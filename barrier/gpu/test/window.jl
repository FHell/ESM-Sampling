# The block for a window of steps (src/window.jl), deterministic: the choice of window and stores on made-up energies; its answer against S itself, symmetric; and a round's solve with it: the same answer within the solver's tolerance.
#   run.sh 16 test/window.jl FIXED.jls RECORD.jls       as for scripts/capacity_chain.jl (H108/start1: 40 nodes hourly)
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, LinearAlgebra, Serialization, Printf, Statistics, Random, Test; const BG = BarrierGPU
function main(a)
    @testset "choice" begin
        E = exp.(0.1 .* randn(MersenneTwister(1), 30, 500)); up = [3, 7, 20]; E[up, [491:500; 1:10]] .*= 50; up_ = log(50) * 3 / 30; z, m = BG.window_choice(E, 3, 20, up_ / 2, 4); @test length(z) == 1 && z[1].first == 491 && z[1].stores == up && z[1].rise > 10m; E[[1, 2, 5], 300:319] .*= 60; z, m = BG.window_choice(E, 3, 20, up_ / 2, 4); @test [q.first for q in z] == [300, 491] && z[1].stores == [1, 2, 5] && z[2].stores == up; @test length(BG.window_choice(E, 3, 20, up_ / 2, 1)[1]) == 1; @test isempty(BG.window_choice(E, 3, 20, 2up_, 4)[1])
    end
    d, s = deserialize.(a[1:2]); W = BG.Widths(s.state.sig, s.law.q, s.law.rho); f = Dict{Any,Any}(); least(n, m) = (; stores=n, hours=72, least=-9.0, most=m)
    @testset "$m windows of $n stores" for (n, m) in ((0, 0), (48, 1), (d.dims.ns, 3))
        P = BG.Problem(d; window=n == 0 ? nothing : least(n, m)); L = BG.LongSteps(BG.Solver(P), d, s.state; set=s.set, w=s.law.w, W); S = L.R.S; BG.to_centre!(L; round=0); ok = BG.round!(L.R); q = L.R.solved; f[n] = Array(S.v.f); @printf("%d stores: %d iterations (%s, begun again %d), window %s\n", n, q.its, q.why, q.again, n == 0 ? "none" : string((; S.notes[:window_seen]..., raised=[B.ring.bad[] for B in S.notes[:window]])))
        @test q.why === :none; n == 0 && continue; @test norm(f[n] .- f[0]) / norm(f[0]) < 1e-3; @printf("   answers apart %.1e\n", norm(f[n] .- f[0]) / norm(f[0]))
        @test length(S.notes[:window]) == m; (; ns, T) = P.dims; for B in S.notes[:window]; J = Array(B.stores); I = mod1.(B.first[]:B.first[]+71, T); rng = MersenneTwister(2); size_ = sqrt.(Array(S.own2)[J, I]); side() = (b_ = zeros(ns, T); b_[J, I] .= size_ .* randn(rng, n, 72); b_); answer(b_) = (y_ = CUDA.zeros(Float64, ns, T); BG.window_answer!(B, y_, CuArray(b_)); y_)
        b, c = side(), side(); y, x = answer(b), answer(c); h, Sy = similar(y), similar(y); BG.stiffness!(S, h, y); BG.levels_(BG.apply_S!, S, Sy, y, h, S.lam); left = Array(Sy)[J, I] .- b[J, I]; r = zeros(ns, T); r[J, I] .= left; e = sqrt(abs(sum(Array(answer(r)) .* r)) / sum(b .* Array(y))); sym = abs(sum(c .* Array(y)) - sum(b .* Array(x))) / sqrt(sum(b .* Array(y)) * sum(c .* Array(x)))
        @printf("   error left in the window %.1e, not symmetric by %.1e, nothing outside: %s\n", e, sym, all(iszero, Array(y)[setdiff(1:ns, J), :])); @test e < 1e-3; @test sym < 1e-4; @test all(iszero, Array(y)[setdiff(1:ns, J), :]) && all(iszero, Array(y)[:, setdiff(1:T, I)])
        end; BG.free!(L)
    end
    @testset "short windows" begin
        (; ns, T) = d.dims; rng = MersenneTwister(5); list = [(; steps=mod1.(a_:a_+w-1, T), stores=sort(randperm(rng, ns)[1:m])) for (a_, w, m) in ((T - 2, 7, 6), (30, 36, 20), (100, 2, 1), (107, 5, 3), (400, 17, ns))]
        P = BG.Problem(d; window=(; least(4, 0)..., given=list)); L = BG.LongSteps(BG.Solver(P), d, s.state; set=s.set, w=s.law.w, W); S = L.R.S; BG.to_centre!(L; round=0); BG.round!(L.R); q = L.R.solved; e0 = norm(Array(S.v.f) .- f[0]) / norm(f[0]); @printf("short windows: %d iterations (%s), answers apart %.1e, raised %d\n", q.its, q.why, e0, S.notes[:shorts].ring.bad[]); @test q.why === :none && e0 < 1e-3; B = S.notes[:shorts]; size_ = sqrt.(Array(S.own2)); inside = falses(ns, T); for z in list; inside[z.stores, z.steps] .= true; end
        side() = (b_ = zeros(ns, T); b_[inside] .= (size_ .* randn(rng, ns, T))[inside]; b_); answer(b_) = (y_ = CUDA.zeros(Float64, ns, T); BG.window_answer!(B, y_, CuArray(b_)); y_); b, c = side(), side(); y, x = answer(b), answer(c); h, Sy = similar(y), similar(y); BG.stiffness!(S, h, y); BG.levels_(BG.apply_S!, S, Sy, y, h, S.lam); left = Array(Sy); @test all(iszero, Array(y)[.!inside])
        for z in list; r = zeros(ns, T); r[z.stores, z.steps] .= (left.-b)[z.stores, z.steps]; e = sqrt(abs(sum(Array(answer(r)) .* r)) / sum((b .* Array(y))[z.stores, z.steps])); @printf("   %d steps, %d stores: error left %.1e\n", length(z.steps), length(z.stores), e); @test e < 1e-3; end
        sym = abs(sum(c .* Array(y)) - sum(b .* Array(x))) / sqrt(sum(b .* Array(y)) * sum(c .* Array(x))); println("   not symmetric by ", sym); @test sym < 1e-4; BG.free!(L)
    end
end
main(ARGS)
