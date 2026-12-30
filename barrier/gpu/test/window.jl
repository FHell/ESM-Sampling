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
end
main(ARGS)
