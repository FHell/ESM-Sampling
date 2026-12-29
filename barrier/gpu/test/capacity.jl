# Capacity steps on the GPU (src/capacity.jl) against the CPU's (barrier/src/longstep.jl; scripts/capacity_side.jl) with the CPU's random numbers. Deterministic.
#   run.sh 16 test/capacity.jl FIXED.jls RECORD.jls [CPU.jls ...] [digits=10] [cdigits=1] [lag=2] [room=4] [own=1]
# Without files, always: the widths with directions, one column against the CPU's vector form (bits), two and three against the dense matrix; the constants of the limits. Per file: the steps in it, from the record's state on, with the file's tolerances: what the step made. own=1: own random numbers: a side check changes nothing, a restart goes on with the same bits.
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, LinearAlgebra, Random, Serialization, Printf, Statistics, Test; const BG = BarrierGPU; include("cpu_numbers.jl")
module Vector_; using LinearAlgebra; mutable struct LongSteps; sig; q; rho; v; w; lo; hi; end; end      # the CPU's own text
BG.pick!(Vector_, joinpath(@__DIR__, "..", "..", "src", "longstep.jl"), (:place, :stride_, :pull, :drift!))
off(a, b) = maximum(abs.(a .- b)); rel(a, b) = off(a, b) / maximum(abs, b)
"the way by the dense L alone: up to the next bound, there v <- v less twice its part along that row"
function dense_drift(A, D, v, y, T, lo, hi)
    v, y = copy(v), copy(y); hits = 0; while true; dy = D .* (A * v); ts = [dy[i] > 0 ? (hi[i] - y[i]) / dy[i] : dy[i] < 0 ? (lo[i] - y[i]) / dy[i] : Inf for i in eachindex(y)]; t, i = findmin(max.(ts, 0.0)); t >= T && return y .+ T .* dy, v, hits; y .+= t .* dy; y[i] = dy[i] > 0 ? hi[i] : lo[i]; T -= t; l = A[i, :]; v .-= 2 * dot(l, v) / dot(l, l) .* l; hits += 1; end
end
function widths(n=60)
    rng = Xoshiro(3); D = exp.(randn(rng, n)); w = exp.(randn(rng, n)); f = randn(rng, n); lo, hi = fill(0.1, n), 0.2 .+ 3 .* rand(rng, n); c = lo .+ rand(rng, n) .* (hi .- lo); y0 = BG.Moves.place(w, c); zl, zh = BG.Moves.place(w, lo), BG.Moves.place(w, hi)
    q = normalize(randn(rng, n)); v = randn(rng, n); W = BG.Widths(D, q, 0.05); V = Vector_.LongSteps(D, q, 0.05, copy(v), w, lo, hi); v1, y1, y2 = copy(v), copy(y0), copy(y0); BG.drift!(W, v1, y1, 1.0, zl, zh); Vector_.drift!(V, y2, 1.0)
    e = (off(BG.stride_(W, v), Vector_.stride_(V, v)), off(BG.pull_back(W, f), Vector_.pull(V, f)), off(y1, y2), off(v1, V.v)); println("one direction against the CPU's vector form: L v, L'f, way, velocity after it apart by ", e); @test all(==(0), e)
    for m in 2:3
        Q = Matrix(qr(randn(rng, n, m)).Q); rho = [0.05, 0.3, 0.7][1:m]; W = BG.Widths(D, Q, rho); A = I - Q * Diagonal(1 .- rho) * Q'; v1, y1 = copy(v), copy(y0); BG.drift!(W, v1, y1, 1.0, zl, zh); y2, v2, hits = dense_drift(A, D, v, y0, 1.0, zl, zh); vb, yb = -v1, copy(y1); BG.drift!(W, vb, yb, 1.0, zl, zh)
        e = (rel(BG.stride_(W, v), D .* (A * v)), rel(BG.pull_back(W, f), A' * (D .* f)), rel(y1, y2), rel(v1, v2), abs(norm(v1) / norm(v) - 1), rel(yb, y0), rel(vb, -v)); @printf("%d directions against the dense matrix, %d reflections: L v %.1e, L'f %.1e, way %.1e, velocity %.1e; |v| %.1e; back to the start %.1e, %.1e\n", m, hits, e...); @test hits > 0; @test maximum(e) < 1e-10; @test all(zl .<= y1 .<= zh)
    end
    @test_throws ErrorException BG.Widths(D, [q q], [0.1, 0.1]); @test_throws ErrorException BG.Widths(D, 2q, 0.1); return
end
eps_of(s, step) = (z = haskey(s.law0, :slow) ? parse.(Float64, split(s.law0.slow, ":")) : (0.0, s.set.eps); step < z[1] ? z[2] : s.set.eps)
function main(a)
    files = filter(z -> !occursin("=", z), a); o = Dict(split(z, "="; limit=2) for z in a if occursin("=", z)); all(in(("digits", "cdigits", "lag", "room", "own")), keys(o)) || error("options"); num(k, v) = parse(typeof(v), get(o, k, string(v))); d, s = deserialize.(files[1:2]); W = BG.Widths(s.state.sig, s.law.q, s.law.rho); println(CUDA.name(CUDA.device()), " on ", gethostname(), "; ", files[1])
    make(set, S) = BG.LongSteps(S, d, s.state; set, s.law.w, W, digits=num("cdigits", 1.0), lag=num("lag", 2)); solver(tol) = (P = BG.Problem(merge(d, (; tol)); room=num("room", 4.0), digits=num("digits", 10.0)); BG.fits(P, BG.needs_steps(P, d.steps)); BG.Solver(P))
    @testset "capacity steps" begin
        widths()
        for f in files[3:end]
            c = deserialize(f); L = make(c.set, solver(c.set.tol)); R = L.R; P = R.S.P; (; T, mx, ns) = P.dims; @printf("%s: tol %g, acc %g\n", basename(f), c.set.tol, c.set.acc)
            given(i) = i == 0 ? BG.limits_here(P, CpuNumbers.normals((mx + 2ns) * T, d.seed, R.round, (1 << 28) + 7)) : BG.gpu(cpu_numbers(d, P, d.seed, R.round + 1))
            for q in c.steps
                L.eps = q.eps; BG.capacity_step!(L; given); I, J = L.info, q.info; z = BG.state(L); same = I.ok .== J.ok; ref = L.host.beta .* d.steps.cost
                @printf("step %d: centre: %d steps, %d iterations (CPU %d, %d); capacities apart %.1e relative, centre: coordinates %.1e of the largest, distances %.1e relative at worst, prices %.1e\n", q.step, I.steps, I.drag, J.steps, J.drag, maximum(abs.(z.kap ./ q.kap .- 1)), rel(z.x, q.x), maximum(abs.(z.u ./ q.u .- 1)), maximum(abs.(z.p ./ q.p .- 1)))
                @printf("   rounds: iterations %.1f (%.1f), decisions that differ %d of %d, state after them: coordinates apart: median %.1e, largest %.1e; price sums apart, in shares of beta x capital cost: median %.1e, largest %.1e (their noise in one round, median %.1e); cut off %.1e, clipped %d (%d); cost %.10g (%.10g)\n", mean(I.its), mean(J.its), count(!, same), length(same), median(abs.(z.cx .- q.cx)), off(z.cx, q.cx), median(abs.(I.s .- J.s) ./ ref), maximum(abs.(I.s .- J.s) ./ ref), median(J.noise ./ ref), maximum(abs.(I.cut .- J.cut) ./ ref), sum(I.hit), sum(J.hit), I.cost, J.cost)
                @printf("   force apart %.1e of the largest, velocity %.1e at most (its size 1); not finished: %d solves of the way, %d of the rounds\n", rel(z.force, q.force), off(z.v, q.v), I.gave, I.unfinished); flush(stdout); q.step == s.state.step + 1 && @test maximum(abs.(z.kap ./ q.kap .- 1)) < 1e-12; @test all(same) || c.set.tol > 1e-3; @test z.round == q.round
            end
            BG.constants!(L, c.steps[end].kap); a0 = BG.limits_here(P, c.a0); b = L.C.a0; e = (count(Array(b.a0) .!= a0[1:mx, :]), count(Array(b.lo) .!= a0[mx+1:mx+ns, 1]), count(Array(b.up) .!= a0[mx+ns+1:end, 1])); println("constants of the limits at the CPU's capacities with other bits: ", e); @test all(==(0), e); BG.free!(L); L = R = nothing
        end
        if num("own", 1) == 1
            S = solver(d.tol); L = make(s.set, S); L.eps = eps_of(s, L.step); BG.capacity_step!(L); z = BG.state(L); y = Array(L.R.z); b = BG.side_check!(L, d.steps.cost; rounds=20); z2 = BG.state(L); @test isequal(z, z2) && y == Array(L.R.z); L.eps = eps_of(s, L.step); BG.capacity_step!(L); u = BG.state(L)
            M = BG.LongSteps(S, d, z; s.set, s.law.w, W, digits=num("cdigits", 1.0), lag=num("lag", 2)); M.eps = eps_of(s, M.step); BG.capacity_step!(M); w = BG.state(M); ok = isequal(u, w) && L.info.s == M.info.s && L.info.cost == M.info.cost; println("own numbers: a step, side check, a step; the second again from the state after the first, all arrays anew: the same bits: $ok"); @test ok
            BG.to_centre!(L; seed=5, round=1000, quiet=2); p1 = [BG.price_round!(L)[1] for _ in 1:4]; al = L.R.F.alpha; BG.to_centre!(L; seed=5, round=1000, quiet=2); p2 = [BG.price_round!(L)[1] for _ in 1:4]; @test p1 == p2 && al == d.alpha; println("rounds from the centre by a given seed, the first two with alpha = 0, twice: the same prices: $(p1 == p2)")
        end
    end
end
main(ARGS)
