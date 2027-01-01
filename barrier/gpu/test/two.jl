# The answer of a round as two numbers (`Halves` of src/steps.jl) against one. Deterministic.   run.sh 4 test/two.jl FIXED.jls RECORD.jls
# (1) Ordinary rounds from a centre: the same decisions, distances and coordinates the same but for round-off. (2) A hard state: one balance at 1e-9 or 1e-10 from its limit, its coordinates shifted by 1e5 (the constants of the limits take the shift up, so the state is as good as before): every solve ends within
# the tolerance, and the move there and back with the same answer gives the distances back. One number is run beside it and only reported.
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Serialization, Test, Printf; const BG = BarrierGPU
function run_(d, s, two; far=1e5, hour=3022)
    L = BG.LongSteps(BG.Solver(BG.Problem(merge(d, (; two)))), d, s.state; s.set, s.law.w, W=BG.Widths(s.state.sig, s.law.q, s.law.rho), correctors=4); R = L.R; P = R.S.P; (; nx, ns, mx) = P.dims; BG.to_centre!(L; seed=3, round=0)
    plain = [(ok = BG.round!(R; shorten=i <= 8); (; ok, R.solved.why, R.last.fix, x=Array(R.x), u=Array(R.u))) for i in 1:16]; hard = NamedTuple[]
    rows = d.rows; grid = [a for a in 1:mx if count(p -> rows.i[p] <= nx && abs(rows.v[p]) != 1, rows.p[a]:rows.p[a+1]-1) >= 4]; a = grid[end÷2]; J = [Int(rows.i[p]) for p in rows.p[a]:rows.p[a+1]-1 if rows.i[p] <= nx]
    x, u, z, a0 = Array(R.x), Array(R.u), Array(R.z), Array(R.F.a0); x[J, hour] .-= far; for b in 1:mx; a0[b, hour] += far * sum(rows.v[p] for p in rows.p[b]:rows.p[b+1]-1 if rows.i[p] in J; init=0.0); end
    for near in (1e-9, 1e-10)
        a1 = copy(a0); u1 = copy(u); a1[a, hour] -= u1[a, hour] - near; u1[a, hour] = near; R.F.a0 .= CuArray(a1)
        for i in 1:5
            R.x .= CuArray(x); R.u .= CuArray(u1); R.z .= CuArray(z); back = Ref(0.0); at = Ref(0.0)
            ok = BG.round!(R; between=K -> (k = Array.((R.x, R.u, R.z)); BG.take!(R); all(>(0), Array(R.u)) && BG.refresh!(R); BG.take!(R); e = abs.(Array(R.u) .- k[2]) ./ k[2]; back[] = maximum(e); at[] = e[a, hour]; copyto!.((R.x, R.u, R.z), k)))
            push!(hard, (; near, ok, R.solved.why, R.solved.its, R.solved.again, err=R.solved.error / P.opts.tol^2, back=back[], at=at[], R.last.fix)); end
    end
    return plain, hard, a, length(J)
end
function main(a)
    d, s = deserialize.(a[1:2]); p1, h1, row, n = run_(d, s, false); GC.gc(); CUDA.reclaim(); p2, h2, = run_(d, s, true); off(f) = maximum(maximum(abs, getfield(q, f) .- getfield(p, f)) for (p, q) in zip(p1, p2))
    @printf("16 rounds from a centre: %d and %d accepted, the same decisions: %s; coordinates apart by %.1e, distances by %.1e at most, corrections by %.1e\nlimit %d with %d coordinates:\n", count(p.ok for p in p1), count(p.ok for p in p2), [p.ok for p in p1] == [p.ok for p in p2], off(:x), off(:u), off(:fix), row, n)
    for (name, h) in (("one", h1), ("two", h2)), q in h; @printf("   %s, distance %.0e: %s, %s, %d iterations, %d further starts, squared error / tolerance %.2g, correction %.3f; there and back: worst %.1e, that limit %.1e\n", name, q.near, q.ok ? "accepted" : "refused", q.why, q.its, q.again, q.err, q.fix, q.back, q.at); end
    @testset "answers of two numbers" begin; @test [p.ok for p in p1] == [p.ok for p in p2]; @test off(:u) < 1e-3; @test all(q -> q.why === :none, h2); @test all(q -> q.back < 1e-6, h2); end
end
main(ARGS)
