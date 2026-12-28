# The round on the GPU against the CPU's (scripts/rounds.jl), with the CPU's random numbers.
#   run.sh 16 test/rounds.jl DIR [mode=parts|free|restart|all] [rounds=20] [room=4] [loss=1e-9] [Tc=Float64] [mixed=true] [digits=0.1] (the coarse chain; the CPU's is in single)
# parts: every round from the CPU's state before it, part by part; the solves agree within the tolerance of the solver alone, so the test and the move are also made with the CPU's f. free: the GPU goes on by itself from the first state; how far it drifts, whether a decision differs.
# restart: the GPU's own numbers: the same bits again after a restart from a saved state, on a chain made anew. Deterministic.
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, LinearAlgebra, Serialization, Printf, Statistics, Test; const BG = BarrierGPU; include("cpu_numbers.jl")
largest(X, Y) = maximum(abs.(X .- Y)); worse(X, Y) = (i = X .!= Y; any(i) ? maximum(abs.(X[i] .- Y[i]) ./ abs.(Y[i])) : 0.0)
sides_kernel!(b, w, s) = (a = Int(BG.threadIdx().x) + (Int(BG.blockIdx().x) - 1) * 64; t = Int(BG.blockIdx().y); (@inbounds a <= size(b, 1) && (b[a, t] = BG.side(s, w, a, t))); return)
"How far the distances are apart: grid's limits with other bits (the last step apart: there the CPU adds up a row in another order), the largest difference of the last step, and of the levels' limits in units of the round-off of the largest level"
function rooms(P, U, V, up); (; mx, T) = P.dims; ns = P.dims.ns; X, Y = U[1:mx, 1:T-1], V[1:mx, 1:T-1]; return count(X .!= Y), largest(U[1:mx, T], V[1:mx, T]), max(largest(U[mx+1:mx+ns, :] ./ up, V[mx+1:mx+ns, :] ./ up), largest(U[mx+ns+1:end, :] ./ up, V[mx+ns+1:end, :] ./ up)) / eps(); end
levels_off(P, X, Y, up) = (nx = P.dims.nx; (largest(X[1:nx, :], Y[1:nx, :]), largest(X[nx+1:end, :] ./ up, Y[nx+1:end, :] ./ up) / eps()))      # coordinates of the steps; levels in the same units
odds(l) = l.logw + l.kink + l.fix                          # log of the ratio that the test compares
load(dir, i) = deserialize(joinpath(dir, "round$(lpad(i, 3, '0')).jls"))
function parts(C, d, dir, N)
    S = C.S; P = S.P; (; T, nx, mx, ns, ml) = P.dims; m = mx + 2ns; o = P.host.stores; qs = [fill(d.k, mx); fill(d.kw, 2ns); fill(d.k, ns)]; b = CUDA.zeros(Float64, ml, T); zz = CUDA.zeros(Float64, nx + ns, T); solves = NamedTuple[]; up = Array(C.F.up); tiny = 8eps() * maximum(up)      # a few times the round-off of the largest level: what a sum with levels may differ by
    for i in 1:N
        q = load(dir, i); K = BG.gpu(cpu_numbers(d, P, d.seed, q.round)); BG.put_state!(C; q.x, q.z, q.u); C.round = q.round; BG.refresh!(C); BG.shift!(C, K); u, us = Array(C.u), BG.limits_here(P, q.us); x, xs = Array(C.x), BG.to_here(P, q.xs); bits, last_, lev = rooms(P, u, us, up); ex = levels_off(P, x, xs, up); BG.auxiliaries!(C, K); w = Array(C.w); r = BG.limits_here(P, q.r); wc = [r .^ 2 ./ qs[1:m]; q.walls[o, :, 1] .^ 2]; on = (w .> 0) .== (wc .> 0); ez = largest(Array(C.z), BG.limits_here(P, q.zs)); g_ = 1:mx; ew = worse((w .* on)[g_, :], (wc .* on)[g_, :]); el = worse((w .* on)[mx+1:end, :], (wc .* on)[mx+1:end, :]); flips = count(!, on)
        sg = sign.(q.walls[o, :, 1]); wa = sg .* q.walls[o, :, 3]; here = sg .!= 0; ea = any(here) ? largest(Array(C.wa)[here], wa[here]) : 0.0; n = BG.inputs(C, K); @cuda threads=64 blocks=(cld(ml, 64), T) sides_kernel!(b, n.w, n.b); s = [BG.limits_here(P, q.s); q.walls[o, :, 2]]; bc = 2 .* sqrt.(qs) .+ 2 .* s ./ d.kap; bc[m+1:ml, :] .*= sg; B = Array(b); act = (w .> 0) .& on; eb = largest(B[act], bc[act])
        @printf("round %d: distances of the grid with other bits %d, last step apart %.1e; levels apart %.1f of their round-off, coordinates %.1e; scores %.1e; weights of the grid %.1e relative, of levels and walls %.1e, limits with another choice %d; walls' constants %.1e; right-hand side %.1e\n", i, bits, last_, max(lev, ex[2]), ex[1], ez, ew, el, flips, ea, eb)
        @test bits == 0; @test last_ < tiny; @test lev <= 8 && ex[2] <= 8 && ex[1] == 0; @test ez < 1e-12; @test ew < 1e-6; @test el < 1e-3; @test flips == 0; @test ea < 1e-9; @test eb < 1e-6; isempty(q.count) || @test Array(C.count) == q.count[invperm(d.thin.order)][o]
        BG.setup!(S, C.w); v = BG.solve!(S, n); BG.test!(C, K); own = C.last; f = CuArray(BG.to_here(P, q.f)); zz .= S.v.f .- f; apart = sqrt(P.opts.c * BG.energy(S, zz, n.w)) / d.tol; S.v.f .= f; ok = BG.test!(C, K); l = C.last; c = q.last
        @printf("   test with the CPU's f: log w %.9g (CPU %.9g), residual %.6g (%.6g), kinks %.6g (%.6g), below 0 %d (%d), walls %d (%d): log ratio apart %.1e, %s\n", l.logw, c.logw, l.fix, c.fix, l.kink, c.kink, l.outside, c.outside, l.walls, c.walls, abs(odds(l) - odds(c)), ok == c.ok ? "same decision" : "OTHER DECISION")
        @test ok == c.ok; @test (l.outside, l.walls, l.hit) == (c.outside, c.walls, c.hit); c.outside == 0 && @test abs(odds(l) - odds(c)) < 1e-4
        if l.outside > 0; b_ = copy.((C.x, C.u)); C.x .= S.v.f .- C.x; C.u .= 0; @cuda threads=64 blocks=T shmem=8 * 64 BG.refresh_kernel!(C.part, C.u, C.x, C.F, P.G, nx, mx, ns); n_ = count((Array(C.u) .<= 0) .& (Array(C.w)[1:m, :] .== 0)); println("   of the distances below 0 without a variable: $(l.unseen), counted anew $n_"); @test l.unseen == n_; copyto!.((C.x, C.u), b_); end
        c.ok && BG.take!(C); nxt = load(dir, i + 1); a = Array(C.x), Array(C.u), Array(C.z); ro = rooms(P, a[2], BG.limits_here(P, nxt.u), up); eg = largest(a[2][1:mx, :], BG.limits_here(P, nxt.u)[1:mx, :]); lo = levels_off(P, a[1], BG.to_here(P, nxt.x), up); e = (lo[1], ro[1], eg, max(ro[3], lo[2]), largest(a[3], BG.limits_here(P, nxt.z))); @test e[1] == 0; @test e[3] < tiny; @test e[4] <= 8; @test e[5] < 1e-4;      # the shifts leave levels with other last bits, and the move reads them
         m_ = -K.test
        @printf("   state after the round: coordinates %.1e, distances of the grid with other bits %d, largest %.1e, levels %.1f of their round-off, scores %.1e | solve: %s, %d iterations (CPU %d), apart / tol %.2g, log ratio %.6g (CPU %.6g, needs %.6g), %s\n", e..., v.why, v.its, q.its, apart, odds(own), odds(c), m_, own.ok == c.ok ? "same decision" : "OTHER DECISION"); flush(stdout)
        push!(solves, (; v.why, v.its, cpu=q.its, apart, gap=abs(odds(own) - odds(c)), margin=abs(odds(c) - m_), same=own.ok == c.ok, inside=c.outside == 0)); @test v.why === :none
    end
    g(k) = getindex.(solves, k); inn = filter(z -> z.inside, solves); @printf("own solves over %d rounds: iterations %.1f (CPU %.1f), answers apart / tol: median %.2g, largest %.2g; log ratios apart: median %.2g, largest %.2g; decisions that differ %d\n", N, mean(g(:its)), mean(g(:cpu)), median(g(:apart)), maximum(g(:apart)), median([z.gap for z in inn]), maximum(z -> z.gap, inn; init=0.0), count(!, g(:same)))
    @test all(z -> z.same || z.margin <= 2z.gap, solves); @test maximum(g(:apart)) < 2      # another decision only where the log ratio is nearer to the limit than the solves are apart. Two answers with an error of tol each
end
function free(C, d, dir, N)
    P = C.S.P; q = load(dir, 1); BG.put_state!(C; q.x, q.z, q.u); C.round = q.round - 1; other = 0
    for i in 1:N
        q = load(dir, i); ok = BG.round!(C; given=BG.gpu(cpu_numbers(d, P, d.seed, q.round))); n = load(dir, i + 1); e = abs.(Array(C.x) .- BG.to_here(P, n.x)); l, c = C.last, q.last; other += ok != c.ok
        @printf("round %d by itself: %s, %d iterations (CPU %d), accepted %d %d, below 0 %d %d, log ratio %.6g (CPU %.6g); coordinates apart: median %.1e, 99.9 %% %.1e, largest %.1e; scores: largest %.1e%s\n", i, C.solved.why, C.solved.its, q.its, ok, c.ok, l.outside, c.outside, odds(l), odds(c), median(e), quantile(vec(e), 0.999), maximum(e), largest(Array(C.z), BG.limits_here(P, n.z)), ok == c.ok ? "" : "  OTHER DECISION"); flush(stdout)
    end
    println("by itself over $N rounds: decisions that differ $other"); println("further starts, repair steps, solves not finished: ", C.solves); @test C.solves[:unfinished] == 0
end
function restart(C, d, dir)
    q = load(dir, 1); BG.put_state!(C; q.x, q.z, q.u); C.round = 0; for _ in 1:2; BG.round!(C); end; s = BG.state(C); for _ in 1:2; BG.round!(C); end; a = BG.state(C)
    D = BG.Chain(C.S, d; s.x, s.z, s.u, s.seed, s.round); for _ in 1:2; BG.round!(D); end; b = BG.state(D); @test a.x == b.x && a.u == b.u && a.z == b.z && C.last == D.last; println("own numbers, 2 rounds, saved, 2 rounds more: the same bits after the restart: $(a.x == b.x); last test $(D.last)")
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[2:end]); dir = a[1]; mode = get(o, "mode", "all"); N = min(parse(Int, get(o, "rounds", "20")), count(startswith("round"), readdir(dir)) - 1); d = deserialize(joinpath(dir, "fixed.jls")); P = BG.Problem(d; room=parse(Float64, get(o, "room", "4")), digits=parse(Float64, get(o, "digits", "0.1")), loss=parse(Float64, get(o, "loss", "1e-9")), Tc=get(o, "Tc", "Float64") == "Float32" ? Float32 : Float64, mixed=get(o, "mixed", "true") == "true"); q = load(dir, 1)
    C = BG.Chain(BG.Solver(P), d; q.x, q.z, q.u, d.seed); println(CUDA.name(CUDA.device()), " on ", gethostname(), "; ", dir, "; ", mode, "; coarse chain in ", P.opts.mixed ? "single matrices, double vectors" : P.opts.Tc, "; thin ", d.thin === nothing ? "off" : d.thin.z)
    @testset "$(basename(dir)) $mode" begin; mode in ("parts", "all") && parts(C, d, dir, N); mode in ("free", "all") && free(C, d, dir, N); mode in ("restart", "all") && restart(C, d, dir); end
end
main(ARGS)
