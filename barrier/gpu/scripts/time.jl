# Seconds of set-up and solve of one exported state, by parts and as a whole, and the memory.   run.sh 16 scripts/time.jl FILE [piece=512] [ring_piece=512] [Tc=Float32] [Tf=Float64] [diff=true] [parts=1] [blocks=true] [profile=false]
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, LinearAlgebra, Serialization, Printf, Statistics; const BG = BarrierGPU
line(D, n) = join([@sprintf("%s %.1f", k, 1e3D[k] / n) for k in sort!(collect(keys(D)); by=k -> -D[k])], " | ")
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[2:end]); g(k, v) = get(o, k, v); int(k, v) = parse(Int, g(k, v)); F(k, v) = Dict("Float64" => Float64, "Float32" => Float32)[g(k, v)]; d = deserialize(a[1]); c = d.cpu; GC.gc(); free = CUDA.free_memory()
    t0 = @elapsed P = BG.Problem(d; piece=int("piece", "512"), ring_piece=int("ring_piece", "512"), Tc=F("Tc", "Float32"), Tf=F("Tf", "Float64"), diff=g("diff", "true") == "true", blocks=g("blocks", "true") == "true", rounds=BG.ring_rounds(d.dims.T; parts=int("parts", "1")))
    t1 = @elapsed (S = BG.Solver(P); st = BG.round_state(P, d); CUDA.synchronize()); println(CUDA.name(CUDA.device()), " on ", gethostname(), "; ", basename(a[1]), "; ", join(a[2:end], " ")); @printf("tables %.1f s, arrays %.1f s; %d and %d passes, merged rows %d, %d with stores\n", t0, t1, P.S.F.n, P.S.B.n, P.M.n, P.M.on)
    BG.setup!(S, st.w); q = BG.solve!(S, st); BG.solve!(S, st; clock=true); empty!(S.time); n = 5; ts, tl, both = Float64[], Float64[], Float64[]
    for _ in 1:n; CUDA.synchronize(); push!(ts, @elapsed (BG.setup!(S, st.w); CUDA.synchronize())); end; parts = copy(S.time); for _ in 1:n; push!(tl, @elapsed (q = BG.solve!(S, st); CUDA.synchronize())); push!(both, @elapsed (BG.setup!(S, st.w); BG.solve!(S, st); CUDA.synchronize())); end
    empty!(S.time); BG.solve!(S, st; clock=true)
    @printf("CPU %s, %d threads: set-up %.3f s, solve %.3f s, %d iterations\nset-up %.4f s (%.4f to %.4f); ms: %s\n", c.node, c.threads, c.setup_s, c.solve_s, c.its, median(ts), extrema(ts)..., line(parts, n))
    @printf("solve %.4f s (%.4f to %.4f), %s, %d iterations, %d further repair steps, %.2f ms per iteration with start and end; ms per iteration by parts, synchronised: %s\nset-up and solve %.4f s (%.4f to %.4f)\n", median(tl), extrema(tl)..., q.why, q.its, q.more, 1e3median(tl) / q.its, line(S.time, q.its), median(both), extrema(both)...)
    gb(x) = round(BG.bytes(x) / 1e9; digits=2); ring(R) = (R.H, R.E, R.F, R.H1, R.E1, R.F1, R.V, R.X); println("GB: tables $(gb((P.S, P.M, P.C, P.G, P.V))), state (w, b, a0) $(gb(st)), factors by position $(gb((S.L, S.D, S.wc))), along the lanes $(gb(S.K)), merged weights $(gb(S.wm)), capped limits $(gb(S.Y)), levels' vectors $(gb((S.v, S.own, S.own2, S.lam, S.Z))), blocks $(gb(ring(S.blocks))), coarse chain $(gb(ring(S.coarse)))")
    m = S.mk; println("GB, set-up alone: coarse chain in double $(gb((m.K, m.g, m.C, m.diag))), single stores $(gb((m.K1, m.g1))), pieces of the energies $(gb((m.U, m.V))), pieces of the chains $(gb((m.coarse.S, m.coarse.W, m.blocks.S, m.blocks.W)))"); @printf("taken from the card %.2f GB\n", (free - CUDA.free_memory()) / 1e9)
    println(S.notes[:capped], ", stiff steps ", S.notes[:stiff]); g("profile", "false") == "true" && (show(stdout, CUDA.@profile BG.setup!(S, st.w)); show(stdout, CUDA.@profile BG.solve!(S, st)); println())
end
main(ARGS)
