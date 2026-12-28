# Seconds of whole rounds with the chain's own random numbers, by parts, and the memory.   run.sh 16 scripts/time_round.jl DIR [rounds=10] [piece=512] [Tc=Float64] [mixed=true]   (DIR: what scripts/rounds.jl wrote)
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Serialization, Printf, Statistics; const BG = BarrierGPU
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[2:end]); n = parse(Int, get(o, "rounds", "10")); d = deserialize(joinpath(a[1], "fixed.jls")); q = deserialize(joinpath(a[1], "round001.jls")); free = CUDA.free_memory()
    P = BG.Problem(d; piece=parse(Int, get(o, "piece", "512")), Tc=get(o, "Tc", "Float64") == "Float32" ? Float32 : Float64, mixed=get(o, "mixed", "true") == "true"); C = BG.Chain(BG.Solver(P), d; q.x, q.z, q.u, d.seed); S = C.S; println(CUDA.name(CUDA.device()), " on ", gethostname(), "; ", join(a, " ")); for _ in 1:2; BG.round!(C); end; out = -C.outside; empty!(S.time); ts = Float64[]; its = Int[]; ok = 0
    for _ in 1:n; CUDA.synchronize(); push!(ts, @elapsed (ok += BG.round!(C); CUDA.synchronize())); push!(its, C.solved.its); end; out += C.outside; println("solves of all rounds: ", C.solves, "; coarse chain in ", P.opts.mixed ? "single matrices, double vectors" : P.opts.Tc, "; iterations by round: ", join(its, " "))
    @printf("round: median %.4f s (%.4f to %.4f), %.1f iterations, taken %d of %d, refused for a distance below 0: %d, distances kept %d\nms per round: %s\n", median(ts), extrema(ts)..., mean(its), ok, n, out, C.kept, join([@sprintf("%s %.1f", k, 1e3S.time[k] / n) for k in sort!(collect(keys(S.time)); by=k -> -S.time[k])], " | "))
    gb(x) = @sprintf("%.3f", BG.bytes(x) / 1e9); @printf("GB: state x %s, u %s, z %s; round: weights %s, walls %s; fixed: distances at 0 %s, tables of the scores %s; taken from the card %.2f\n", gb(C.x), gb(C.u), gb(C.z), gb(C.w), gb((C.wt, C.wa)), gb((C.F.a0, C.F.lo, C.F.up)), gb((C.F.tab, C.F.tabw)), (free - CUDA.free_memory()) / 1e9)
    d.thin === nothing || @printf("level limits with a variable %.3f\n", sum(Array(C.count)) / (2d.dims.ns * d.dims.T)); println(S.notes[:capped], ", stiff steps ", S.notes[:stiff])
end
main(ARGS)
