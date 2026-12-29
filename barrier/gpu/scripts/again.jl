# How many further starts of a solve pay (`again` of `solve!`): rounds from RECORD, thrown away; in every round the solves with each number on the same matrix and right side, one after the other, and the test of each answer with the same random numbers. The state moves with the first number.
#   run.sh 16 scripts/again.jl FIXED.jls RECORD.jls [again=3,1,0] [rounds=10]
# log ratio: of the test, without the exponential number (accepted if larger than -E, and no limit below 0); accepted on average: the mean over the rounds of min(1, exp(log ratio)), 0 where a limit ends below 0, free of the noise of E. Seconds: distances to variables and set-up once a round, solve and test of each number.
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Serialization, Printf, Statistics; const BG = BarrierGPU
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[3:end]); all(in(("again", "rounds")), keys(o)) || error("options"); counts = parse.(Int, split(get(o, "again", "3,1,0"), ",")); n = parse(Int, get(o, "rounds", "10")); d, s = deserialize(a[1]), deserialize(a[2]); c = s.gauss.cg
    (d.k, d.tol, d.blocks) == (s.k, c.tol, length.(c.chosen.blocks)) && d.alone == (haskey(c.chosen, :single) ? c.chosen.single.stores : Int[]) || error("$(a[1]) was made of another record"); println("$(a[2]): $(s.passes) rounds done, round number $(s.round); tolerance $(d.tol), at most $(d.most) iterations")
    P = BG.Problem(d); BG.fits(P, BG.needs_chain(P)); C = BG.Chain(BG.Solver(P), d; s.x, s.gauss.z, s.u, seed=100s.seed + (s.start == "A" ? 1 : 2), s.round); S = C.S; log = [NamedTuple[] for _ in counts]; setups = Float64[]; sec(f) = (CUDA.synchronize(); @elapsed (f(); CUDA.synchronize()))
    for i in 0:n                                          # 0: compilation, its round is made again
        C.round += i > 0; K = BG.Keys(C.seed, C.round + (i == 0)); q = BG.inputs(C, K); keep = i == 0 ? Array.((C.x, C.u, C.z)) : nothing; t = sec(() -> (BG.refresh!(C); BG.shift!(C, K); BG.auxiliaries!(C, K); BG.setup!(S, C.w))); i > 0 && push!(setups, t); i > 0 && @printf("round %d: set-up %.2f s\n", C.round, t)
        for j in [2:length(counts); 1]                    # the first last: its answer moves the state
            r = Ref{Any}(); ok = false; t1 = sec(() -> (r[] = BG.solve!(S, q; again=counts[j]))); t2 = sec(() -> (ok = BG.test!(C, K, r[].why !== :number))); l = C.last; z = (; ok, its=r[].its, starts=r[].again, r[].why, off=sqrt(max(r[].error, 0)) / d.tol, solve=t1, test=t2, ratio=l.logw + l.kink + l.fix, l.fix, below=l.outside); i == 0 && continue; push!(log[j], z)
            @printf("   again %d: %s, %d iterations, %d further starts, %s, error / tolerance %.2f, solve %.2f s; log ratio %.4f (of the solve %.4f), below 0: %d\n", counts[j], ok ? "accepted" : "refused", z.its, z.starts, z.why === :none ? "finished" : "unfinished ($(z.why))", z.off, t1, z.ratio, z.fix, z.below)
        end; flush(stdout); if i == 0; C.x .= CuArray(keep[1]); C.u .= CuArray(keep[2]); C.z .= CuArray(keep[3]); elseif log[1][end].ok; BG.take!(C); end
    end
    chance(z) = z.below > 0 ? 0.0 : min(1.0, exp(z.ratio)); println("\nagain | seconds a round, set-up and all | solve | iterations | further starts | unfinished | refused | refused on average % | by the ratio alone % | mean, spread of the log ratio")
    for (j, l) in enumerate(log); r = [z.ratio for z in l]; @printf("%d | %.2f | %.2f | %.0f | %.2f | %d of %d | %d | %.2f | %.2f | %.3f %.3f\n", counts[j], mean(setups) + mean(z.solve + z.test for z in l), mean(z.solve for z in l), mean(z.its for z in l), mean(z.starts for z in l), count(z -> z.why !== :none, l), n, count(z -> !z.ok, l), 100 * (1 - mean(chance, l)), 100 * (1 - mean(min(1, exp(x)) for x in r)), mean(r), std(r)); end
end
main(ARGS)
