# Why the solves of the rounds of step 41 did not finish (start big): the first rounds of that step again from its centre (state of the record), the threshold for capping a pivot, the capped limits, the iterations; with other `digits`, and with the labels of single stores learned anew at that centre. The chain is not touched.
#   run.sh 16 campaigns/H112/solver41.jl FIXED.jls RECORD.jls DIRECTION.jls ROUNDS CASE...       CASE: name:digits:old|anew|OTHER.jls (the labels of that record)
include(joinpath(pwd(), "barrier/gpu/src/BarrierGPU.jl")); using .BarrierGPU, CUDA, Serialization, Printf, Statistics; const BG = BarrierGPU
function main(a)
    d, s, q = deserialize.(a[1:3]); d = merge(d, (; most=1500)); n = parse(Int, a[4]); W = BG.Widths(q.D, q.q, q.rho); o = s.gpu.asked; wall = BG.walls(s.law.w, W.D, o.wall); println(s.start, " after step ", s.state.step, ", round ", s.state.round, ", open ", s.state.open)
    make(digits, alone) = (P = BG.Problem(BG.Problem(d; room=4.0, digits), d.lists, BG.zones_of(d, alone)); BG.LongSteps(BG.Solver(P), d, s.state; set=s.set, w=wall, W, digits=o.cdigits, o.lag, o.correctors, o.most, short=true, short_most=o.shortmost, short_acc=o.shortacc, short_even=o.shorteta, short_guard=o.shortguard, short_early=o.shortearly, o.patience, o.quiet, o.shorten, o.rough, shares=BG.Shares(s.gpu.share.state)))
    for c in a[5:end]
        name, digits, labels = split(c, ":"); digits = parse(Float64, digits); first_ = labels in ("old", "anew") ? s.gpu.alone : deserialize(String(labels)).gpu.alone; @printf("%s: %d labels, %d of them the record's own\n", name, length(first_), length(intersect(first_, s.gpu.alone))); L = make(digits, first_)
        if labels == "anew"; t = @elapsed z = BG.learn(L); alone = d.stores[z.stores[1:length(s.gpu.alone)]]; @printf("%s: labels learned in %.0f s, iterations %s, smallest value %.2g, %d of %d as before\n", name, t, join(z.its, " "), z.least, length(intersect(alone, s.gpu.alone)), length(alone)); BG.free!(L); L = make(digits, alone); end
        R = L.R; S = R.S; ran = s.set.calm + s.set.relax; BG.to_centre!(L; round=s.state.round - ran); v = L.C; @printf("%s: distances at the centre %.3g to %.3g, x finite %s\n", name, minimum(v.s), maximum(v.s), all(isfinite, v.x))
        for i in 1:n
            t = @elapsed (p = BG.price_round!(L)[1]); own = Array(S.own); pos = filter(>(0), vec(own)); j = argmin(ifelse.(own .> 0, own, Inf)); N = S.notes
            @printf("%s %2d: %4d iterations (%s, begun again %d, error %.1e), ok %s, %.1f s | threshold %.3g, least own energy %.3g (store %d, step %d), median %.3g, largest %.3g, zero %d | capped %d in %d steps, most %d, factorisations at most %d, dropped %d | largest price sum %.3g\n", name, i, R.solved.its, R.solved.why, R.solved.again, R.solved.error, R.last.ok, t, N[:need], minimum(pos), j[1], j[2], median(pos), maximum(pos), length(own) - length(pos), N[:capped].limits, N[:capped].steps, N[:capped].most, N[:capped].most_factorisations, N[:capped].dropped, maximum(abs, p)); flush(stdout)
        end
        BG.free!(L)
    end
end
main(ARGS)
