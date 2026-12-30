# X72: the first rounds from a centre with the block for a window of scarce hours (barrier/gpu/src/window.jl) and without. Each case goes the same rounds twice; the second time is printed (nothing compiles then).
#   run.sh 16 campaigns/H112/window41.jl FIXED.jls RECORD.jls SETTINGS.jls DIRECTION.jls ROUNDS CASE ...       as slow41.jl; CASE: STORES:LEAST (0:0 without; LEAST 1 the rule, a window for every such rise, at most 4; the runs of X72 had one window and the comparison with the next)
include(joinpath(pwd(), "barrier/gpu/src/BarrierGPU.jl")); using .BarrierGPU, CUDA, Serialization, Printf; const BG = BarrierGPU
function main(a)
    d, s, r, q = deserialize.(a[1:4]); d = merge(d, (; most=1500)); W = BG.Widths(q.D, q.q, q.rho); o = r.gpu.asked; wall = BG.walls(r.law.w, W.D, o.wall); get(s.state, :open, false) && error("no whole centre"); println(s.start, " after step ", s.state.step); round_ = s.state.step == 0 ? 0 : s.state.round - r.set.calm - r.set.relax
    for c in a[6:end]
        n, least = parse.(Float64, split(c, ":")); window = n == 0 ? nothing : (; stores=Int(n), hours=72, least, most=4); P = BG.Problem(BG.Problem(d; room=4.0, digits=o.digits, window), d.lists, BG.zones_of(d, r.gpu.alone))
        L = BG.LongSteps(BG.Solver(P), d, s.state; set=r.set, w=wall, W, digits=o.cdigits, o.lag, o.correctors, o.most, short=true, short_most=o.shortmost, short_acc=o.shortacc, short_even=o.shorteta, short_guard=o.shortguard, short_early=o.shortearly, o.patience, o.quiet, o.shorten, o.rough, shares=nothing); S = L.R.S
        for go in 1:2; BG.to_centre!(L; round=round_); for i in 1:parse(Int, a[5])
            empty!(S.time); t = @elapsed BG.round!(L.R); go == 1 && continue; w = get(S.notes, :window_seen, nothing)
            @printf("%-8s round %d: %4d iterations (%s, begun again %d), ok %s, %.2f s: set-up %.2f, of it the window %.2f, solve %.2f%s; free on the card %.1f GB\n", c, i, L.R.solved.its, L.R.solved.why, L.R.solved.again, L.R.last.ok, t, S.time["set-up"], get(S.time, "window", 0.0), S.time["solve"], w === nothing ? "" : @sprintf(" | windows from steps %s, rises %s, next %.2f", join(w.firsts, " "), join(round.(w.rises; digits=2), " "), w.next), CUDA.free_memory() / 1e9); flush(stdout)
        end; end; BG.free!(L); L = S = nothing; GC.gc(); CUDA.reclaim()
    end
end
main(ARGS)
