# Stage B of experiment E51: one system, several (kappa, passes per round), two weightings, two far-apart starts.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/stage_b.jl SYSTEM WEIGHTS KAPPAS PASSES_PER_ROUND PASSES [SEED] [LIMIT_S]
#   SYSTEM   steps:T | season:T | short:T | grid:N | gt:NxT:EVERY     WEIGHTS  flat,level     KAPPAS  2,4,16 (k_a = kappa b_a)
# WEIGHTS flat, level: b = 2 (see `weigh`), beta = 2e-4, shift draw off. zero: b = 0, beta = 2e-4/3, KAPPAS is then k itself, with the draw
# along the level shift of every store; zeronoshift: the same without that draw.
# Writes results/barrier/runs/<name>_<weights>_kappa<..>_np<..>_s<seed>.jls: names, series of both starts (observables, both sides of the
# identity), cost of a pass, LP reference. Tables: barrier/scripts/table_b.jl.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics
const BR = Barrier

Base.include(Main, joinpath(@__DIR__, "systems.jl"))

function main(args)
    spec, weights = args[1], split(args[2], ","); kappas = parse.(Float64, split(args[3], ",")); nps = parse.(Int, split(args[4], ","))
    n = parse(Int, args[5]); seed = length(args) > 5 ? parse(Int, args[6]) : 1; lim = length(args) > 6 ? parse(Float64, args[7]) : 600.0
    dir = joinpath("results", "barrier", "runs"); mkpath(dir)
    sys = make(spec); ref = BR.references(sys)
    for w in weights
        zero_ = startswith(w, "zero"); sh = w == "zero"; P = BR.weigh(sys, zero_ ? "zero" : w); pl = BR.Plan(P; order=sys.order); R = BR.Record(sys, pl, ref)
        BR.run_chain(sys, pl, R, ref.starts[1]; k=8, n=3)
        kvec(kap) = zero_ ? fill(kap, BR.nlimit(P)) : kap .* P.b
        for kap in kappas, np in nps
            rs = [BR.run_chain(sys, pl, R, ref.starts[s]; k=kvec(kap), shift=sh, npass=np, n, seed=100seed + s, limit_s=lim) for s in 1:2]
            c = BR.cost_row(pl, rs[1])
            out = (; system=sys.name, weights=String(w), kappa=kap, np, seed, names=R.names, nobs=length(sys.obs) + 1, X=[Float32.(r.X) for r in rs],
                   cost=c, drift=maximum(r.drift for r in rs), shift=sh, kept=sum(r.kept for r in rs), lost=sum(r.lost for r in rs), pass_s=[sum(r.time) for r in rs], T=sys.T)
            f = joinpath(dir, "$(sys.name)_$(w)_kappa$(kap)_np$(np)_s$seed.jls"); serialize(f, out)
            @printf("%s: %d + %d passes, %.3g s per pass\n", basename(f), size(rs[1].X, 2), size(rs[2].X, 2), sum(rs[1].time)); flush(stdout)
        end
    end
end
main(ARGS)
