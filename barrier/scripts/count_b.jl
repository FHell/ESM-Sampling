# Operation counts and bytes from the elimination tree alone (no LP, no sampling), for sizes beyond the measured ones.
#   nice -n 19 julia --project=. -t 1 barrier/scripts/count_b.jl SYSTEM...      (systems as in stage_b.jl)
# factor, solves: multiply-adds per round, per pass (each direction solved from L when it is drawn); touched: limits seen by all draws of a pass
# (a draw reads each about 8.3 times); GB: values and row numbers of L; stored GB: all directions and their A w.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Statistics
const BR = Barrier
Base.include(Main, joinpath(@__DIR__, "systems.jl"))
@printf("%-16s %9s %9s %7s %10s %10s %10s %9s %9s %8s\n", "system", "n", "m", "height", "factor", "solves", "touched", "L GB", "stored GB", "seconds")
for spec in ARGS
    t = @elapsed begin
        sys = make(spec); P = BR.weigh(sys, "zero"); pl = BR.Plan(P; order=sys.order); S = pl.S; o = BR.op_counts(S)
        touched = sum(float(pl.lb[j] - pl.la[j] + 1) for j in eachindex(S.parent))
        solves = sum(float(S.depth[i]) for i in S.Li) + touched * mean(diff(pl.Ap))
    end
    @printf("%-16s %9d %9d %7d %10.3g %10.3g %10.3g %9.3g %9.3g %8.0f\n", sys.name, length(S.parent), length(P.a0), BR.height(S), o.factor, solves, touched, 16e-9 * length(S.Li), 8e-9 * (pl.offw[end] + pl.offd[end]), t); flush(stdout)
end
