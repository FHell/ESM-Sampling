# X22 (E67): independent draws from centres with random weights, after 0, 1, 3, ... exact rounds, against long runs. Rule: docs/barrier_test.md, "Draws from centres with random weights".
#   nice -n 19 julia --project=. -t 4 barrier/scripts/draws_compare.jl DRAWS.jls RUN.jls,RUN.jls,...
# DRAWS: written by volumetric.jl draws=N. Runs: records of stage_c.jl (round=gauss, form=burn). Offsets in spreads of the long runs; error: spread / sqrt(draws) and the error of the long mean together.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics
const CONTRASTS = ["Kphs", "Khyd", "Kh2", "Kbat", "op_poly"]          # decide, at two errors
const ALSO = ["op", "gas_TWh", "dump_TWh", "shed_TWh", "burnt_TWh", "burnt_PHS", "burnt_H2", "c_storage", "Lphs", "Lhyd", "Lh2"]      # shown, do not decide
function main(args)
    q = deserialize(args[1]); runs = deserialize.(split(args[2], ",")); burn = runs[1].burn; N = size(q.Y, 3)
    function long(nm)
        i = findfirst(==(nm), runs[1].names); xs = [r.X[i, burn+2:end] for r in runs]; a = reduce(vcat, xs); t = Barrier.tau_of(xs); return mean(a), std(a), std(a) * sqrt(max(t.τ, 1) / length(a)), t.τ
    end
    L = Dict(nm => long(nm) for nm in q.names if nm in runs[1].names)
    stores = reduce(vcat, [sort([nm for nm in keys(L) if startswith(nm, c)]; by=nm -> -L[nm][2])[1:4] for c in ("K PHS ", "K hydro ")])    # single stores with the largest spread, at three errors
    println("$N draws; offset of their mean / its error, (spread of the draws / spread of the long runs), after rounds: ", join(q.at, ", "), " | offset of the centre itself")
    @printf("one error of an offset is about %.2f, of a ratio of spreads %.2f\n", 1 / sqrt(N), 1 / sqrt(2N)); miss = [String[] for _ in q.at]
    for (group, lim) in ((CONTRASTS, 2), (stores, 3), (ALSO, Inf))
        for nm in group
            haskey(L, nm) || continue; mu, sd, se, tau = L[nm]; i = findfirst(==(nm), q.names); sd > 0 || continue; @printf("  %-12s tau %3.0f |", nm, tau)
            for j in eachindex(q.at)
                y = q.Y[i, j, :]; off = (mean(y) - mu) / sd; e = sqrt(1 / N + (se / sd)^2); abs(off) > lim * e && push!(miss[j], nm); @printf(" %6.2f /%5.1f (%.2f)", off, off / e, std(y) / sd)
            end
            @printf(" | %6.2f\n", (q.centre[i] - mu) / sd)
        end
        println()
    end
    for j in eachindex(q.at); println("after $(q.at[j]) rounds: ", isempty(miss[j]) ? "all deciding quantities agree" : "off: " * join(miss[j], ", ")); end
end
main(ARGS)
