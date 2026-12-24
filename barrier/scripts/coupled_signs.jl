# E62: do the stores and steps where one coupled chain charges and the other releases hold the largest differences? (theory/scripts/check_coupled_kink.py)
#   nice -n 19 julia --project=. -t 1 barrier/scripts/coupled_signs.jl coupled_s1.jls ...      (files of coupled.jl; the pair of states after the last round, form without burning)
# d: change of the level over a step without the inflow. Difference of a step: that of its two levels, over their spreads, the larger one.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics
const BR = Barrier
let R = BR.real_system(deserialize("/p/projects/coen/esm/campaigns/H35/data/n40_t24.jls"); burn=false), d = R.d
    for f in ARGS
        r = deserialize(f); x, y = r.x; println("\n", f, ": k ", r.k, ", ", size(r.acc, 2), " rounds, last one-sided refusal in round ", something(findlast(r.acc[1, :] .!= r.acc[2, :]), 0))
        rows = Dict{String,Vector{Tuple{Float64,Bool}}}()
        for (S, s) in zip(R.sys.lines, R.stores)
            S.kink == 0 && continue; T = length(S.lev)
            for t in 1:T
                q = t == T ? 1 : t + 1; D(i) = abs(x[i] - y[i]) / r.sx[i]
                push!(get!(rows, d.scar[s], []), (max(D(S.lev[t]), D(S.lev[q])), sign(BR.netto(x, S, t)) != sign(BR.netto(y, S, t))))
            end
        end
        rows["all"] = reduce(vcat, values(rows))
        for (c, v) in sort!(collect(rows); by=first)
            v = sort(v; by=first, rev=true); n = length(v); m = cld(n, 20); op = last.(v); sq(w) = sum(z -> z[1]^2, w; init=0.0)
            @printf("  %-8s %6d store steps; opposite signs: all %.3f, largest 5 %% %.3f, middle fifth %.3f, smaller half %.3f; opposite steps hold %.2f of the squares; rms opposite %.2f, equal %.2f\n",
                    c, n, mean(op), mean(op[1:m]), mean(op[2n÷5:3n÷5]), mean(op[n÷2:end]), sq(v[op]) / sq(v), sqrt(sq(v[op]) / max(1, count(op))), sqrt(sq(v[.!op]) / count(!, op)))
        end
    end
end
