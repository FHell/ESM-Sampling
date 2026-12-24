# Stage C: tau, arrival, means of both starts beside campaign H32.
#   julia --project=. barrier/scripts/table_c.jl BURN FILE_A.jls FILE_B.jls [all]
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics
const BR = Barrier
const H32 = "/p/tmp/hellmann/esm/runs/H32/H32-n40_t24-4138397_"
function reference(line; frac=0.5)                          # history.csv: sweep, chain, columns; late part of the run, one series per chain
    rows = [split(l, ",") for l in eachline("$H32$line/history.csv")]; h = String.(rows[1]); M = reduce(vcat, [permutedims(parse.(Float64, r)) for r in rows[2:end]])
    cut = frac * maximum(M[:, 1]); return h, [M[(M[:, 2].==c).&(M[:, 1].>cut), :] for c in 1:4]
end
let burn = parse(Int, ARGS[1]), rs = [deserialize(f) for f in ARGS[2:3]], nm = rs[1].names, Xs = [Float64.(r.X[:, 2:end]) for r in rs]
    println("rounds ", join((r.passes for r in rs), ", "), "; burn-in $burn; seconds per round ", join((round(mean(r.tpass); digits=2) for r in rs), ", "), "; k $(rs[1].k), passes per round $(rs[1].np)")
    J = BR.judge(nm, Xs; burn); refs = [(l, reference(l)...) for l in (19, 20, 23, 24)]
    @printf("%-16s %12s %6s | %-22s %6s %6s | %s\n", "observable", "tau", "arrive", "mean of both", "A-B", "fifth", "H32 lines 19, 20 (from H31's state), 23, 24 (far starts): mean +- se over 4 chains, second half")
    for (i, j) in enumerate(J)
        "all" in ARGS || !(startswith(nm[i], "random") || startswith(nm[i], "K ") || startswith(nm[i], "L ") || occursin("cut", nm[i])) || continue
        n = sum(size(X, 2) - burn for X in Xs); se = j.sd * sqrt(max(j.τ, 1) / n); col = nm[i]
        ref = map(refs) do (l, h, C)
            c = findfirst(==(col), h); c === nothing && return "-"
            v(M) = col == "op" ? M[:, c] .- M[:, findfirst(==("c_line"), h)] .- M[:, findfirst(==("c_link"), h)] .- M[:, findfirst(==("c_wall"), h)] : M[:, c]
            xs = [v(M) for M in C]; t = BR.tau_of(xs; blocks=clamp(minimum(length, xs) ÷ 51, 1, 5)); @sprintf("%.6g+-%.2g (tau %.0f%s)", mean(mean.(xs)), max(std(mean.(xs)) / 2, std(reduce(vcat, xs)) * sqrt(max(t.τ, 1) / sum(length, xs))), t.τ, t.flag)
        end
        @printf("%-16s %5.1f±%4.1f%-2s %3d/%3d | %10.6g +- %-8.2g %+6.1f %+6.1f | %s\n", nm[i], j.τ, j.se, j.flag, j.arrive..., j.mean, se, j.gap, j.fifth, join(ref, "  "))
    end
    r = [j for (j, m) in zip(J, nm) if startswith(m, "random")]; s = [j for (j, m) in zip(J, nm) if startswith(m, "K ") || startswith(m, "L ")]
    f(v) = (m = v[argmax([j.τ for j in v])]; @sprintf("%.1f±%.1f%s (%s), median %.1f, arrival at most %d", m.τ, m.se, m.flag, m.name, median(j.τ for j in v), maximum(maximum(j.arrive) for j in v)))
    println("slowest of 20 random: ", f(r)); println("slowest single store: ", f(s)); println("|A-B| > 3: ", [j.name for j in J if abs(j.gap) > 3], "; |fifth| > 3: ", [j.name for j in J if abs(j.fifth) > 3])
    hasproperty(rs[1], :accepted) && rs[1].accepted !== nothing && for k in (:chains, :pairs); println("accepted, $k (the runs since their last start): ", BR.tests_line(sum(getproperty(r.accepted, k) for r in rs))); end
    println("pivots lost $(sum(r.lost for r in rs)), distances kept $(sum(r.kept for r in rs)), drift $(maximum(r.drift for r in rs)); memory $(maximum(r.rss for r in rs)) GB")
end
