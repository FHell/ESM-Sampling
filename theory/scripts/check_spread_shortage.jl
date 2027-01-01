# A shortage spread out: the energy missing in one spell, as hours with 5 % of the load cut (theory/40 §40.8)
#   spells: julia --project=. -t 1 theory/scripts/check_spread_shortage.jl spells SHED.jls [SHED.jls ...]        one price, by check_load_not_served.jl collect; G: every hour's shortage less G
#   two:    julia --project=. -t 1 theory/scripts/check_spread_shortage.jl two PRICES_DIR SHED_s.jls YEAR STATE ...    the same year with two prices (fields cut and shed of the price files)
using Serialization, Statistics, Printf
spells(b; gap=48) = (R = UnitRange{Int}[]; for t in findall(b); isempty(R) || t - last(R[end]) > gap ? push!(R, t:t) : (R[end] = first(R[end]):t); end; R)
"hours at 5 % that the energy missing in the worst spell makes, G GW (MW here) less in every hour"
function hours5(r, G); z = max.(r.shed .- G, 0); R = spells(z .> 0.001 .* r.load); isempty(R) ? 0.0 : maximum(sum(@view z[q]) / (0.05 * mean(@view r.load[q])) for q in R); end
if ARGS[1] == "spells"
    A = [deserialize(f) for f in ARGS[2:end]]; Y = sort(unique(r.year for a in A for r in a)); ns = length(A)
    h0 = [hours5(a[findfirst(r -> r.year == y, a)], 0) for y in Y, a in A]; o = sortperm(vec(mean(h0; dims=2)); rev=true)
    println("hours at 5 % of the load that the worst spell of a year makes, mean of the systems (least, most): ", join([@sprintf("%s %.0f (%.0f-%.0f)", Y[j], mean(h0[j, :]), extrema(h0[j, :])...) for j in o[1:14]], ", "))
    println("G, GW | once in 5, 10, 20, 40, 80 years at least .. hours at 5 % | share of years with more than 1, 6, 24, 72 such hours, %")
    for G in (0, 5, 10, 15, 20, 30, 40); v = [hours5(r, 1e3G) for a in A for r in a]; println("  ", lpad(G, 3), " | ", join([@sprintf("%4.0f", quantile(v, 1 - 1 / T)) for T in (5, 10, 20, 40, 80)], " "), " | ", join([@sprintf("%4.1f", 100mean(v .> h)) for h in (1, 6, 24, 72)], " ")); end
else
    dir, A = ARGS[2], deserialize(ARGS[3]); for k in 4:2:length(ARGS); y, s = ARGS[k], ARGS[k+1]; p = deserialize("$dir/$(y)_$s.jls"); r = A[findfirst(x -> x.year == y, A)]; c = vec(sum(p.cut; dims=2)); u = vec(sum(max.(p.shed .- 0.2f0, 0); dims=2)); x = c .+ u; x1 = r.shed; f(x) = (b = x .> 0.005 .* r.load; R = spells(b); q = R[argmax([sum(x[a]) for a in R])]; @sprintf("%.0f GWh in the year, worst spell %.0f GWh from hour %d to %d (%d h, %d h above 0.5 %%), highest %.1f %%, mean over 24 h %.1f %%, hours above 4 %% %d", sum(x) / 1e3, sum(x[q]) / 1e3, first(q), last(q), length(q), count(b[q]), 100maximum(x ./ r.load), 100maximum(sum(x[i:i+23]) / sum(r.load[i:i+23]) for i in 1:8737), count(x .> 0.04 .* r.load)))
        println(y, " system ", s, "\n   one price:  ", f(x1), "\n   two prices: ", f(x), "; second step ", round(sum(u) / 1e3; digits=2), " GWh"); end
end
