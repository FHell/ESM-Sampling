# A shortage spread out: the energy missing in one spell, as hours with 5 % of the load cut (theory/40 §40.8)
#   spells: julia --project=. -t 1 theory/scripts/check_spread_shortage.jl spells SHED.jls [SHED.jls ...]        one price, by check_load_not_served.jl collect; G: every hour's shortage less G
#   two:    julia --project=. -t 1 theory/scripts/check_spread_shortage.jl two PRICES_DIR SHED_s.jls YEAR STATE ...    the same year with two prices (fields cut and shed of the price files)
#   fill:   julia --project=. -t 1 theory/scripts/check_spread_shortage.jl fill SHED_PREFIX PRICES_DIR YEAR ...    every spell of a year with one price: hours at 5 % that its energy makes over the hours it lasts ("filling"), against the use of the second step in the same hours; states 1 to 8; PRICES_DIR may be DIR1,DIR2 (first that has the file)
#   depth:  julia --project=. -t 1 theory/scripts/check_spread_shortage.jl depth SHED.jls [...] [weights=DRAWN.jls]   backup of G GW running through a whole spell lowers its filling by G / (5 % of the load): how often is the limit of 5 % passed with G more, and which G does every year need (limit: a filling of 1; 0.86 on the safe side)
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
elseif ARGS[1] == "weighted"      # weighted DRAWN.jls SHED.jls ...: years drawn with events and exact weights; once in T years: the value passed with the (weighted) frequency 1/T
    o = deserialize(ARGS[2]); w = Dict(string.(o.years) .=> o.weights ./ mean(o.weights)); A = [deserialize(f) for f in ARGS[3:end]]; R = [r for a in A for r in a]; W = [w[r.year] for r in R]; W ./= sum(W); ny = length(o.years); pl = [parse(Int, r.year) - first(o.years) < o.plain for r in R]
    lev(v, T, u) = (i = sortperm(v; rev=true); c = cumsum(u[i]); k = findfirst(>=(1 / T - 1e-12), c); v[i[k]]); fr(b, u) = (ys = [r.year for r in R]; p = sum(u[b]); e = sqrt(sum(abs2, [sum(u[(ys .== y) .& b]) - p * sum(u[ys .== y]) for y in unique(ys)])); (100p, 100e)); uw = pl ./ sum(pl)
    x5 = [maximum(r.shed ./ r.load) for r in R]; h = [hours5(r, 0) for r in R]; @printf("%d years x %d systems, %d plain. Energy not served %.0f GWh a year (plain years alone %.0f)\n", ny, length(A), o.plain, sum(W[i] * sum(R[i].shed) for i in eachindex(R)) / 1e3, sum(uw[i] * sum(R[i].shed) for i in eachindex(R)) / 1e3)
    for (l, b) in (("more than 5 % in some hour", x5 .> 0.05), ("more than 10 %", x5 .> 0.10), ("more than 24 h at 5 %", h .> 24), ("more than 72 h", h .> 72)); @printf("  %-28s %.1f +- %.1f %% of the years   (plain alone %.1f +- %.1f)\n", l, fr(b, W)..., fr(b, uw)...); end
    for G in (0, 5, 10, 15, 20, 30); v = [hours5(r, 1e3G) for r in R]; hs = sum(W[i] * count(>(1e3G + 100), R[i].shed) for i in eachindex(R)) * 1.0; @printf("  (short %.2f h a year, price %.0f EUR/MWh)", hs, 120 + 43.9e3 / hs); println("  G ", lpad(G, 2), " GW: hours at 5 % once in 10, 20, 50, 100 years: ", join([@sprintf("%.0f", lev(v, T, W)) for T in (10, 20, 50, 100)], " "), "; more than 24 h: ", @sprintf("%.2f +- %.2f %%", fr(v .> 24, W)...)); end
    i = sortperm(h .* W; rev=true); D = unique([R[j].year for j in i])[1:min(8, end)]; println("  years behind it (weight, hours at 5 %, event): ", join([(k = parse(Int, y) - first(o.years) + 1; @sprintf("%s (%.2f, %.0f, %s)", y, w[y], mean(h[j] for j in eachindex(R) if R[j].year == y), o.events[k] === nothing ? "plain" : string("week ", o.events[k][2]))) for y in D], ", "))
elseif ARGS[1] == "two"
    dir, A = ARGS[2], deserialize(ARGS[3]); for k in 4:2:length(ARGS); y, s = ARGS[k], ARGS[k+1]; p = deserialize("$dir/$(y)_$s.jls"); r = A[findfirst(x -> x.year == y, A)]; c = vec(sum(p.cut; dims=2)); u = vec(sum(max.(p.shed .- 0.2f0, 0); dims=2)); x = c .+ u; x1 = r.shed; f(x) = (b = x .> 0.005 .* r.load; R = spells(b); q = R[argmax([sum(x[a]) for a in R])]; @sprintf("%.0f GWh in the year, worst spell %.0f GWh from hour %d to %d (%d h, %d h above 0.5 %%), highest %.1f %%, mean over 24 h %.1f %%, hours above 4 %% %d", sum(x) / 1e3, sum(x[q]) / 1e3, first(q), last(q), length(q), count(b[q]), 100maximum(x ./ r.load), 100maximum(sum(x[i:i+23]) / sum(r.load[i:i+23]) for i in 1:8737), count(x .> 0.04 .* r.load)))
        println(y, " system ", s, "\n   one price:  ", f(x1), "\n   two prices: ", f(x), "; second step ", round(sum(u) / 1e3; digits=2), " GWh"); end
end
if ARGS[1] == "fill"
    dirs = split(ARGS[3], ","); rows = NamedTuple[]
    for s in 1:8; A = deserialize("$(ARGS[2])$s.jls")
        for y in ARGS[4:end]; g = [joinpath(d, "$(y)_$s.jls") for d in dirs]; g = g[isfile.(g)]; isempty(g) && (println("$y system $s: no file with two prices"); continue)
            q = deserialize(g[1]); r = A[findfirst(r -> r.year == y, A)]; sec = vec(sum(q.shed; dims=2)); tot = vec(sum(q.cut; dims=2)) .+ sec
            z = r.shed; for S in spells(z .> 0.001 .* r.load); E = sum(z[S]); l = mean(r.load[S]); h = E / (0.05l); h < 8 && continue; W = max(1, first(S)-3):min(length(z), last(S)+3)
                push!(rows, (; y, s, from=first(S), L=length(S), h, fill=h / length(S), sec=sum(sec[W]) / 1e3, deep=100maximum(tot[W] ./ r.load[W]), one=100maximum(z[S] ./ r.load[S]))); end; end; end
    sort!(rows; by=r -> r.fill); println("year system | first hour, hours | hours at 5 %, filling | one price: highest % | two prices: highest %, second step GWh")
    for r in rows; @printf("%s %d | %4d %3d | %5.0f  %4.2f | %4.1f | %4.1f  %6.1f\n", r.y, r.s, r.from, r.L, r.h, r.fill, r.one, r.deep, r.sec); end
    used = [r.sec > 1 for r in rows]; f = [r.fill for r in rows]; println("spells $(length(rows)); second step used above a filling of $(round(minimum(f[used]); digits=2)), not used up to $(round(maximum(f[.!used]); digits=2)); rank order wrong in $(count(f[i] < f[j] for i in findall(used), j in findall(.!used))) of $(count(used) * count(.!used)) pairs")
end
if ARGS[1] == "depth"
    F = filter(f -> !occursin("=", f), ARGS[2:end]); A = [deserialize(f) for f in F]; Y = sort(unique(r.year for a in A for r in a)); wf = [split(x, "=")[2] for x in ARGS if startswith(x, "weights=")]
    W = isempty(wf) ? Dict(y => 1.0 for y in Y) : (d = deserialize(wf[1]); m = mean(d.weights); Dict(string(y) => x / m for (y, x) in zip(d.years, d.weights)))
    need(r, top) = (z = r.shed; v = 0.0; for S in spells(z .> 0.001 .* r.load); l = mean(r.load[S]); v = max(v, sum(z[S]) / length(S) - top * 0.05l); end; v / 1e3)      # GW
    for top in (1.0, 0.86); N = [need(a[findfirst(r -> r.year == y, a)], top) for y in Y, a in A]; w = [W[y] for y in Y]; w ./= sum(w); o = sortperm(vec(mean(N; dims=2)); rev=true)
        @printf("limit at a filling of %.2f; years that need most, GW mean (least, most): %s\n", top, join([@sprintf("%s %.1f (%.1f-%.1f)", Y[j], mean(N[j, :]), extrema(N[j, :])...) for j in o[1:8]], ", "))
        println("   G, GW: share of years that pass 5 %, % (error over the years): ", join([(f = vec(mean(N .> G; dims=2)); p = sum(w .* f); @sprintf("%g: %.1f +- %.1f", G, 100p, 100sqrt(sum((w .* (f .- p)) .^ 2)))) for G in (0, 2.5, 5, 7.5, 10, 15)], "  ")); end
end
