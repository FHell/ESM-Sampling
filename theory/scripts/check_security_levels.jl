# Security of supply levels: what they cost, which weather sets the last unit of backup, what the event of one year in T looks like (theory/40 §40.6, §40.7)
#   levels:   julia --project=. -t 1 theory/scripts/check_security_levels.jl levels SHED.jls [SHED.jls ...]           (from check_load_not_served.jl collect)
#   portrait: julia --project=. -t 1 theory/scripts/check_security_levels.jl portrait WEATHER.h5 PRICES_DIR STATES.jls STATE SHED.jls YEAR ... [ref=N: means, spreads and ranks from the first N years of the file, for drawn years the plain ones]
using Serialization, Statistics, Printf, Random, HDF5
const K, C, V0 = 43.9, 120.0, 3000.0          # gas: EUR/kW a, EUR/MWh; price of load not served today
spells(b; gap=48) = (R = UnitRange{Int}[]; for t in findall(b); isempty(R) || t - last(R[end]) > gap ? push!(R, t:t) : (R[end] = first(R[end]):t); end; R)
if ARGS[1] == "levels"
    A = [deserialize(f) for f in ARGS[2:end]]; Y = sort(unique(r.year for a in A for r in a)); ns, ny = length(A), length(Y); at = [Dict(r.year => r for r in a) for a in A]
    # need[y, s]: GW of firm capacity with which no hour of year y has more than 5 % of the load not served; day: the same for the mean of 24 h
    day(x) = (c = cumsum([0.0; x]); maximum(c[25:end] .- c[1:end-24]) / 24)
    need = [max(maximum(at[s][y].shed .- 0.05 .* at[s][y].load), 0) / 1e3 for y in Y, s in 1:ns]; nday = [max(day(at[s][y].shed .- 0.05 .* at[s][y].load), 0) / 1e3 for y in Y, s in 1:ns]
    m = vec(mean(need; dims=2)); o = sortperm(m; rev=true)
    println("GW of firm capacity each year asks for, mean of the systems (least, most; for a day's mean): ", join([@sprintf("%s %.0f (%.0f-%.0f; %.0f)", Y[j], m[j], extrema(need[j, :])..., mean(nday[j, :])) for j in o[1:14]], ", "))
    # level passed once in T years: counting, and an exponential tail above the k-th largest (rate of passing k/ny), error from drawing the years again
    function level(x, T; k=10); z = sort(x; rev=true); u = z[k+1]; u + max(mean(z[1:k]) - u, 0) * log(T * k / length(x)); end
    rng = MersenneTwister(1); B = [rand(rng, 1:ny, ny) for _ in 1:400]
    for T in (10, 20, 50, 100, 200); v = [level(need[:, s], T) for s in 1:ns]; b = [mean(level(need[j, s], T) for s in 1:ns) for j in B]; d = mean(level(nday[:, s], T) for s in 1:ns); @printf("  once in %3d years: %.0f GW more (between systems %.0f to %.0f; years drawn again: sd %.0f); for a day's mean %.0f GW\n", T, mean(v), extrema(v)..., std(b), d); end
    println("  G, GW | once in .. years | hours a year of the last GW | its price, EUR/MWh | cost of the G, bn a year | less energy not served, GWh a year | years that pay for the last GW (share of its hours) | effective number | median length of its spells, h | share Dec-Feb")
    for G in (0, 5, 10, 15, 20, 30, 40)
        H = [mean(count(>(1e3G + 100), at[s][y].shed) for s in 1:ns) for y in Y]; h = sum(H) / ny; h > 0 || continue; local w = H ./ sum(H); q = sortperm(w; rev=true)
        p = mean(need .> G); saved = mean(sum(min.(r.shed, 1e3G)) for a in A for r in a) / 1e3
        L = [length(x) for a in A for r in a for x in spells(r.shed .> 1e3G + 100)]; T = [t for a in A for r in a for t in findall(>(1e3G + 100), r.shed)]
        @printf("  %3d | %5.0f | %6.2f | %8.0f | %.2f | %.0f | %s | %.1f | %.0f | %.2f\n", G, 1 / p, h, C + 1e3K / h, K * G / 1e3 + C * saved / 1e6, saved, join([@sprintf("%s %.2f", Y[j], w[j]) for j in q[1:6]], " "), 1 / sum(abs2, w), median(L), mean(t -> t <= 1416 || t > 8016, T))
    end
elseif ARGS[1] == "portrait"
    file, dir, st, s, shed = ARGS[2], ARGS[3], deserialize(ARGS[4]), parse(Int, ARGS[5]), deserialize(ARGS[6]); E = [a for a in ARGS[7:end] if !startswith(a, "ref=")]; nr = [parse(Int, a[5:end]) for a in ARGS[7:end] if startswith(a, "ref=")]; c = st.states[s].c; caps = st.caps
    Y, G, kinds = h5open(file) do h
        ys = string.(Int.(read(attributes(h)["years"]))); G = zeros(Float32, 8760, length(ys), 4); G[:, :, 1] = sum(h["weather/load/data"][:, :, :]; dims=1)[1, :, :] ./ 1f3
        for (i, k) in enumerate(("onwind", "offwind", "solar")); nd = Int.(read(h["weather/$k/nodes"])) .+ 1; d = h["weather/$k/data"][:, :, :]
            for (j, n) in enumerate(nd); q = findfirst(x -> x.carrier == k && (x.node == n), caps); q === nothing && continue; a = Float32(c[q] / 1e3); @views G[:, :, i+1] .+= a .* d[j, :, :];           # weather_calibration is already in the data (prepare_era5.py)
                end; end
        ys, G, read(h["storage/carrier"]); end
    lev = Dict(k => zeros(Float32, 8760, length(Y)) for k in unique(kinds)); for (j, y) in enumerate(Y); p = deserialize("$dir/$(y)_$s.jls"); for k in keys(lev); J = [i for (i, x) in enumerate(p.stores) if x[1] == k]; isempty(J) || (lev[k][:, j] = sum(@view(p.level[:, J]); dims=2) ./ 1f6); end; end
    ref = isempty(nr) ? eachindex(Y) : 1:nr[1]; win(a, b) = mod1.(a:b, 8760); rk(x, j) = count(<(x[j]), x[ref]) + 1
    @printf("system %d: capacities GW onwind %.0f offwind %.0f solar %.0f; mean load %.0f GW, wind and solar %.0f GW; the year is a closed circle, as in the model\n", s, (sum(c[q] for q in eachindex(c) if caps[q].carrier == k; init=0.0) / 1e3 for k in ("onwind", "offwind", "solar"))..., mean(G[:, :, 1]), sum(mean(G[:, :, i]) for i in 2:4))
    for y in E; j = findfirst(==(y), Y); r = shed[findfirst(x -> x.year == y, shed)]; t = argmax(r.shed .- 0.05 .* r.load); R = spells(r.shed .> 0.001 .* r.load); q = R[findfirst(x -> t in x, R)]; a, b = first(q), last(q)
        @printf(" %s: day %.0f to %.0f of the year, %d h from first to last shortage, %d h short, %.0f GWh, deepest %.0f %% of load\n", y, a / 24, b / 24, b - a + 1, count(>(0), r.shed[q]), sum(r.shed[q]) / 1e3, 100maximum(r.shed[q] ./ r.load[q]))
        for (nm, W) in (("the week around it", win(t - 84, t + 83)), ("4 weeks before its start", win(a - 672, a - 1)), ("13 weeks before its start", win(a - 2184, a - 1)), ("whole year", 1:8760))
            z = [vec(mean(G[W, :, i]; dims=1)) for i in 1:4]; n = z[1] .- z[2] .- z[3] .- z[4]; @printf("    %-26s load %+.0f GW, wind %+.0f, solar %+.0f, missing in all %+.0f GW against the mean of the years (rank %d of %d, sd %.0f)\n", nm, z[1][j] - mean(z[1][ref]), z[2][j] + z[3][j] - mean((z[2] .+ z[3])[ref]), z[4][j] - mean(z[4][ref]), n[j] - mean(n[ref]), length(ref) + 2 - rk(n, j) - (j in ref), length(ref), std(n[ref])); end
        println("    stores, TWh (median of the years; rank from the emptiest): ", join([@sprintf("%s %s", k, join([@sprintf("%s %.1f (%.1f; %d)", nm, lev[k][u, j], median(lev[k][u, ref]), rk(lev[k][u, :], j)) for (nm, u) in (("4 weeks before", mod1(a - 672, 8760)), ("at its start", mod1(a - 1, 8760)), ("at its end", b))], ", ")) for k in sort(collect(keys(lev)))], " | "))
    end
end
