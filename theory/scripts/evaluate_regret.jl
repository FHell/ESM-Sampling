# Cost against regret from the table of X84 (theory/41 §41.8, Prop. 159; NEXT_EXPERIMENTS X84, predictions 29 to 34). Seconds.
#   julia --project=. -t 1 theory/scripts/evaluate_regret.jl DISPATCH.jls [points=theory/x84_points.txt] [today=RECORD.jls of a chain at today's prices] [levels=0.1,0.2,0.4,0.2,0.1] [Eh=0.8] [Es=1.05]
#   julia --project=. -t 1 theory/scripts/evaluate_regret.jl toy [REGIONS]   a small system (2 regions, 8 capacities) in which everything is also known exactly
# DISPATCH: barrier/gpu/scripts/at_prices.jl. A world is (h, f, s): hydrogen's capital cost, running cost of gas, capital cost of wind, sun and batteries, as factors. h and s act on the capital part only.
# Cost used: cost - logs / beta, the function whose slopes the price sums s are (at the centre the cost alone is not convex and has other slopes). Checked along the gas price too: its slope there is the gas burnt.
# levels: weights of the five running costs of gas, Eh, Es: expected h and s, for the expected cost only. The worst case needs none of them.
using Serialization, Statistics, Printf, LinearAlgebra, JuMP, HiGHS
const SUN = ("onwind", "solar", "battery")
group(c) = startswith(c, "offwind") ? :s : c in SUN ? :s : c == "H2" ? :h : :none
"T: capital cost C0, running part P (EUR/MW/a), kind, lo, hi of every capacity; M: systems (columns); run[i, l], S[:, i, l]: dispatch cost and its fall per MW at fuel level l; worlds: (h, l, s)"
capital(T, h, s) = [T.C0[a] * (T.g[a] == :h ? h : T.g[a] == :s ? s : 1.0) + T.P[a] for a in eachindex(T.C0)]
function table(T, worlds); K = reduce(hcat, [capital(T, w[1], w[3]) for w in worlds]); F = [dot(view(K, :, j), view(T.M, :, i)) + T.run[i, worlds[j][2]] for i in axes(T.M, 2), j in eachindex(worlds)]; best = vec(minimum(F; dims=1)); (; K, F, best, R=F .- best'); end
model() = (m = Model(HiGHS.Optimizer); set_silent(m); m)
"weights w of the systems: least worst regret over the worlds J, or least expected cost c with the worst regret at most lim, or (tail < 1) least mean of the worst share `tail` of the worlds"
function mixture(R, J; c=nothing, lim=Inf, tail=1.0)
    m = model(); n = size(R, 1); @variable(m, w[1:n] >= 0); @constraint(m, sum(w) == 1); @variable(m, t)
    if tail < 1; @variable(m, z[J] >= 0); @constraint(m, [j in J], z[j] >= sum(w[i] * R[i, j] for i in 1:n) - t); @objective(m, Min, t + sum(z) / (tail * length(J)))
    else; @constraint(m, [j in J], sum(w[i] * R[i, j] for i in 1:n) <= t); if c === nothing; @objective(m, Min, t); else; @constraint(m, t <= lim); @objective(m, Min, dot(c, w)); end; end
    optimize!(m); termination_status(m) == OPTIMAL || error("mixture: $(termination_status(m))"); (value.(w), objective_value(m))
end
"no system at all has a worst regret below this (left side of Prop. 159); J one world and best = 0: a lower bound of its best cost"
function below(T, K, worlds, best, J)
    u = 1e3; e = 1e9; m = model(); n = length(T.C0); @variable(m, T.lo[a] / u <= x[a=1:n] <= T.hi[a] / u); @variable(m, t)      # GW, bn EUR
    for j in J, i in axes(T.M, 2); l = worlds[j][2]; s = view(T.S, :, i, l); g = (K[:, j] .- s) .* (u / e); @constraint(m, t >= dot(g, x) + (T.run[i, l] + dot(s, view(T.M, :, i)) - best[j]) / e); end
    @objective(m, Min, t); optimize!(m); termination_status(m) == OPTIMAL || error("below: $(termination_status(m))"); objective_value(m) * e, value.(x) .* u
end
"the next system to dispatch (level method): nearest to x0, each capacity in units of the spread of the systems, among those whose tangents all stay below lb + a (ub - lb)"
function proposal(T, K, worlds, best, J, x0, lb, ub; a=0.5)
    u = 1e3; e = 1e9; m = model(); n = length(T.C0); @variable(m, T.lo[a] / u <= x[a=1:n] <= T.hi[a] / u); d = max.(vec(std(T.M; dims=2)), 1e-3 * maximum(T.M)) ./ u; lev = lb + a * (ub - lb)
    for j in J, i in axes(T.M, 2); l = worlds[j][2]; s = view(T.S, :, i, l); g = (K[:, j] .- s) .* (u / e); @constraint(m, dot(g, x) + (T.run[i, l] + dot(s, view(T.M, :, i)) - best[j] - lev) / e <= 0); end
    @objective(m, Min, sum(((x[a] - x0[a] / u) / d[a])^2 for a in 1:n)); optimize!(m); termination_status(m) == OPTIMAL ? value.(x) .* u : (x0 .+ below(T, K, worlds, best, J)[2]) ./ 2      # the solver of the small problem gave up: halfway to the lowest point of the tangents
end
sums(T, x) = [sum(x[a] for a in eachindex(x) if T.kind[a] == k; init=0.0) / 1e3 for k in T.kinds]
row(T, x) = join([@sprintf("%s %.1f", k, v) for (k, v) in zip(T.kinds, sums(T, x))], "  ")
function report(T, pts, worlds, names; levels, Eh, Es, now=1)
    q = table(T, worlds); R = q.R ./ 1e9; n = size(R, 1); J = eachindex(worlds); lb = [below(T, q.K, worlds, zero(q.best), [j])[1] for j in J]
    own = [argmin(q.F[:, j]) for j in J]; println("best system of the table in each world is its own in ", count(own[j] == j for j in J), " of ", length(J), " worlds; where not, own regret at most ", @sprintf("%.3f bn", maximum(R[j, j] for j in J if j <= n; init=0.0)))
    println("best cost of a world, known from above by the table and from below by the tangents; gap, bn: ", @sprintf("median %.2f, largest %.2f", median((q.best .- lb) ./ 1e9), maximum((q.best .- lb) ./ 1e9)))
    w0 = vec(maximum(R; dims=2)); i1 = argmin(w0); w, t = mixture(R, J); tl, xl = below(T, q.K, worlds, q.best, J); x = T.M * w
    Ec = [dot(capital(T, Eh, Es), view(T.M, :, i)) + dot(levels, view(T.run, i, :)) for i in 1:n] ./ 1e9; c20 = [mean(sort(R[i, :]; rev=true)[1:max(1, end ÷ 5)]) for i in 1:n]; wc, tc = mixture(R, J; tail=0.2)
    println("\nsystem | worst regret, bn (world) | mean of the worst fifth | expected cost less the least | capacities, GW")
    line(nm, r, x, E) = (j = argmax(r); @printf("%-22s | %6.2f (%s) | %6.2f | %6.2f | %s\n", nm, r[j], names[j], mean(sort(r; rev=true)[1:max(1, end ÷ 5)]), E - minimum(Ec), row(T, x))); line("today's", R[now, :], T.M[:, now], Ec[now]); i1 == now || line("best of the table, $(names[i1])", R[i1, :], T.M[:, i1], Ec[i1]); ie = argmin(Ec); line("least expected, $(names[ie])", R[ie, :], T.M[:, ie], Ec[ie])
    line("mixture, worst regret", vec(w' * R), x, dot(w, Ec)); line("mixture, worst fifth", vec(wc' * R), T.M * wc, dot(wc, Ec)); println("   mixture of ", join([@sprintf("%.2f of (%s)", w[i], names[i]) for i in sortperm(w; rev=true) if w[i] > 0.01], ", "), "\n   binding worlds: ", join([names[j] for j in J if dot(w, R[:, j]) > t - 1e-6], "; "))
    @printf("no system at all has a worst regret below %.2f bn (tangents); mixtures reach %.2f\n", tl / 1e9, t); println("\ncost of caution: worst regret at most | expected cost more than the least | capacities")
    c0 = mixture(R, J; c=Ec, lim=1e6)[2]; top = maximum(R[ie, :]); for lim in range(t + 1e-6, max(top, t + 1e-5); length=6); wl, v = mixture(R, J; c=Ec, lim); @printf("  %6.2f | %6.3f | %s\n", lim, v - c0, row(T, T.M * wl)); end
    (; R, t, w0, x, w, tl)
end
function predictions(T, pts, r)
    at(h, f, s) = only(findall(==((h, f, s)), pts)); R1 = r.R[1, :]; one(v) = [(names = p; (p, R1[i])) for (i, p) in enumerate(pts) if v(p)]; fm(v) = join([@sprintf("(%g, %g, %g) %.2f", p..., x) for (p, x) in v], "  "); S = reduce(hcat, [sums(T, T.M[:, i]) for i in eachindex(pts)]); k(n) = findfirst(==(n), T.kinds)
    println("\n29. regret of today's system, one price changed: h: ", fm(one(p -> p[1] != 1 && p[2] == 120 && p[3] == 1)), " | s: ", fm(one(p -> p[1] == 1 && p[2] == 120 && p[3] != 1)), " | f: ", fm(one(p -> p[1] == 1 && p[2] != 120 && p[3] == 1)))
    @printf("30. best mixture over today's worst regret: %.2f\n", r.t / r.w0[1]); a, b = at(1.0, 60.0, 1.0), at(1.0, 300.0, 1.0); g = k("gas"); @printf("31. f from 60 to 300: gas capacity %.1f to %.1f GW (%+.0f %%)%s\n", S[g, a], S[g, b], 100 * (S[g, b] / S[g, a] - 1), T.gas === nothing ? "" : @sprintf(", gas burnt at its own price %.1f to %.1f TWh (%+.0f %%)", T.gas[a, 1] / 1e6, T.gas[b, 5] / 1e6, 100 * (T.gas[b, 5] / T.gas[a, 1] - 1)))
    h = k("H2"); @printf("32. hydrogen at h = 0.35 over today: %.2f\n", S[h, at(0.35, 120.0, 1.0)] / S[h, 1])
    y = log.(S); X(p) = (u = log.([p[1], p[2] / 120, p[3]]); [1; u; u .^ 2; u[1] * u[2]; u[1] * u[3]; u[2] * u[3]]); A = reduce(vcat, [X(p)' for p in pts[1:29]]); B = A \ y[:, 1:29]'; e = exp.(vec(X(pts[30])' * B)) ./ S[:, 30] .- 1; println("34. point 30 from a quadratic fit of the other 29, error in %: ", join([@sprintf("%s %+.1f", T.kinds[i], 100e[i]) for i in eachindex(e)], "  "), "; residuals of the fit, largest in %: ", join([@sprintf("%.1f", 100maximum(abs, (y[i, 1:29] .- A * B[:, i]))) for i in eachindex(e)], " "))
end
function main(args)
    o = Dict(split(a, "=")[1] => split(a, "=")[2] for a in args[2:end]); levels = parse.(Float64, split(get(o, "levels", "0.1,0.2,0.4,0.2,0.1"), ",")); Eh, Es = parse(Float64, get(o, "Eh", "0.8")), parse(Float64, get(o, "Es", "1.05")); levels ./= sum(levels)
    d = deserialize(args[1]); P = [Tuple(parse.(Float64, split(l)[2:4])) for l in eachline(get(o, "points", "theory/x84_points.txt")) if !isempty(l) && !startswith(l, "#")]; fuel = [60.0, 85.0, 120.0, 190.0, 300.0]; length(d.mc) == 5 || error("fuels")
    # mine: a point's last record; an earlier one (point 19 before its second part) is left aside
    mine(r, i) = occursin(Regex("/$i/(run/from|end)\\.jls\$"), r) || occursin(Regex("/$i/run/K_[^/]*\\.jls\$"), r) && !any(x -> occursin(Regex("/$i/(run/from|end)\\.jls\$"), x), first.(keys(d.cells))); rec = [[r for r in unique(first.(keys(d.cells))) if mine(r, i)] for i in 1:31]; have = [i for i in 1:30 if length(rec[i]) == 1 && all(l -> haskey(d.cells, (rec[i][1], l)), 1:5)]; length(have) < 30 && println("points missing: ", setdiff(1:30, have)); 1 in have || error("point 1 is needed")
    # the table's own list of capacities carries the prices of its last record, so today's capital costs come from a record at today's prices
    q0 = haskey(o, "today") ? deserialize(o["today"]).caps : d.caps; [(c.carrier, c.node) for c in q0] == [(c.carrier, c.node) for c in d.caps] || error("today: other capacities"); C0 = [c.cost for c in q0]; kind = [startswith(c.carrier, "offwind") ? "offwind" : c.carrier for c in d.caps]; g = [group(c.carrier) for c in d.caps]; z(i, l) = d.cells[(rec[i][1], l)]; P0 = z(1, 3).K .- C0
    beta = hasproperty(d, :beta) ? d.beta : parse(Float64, get(o, "beta", "0.0038112")); logs = haskey(z(1, 3), :logs); lg(c) = logs ? c.logs / beta : 0.0; logs || println("NOTE: no field `logs`: costs without the centre's logarithms do not belong to the slopes s exactly")      # convex in the capacities, with slopes -s: cost - logs / beta
    T = (; C0, P=P0, g, kind, kinds=unique(kind), lo=[c.lo for c in d.caps], hi=[c.hi for c in d.caps], M=reduce(hcat, [z(i, 3).c for i in have]), run=[z(i, l).run - lg(z(i, l)) for i in have, l in 1:5], S=[z(i, l).s[a] for a in eachindex(C0), i in have, l in 1:5], gas=[z(i, l).gas for i in have, l in 1:5])
    for (n, i) in enumerate(have); e = maximum(abs, capital(T, P[i][1], P[i][3]) ./ z(i, 3).K .- 1); e < 1e-6 || error("point $i: its prices are not those of the list ($e)"); end
    if length(d.mc) == 5; e = [(T.run[n, l+1] - T.run[n, l]) / (d.mc[l+1] - d.mc[l]) / 1e6 for n in eachindex(have), l in 1:4]; bad = [(have[n], l) for n in eachindex(have), l in 1:4 if !(T.gas[n, l+1] / 1e6 * 0.999 <= e[n, l] <= T.gas[n, l] / 1e6 * 1.001)]; println(isempty(bad) ? "slope of the cost in the gas price lies between the gas burnt at both ends everywhere" : "SLOPE of the cost in the gas price outside the gas burnt at both ends: (point, interval) $(bad)"); end
    pts = P[have]; extra = [(0.35, 300.0, 1.0), (1.25, 300.0, 1.0), (0.35, 60.0, 1.0), (1.25, 60.0, 1.0)]; all_ = vcat(pts, extra); worlds = [(p[1], findfirst(==(p[2]), fuel), p[3]) for p in all_]; names = [@sprintf("h %g f %g s %g", p...) for p in all_]
    T = merge(T, (; M=T.M)); r = report(T, pts, worlds[1:length(pts)], names; levels, Eh, Es); q = table(T, worlds); i1 = 1; j = length(pts) + 1; length(have) == 30 && predictions(T, pts, r)
    @printf("33. today's regret at (h 0.35, f 300, s 1), best system taken from the table: %.2f bn, the two single ones together %.2f\n", q.R[i1, j] / 1e9, sum(r.R[i1, k] for (k, p) in enumerate(pts) if p in ((0.35, 120.0, 1.0), (1.0, 300.0, 1.0)); init=0.0))
end
"two renewables, a store of energy for a day left out, gas, a dear firm unit ('H2'); two regions without a line; T hours. Exact dispatch by hand, exact optima by LP."
function toy(Z)
    nt = Z > 2 ? 60 : 150; rnd(k) = mod(sin(12.9898k) * 43758.5453, 1.0); kind = repeat(["onwind", "solar", "gas", "H2"], Z); n = 4Z; D = [60e3 + 20e3 * sin(2pi * t / 24 + z) + 20e3 * rnd(t + 1000z) for t in 1:nt, z in 1:Z]; av = [k == 1 ? rnd(7t + 31z)^1.5 : max(0, sin(2pi * (t - 6) / 24)) * (0.5 + 0.5rnd(3t + z)) for t in 1:nt, k in 1:2, z in 1:Z]; hr = 8760 / nt; fu = [65.0, 92.0, 130.0, 206.0, 326.0]
    function disp(x, f); c = 0.0; s = zeros(n); for z in 1:Z, t in 1:nt; b = 4(z - 1); res = D[t, z] - av[t, 1, z] * x[b+1] - av[t, 2, z] * x[b+2]; res <= 0 && continue; merit = sort([(f, b + 3), (200.0, b + 4)]); u = res; price = 3000.0; for (m, a) in merit; y = min(u, x[a]); c += hr * m * y; u -= y; end; c += hr * 3000u; left = res; price = 3000.0; for (m, a) in merit; if left <= x[a]; price = m; break; end; left -= x[a]; end
            for (m, a) in merit; price > m && (s[a] += hr * (price - m)); end; s[b+1] += hr * price * av[t, 1, z]; s[b+2] += hr * price * av[t, 2, z]; end; c, s; end
    C0 = repeat([100e3, 45e3, 60e3, 90e3], Z); T0 = (; C0, P=zeros(n), g=repeat([:s, :s, :none, :h], Z), kind, kinds=unique(kind), lo=zeros(n), hi=fill(400e3, n), gas=nothing); pts = [(h, l, s) for h in (0.35, 1.25) for s in (0.75, 1.35) for l in 1:5]; pushfirst!(pts, (1.0, 3, 1.0))
    function exact(W, best); m = model(); @variable(m, 0 <= x[1:n] <= 400); @variable(m, t); ex = Dict(); for l in unique(w[2] for w in W); p = @variable(m, [1:nt, 1:Z, 1:3], lower_bound = 0); for z in 1:Z, a in 1:nt; b = 4(z - 1); @constraint(m, p[a, z, 1] <= x[b+3]); @constraint(m, p[a, z, 2] <= x[b+4]); @constraint(m, sum(p[a, z, :]) + av[a, 1, z] * x[b+1] + av[a, 2, z] * x[b+2] >= D[a, z] / 1e3); end; ex[l] = sum(hr * (fu[l] * p[a, z, 1] + 200p[a, z, 2] + 3000p[a, z, 3]) for a in 1:nt, z in 1:Z) / 1e6; end
        for (w, b) in zip(W, best); @constraint(m, t >= dot(capital(T0, w[1], w[3]) ./ 1e6, x) + ex[w[2]] - b / 1e9); end; @objective(m, Min, t); optimize!(m); objective_value(m) * 1e9, value.(x) .* 1e3; end
    sol = [exact([w], [0.0]) for w in pts]; M = reduce(hcat, [s[2] .+ 300 .* [rnd(50i + a) for a in 1:n] for (i, s) in enumerate(sol)]); v = [disp(M[:, i], fu[l]) for i in eachindex(pts), l in 1:5]; T = merge(T0, (; M, run=first.(v), S=[v[i, l][2][a] for a in 1:n, i in eachindex(pts), l in 1:5]))
    q = table(T, pts); lb = [below(T, q.K, pts, zero(q.best), [j])[1] for j in eachindex(pts)]; ex = [s[1] for s in sol]; @printf("toy: best costs: table above the exact ones by %.4f to %.4f bn, tangents below them by %.4f to %.4f bn\n", extrema((q.best .- ex) ./ 1e9)..., extrema((ex .- lb) ./ 1e9)...)
    r = report(T, pts, pts, [@sprintf("h %g f%d s %g", p...) for p in pts]; levels=fill(0.2, 5), Eh=0.8, Es=1.05); xt = exact(pts, q.best)[1] / 1e9; x = r.x; real = maximum(dot(capital(T, w[1], w[3]), x) + disp(x, fu[w[2]])[1] - q.best[j] for (j, w) in enumerate(pts)) / 1e9
    @printf("toy: least worst regret: from below %.3f, exact %.3f, the mixture's system dispatched %.3f, bound from above %.3f: %s\n", r.tl / 1e9, xt, real, r.t, r.tl / 1e9 <= xt + 1e-6 && xt <= real + 1e-6 && real <= r.t + 1e-6 ? "in order" : "WRONG")
    N = length(pts); Mx, rn, Sx = T.M, T.run, T.S; xb, ub = x, real * 1e9; lb = r.tl; print("toy: further systems, one at a time (gap between below and above | above less the exact one, bn): ")
    for it in 1:60
        Tn = merge(T, (; M=Mx, run=rn, S=Sx)); y = proposal(Tn, q.K, pts, q.best, 1:N, xb, lb, ub); w = [disp(y, f) for f in fu]; f = maximum(dot(q.K[:, j], y) + w[pts[j][2]][1] - q.best[j] for j in 1:N); f < ub && ((ub, xb) = (f, y)); Mx = hcat(Mx, y); rn = vcat(rn, first.(w)'); Sx = cat(Sx, reshape(reduce(hcat, last.(w)), n, 1, 5); dims=2)
        lb = max(lb, below(merge(T, (; M=Mx, run=rn, S=Sx)), q.K, pts, q.best, 1:N)[1]); it % 5 == 0 && @printf("%d: %.2f | %.2f  ", it, (ub - lb) / 1e9, ub / 1e9 - xt); ub - lb < 0.005ub && break
    end; @printf("\ntoy: then from below %.3f, from above %.3f, exact %.3f\n", lb / 1e9, ub / 1e9, xt)
end
ARGS[1] == "toy" ? toy(length(ARGS) > 1 ? parse(Int, ARGS[2]) : 2) : main(ARGS)
