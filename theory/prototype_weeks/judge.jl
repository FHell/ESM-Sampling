# X69: what law B gives against law A.   julia --project=. -t 1 theory/prototype_weeks/judge.jl OPTIMUM(bn EUR) FIRST A1.jls,A2.jls NAME=B1.jls,B2.jls ...      steps from FIRST on; two runs per arm
# Times as in campaigns/H86/judge.jl: 1 + 2 sum of the autocorrelations up to five times itself. Errors of a mean: spread times root (time / steps), both runs.
using Serialization, Statistics, Printf, Random
mutable struct State; z; y; vz; vy; Dz; Dy; q; rho; step; rng; blocks; end
function tau(x); n = length(x); y = x .- mean(x); v = sum(abs2, y) / n; v <= 1e-24 * mean(abs2, x) && return 1.0; t = 1.0; for l in 1:n-1; t += 2 * sum(y[i] * y[i+l] for i in 1:n-l) / n / v; l >= 5t && break; end; return max(t, 1.0); end
const OPT = parse(Float64, ARGS[1]); const FIRST = parse(Int, ARGS[2]); load(s) = [deserialize(f) for f in split(s, ",")]; arms = [("A", load(ARGS[3])); [(n, load(f)) for (n, f) in split.(ARGS[4:end], "=")]]
use(q) = FIRST:length(q.hist.cost); pool(f, R) = [f(q) for q in R]; q0 = arms[1][2][1]; kinds, car, sorts = q0.kinds, q0.car, q0.sorts
stat(X) = (m = mean(mean.(X)); s = sqrt(mean(mean(abs2, x .- m) for x in X)); t = mean(tau.(X)); (; m, s, t, e=s * sqrt(t / sum(length, X)), each=mean.(X)))      # X: one series per run
gw(q, k) = [sum(H[car.==k]) / 1e3 for H in q.hist.kap[use(q)]]; sums = [Dict(k => stat(pool(q -> gw(q, k), R)) for k in kinds) for (_, R) in arms]
println("steps used per run: ", [(n, length.(use.(R))) for (n, R) in arms])
println("\nsums, GW: mean (runs) spread, time; difference to A in spreads of A, +- its error"); for k in kinds, (a, (n, _)) in enumerate(arms); z = sums[a][k]; o = sums[1][k]; @printf("  %-8s %-4s %8.2f (%s) %6.2f, time %5.1f; %+.2f +- %.2f\n", k, n, z.m, join([@sprintf("%.2f", x) for x in z.each], " "), z.s, z.t, (z.m - o.m) / o.s, hypot(z.e, o.e) / o.s); end
cost = [stat(pool(q -> q.hist.cost[use(q)] ./ 1e9, R)) for (_, R) in arms]; cap = [stat(pool(q -> [sum(q.cost .* c) / 1e9 for c in q.hist.kap[use(q)]], R)) for (_, R) in arms]
println("\ncost, bn EUR (operation and capital, dispatch at the centres)"); for (a, (n, _)) in enumerate(arms); z = cost[a]; @printf("  %-4s %.3f +- %.3f (%s), spread %.3f, time %.1f; above the optimum %.3f, of A's %.3f +- %.3f; capital %.3f\n", n, z.m, z.e, join([@sprintf("%.3f", x) for x in z.each], " "), z.s, z.t, z.m - OPT, (z.m - OPT) / (cost[1].m - OPT), hypot(z.e, cost[1].e) / (cost[1].m - OPT), cap[a].m); end
month = [(t - 1) * 12 ÷ 365 + 1 for t in 1:365]; println("\nstored energy, TWh, mean of every twelfth of the year; last: mean of the year and its spread along the run")
for (j, k) in enumerate(sorts), (n, R) in arms; L = mean(mean(q.hist.lev[t][:, j] for t in use(q)) for q in R); y = stat(pool(q -> [Float64(mean(q.hist.lev[t][:, j])) for t in use(q)], R)); @printf("  %-8s %-4s %s | %.3f, %.3f\n", k, n, join([@sprintf("%7.3f", mean(L[month.==m])) for m in 1:12], " "), y.m, y.s); end
println("\ntimes, steps")
for (n, R) in arms
    T = [tau([log(Float64(c[i])) for c in q.hist.kap[use(q)]]) for i in eachindex(car), q in R]; f = sum(length(use(q)) for q in R)
    firsts = [findfirst(==(m), month) for m in 1:12]; best = (0.0, ""); all_ = Float64[]
    for (j, k) in enumerate(sorts); s = Any[("$k at the start of twelfth $m", (l, _) -> Float64(l[firsts[m], j])) for m in 1:12]; push!(s, ("$k, mean of the year", (l, _) -> Float64(mean(l[:, j])))); for (w, g) in (("cos", cos), ("sin", sin)); push!(s, ("$k, season ($w)", (l, _) -> sum(l[t, j] * g(2pi * t / 365) for t in 1:365))); end
        for (name, g) in s; t = mean(tau([g(l, 0) for l in q.hist.lev[use(q)]]) for q in R); push!(all_, t); t > best[1] && (best = (t, name)); end; end
    @printf("  %-4s log kappa: median %.1f, 90 %% %.1f (runs %s), largest %.0f; seasonal sums (%d): median %.1f, slowest %.1f: %s\n", n, median(T), quantile(vec(T), 0.9), join([@sprintf("%.1f", quantile(T[:, j], 0.9)) for j in axes(T, 2)], " "), maximum(T), length(all_), median(all_), best...)
    if !isempty(R[1].hist.sig[1]); rng = Xoshiro(1); S = R[1].hist.sig[1]; some = randperm(rng, length(S))[1:min(end, 400)]; what = [Tuple(CartesianIndices(S)[i]) for i in some]; ts = [mean(tau([Float64(s[i]) for s in q.hist.sig[use(q)]]) for q in R) for i in some]
        w = R[1].what; @printf("       single shares (%d at random): median %.1f, 90 %% %.1f; by kind, 90 %%: %s\n", length(some), median(ts), quantile(ts, 0.9), join([@sprintf("%s %.1f", k, quantile(ts[[w[x[1]] == k for x in what]], 0.9)) for k in sorts], ", ")); end
end
println("\nwork"); for (n, R) in arms
    y = [q.hist.years[t] for q in R for t in use(q)]; V = [q.hist.vv[t] for q in R for t in use(q)]; ref = [sum(q.hist.turned[t]) for q in R for t in use(q)]; ns = size(R[1].hist.turned[1], 1); N = [q.hist.n[t] for q in R for t in use(q)]; L = [mean(x[b] for x in N) for b in eachindex(N[1])]; h = argmax(L)
    @printf("  %-4s Newton steps in years %.2f (median %.2f, largest %.1f), of A's %.3f; %.2f s a step; hardest block %d: %.1f steps, median block %.1f; blocks have a longest way of %.1f in the mean\n", n, mean(y), median(y), maximum(y), mean(y) / mean(q.hist.years[t] for q in arms[1][2] for t in use(q)), mean(q.hist.seconds[t] for q in R for t in use(q)), h, L[h], median(L), mean(maximum, N))
    @printf("       squared velocities: %s; steps with a store turned round %.1f %%, stores turned round per half drift %.2f %%\n", join([@sprintf("%s %.2f", k, mean(v[j] for v in V)) for (j, k) in enumerate([kinds; "shares"; "store at most"][1:length(V[1])])], ", "), 100mean(>(0), ref), 100mean(ref) / 2ns)
end
