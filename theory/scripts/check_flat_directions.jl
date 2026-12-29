# 27 §27.11: how fast a capacity chain moves along the flat directions of the capacities. From two records of capacity_steps.jl of the same problem from far starts; half a minute at 256 nodes.
#   julia --project=. -t 4 theory/scripts/check_flat_directions.jl A.jls B.jls [first=201] [many=60]
# In annual capital cost (EUR 1e9): totals per kind (range, integrated times in steps), the `many` directions of largest spread (flattest) with their times and the starts' difference in errors, swaps between two places of one kind, how far apart two independent systems are.
using Serialization, Statistics, LinearAlgebra, Printf, Random
o = Dict(split(z, "="; limit=2) for z in ARGS if occursin("=", z)); Q = deserialize.(filter(z -> !occursin("=", z), ARGS)); first_, many = parse(Int, get(o, "first", "201")), parse(Int, get(o, "many", "60"))
car = [z.carrier for z in Q[1].caps]; node = [z.node for z in Q[1].caps]; cost = [z.cost for z in Q[1].caps] ./ 1e9; X = [q.kap[:, first_+1:end] .* cost for q in Q]
function tau(x); n = length(x); y = x .- mean(x); v = sum(abs2, y) / n; t = 1.0; for l in 1:n-1; t += 2 * dot(view(y, 1:n-l), view(y, l+1:n)) / (n - l) / v; l >= 5t && break; end; max(t, 1.0); end
A = reduce(hcat, X); total = vec(sum(A; dims=1)); @printf("capital cost %.2f ± %.2f\n", mean(total), std(total))
for K in unique(car); s = [vec(sum((x./cost)[car.==K, :]; dims=1)) ./ 1e3 for x in X]; a = reduce(vcat, s); @printf("  %-8s %7.1f GW, spread %.2f, from %.1f to %.1f; times %s\n", K, mean(a), std(a), extrema(a)..., round.(Int, tau.(s))); end
e = eigen(Symmetric(cov(A')), size(A, 1)-many+1:size(A, 1)); V = e.vectors[:, end:-1:1]; l = e.values[end:-1:1]; all_ = sum(var(A; dims=2)); T = zeros(many, 2); z = zeros(many)
for j in 1:many; p = [vec(V[:, j]' * x) for x in X]; T[j, :] .= tau.(p); z[j] = (mean(p[1]) - mean(p[2])) / sqrt(sum(var(q) * t / length(q) for (q, t) in zip(p, T[j, :]))); end
for j in 1:5; i = partialsortperm(-abs.(V[:, j]), 1:3); @printf("  flattest %d: %.1f %% of the variance, spread %.3f, times %.0f %.0f, starts %+.1f errors apart; %s\n", j, 100l[j] / all_, sqrt(l[j]), T[j, :]..., z[j], join(["$(car[a]) $(node[a]) $(round(V[a, j]; digits=2))" for a in i], ", ")); end
@printf("the %d flattest carry %.0f %% of the variance; times: median %.0f, 90 %% %.0f, largest %.0f; starts apart: beyond 3 errors %d, largest %.1f\n", many, 100sum(l) / all_, median(T), quantile(vec(T), 0.9), maximum(T), count(>(3), abs.(z)), maximum(abs, z))
rng = Xoshiro(1); for K in unique(car); i = findall(==(K), car); u = [(a = shuffle(rng, i)[1:2]; mean(tau(x[a[1], :] .- x[a[2], :]) for x in X)) for _ in 1:60]; @printf("  swaps between two places, %-8s times: median %.0f, 90 %% %.0f\n", K, median(u), quantile(u, 0.9)); end
n = minimum(size.(X, 2)); @printf("two independent systems have %.0f %% of the capital cost in other places or kinds\n", 100mean(sum(abs, X[1][:, t] .- X[2][:, t]) for t in 1:50:n) / 2 / mean(total))
