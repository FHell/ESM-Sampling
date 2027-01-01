# X85 (theory/43 §43.4 c): hidden local costs as random fields over the map, and a start for every draw.
#   julia --project=. -t 1 theory/scripts/draw_hidden_costs.jl OUT.jls MODEL.h5 DRAWS SIGMA ELL_KM RECORD.jls:FROM [RECORD.jls:FROM ...]
# Field of a technology: white noise on a fixed grid of 50 km over Europe, smoothed with exp(-d^2/ell^2), variance 1: covariance exp(-d^2/(2 ell^2)). The noise depends on the draw and the
# place of the technology's name in the alphabet only, so another map (MODEL with other nodes) sees the same fields. A capacity costs K (1 + SIGMA z). Start: mean of the records m, moved by the
# response at the records' temperature, -beta_k Cov(kappa) xi, correlations below 0.15 set to zero; relative change d: m (1 + d) if d > 0, m exp(d) if not; at most the ceiling.
# OUT: factor (capacities x draws, on the capital cost), start (capacities x draws), mean, caps (carrier, node) in the records' order.
using Serialization, Statistics, Random, Printf, LinearAlgebra, HDF5
out, model, nd, sg, ell = ARGS[1], ARGS[2], parse(Int, ARGS[3]), parse(Float64, ARGS[4]), parse(Float64, ARGS[5])
R = [(p = split(a, ":"); q = deserialize(String(p[1])); (q, Float64.(q.kap[:, parse(Int, p[2])+1:end]))) for a in ARGS[6:end]]; caps = R[1][1].caps; K = Float64[c.cost for c in caps]; hi = Float64[c.hi for c in caps]; car = [String(c.carrier) for c in caps]; node = [c.node for c in caps]
@assert all(r -> [(c.carrier, c.node) for c in r[1].caps] == [(c.carrier, c.node) for c in caps], R); bk = R[1][1].set.r * R[1][1].beta
f = h5open(model); find(g, k) = (haskey(g, k) ? read(g[k]) : nothing); lon, lat = find(f["network"], "x"), find(f["network"], "y"); lon === nothing && error("no coordinates: " * join(keys(f), " ")); close(f)
laea(lo, la) = (l = deg2rad(lo - 10); p = deg2rad(la); q = deg2rad(52); k = sqrt(2 / (1 + sin(q) * sin(p) + cos(q) * cos(p) * cos(l))); (6371k * cos(p) * sin(l), 6371k * (cos(q) * sin(p) - sin(q) * cos(p) * cos(l))))
X = laea.(lon, lat); G = [(x, y) for x in -3000:50:3000 for y in -3000:50:3000]; W = [exp(-((x[1] - g[1])^2 + (x[2] - g[2])^2) / ell^2) for x in X, g in G]; W ./= sqrt.(sum(abs2, W; dims=2)); W[W.<1e-9] .= 0
kinds = sort(unique(car)); Z = zeros(length(caps), nd); for d in 1:nd, (j, k) in enumerate(kinds); z = W * randn(Xoshiro(1000d + j), length(G)); I = findall(==(k), car); Z[I, d] = z[node[I]]; end
fac = 1 .+ sg .* Z; @assert minimum(fac) > 0.5
m = vec(mean(vec(mean(x; dims=2)) for (_, x) in R)); Y = reduce(hcat, [x .- mean(x; dims=2) for (_, x) in R]); C = Y * Y' / size(Y, 2); s = sqrt.(diag(C)); Q = C ./ (s .* s'); C[abs.(Q).<0.15] .= 0
D = -bk .* (C * (K .* (fac .- 1))) ./ m; start = min.(m .* ifelse.(D .> 0, 1 .+ D, exp.(min.(D, 0))), 0.98hi)
serialize(out, (; factor=fac, start, mean=m, caps=[(; carrier=c.carrier, node=c.node) for c in caps], sigma=sg, ell, lon, lat, args=copy(ARGS)))
@printf("%d capacities, %d draws, %d steps of %d records; factor %.2f to %.2f, sd %.3f; correlation of fields at neighbouring nodes (nearest): %.2f\n", length(caps), nd, size(Y, 2), length(R), extrema(fac)..., std(fac), (d = [minimum(hypot((X[i] .- X[j])...) for j in eachindex(X) if j != i) for i in eachindex(X)]; mean(exp.(-d .^ 2 ./ (2ell^2)))))
for k in kinds; I = findall(==(k), car); S = vec(sum(start[I, :]; dims=1)) ./ sum(m[I]); @printf("  %-8s mean %6.1f GW; start: sum %.2f to %.2f of it, sd %.1f %%; single ones, median relative sd over the draws %.0f %%; relative change below -0.9: %.0f %%, above 1: %.0f %%\n", k, sum(m[I]) / 1e3, extrema(S)..., 100std(S), 100median(std(start[I, :]; dims=2) ./ m[I]), 100mean(D[I, :] .< -0.9), 100mean(D[I, :] .> 1)); end
