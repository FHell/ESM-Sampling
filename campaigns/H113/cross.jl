# H113, written after the verdict was seen: point 2 of the rule again without the steps that a direction was learned from. Leading directions of the forces of one run (steps FIRST on, mean taken off), their frequency and squared velocity in the other run; H107, which has a direction beyond stability, as control.
#   julia -t 4 campaigns/H113/cross.jl RUNS
using Serialization, Statistics, LinearAlgebra, Printf
const R = ARGS[1]; tau(x) = (n = length(x); y = x .- mean(x); v = sum(abs2, y) / n; t = 1.0; for l in 1:n-1; t += 2sum(y[i] * y[i+l] for i in 1:n-l) / n / v; l >= 5t && break; end; max(t, 1.0)); err(x) = std(x) * sqrt(tau(x) / length(x))
lead(F, m) = (e = eigen(Symmetric(F'F ./ size(F, 2))); i = sortperm(e.values; rev=true)[1:m]; (sqrt.(e.values[i]), reduce(hcat, [normalize(F * e.vectors[:, j]) for j in i])))
felt(q, t) = (F = q.widths[end][2] .* q.force[:, t]; F .-= (1 - q.law.rho) .* q.law.q * (q.law.q'F); F .- mean(F; dims=2))
for (c, first_, last_) in (("H107", 1001, 1500), ("H113", 1601, 2100))
    B = [deserialize("$R/$c/run/$x.jls") for x in ("K_E68", "K_big")]; t = first_+1:last_+1; F = [felt(b, t) for b in B]
    for (i, j) in ((1, 2), (2, 1)); w, U = lead(F[i], 6); for k in 1:6; u = U[:, k]; v = (u' * B[j].vel[:, t])[:] .^ 2; @printf("%s, learned in run %d: frequency there %.1f, in run %d %.2f, squared velocity there %.2f +- %.2f\n", c, i, w[k], j, sqrt(mean(abs2, u'F[j])), mean(v), err(v)); end; end
end
