# H113: the rule of E99 (campaign.toml). Steps 1601 on of both runs (101 on of this campaign) against H107's 301 to 1500.   julia -t 4 campaigns/H113/judge.jl RUNS [last=2100]       written before the runs ended
# (1) squared velocity along the repaired direction q 1.0 +- 0.1; (2) no other direction above the noise edge with more than 1.15; (3) the sums of the kinds other than the one that carries most of q within 2.8 errors of H107. Reports: spread of the sums, frequencies left, the second direction of H107's moments about zero, times.
using Serialization, Statistics, LinearAlgebra, Printf
const R = ARGS[1]; const LAST = length(ARGS) > 1 ? parse(Int, split(ARGS[2], "=")[2]) : 2100
function tau(x); n = length(x); y = x .- mean(x); v = sum(abs2, y) / n; v == 0 && return 1.0; t = 1.0; for l in 1:n-1; t += 2sum(y[i] * y[i+l] for i in 1:n-l) / n / v; l >= 5t && break; end; max(t, 1.0); end
err(x) = std(x) * sqrt(tau(x) / length(x))
lead(F, m) = (e = eigen(Symmetric(F'F ./ size(F, 2))); i = sortperm(e.values; rev=true)[1:m]; (sqrt.(max.(e.values[i], 0)), reduce(hcat, [normalize(F * e.vectors[:, j]) for j in i])))
"forces as the velocities feel them, in widths"
felt(q, t) = (F = q.widths[end][2] .* q.force[:, t]; F .-= (1 - q.law.rho) .* q.law.q * (q.law.q'F); F)
function main()
    n = ("K_E68", "K_big"); A = [deserialize("$R/H107/run/$x.jls") for x in n]; B = [deserialize("$R/H113/run/$x.jls") for x in n]; ta = 302:1501; car = [z.carrier for z in A[1].caps]; kinds = unique(car); D = A[1].widths[end][2]; q = B[1].law.q; W = A[1].law.w; ok = Bool[]
    ts = [1602:min(LAST, b.state.step)+1 for b in B]; println("steps ", [(first(t) - 1, last(t) - 1) for t in ts]); main_ = kinds[argmax([sum(abs2, q[car.==k]) for k in kinds])]
    along(Q, T, u) = [vec(u'z.vel[:, t]) for (z, t) in zip(Q, T)]; heat(v) = (x = [abs2.(y) for y in v]; (mean(mean.(x)), sqrt(sum(abs2, err.(x))) / length(x))); m, e = heat(along(B, ts, q)); push!(ok, abs(m - 1) <= 0.1); m0, e0 = heat(along(A, (ta, ta), q))
    @printf("1. squared velocity along the repaired direction %.2f +- %.2f (1.0 +- 0.1): %s; in H107 %.2f +- %.2f\n", m, e, ok[1], m0, e0)
    F = reduce(hcat, [(f = felt(b, t); f .- mean(f; dims=2)) for (b, t) in zip(B, ts)]); fr, U = lead(F, 6); s2 = median(vec(mean(abs2, F; dims=2))); edge = sqrt(s2) * (1 + sqrt(size(F, 1) / size(F, 2))); good = true
    @printf("2. noise edge %.1f (typical frequency of one capacity %.2f); eps times it %.2f\n", edge, sqrt(s2), B[1].set.eps * edge)
    for j in 1:6; h, eh = heat(along(B, ts, U[:, j])); over = fr[j] > edge; over && h > 1.15 && (good = false); @printf("   frequency %.1f, eps omega %.2f%s, squared velocity %.2f +- %.2f, overlap with q %.2f, shares %s\n", fr[j], B[1].set.eps * fr[j], over ? " ABOVE THE EDGE" : "", h, eh, abs(U[:, j]'q), join((@sprintf("%s %.2f", k, sum(abs2, U[car.==k, j])) for k in kinds), " ")); end; push!(ok, good); println("   holds: $good")
    s(z, t, k) = vec(sum(z.kap[car.==k, t]; dims=1)) ./ 1e3; good = true
    for k in kinds; a = [s(z, ta, k) for z in A]; b = [s(z, t, k) for (z, t) in zip(B, ts)]; d = mean(mean.(b)) - mean(mean.(a)); ed = sqrt(sum(abs2, err.(a)) / 4 + sum(abs2, err.(b)) / 4); k == main_ || (good &= abs(d) <= 2.8ed); y(z, t) = vec(sum(z.kap[car.==k, t] ./ W[car.==k]; dims=1)); u = (car .== k) ./ sqrt(count(==(k), car)); h, eh = heat(along(B, ts, u)); h0, _ = heat(along(A, (ta, ta), u))
        @printf("3. %-8s %.2f GW, H107 %.2f, difference %+.1f errors%s; spread of the sum of capacity / w %.0f, H107 %.0f; squared velocity along the sum %.2f +- %.2f, H107 %.2f; times of the sum %s, H107 %s\n", k, mean(mean.(b)), mean(mean.(a)), d / ed, k == main_ ? " (no rule)" : "", mean(std(y(z, t)) for (z, t) in zip(B, ts)), mean(std(y(z, ta)) for z in A), h, eh, h0, join(round.(tau.(b); digits=0), " "), join(round.(tau.(a); digits=0), " ")); end; push!(ok, good); println("   holds: $good")
    F0 = reduce(hcat, [felt(z, ta) for z in A]); f0, U0 = lead(F0, 3); for j in 1:3; h, eh = heat(along(B, ts, U0[:, j])); h0, e0 = heat(along(A, (ta, ta), U0[:, j])); @printf("report: H107's direction %d about zero (frequency %.1f): squared velocity %.2f +- %.2f, in H107 %.2f +- %.2f\n", j, f0[j], h, eh, h0, e0); end
    q90(z, t) = quantile([tau(log.(z.kap[i, t])) for i in 1:4:length(car)], 0.9); @printf("report: 90 %% quantile of the times of log kappa (every fourth capacity) %s, H107 over as many steps %s; M at the end %s; seconds a step %s\n", join((@sprintf("%.1f", q90(b, t)) for (b, t) in zip(B, ts)), " "), join((@sprintf("%.1f", q90(z, 302:301+length(t))) for (z, t) in zip(A, ts)), " "), join((b.gpu.share.state.every for b in B), " "), join((@sprintf("%.1f", mean(p.wall for p in b.gpu.parts[2:end])) for b in B), " "))
    println("RULE: ", all(ok) ? "holds" : "MISSED", " ", ok)
end
main()
