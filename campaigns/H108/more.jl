# H108 beside the points of X53 (campaigns/H102/judge.jl): the two points of this run's own rule (campaign.toml: 4 with 37 steps, 6 b the heat along the kinds' sums), the wide capacities, the spreads, X58's residuals, the ways; splits the side checks by steps with and without rounds into DIR.   julia campaigns/H108/more.jl RUNS DIR
using Serialization, Statistics, Printf
R, S = ARGS; w = 202:1501; Q = [deserialize("$R/H108/run/K_$m.jls") for m in ("E68", "big")]; all(size(q.kap, 2) == 1501 for q in Q) || error("not all runs have 1 500 steps"); car = [z.carrier for z in Q[1].caps]; kinds = unique(car); D = Q[1].widths[end][2]; W = Q[1].law.w
hot = findall(Q[1].set.eps .* D ./ W .> 2); x = [mean(abs2, q.vel[hot, w]) for q in Q]; @printf("%d capacities with eps D / w > 2: squared velocity %.3f %.3f, mean %.3f\n", length(hot), x..., mean(x))
s(q, k; over=ones(length(car))) = vec(sum(q.kap[car.==k, w] ./ over[car.==k]; dims=1)); err(x) = (k = length(x) ÷ 50; std([mean(@view x[(j-1)*50+1:j*50]) for j in 1:k]) / sqrt(k))
for k in kinds; @printf("   %-8s spread of the sum of capacity / w %.0f %.0f\n", k, (std(s(q, k; over=W)) for q in Q)...); end
# reports added 2026-12-30, while the runs were at steps 210 and 250: the heat along each kind's sum (1: none), v along the unit vectors of sum z / D and of sum z
for k in kinds; i = car .== k; u = D .* i ./ sqrt(sum(abs2, D[i])); @printf("   %-8s squared velocity along the sum, steps 301 on: of z / D %.2f %.2f, of z %.2f %.2f\n", k, (mean(abs2, vec(sum(q.vel[i, 302:1501]; dims=1))) / count(i) for q in Q)..., (mean(abs2, q.vel[:, 302:1501]' * u) for q in Q)...); end
for (q, m) in zip(Q, ("E68", "big"))
    h = q.gpu.share; j = [i for i in 301:1500 if h.ran[i]]; g = 1 .- exp.(-q.kap[:, j.+1] ./ q.law.wall); u = vec(mean(abs2, q.set.r .* D .* g .* h.res[:, j]; dims=1)); P = q.gpu.parts
    @printf("%s: share at the end %.2f, %d steps with rounds after 300, mean square of the residual %.4f; ways: mean %.1f steps, largest %d, %d fell back, %d steps shortened; %.1f s a step without side checks\n", m, h.p[end], length(j), mean(u), mean(q.drag[1, w]), maximum(q.drag[1, w]), count(p -> p.fell !== nothing, P), sum(p.shortened for p in P), mean(p.wall for p in P[2:end]))
    mkpath(S); for on in (true, false); serialize("$S/$(m)_$(on ? "with" : "without").jls", merge(q, (; checks=[c for c in q.checks if c.ran == on]))); end
end
function tau(x); n=length(x); y=x.-mean(x); v=sum(abs2,y)/n; v == 0 && return 1.0; t=1.0; for l in 1:n-1; t+=2*sum(y[i]*y[i+l] for i in 1:n-l)/n/v; l>=5t && break; end; max(t,1.0); end      # as campaigns/H102/judge.jl
q9 = [quantile([tau(log.(q.kap[i, w])) for i in eachindex(car)], 0.9) for q in Q]; @printf("rule, point 4: 90 %% quantile of the times of log kappa %.1f %.1f (at most 37): %s\n", q9..., all(q9 .<= 37))
x = [(i = car .== k; u = D .* i ./ sqrt(sum(abs2, D[i])); mean(mean(abs2, q.vel[:, w]' * u) for q in Q)) for k in kinds]; @printf("rule, point 6 b: squared velocity along the kinds' sums of z, steps 201 on, mean of the starts: %s (at most 1.10): %s\n", join((@sprintf("%s %.2f", k, v) for (k, v) in zip(kinds, x)), ", "), all(x .<= 1.10))
