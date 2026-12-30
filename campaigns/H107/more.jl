# H107 beside the points of X53: capacities with eps D / w > 2 (w: the old wall), the spread of the kinds' sums, X58's residuals, the ways, and the sums less those of H102 where that has its steps (a report); splits the side checks by steps with and without rounds into DIR.   julia campaigns/H107/more.jl RUNS DIR
using Serialization, Statistics, Printf
R, S = ARGS; w = 202:1501; Q = [deserialize("$R/H107/run/K_$m.jls") for m in ("E68", "big")]; all(size(q.kap, 2) == 1501 for q in Q) || error("not all runs have 1 500 steps"); car = [z.carrier for z in Q[1].caps]; kinds = unique(car); D = Q[1].widths[end][2]; W = Q[1].law.w
hot = findall(Q[1].set.eps .* D ./ W .> 2); x = [mean(abs2, q.vel[hot, w]) for q in Q]; @printf("%d capacities with eps D / w > 2: squared velocity %.3f %.3f, mean %.3f (predicted at most 1.03)\n", length(hot), x..., mean(x))
s(q, k; over=ones(length(car))) = vec(sum(q.kap[car.==k, w] ./ over[car.==k]; dims=1)); err(x) = (k = length(x) ÷ 50; std([mean(@view x[(j-1)*50+1:j*50]) for j in 1:k]) / sqrt(k))
for k in kinds; @printf("   %-8s spread of the sum of capacity / w %.0f %.0f\n", k, (std(s(q, k; over=W)) for q in Q)...); end
# reports added 2026-12-30, while the runs were at steps 210 and 250: the heat along each kind's sum (1: none), v along the unit vectors of sum z / D and of sum z
for k in kinds; i = car .== k; u = D .* i ./ sqrt(sum(abs2, D[i])); @printf("   %-8s squared velocity along the sum, steps 301 on: of z / D %.2f %.2f, of z %.2f %.2f\n", k, (mean(abs2, vec(sum(q.vel[i, 302:1501]; dims=1))) / count(i) for q in Q)..., (mean(abs2, q.vel[:, 302:1501]' * u) for q in Q)...); end
for (q, m) in zip(Q, ("E68", "big"))
    h = q.gpu.share; j = [i for i in 301:1500 if h.ran[i]]; g = 1 .- exp.(-q.kap[:, j.+1] ./ q.law.wall); u = vec(mean(abs2, q.set.r .* D .* g .* h.res[:, j]; dims=1)); P = q.gpu.parts
    @printf("%s: share at the end %.2f, %d steps with rounds after 300, mean square of the residual %.4f; ways: mean %.1f steps, largest %d, %d fell back, %d steps shortened; %.1f s a step without side checks\n", m, h.p[end], length(j), mean(u), mean(q.drag[1, w]), maximum(q.drag[1, w]), count(p -> p.fell !== nothing, P), sum(p.shortened for p in P), mean(p.wall for p in P[2:end]))
    mkpath(S); for on in (true, false); serialize("$S/$(m)_$(on ? "with" : "without").jls", merge(q, (; checks=[c for c in q.checks if c.ran == on]))); end
end
H = [f for f in ("$R/H102/run/K_E68.jls", "$R/H102/run/K_big.jls") if isfile(f)]; G = deserialize.(H); all(size(g.kap, 2) == 1501 for g in G) || (println("H102 is not complete: no comparison"); exit())
for k in kinds; a, b = [s(q, k) ./ 1e3 for q in Q], [s(g, k) ./ 1e3 for g in G]; d = mean(mean.(a)) - mean(mean.(b)); sd = mean(std.(b)); @printf("   %-8s GW, here %.2f %.2f, H102 %.2f %.2f: difference %+.3f spreads, error %.3f (as if independent; the seeds are the same)\n", k, mean.(a)..., mean.(b)..., d / sd, sqrt(sum(abs2, err.([a; b]))) / 2 / sd); end
