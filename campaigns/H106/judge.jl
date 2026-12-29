# H106 = X60, the part of the rule that is its own, against the share arm of H104 by seed (points 1 to 6: campaigns/H103/judge.jl and theory/scripts/check_price_bias.jl, see judge.sh): sums of the kinds in the mean of the two seeds within 2.8 errors (block means of 50 steps) or 0.1 spreads; capacities with eps D / w > 2 (w: the old wall) at most 1.03 squared velocity; for the record |v| > 4 there and the times of log kappa.   julia campaigns/H106/judge.jl RUNS
using Serialization, Statistics, Printf
function tau(x); n=length(x); y=x.-mean(x); v=sum(abs2,y)/n; v == 0 && return 1.0; t=1.0; for l in 1:n-1; t+=2*sum(y[i]*y[i+l] for i in 1:n-l)/n/v; l>=5t && break; end; max(t,1.0); end
R = ARGS[1]; Q = [deserialize(joinpath(R, "$h/run/share_$s.jls")) for s in (505, 606), h in ("H106", "H104")]; all(size(q.kap, 2) == 1501 for q in Q) || error("not all runs have 1 500 steps"); all(q.gpu.asked.wall == 0.25 for q in Q[:, 1]) || error("wall"); w = 202:1501
car = [z.carrier for z in Q[1].caps]; s(q, k) = vec(sum(q.kap[car.==k, w]; dims=1)) ./ 1e3; err(x) = (k = length(x) ÷ 50; std([mean(@view x[(j-1)*50+1:j*50]) for j in 1:k]) / sqrt(k)); passed = true
for k in unique(car)
    S = [s(q, k) for q in Q]; m = mean.(S); sd = mean(std.(S[:, 2])); d = m[:, 1] .- m[:, 2]; e = sqrt(sum(abs2, err.(S))) / 2; D = mean(d); ok = abs(D) <= 2.8e || abs(D) <= 0.1sd; global passed &= ok
    @printf("%-8s GW, thick wall %.2f %.2f, old %.2f %.2f | difference %+.3f spreads (%+.3f %+.3f), %+.1f errors: %s\n", k, m[:, 1]..., m[:, 2]..., D / sd, (d ./ sd)..., D / e, ok ? "holds" : "MISSED")
end
D = Q[1].widths[end][2]; hot = findall(Q[1].set.eps .* D ./ Q[1].law.w .> 2); v2 = [mean(abs2, q.vel[hot, w]) for q in Q]; far = [mean(abs.(q.vel[hot, w]) .> 4) for q in Q]; ok = all(v2[:, 1] .<= 1.03); passed &= ok
@printf("%d capacities with eps D / w > 2: squared velocity %.3f %.3f (at most 1.03), old %.3f %.3f: %s; |v| > 4: %.1e %.1e, old %.1e %.1e\n", length(hot), v2..., ok ? "holds" : "MISSED", far...)
T = [tau(log.(q.kap[i, w])) for i in eachindex(car), q in vec(Q)]; println("times of log kappa, 90 % quantile: thick wall ", round.([quantile(T[:, j], 0.9) for j in 1:2]; digits=1), " (13 predicted), old ", round.([quantile(T[:, j], 0.9) for j in 3:4]; digits=1), "; medians ", round.([median(T[:, j]) for j in 1:4]; digits=1))
println(passed ? "sums and wall hold" : "sums or wall MISSED")
