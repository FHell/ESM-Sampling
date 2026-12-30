# H115: the points of its rule (campaign.toml), for the arms X (mixed year) and N (without), each run against the reference run of the same start and seed.   julia campaigns/H115/judge.jl RUNS OUT
# X also: the heat that the held difference of the mixed year puts in, -1/2 of its changes times the moves (1 / (2 gamma M eps) = 1/2; theory session, 30 December, before any run); changes across other weeks left out, at more than 5 % of them not judged here; the slopes delta are a report
# Groups are the labels of the capacities. Spreads: standard deviations of the sums in the four reference runs, their mean. Along a sum: unit vector over the kind, of z / D for velocities, of the forces in widths for differences.
using Serialization, Statistics, Printf
R, OUT = ARGS; w = 202:1501; files(a) = ["$R/H115/$a/$j/K_$(isodd(j) ? "E68" : "big").jls" for j in 1:4]; ref = deserialize.(files("ref")); car = [z.carrier for z in ref[1].caps]; kinds = unique(car); mkpath(OUT)
function tau(x); n=length(x); y=x.-mean(x); v=sum(abs2,y)/n; v == 0 && return 1.0; t=1.0; for l in 1:n-1; t+=2*sum(y[i]*y[i+l] for i in 1:n-l)/n/v; l>=5t && break; end; max(t,1.0); end
block(x) = maximum(std(vec(mean(reshape(x[1:length(x)÷L*L], L, :); dims=1))) / sqrt(length(x) ÷ L) for L in (25, 50, 100))
sums(q, k) = vec(sum(q.kap[car.==k, w]; dims=1)) ./ 1e3; q90(q) = quantile([tau(log.(max.(q.kap[i, w], 1e-9))) for i in eachindex(car)], 0.9); all_v(q) = mean(abs2, q.vel[:, w]); full(q) = size(q.kap, 2) == 1501
heat(q, k) = (D = q.widths[end][2]; i = car .== k; u = D .* i ./ sqrt(sum(abs2, D[i])); x = abs2.(q.vel[:, w]' * u); (mean(x), block(x)))
"what the held part was wrong by at every step with rounds after the first 30, in widths: capacities x times (the residual of the rounds, and with a mixed year the change of its difference from the hourly one)"
function errors(q)
    g = q.gpu.share; J = findall(g.ran); J = J[J.>30]; W = haskey(q.law, :wall) ? q.law.wall : q.law.w; A = q.widths[end][2] .* q.set.r .* -expm1.(-q.kap[:, J .+ q.gpu.first_ .+ 1] ./ W) .* g.res[:, J]; B = zero(A)
    for (i, j) in enumerate(J); m = get(q.gpu.parts[j], :mixed, nothing); m === nothing || isempty(m.change) || m.other || (B[:, i] .= m.change); end; return A, B
end
"slope through zero of the changes of y on those of x"
slope(x, y) = sum(x .* y) / sum(abs2, x)
"at the steps with rounds after step 200: z / D, what is held for the mixed year (force in widths) and the residual of the rounds, capacities x times"
function held(q); g = q.gpu.share; J = [j for j in findall(g.ran) if j + q.gpu.first_ > 200]; W = haskey(q.law, :wall) ? q.law.wall : q.law.w; K = q.kap[:, J .+ q.gpu.first_ .+ 1]; D = q.widths[end][2]; z = (K .+ W .* log.(-expm1.(-K ./ W))) ./ D; A = D .* q.set.r .* -expm1.(-K ./ W) .* g.res[:, J]; B = reduce(hcat, [Float64.(q.gpu.parts[j].mixed.B) for j in J]); keep = [!q.gpu.parts[j].mixed.other for j in J[2:end]]; return diff(z; dims=2)[:, keep], diff(B; dims=2)[:, keep], A[:, 2:end][:, keep], count(!, keep), length(keep); end
along(E, k) = (i = findall(==(k), car); vec(sum(E[i, :]; dims=1)) ./ sqrt(length(i)))
all(full, ref) || error("reference not complete"); H0 = Dict(k => [heat(q, k) for q in ref] for k in kinds); runs = Dict{String,Any}()
for arm in ("N", "X")
    f = files(arm); all(isfile, f) || (println("arm $arm: not there"); continue); Q = deserialize.(f); all(full, Q) || (println("arm $arm: not complete"); continue); all(Q[i].set.seed == ref[i].set.seed && Q[i].start == ref[i].start for i in 1:4) || error("seeds or starts"); runs[arm] = Q; println("== arm $arm, seeds ", join((q.set.seed for q in Q), " ")); ok1 = ok2 = ok3 = true; E = errors.(Q); HE = arm == "X" ? held.(Q) : []
    for k in kinds
        sd = mean(std(sums(q, k)) for q in ref); d = [(mean(sums(a, k)) - mean(sums(b, k))) / sd for (a, b) in zip(Q, ref)]; e = std(d) / 2; far = e > 0.05; one = abs(mean(d)) <= 0.10 && abs(mean(d[3:4])) <= 0.10; ok1 &= one && !far
        H = [heat(q, k) for q in Q]; h, he = mean(first.(H)), sqrt(sum(abs2, last.(H))) / 4; h0 = mean(first.(H0[k])); dh = first.(H) .- first.(H0[k]); de = std(dh) / 2; two = mean(dh) <= 0.05 + 2de; ok2 &= two
        @printf("   %-8s 1. sum less the reference, spreads: %+.3f +- %.3f (%s; fresh two %+.3f) %s | 2. squared velocity along the sum %.2f +- %.2f, reference %.2f, difference %+.3f +- %.3f %s (X64's form: %s)\n", k, mean(d), e, join((@sprintf("%+.3f", x) for x in d), " "), mean(d[3:4]), far ? "NOT DECIDED" : one ? "holds" : "MISSED", h, he, h0, mean(dh), de, two ? "holds" : "MISSED", h <= 1.1 + 2he ? "holds" : "missed")
        a, b = (reduce(vcat, along(x[n], k) for x in E) for n in 1:2); c = a .+ b; @printf("            held part wrong by, along the sum, widths: mean %+.3f, scatter %.3f (rounds %.3f, mixed year %.3f)\n", mean(c), std(c), std(a), std(b))
        if arm == "X"
            Z = [Tuple(along(y, k) for y in x[1:3]) for x in HE]; h3 = [-mean(x[2] .* x[1]) / 2 for x in Z]; e3 = std(h3) / 2; three = mean(h3) <= 0.05 && e3 <= 0.025; ok3 &= three; ha = mean(-mean(x[3] .* x[1]) / 2 for x in Z); i = findall(==(k), car); each = [-slope(x[1], x[2]) for x in Z]; all_(n) = reduce(vcat, x[n] for x in Z); one_(n) = reduce(vcat, vec(x[n][i, :]) for x in HE)
            @printf("            3. (b) heat put into the sum by the held difference %+.4f +- %.4f by runs (%s; limit 0.05) %s; rounds' part %+.4f | report, delta %+.4f +- %.4f, rounds' part %+.4f; single capacities %+.4f, rounds %+.4f\n", mean(h3), e3, join((@sprintf("%+.4f", x) for x in h3), " "), e3 > 0.025 ? "NOT DECIDED" : three ? "holds" : "MISSED", ha, -slope(all_(1), all_(2)), std(each) / 2, -slope(all_(1), all_(3)), -slope(one_(1), one_(2)), -slope(one_(1), one_(3)))
        end
    end
    if arm == "X"; h3 = [-mean(x[2] .* x[1]) / 2 for x in HE]; ha = [-mean(x[3] .* x[1]) / 2 for x in HE]; ok3 &= mean(h3) <= 0.01; @printf("   3. (a) heat put into all capacities by the held difference %+.4f +- %.4f (limit 0.01) %s; rounds' part %+.4f; %d changes, %d more left out for other weeks%s\n", mean(h3), std(h3) / 2, mean(h3) <= 0.01 ? "holds" : "MISSED", mean(ha), sum(size(x[1], 2) for x in HE), sum(x[4] for x in HE), sum(x[4] for x in HE) > 0.05 * sum(x[5] for x in HE) ? ": MORE THAN 5 %, POINT 3 NOT JUDGED HERE" : ""); end
    t = mean(q90.(Q)) / mean(q90.(ref)); v = mean(all_v.(Q)) - mean(all_v.(ref)); every = [q.gpu.share.state.every for q in Q]; wide = [maximum(mean(vec(mean(abs2, (x[1].+x[2])[:, i-19:i]; dims=2)) .> 0.25) for i in 20:size(x[1], 2)) for x in E]; ok5 = all(==(20), every) && all(<=(0.01), wide)
    @printf("   point 1 %s | 2 sums %s, single capacities %+.4f (at most +0.01) %s | 3 %s | 4 time %.1f, %.2f of the reference (1.15) %s | 5 M at the end %s, capacities beyond 1/4: %s %s\n", ok1 ? "holds" : "MISSED", ok2 ? "hold" : "MISSED", v, v <= 0.01 ? "holds" : "MISSED", arm == "N" ? "by its side checks below" : ok3 ? "holds" : "MISSED", mean(q90.(Q)), t, t <= 1.15 ? "holds" : "MISSED", join(every, " "), join((@sprintf("%.2f %%", 100x) for x in wide), " "), ok5 ? "holds" : "MISSED")
    sec(on) = mean(p.wall for q in Q for p in q.gpu.parts[2:end] if p.ran == on); @printf("   seconds of a step without rounds %.2f, with rounds %.2f; ways that fell back %s\n", sec(false), sec(true), join((count(p -> p.fell !== nothing, q.gpu.parts) for q in Q), " "))
    for (j, q) in enumerate(Q); C = [c for c in q.checks if !c.ran]; isempty(C) || serialize("$OUT/$(arm)_$j.jls", merge(q, (; checks=C))); end
end
length(runs) == 2 && for k in kinds; sd = mean(std(sums(q, k)) for q in ref); d = [(mean(sums(a, k)) - mean(sums(b, k))) / sd for (a, b) in zip(runs["X"], runs["N"])]; @printf("   X less N, %-8s %+.3f +- %.3f spreads\n", k, mean(d), std(d) / 2); end
