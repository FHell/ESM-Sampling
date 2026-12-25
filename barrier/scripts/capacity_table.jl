# E74 (X17): what the records of capacity_steps.jl say.   nice -n 19 julia --project=. barrier/scripts/capacity_table.jl RECORD.jls [RECORD.jls ...] [from=STEP] [to=STEP] [csv=FILE]
# from, to: first and last step counted (default: from the step after the widths are fixed, at least 101, to the end). tau = 1 + 2 sum of the autocorrelations up to the first window of 5 tau (integrated time, in steps; an independent value every tau steps); in rounds:
# times the mean rounds of a step, the steps of the drag included. Median and 90 % quantile over the capacities. If a time is not well below a tenth of the steps, it is a lower bound only: such capacities are counted.
# In y = log kappa (or the coordinate of the record, coordinate=mixed), bounds a = log max(lo, 0.1 MW) and b = log hi: identity (theory/27 par. 27.4): E[(a + b - 2 y) + (y - a) (b - y) force] = 0, given as - mean of the second term / mean of the first: 1 if right. Units that came within 0.3 (in y; of its width with coordinate=mixed) of a bound and the others apart; of these only where the first term
# is above 2 (widths) on average, else the ratio is noise. It tests that states and forces belong together, NOT the forces:
# a price that is wrong in the same way in every step passes. Two records or more: every pair, the difference of the means in errors, per capacity and for the sums of a kind.
using Serialization, Statistics, Printf, LinearAlgebra
function tau(x)
    n = length(x); y = x .- mean(x); v = sum(abs2, y) / n; v > 0 || return 1.0; t = 1.0
    for l in 1:n-1; t += 2 * sum(y[i] * y[i+l] for i in 1:n-l) / n / v; l >= 5t && break; end; return max(t, 1.0)
end
stat(x) = (t = tau(x); (; m=mean(x), sd=std(x), t, e=std(x) * sqrt(t / length(x))))
function table(path, from, to)
    s = deserialize(path); n = min(size(s.kap, 2) - 1, something(to, typemax(Int))); f = something(from, max(s.set.learn, 100) + 1); f < n - 3 || (f = 1; println("(too few steps after the learning: all counted)")); w = f+1:n+1; car = [q.carrier for q in s.caps]; kinds = unique(car)
    per = mean(s.drag[1, w]) + size(s.its, 1); sec = vec(sum(s.seconds[:, w]; dims=1)); K = [stat(s.kap[i, w]) for i in eachindex(car)]; t = [q.t for q in K]
    @printf("\n%s: %s, eps %g, r %g, %s + %d rounds, %d steps, counted from %d; %d threads\n", basename(path), s.start, s.set.eps, s.set.r, "$(s.set.along ? "moved, " : "")$(s.set.calm)", s.set.relax, n, f, s.threads)
    @printf("per step: drag %.1f (90 %% %.0f, largest %d; halved %d), rounds in all %.1f; seconds: drag %.1f, rounds %.1f; accepted %.3f, solves of the drag %.0f iterations, of a round %.1f; log of the residual's factor, 99 %% %.2g\n", mean(s.drag[1, w]), quantile(s.drag[1, w], 0.9), maximum(s.drag[1, w]), sum(s.drag[3, w]), per,
        mean(s.seconds[1, w]), mean(s.seconds[2, w]), mean(s.ok[:, w]), mean(s.drag[2, w]), mean(s.its[:, w]), quantile(s.fix[w], 0.99))
    q(v) = @sprintf("%7.1f %7.1f", median(v), quantile(v, 0.9)); v2 = vec(mean(abs2, s.vel[:, w]; dims=2)); law = get(s, :law, (; w=Float64[])); mixed = !isempty(law.w); place(c) = mixed ? c .+ law.w .* log.(-expm1.(-c ./ law.w)) : log.(c); unit = mixed ? s.widths[end][2] : ones(length(car)); lo, hi = place([max(c.lo, 0.1) for c in s.caps]), place([c.hi for c in s.caps]); y = place(s.kap[:, w]); ref = s.beta .* [c.cost for c in s.caps]
    a = lo .+ hi .- 2 .* y; b = a .+ (y .- lo) .* (hi .- y) .* s.force[:, w]; sa = vec(mean(a; dims=2)); id = 1 .- vec(mean(b; dims=2)) ./ sa; wall = vec(minimum(min.(y .- lo, hi .- y); dims=2)) .< 0.3 .* unit
    idm(j) = isempty(j) ? "-" : @sprintf("%.2f +- %.2f (%.2f, %d)", mean(id[j]), length(j) > 1 ? std(id[j]) / sqrt(length(j)) : NaN, median(id[j]), length(j))
    println("              tau, steps      tau, rounds     s per value  | v^2 mean, largest | identity: units at a bound, others (median, number) | clipped off, share of the kind's capital cost | noise of a round's price sum, median")
    for c in [kinds; "all"]; i = c == "all" ? eachindex(car) : findall(==(c), car)
        @printf("  %-8s %s %s %s | %.3f %.2f | %s, %s | %+.4f | %.3f\n", c, q(t[i]), q(per .* t[i]), q(mean(sec) .* t[i]), mean(v2[i]), maximum(v2[i]), idm(filter(j -> wall[j], i)), idm(filter(j -> !wall[j] && abs(sa[j]) > 2unit[j], i)), sum(s.kap[i, w] .* s.cut[i, w]) / sum(s.kap[i, w] .* ref[i]), median(vec(mean(s.noise[i, w]; dims=2)) ./ ref[i])); end
    println("  tau above a tenth of the steps: $(count(>(length(w) / 10), t)) of $(length(t)); squared velocity above 1.2: ", join(("$(car[i]) $(s.caps[i].node) ($(round(v2[i]; digits=2)))" for i in sortperm(-v2) if v2[i] > 1.2), ", "))
    big = findall(>(6), abs.(s.vel)); println("  velocities above 6, over all steps (any is an alarm): ", isempty(big) ? "none, largest $(round(maximum(abs, s.vel); digits=1))" : join(("$(car[j[1]]) $(s.caps[j[1]].node) step $(j[2] - 1) ($(round(s.vel[j]; digits=1)), $(round(s.kap[j]; sigdigits=2)) MW)" for j in big[1:min(20, end)]), ", ") * (length(big) > 20 ? " and $(length(big) - 20) more" : ""))
    near = s.set.r .* s.kap .* ref .< 0.3; m2(A, B) = (z = s.vel[:, A][B]; isempty(z) ? NaN : mean(abs2, z)); println("  squared velocity in steps, all; r beta K kappa below 0.3; above (theory/27: a start far out drifts, 1 only after it):")
    for A in [[l:min(l + 9, n) for l in 1:10:n]; [l:h for (l, h) in ((101, max(s.set.learn, 100)), (max(s.set.learn, 100) + 1, n)) if l <= h <= n]]; j = A .+ 1; @printf("    %4d-%-4d %.2f  %.2f (%.0f capacities)  %.2f\n", first(A), last(A), m2(j, trues(length(car), length(j))), m2(j, near[:, j]), count(near[:, j]) / length(j), m2(j, .!near[:, j])); end
    sums = [(c => vec(sum(s.kap[car.==c, w]; dims=1)) ./ 1e3 for c in kinds)...; "capital" => s.capital[w] ./ 1e9; "cost" => s.cost[w] ./ 1e9]; S = [k => stat(x) for (k, x) in sums]
    for (k, z) in S; @printf("  %-8s %10.4g +- %.2g, spread %.3g, tau %.0f steps, %.0f rounds (%s)\n", k, z.m, z.e, z.sd, z.t, per * z.t, k in ("capital", "cost") ? "billion EUR/a" : "GW"); end
    drag = float.(s.drag[1, w]); small(j) = cor(drag, log.(s.small[j, w])); far = [maximum(abs.(s.kap[:, i] ./ s.kap[:, i-1] .- 1)) for i in w]
    @printf("  steps of the drag: correlation with the log of the smallest capacity in MW %+.2f (median %.3g MW), of the smallest share of the upper bound %+.2f, of the largest relative change of a capacity %+.2f\n", small(1), median(s.small[1, w]), small(3), cor(drag, log.(far)))
    isempty(s.checks) ? println("  no side checks: nothing is known about an error of the prices that is the same in every step") : side(s, w, car, kinds, ref)
    return (; path, s.caps, K, S, v2, id, t, per)
end
"""
The side checks: b per kind (mean over its capacities, weighted with their capital, then over the checks; error from the spread over the checks); for capacities with r beta K kappa < 1, which carry no weight there, the
error of the force on log kappa itself, r kappa (s used - s of the check), fine up to 0.05. The error taken as constant, U has the term - f.kappa too much, f_i = r x (b of the kind) x beta x capital cost,
so to first order every mean is off by Cov(kappa_i, f.kappa) (theory/27 §27.8), here in spreads.
"""
function side(s, w, car, kinds, ref)
    q = s.checks; n = length(q); M = [ref .* s.kap[:, c.step+1] for c in q]; share(m, k) = (i = car .== k; m[i] ./ sum(m[i])); B = [dot(share(m, k), c.b[car.==k]) for k in kinds, (c, m) in zip(q, M)]; b = vec(mean(B; dims=2)); e = n > 1 ? vec(std(B; dims=2)) ./ sqrt(n) : fill(NaN, length(b)); own = [norm(share(m, k) .* c.se[car.==k]) for k in kinds, (c, m) in zip(q, M)]
    @printf("  side checks: %d, steps %d to %d, %.1f s each; prices too high by, share of the capital cost: %s\n", n, q[1].step, q[end].step, mean(c.seconds for c in q), join((@sprintf("%s %+.4f +- %.4f", k, b[i], e[i]) for (i, k) in enumerate(kinds)), ", "))
    println("     (error of one check from its own rounds alone: ", join((@sprintf("%s %.4f", k, sqrt(mean(abs2, own[i, :]))) for (i, k) in enumerate(kinds)), ", "), ")")
    low = [(k, s.set.r .* m[i] .* c.b[i]) for (c, m) in zip(q, M) for k in kinds for i in (findall((car .== k) .& (s.set.r .* m .< 1)),) if !isempty(i)]
    println("     small capacities (r beta K kappa < 1), error of the force on log kappa: ", isempty(low) ? "none" : join((@sprintf("%s %+.3f (largest of a mean over the checks' capacities %.3f)", k, mean(reduce(vcat, [v for (j, v) in low if j == k])), maximum(abs(mean(v)) for (j, v) in low if j == k)) for k in kinds if any(z -> z[1] == k, low)), ", "))
    f = [s.set.r * b[findfirst(==(car[i]), kinds)] * ref[i] for i in eachindex(car)]; y = s.kap[:, w]' * f; sh = [(sd = std(s.kap[i, w]); sd > 0 ? cov(s.kap[i, w], y) / sd : 0.0) for i in eachindex(car)]; o = sortperm(-abs.(sh))[1:min(5, end)]
    @printf("  spread of f.kappa %.3f; shifts of the means, in spreads, largest: %s\n", std(y), join((@sprintf("%s %d %+.2f", car[i], s.caps[i].node, sh[i]) for i in o), ", "))
    println("  verdict: ", all(abs.(b) .<= 0.02) && std(y) <= 0.5 ? "prices right" : "PRICES NOT RIGHT", " (needs |b| <= 0.02 for every kind: ", all(abs.(b) .<= 0.02) ? "yes" : "no: " * join(kinds[abs.(b).>0.02], ", "), "; spread of f.kappa <= 0.5: ", std(y) <= 0.5 ? "yes" : "no", ")")
end
function main(args)
    o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); R = [table(p, (haskey(o, k) ? parse(Int, o[k]) : nothing for k in ("from", "to"))...) for p in args if !occursin("=", p)]
    for i in eachindex(R), j in i+1:length(R)
        d(a, b) = (a.m - b.m) / hypot(a.e, b.e); z = abs.(d.(R[i].K, R[j].K)); println("\n$(basename(R[i].path)) against $(basename(R[j].path)): capacities more than 3 errors apart $(count(>(3), z)) of $(length(z)), rms $(round(sqrt(mean(abs2, z)); digits=2)), largest ", join(("$(R[i].caps[k].carrier) $(R[i].caps[k].node) ($(round(z[k]; digits=1)))" for k in sortperm(-z)[1:min(5, end)]), ", "))
        println("   root mean square difference of the means of a capacity, GW: ", join((@sprintf("%s %.2f", c, sqrt(mean(abs2, [R[i].K[k].m - R[j].K[k].m for k in eachindex(z) if R[i].caps[k].carrier == c])) / 1e3) for c in unique(q.carrier for q in R[i].caps)), ", "))
        println("   sums, in errors: ", join(("$k $(round(d(a, b); digits=1))" for ((k, a), (_, b)) in zip(R[i].S, R[j].S)), ", "))
    end
    haskey(o, "csv") && open(o["csv"], "w") do io; println(io, "record,carrier,node,lo,hi,mean_MW,error_MW,spread_MW,tau_steps,tau_rounds,squared_velocity,identity"); for q in R, (c, k, v, i) in zip(q.caps, q.K, q.v2, q.id); println(io, join((basename(q.path), c.carrier, c.node, c.lo, c.hi, k.m, k.e, k.sd, k.t, q.per * k.t, v, i), ",")); end; end
end
main(ARGS)
