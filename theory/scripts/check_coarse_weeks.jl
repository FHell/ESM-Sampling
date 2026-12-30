# X70 (c): which weeks must stay hourly, chosen beforehand, and how coarse may the rest be? Reads the forces by days of check_coarse.jl (option SAVE, 365 blocks).
#   julia theory/scripts/check_coarse_weeks.jl SAVE.jls [COUNTS=0,1,2,3,5,8]
# beforehand: at the first step of a pair, the weeks with the largest part of (hourly - coarse), root mean square over the capacities. "alone": hourly - mixed at a step, without any correction, weeks chosen at the step before.
using Serialization, Statistics, LinearAlgebra, Printf
q = deserialize(ARGS[1]); COUNTS = length(ARGS) > 1 ? parse.(Int, split(ARGS[2], ",")) : [0, 1, 2, 3, 5, 8]; car = [z.carrier for z in q.caps]; kinds = unique(car); n = length(car); S = q.STEPS; week(b) = min((b - 1) ÷ 7 + 1, 52)
weeks(G) = (W = zeros(n, 52); for b in axes(G, 2); W[:, week(b)] .+= @view G[:, b]; end; W); F1 = weeks.(q.G1); rms(e) = sqrt(mean(abs2, e)); kind(e) = [sum(e[car.==k]) / sqrt(count(==(k), car)) for k in kinds]
worst(e) = (z = kind(e); i = argmax(abs.(z)); (z[i], kinds[i])); top(X, m) = sortperm(vec(sum(abs2, X; dims=1)); rev=true)[1:m]; rest(X, w) = vec(sum(X[:, setdiff(1:52, w)]; dims=2)); pairs_ = [(i, j) for i in eachindex(S), j in eachindex(S) if S[j] - S[i] == 20]
println("steps $(join(S, ", ")); capacities $n; pairs 20 apart: ", join(["$(S[i]) to $(S[j])" for (i, j) in pairs_], ", "))
for (i, j) in pairs_; e = vec(sum(F1[j] .- F1[i]; dims=2)); @printf("hourly force %d to %d: changes by %.2f, along the stiff direction %.2f\n", S[i], S[j], rms(e), dot(q.g1, e)); end
for f in sort(collect(keys(q.Gc))); X = [F1[i] .- weeks(q.Gc[f][i]) for i in eachindex(S)]; println("--- $f h elsewhere; weeks at each step: ", join([join(top(x, 5), " ") for x in X], " | "))
    for m in COUNTS; o = [(w = top(X[i], m); e = rest(X[j] .- X[i], w); (rms(e), worst(e)..., dot(q.g1, e))) for (i, j) in pairs_]; a = [(w = top(X[i-1], m); e = rest(X[i], w); (rms(e), worst(e)..., dot(q.g1, e))) for i in 2:length(S)]
        len = (m * 168 + (8760 - m * 168) / f) / 8760; ok = all(z -> z[1] <= 0.1 && abs(z[2]) <= 0.25, o)
        @printf("  %d weeks hourly (%.2f of the steps): 20 steps later, rms / worst kind: %s -> %s | alone: %s\n", m, len, join([@sprintf("%.3f / %.2f %s", z[1], z[2], z[3]) for z in o], ", "), ok ? "PASSES" : "fails", join([@sprintf("%.3f / %.2f %s", z[1], z[2], z[3]) for z in a], ", ")); end; end
haskey(q, :A) || exit(); A = q.A; Vd = dropdims(var(A; dims=3); dims=3); B = cat([weeks(A[:, :, i]) for i in axes(A, 3)]...; dims=3); Vw = dropdims(var(B; dims=3); dims=3); w(v) = sum(sqrt, v)^2 / (length(v) * sum(v)); T = dropdims(sum(A; dims=2); dims=2)
vw = vec(mean(Vw; dims=1)); @printf("rounds: variance of the whole force %.4f, weeks added %.4f, days added %.4f; w by weeks %.2f, by days %.2f; largest weeks %s with %s\n", mean(var(T; dims=2)), sum(vw), sum(mean(Vd; dims=1)), w(vw), w(vec(mean(Vd; dims=1))), join(top(sqrt.(Vw), 5), " "), join(round.(sort(vw; rev=true)[1:5] ./ sum(vw); digits=2), " "))
for k in kinds; v = vec(mean(Vw[car.==k, :]; dims=1)); @printf("  %-8s variance %.4f, w %.2f, largest week %.2f\n", k, sum(v), w(v), maximum(v) / sum(v)); end
