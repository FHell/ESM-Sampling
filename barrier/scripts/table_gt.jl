# Campaign H33 (E52): tau in passes against grid and time, by the estimators and rules of campaigns/H33/campaign.toml.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/table_gt.jl [BURN=1000] DIR|FILE...      (default: /p/tmp/hellmann/esm/runs/H33)
# Per run: the slowest of the common set (the same number of observables at every size), by lag differences and by batch means, the slowest of
# all recorded functions, whether the run has arrived. Then per size the mean over the grid seeds, and the ratios R of the rules.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics
const BR = Barrier
function common(names, nobs)
    lv = findall(startswith("mean level "), names); ns = length(lv); own = ns == 0 ? Int[] : lv[unique(round.(Int, range(1, ns; length=min(ns, 4))))]
    return vcat([i for i in 1:nobs if !startswith(names[i], "mean level ")], own)
end
function batch(xs; B=12)                                  # as batch_tau.jl
    L = minimum(length, xs) ÷ B; m = mean(mean.(xs)); s2 = mean(mean(abs2, y .- m) for y in xs)
    return L * mean(mean(abs2, [mean(y[(b-1)*L+1:b*L]) for b in 1:B] .- m) for y in xs) / s2
end
function one(f, burn)
    r = deserialize(f); X = [Float64.(x) for x in r.X]; J = BR.judge(r.names, X; burn); C = common(r.names, r.nobs); m = match(r"N(\d+)(?:_T(\d+))?(season|short)?", r.system)
    top(I) = I[argmax([J[i].τ for i in I])]; c = top(C); a = top(eachindex(J)); late = [[x[i, burn+1:end] for x in X] for i in C]; bt = batch.(late)
    bad = [J[i].name for i in C if abs(J[i].gap) > 3 || abs(J[i].fifth) > 3]
    return (; N=parse(Int, m[1]), T=m[2] === nothing ? 1 : parse(Int, m[2]), kind=something(m[3], "-"), arm=(q = replace(r.weights, "zero" => ""); q == "" ? "P" : q), k=r.kappa, seed=r.seed, n=size(X[1], 2),
            tau=J[c].τ, se=J[c].se, flag=J[c].flag, who=J[c].name, bt=maximum(bt), btwho=r.names[C[argmax(bt)]], all=J[a].τ, allwho=J[a].name, cost=J[1].τ, bad, arr=maximum(maximum(J[i].arrive) for i in C), ms=1e3mean(r.pass_s),
            level=maximum([J[i].τ for i in C if occursin("level", J[i].name) || occursin("store", J[i].name)]; init=NaN), grid=maximum(J[i].τ for i in C if occursin("gas-dump", J[i].name)), mean=J[1].mean, lost=r.lost, kept=r.kept)
end
let a = copy(ARGS); burn = !isempty(a) && tryparse(Int, a[1]) !== nothing ? parse(Int, popfirst!(a)) : 1000; isempty(a) && push!(a, "/p/tmp/hellmann/esm/runs/H33")
    fs = reduce(vcat, [isdir(d) ? [joinpath(p, f) for (p, _, q) in walkdir(d) for f in q if startswith(f, "B") && endswith(f, ".jls")] : [d] for d in a]); R = Vector{Any}(undef, length(fs))
    Threads.@threads :dynamic for i in eachindex(fs); R[i] = one(fs[i], burn); end
    sort!(R; by=r -> (r.arm, string(r.k), r.T == 1, r.kind, r.N * r.T, r.N, r.seed))
    println(length(R), " runs, burn-in $burn. tau in passes: lag estimate (flag), batch means; slowest of all; cost; slowest store observable; slower grid half")
    for r in R
        @printf("%-2s k%-3s %-6s N %4d T %4d seed %d | %5.1f±%4.1f%-1s %-26s batch %5.1f %-24s | all %5.1f %-22s | cost %4.1f level %5.1f grid %5.1f | arrival %3d | %6.1f ms, %d rounds%s\n", r.arm, r.k, r.kind, r.N, r.T, r.seed, r.tau, r.se, r.flag, r.who, r.bt, r.btwho, r.all, r.allwho,
                r.cost, r.level, r.grid, r.arr, r.ms, r.n, isempty(r.bad) ? "" : "  NOT ARRIVED: " * join(r.bad, ", "))
    end
    println("\nmean over the grid seeds (error: the larger of the seeds' standard error and the runs' errors over the root of their number)")
    M = Dict(); keys_ = unique((r.arm, r.k, r.kind, r.N, r.T) for r in R)
    for k in keys_
        S = [r for r in R if (r.arm, r.k, r.kind, r.N, r.T) == k && isempty(r.bad)]; nb = count(r -> (r.arm, r.k, r.kind, r.N, r.T) == k, R) - length(S); isempty(S) && (println(k, ": no run has arrived"); continue)
        n = length(S); f(g) = mean(g.(S)); e = max(n > 1 ? std([r.tau for r in S]) / sqrt(n) : 0.0, mean(r.se for r in S) / sqrt(n)); eb = n > 1 ? std([r.bt for r in S]) / sqrt(n) : NaN
        M[k] = (f(r -> r.tau), e, f(r -> r.bt), eb, f(r -> r.all))
        @printf("%-2s k%-3s %-6s N %4d T %4d | %d seeds%s | %5.1f ± %4.1f (%s) | batch %5.1f ± %4.1f | all %5.1f | cost %4.1f, level %5.1f, grid %5.1f\n", k..., n, nb > 0 ? " ($nb not arrived)" : "", M[k][1], e, join((@sprintf("%.0f", r.tau) for r in S), " "), M[k][3], eb, f(r -> r.all), f(r -> r.cost), f(r -> r.level), f(r -> r.grid))
    end
    ratio(a, b, name, lo, hi) = haskey(M, a) && haskey(M, b) && ((x, y) = (M[a], M[b]); q = y[1] / x[1]; e = q * hypot(y[2] / y[1], x[2] / x[1]); @printf("%-40s R %.2f ± %.2f (batch %.2f, all %.2f): %s\n", name, q, e, y[3] / x[3], y[5] / x[5], e > q / 4 ? "undecided (error)" : q <= lo ? "compatible with logarithmic growth" : q >= hi ? "FAILS" : "undecided"))
    println("\nratios")
    for k in (2.0, 4.0), s in ("season", "short"), arm in ("P", "PG"); t = (n, h) -> (arm, k, s, n, h)
        ratio(t(16, 64), t(16, 1024), "$arm k $k $s, T 64 -> 1024, N 16", 2.2, 4); ratio(t(16, 64), t(256, 64), "$arm k $k $s, N 16 -> 256, T 64", 2.2, 4)
        ratio(t(16, 64), t(64, 256), "$arm k $k $s, 16x64 -> 64x256", 2.2, 4)
    end
    for k in (1.0, 2.0, 4.0, 8.0); ratio(("P", k, "-", 16, 1), ("P", k, "-", 1024, 1), "one step, k $k, N 16 -> 1024", 2.5, 8); end
end
