# Campaigns H35 and H36 (form without burning), real systems: arrival, tau and means per size, k and reach, and the ratios of the rules in campaigns/H35/campaign.toml.
# One directory holds one form.
#   nice -n 19 julia --project=. -t 1 barrier/scripts/table_r.jl [BURN=300] [DIR] [burn|net]        (default: /p/tmp/hellmann/esm/runs/H35; the third for a directory with both forms, H40)
# Runs with round=gauss (E61) stand under "alpha" instead of a reach; T after alpha: from tilted starts; D: after a damped warm-up,
# whose rounds are not in the numbers but are given beside them. Z<z>: level limits implied by z standard deviations have no variable (E63); their share with one stands beside. C<w>: solved by conjugate gradients (E64). P0: without the random pairs in time.
# Runs solved by conjugate gradients have a k of their own per size: their ratios are taken over all pairs of k. "scaled": the slowest of the 20 directions scaled by the spread (stage_c.jl spread=), if recorded.
# DECIDING SET: the same five observables at every size; SECOND SET: the 20 random directions. tau: lag differences pooled over the two starts of a
# seed; mean over the seeds, error the larger of the seeds' standard error and the runs' errors over the root of their number.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics
const BR = Barrier
const FIVE = ("op", "gas_TWh", "dump_TWh", "Khyd", "Kphs")
const H32 = "/p/tmp/hellmann/esm/runs/H32"                  # line => what it is; second half of the run
const REF = Dict("n40_t24" => [20 => "FG+O"], "n76_t24" => [22 => "FG+O", 26 => "FC+O, far"], "n256_t24" => [15 => "LMG+O (exchanges only)", 27 => "FC+O, far"], "n40_t3" => [28 => "FC+O, far"])
function reference(size, line)
    d = filter(x -> occursin(size, x) && endswith(x, "_$line"), readdir(H32)); isempty(d) && return nothing
    rows = [split(l, ",") for l in eachline(joinpath(H32, only(d), "history.csv"))]; h = String.(rows[1]); M = reduce(vcat, [permutedims(parse.(Float64, r)) for r in rows[2:end]]); M = M[M[:, 1].>maximum(M[:, 1])/2, :]
    v(nm) = (x = M[:, findfirst(==(nm), h)]; nm == "op" ? x .- M[:, findfirst(==("c_line"), h)] .- M[:, findfirst(==("c_link"), h)] .- M[:, findfirst(==("c_wall"), h)] : x)
    return Dict(nm => (m = [mean(v(nm)[M[:, 2].==c]) for c in 1:4]; (mean(m), std(m) / 2)) for nm in FIVE)
end
function pair(files, burn)
    rs = [deserialize(f) for f in files]; nm = rs[1].names; J = BR.judge(nm, [Float64.(r.X[:, 2:end]) for r in rs]; burn); n = sum(r.passes - burn for r in rs)
    five = [J[findfirst(==(q), nm)] for q in FIVE]; rnd = [j for (j, q) in zip(J, nm) if startswith(q, "random")]; sc = [j for (j, q) in zip(J, nm) if startswith(q, "scaled")]; one = [j for (j, q) in zip(J, nm) if startswith(q, "K ") || startswith(q, "L ")]
    top(v) = v[argmax([j.τ for j in v])]; bad = [j.name for j in five if abs(j.gap) > 3 || abs(j.fifth) > 3]
    return (; five, top=top(five), rnd=top(rnd), scaled=isempty(sc) ? nothing : top(sc), one=top(one), arrive=maximum(maximum(j.arrive) for j in five), bad, n, passes=[r.passes for r in rs], s=mean(mean(r.tpass) for r in rs), terms=mean(r.terms / r.passes for r in rs), threads=rs[1].threads, lost=sum(r.lost for r in rs), kept=sum(r.kept for r in rs), acc=get(rs[1], :gauss, nothing) === nothing ? NaN : mean(mean(first, r.gauss.tests[burn+1:end]) for r in rs), warm=get(something(get(rs[1], :gauss, nothing), (;)), :damped, false) ? "; rounds of the damped warm-up before round 1: " * join((length(r.gauss.warmlog) for r in rs), ", ") : "", share=isempty(get(something(get(rs[1], :gauss, nothing), (;)), :sharekind, String[])) ? "" : "      level limits with a variable: " * join((@sprintf("%s %.3f", c, mean(mean(r.gauss.share[j, burn+1:end]) for r in rs)) for (j, c) in enumerate(rs[1].gauss.sharekind)), ", "), run=get(rs[1], :gauss, nothing) === nothing ? 0 : maximum(BR.longest_refusal(r.gauss.tests) for r in rs))
end
let a = copy(ARGS); burn = !isempty(a) && tryparse(Int, a[1]) !== nothing ? parse(Int, popfirst!(a)) : 300; dir = isempty(a) ? "/p/tmp/hellmann/esm/runs/H35" : a[1]; form = length(a) > 1 ? a[2] : ""; G = Dict{Any,Dict{Int,Dict{String,String}}}()
    for (p, _, q) in walkdir(dir), f in q
        m = match(r"^C_([AB])_k([\d.]+)_np1_s(\d+)(net)?(?:L(\d+|r[\d.]+)|G([\d.]+T?D?(?:W[\d.]+n?(?:[tsa][pm])?)?(?:Z[\d.]+)?(?:C\d+)?(?:K\d+H?)?(?:Q\d+)?R?S?(?:P0)?))_(n\d+_t\d+)\.jls$", f); m === nothing && continue
        isempty(form) || (m[4] === nothing ? "burn" : "net") == form || continue; way = m[6] !== nothing ? "alpha $(m[6])" : m[5][1] == 'r' ? String(m[5]) : parse(Int, m[5])
        get!(get!(get!(G, (m[7], parse(Float64, m[2]), way), Dict()), parse(Int, m[3]), Dict()), String(m[1]), joinpath(p, f))
    end
    order = ["n40_t24", "n76_t24", "n256_t24", "n40_t3"]; S = Dict(); mm(x, e) = (v = mean(x); (v, max(length(x) > 1 ? std(x) / sqrt(length(x)) : 0.0, sqrt(sum(abs2, e)) / length(e))))
    for key in sort!(collect(keys(G)); by=k -> (k[2], k[3] isa Int ? -k[3] : 1, string(k[3]), findfirst(==(k[1]), order)))
        P = [(s, pair([d["A"], d["B"]], burn)) for (s, d) in sort!(collect(G[key]); by=first) if length(d) == 2 && all(f -> deserialize(f).passes > 2burn, values(d))]; isempty(P) && continue
        println("== $(key[1]), k $(key[2]), $(startswith(string(key[3]), "alpha") ? "" : "reach ")$(key[3])")
        for (s, r) in P
            @printf("  seed %d: rounds %s, %.2f s on %d threads, limits x evaluations per round %.4g M (chains and steps); arrival %d%s; slowest of five %.1f±%.1f%s (%s); random %.1f±%.1f%s; single store %.1f±%.1f (%s); pivots lost %d, distances kept %d\n", s, r.passes, r.s, r.threads, r.terms / 1e6, r.arrive,
                    isempty(r.bad) ? "" : " NOT ARRIVED: " * join(r.bad, ", "), r.top.τ, r.top.se, r.top.flag, r.top.name, r.rnd.τ, r.rnd.se, r.rnd.flag, r.one.τ, r.one.se, r.one.name, r.lost, r.kept)
            isnan(r.acc) || @printf("      Gaussian draws accepted %.3f, longest run of refusals %d%s\n", r.acc, r.run, r.warm); isempty(r.share) || println(r.share); r.scaled === nothing || @printf("      scaled directions: slowest %.1f±%.1f%s\n", r.scaled.τ, r.scaled.se, r.scaled.flag)
        end
        ok = [r for (_, r) in P if isempty(r.bad)]; isempty(ok) || (S[key] = (five=mm([r.top.τ for r in ok], [r.top.se for r in ok]), rnd=mm([r.rnd.τ for r in ok], [r.rnd.se for r in ok])))
        refs = [(t, reference(key[1], l)) for (l, t) in REF[key[1]]]
        for (i, q) in enumerate(FIVE)
            js = [r.five[i] for (_, r) in P]; se = [j.sd * sqrt(max(j.τ, 1) / r.n) for (j, (_, r)) in zip(js, P)]
            @printf("    %-9s tau %-22s mean %.6g ± %.2g   %s\n", q, join((@sprintf("%.1f±%.1f%s", j.τ, j.se, j.flag) for j in js), ", "), mean(j.mean for j in js), sqrt(sum(abs2, se)) / length(se), join((@sprintf("H32 %s: %.6g ± %.2g", t, R[q]...) for (t, R) in refs if R !== nothing), "; "))
        end
    end
    println("\nratios (verdict needs an error below R/4)")
    ks(x, w) = [k[2] for k in keys(S) if k[1] == x && k[3] == w]; cases = Any[(k, k, h) for k in (4.0, 8.0) for h in (99, 4, "r1", "r0.5")]
    for w in unique(k[3] for k in keys(S) if k[3] isa String && occursin("C", k[3])), k1 in ks("n40_t24", w), k2 in union(ks("n76_t24", w), ks("n256_t24", w), ks("n40_t3", w)); push!(cases, (k1, k2, w)); end
    for (x, y, lo, hi, what) in (("n40_t24", "n256_t24", 1.7, 2.5, "N 40 -> 256"), ("n40_t24", "n76_t24", NaN, NaN, "N 40 -> 76"), ("n40_t24", "n40_t3", 1.8, 2.8, "T 365 -> 2920")), (k, k2, h) in cases, set in (:five, :rnd)
        haskey(S, (x, k, h)) && haskey(S, (y, k2, h)) || continue
        (a1, e1), (a2, e2) = getfield(S[(x, k, h)], set), getfield(S[(y, k2, h)], set); R = a2 / a1; e = R * hypot(e1 / a1, e2 / a2)
        @printf("%-14s k %s reach %-2s %-8s %5.1f -> %5.1f  R %.2f ± %.2f  %s\n", what, k == k2 ? "$(round(Int, k))" : "$k, $k2", h, set == :five ? "deciding" : "random", a1, a2, R, e, isnan(lo) ? "" : e >= R / 4 ? "undecided (error)" : R <= lo ? "compatible with logarithmic growth" : R >= hi ? "FAILS" : "undecided")
    end
end
