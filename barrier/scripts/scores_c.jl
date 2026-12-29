# E54 (docs/barrier_test.md, "The capacity scores"): scores of the single capacities and their contrasts in space, on the states that the runs keep.
#   nice -n 19 julia --project=. -t 2 barrier/scripts/scores_c.jl [DIR] [size ...] [reach=99,4] [data=DIR] [every=10] [thin=1] [window=0] [tau=lag] [list=0] [without=CARRIER] [out=FILE]      (default DIR: /p/tmp/hellmann/esm/runs/H36; data: the problems, default H35's)
#   nice -n 19 julia --project=. -t 2 barrier/scripts/scores_c.jl check [DIR]    (line densities against quadrature; counts near limits, n40_t24, reach 99)
# every: rounds between kept states (keep= of stage_c.jl), the smallest tau that can be seen; thin=N: only every Nth of them.
# window=0: correlations summed up to lag 50 rounds, the measure of E54 to E66 (cuts off slow scores: too small, the more so the slower). window=5: up to the first lag of at least 5 tau, per score.
# without: one more line, all scores but those of the stores of this carrier (X39: units that one of two compared runs hardly has); the verdict stays with all.
# out: of the last pair of starts, per score: group, name, tau, tau without each fifth of the run, distance of the starts in errors, mean; for comparing two pairs score by score (campaigns/H93/rule.jl).
# tau=lag: correlations 1 - (mean square lag difference) / (2 variance): a spike in the first or last states enters the difference once instead of twice and keeps them near 1/2 at every lag. tau=ends: products about the pooled mean,
# over the mean square of the two stretches that enter; a difference between the starts still counts, an end spike does not.
# Per kept state and unit: gas score and node price from the unit's own line, store scores from the lines of the levels (form without burning
# only). All in units of CAPEX per MW. A rating limit (charge or release of one step) ends two level lines, which estimate the same density:
# the rating part is the mean of the two. The inflow is held. Per-state values are cached in results/barrier/e54/; a second call reads new states only.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, LinearAlgebra
const BR = Barrier
BLAS.set_num_threads(1)
const DATA = Ref("/p/projects/coen/esm/campaigns/H35/data")
const CACHE = normpath(joinpath(@__DIR__, "..", "..", "results", "barrier", "e54"))
const CAPEX = 43900.0                  # annual capital cost of a gas unit, EUR/MW
const ZERO = 1e-9                      # a score below this in every state counts as zero

# ---- lines: density exp(G) on X[1..m], G linear between the points ----
struct Buf; X::Vector{Float64}; G::Vector{Float64}; end
Buf() = Buf(zeros(8), zeros(8))
"lo, the candidates strictly between lo and hi in order, hi; returns the number of points"
function points!(X, lo, hi, cand)
    X[1] = lo; m = 1
    for c in cand
        lo < c < hi || continue
        j = m; while X[j] > c; X[j+1] = X[j]; j -= 1; end
        X[j+1] = c; m += 1
    end
    X[m+1] = hi; return m + 1
end
logadd(a, b) = (h = max(a, b); h == -Inf ? h : h + log1p(exp(min(a, b) - h)))
logpiece(L, a, b) = (d = abs(b - a); log(L) + max(a, b) + (d > 0 ? log(-expm1(-d) / d) : 0.0))
function logZ(B, m)
    z = -Inf
    for i in 1:m-1; L = B.X[i+1] - B.X[i]; L > 0 && (z = logadd(z, logpiece(L, B.G[i], B.G[i+1]))); end
    return z
end
"probability of [a, b]"
function mass(B, m, Z, a, b)
    s = 0.0
    for i in 1:m-1
        x0, x1 = B.X[i], B.X[i+1]; l, h = max(a, x0), min(b, x1); h > l || continue
        g(y) = B.G[i] + (B.G[i+1] - B.G[i]) * ((y - x0) / (x1 - x0)); s += exp(logpiece(h - l, g(l), g(h)) - Z)
    end
    return s
end
phi(r, cs, cd) = r > 0 ? cd * r : -cs * r
"gas unit on [0, k], z the node's residual without it: (m, log integral)"
function gas_line!(B, z, k, mc, bdt, cs, cd)
    m = points!(B.X, 0.0, k, (-z,))
    for i in 1:m; p = B.X[i]; B.G[i] = -bdt * (mc * p + phi(z + p, cs, cd)); end
    return m, logZ(B, m)
end
struct Store; k::Float64; E::Float64; ei::Float64; eo::Float64; smc::Float64; inflow::Float64; dE::Float64; end      # dE = dE/dk = h / dt; ei = 0: cannot charge
netin(s, d) = s.ei > 0 ? min(-s.eo * d, -d / s.ei) : -s.eo * d
"""
The line of the level y = e_t between ep = e_{t-1} and en = e_{t+1}, x0 its value in the state, r1, r2 the node's residual in steps t-1, t.
Returns the ends, d(end)/dk of an end set by a rating (0 else), whether the upper end is the energy limit, the points and the log integral.
"""
function store_line!(B, s::Store, ep, x0, en, r1, r2, bdt, cs, cd)
    a, b = ep + s.inflow, en - s.inflow; can = s.ei > 0                 # d_{t-1} = y - a, d_t = b - y
    hi, rhi, isE = s.E, 0.0, true
    v = can ? a + s.k * s.ei : a; v < hi && ((hi, rhi, isE) = (v, can ? s.ei : 0.0, false))
    v = b + s.k / s.eo; v < hi && ((hi, rhi, isE) = (v, 1 / s.eo, false))
    lo, rlo = 0.0, 0.0
    v = a - s.k / s.eo; v > lo && ((lo, rlo) = (v, 1 / s.eo))
    v = can ? b - s.k * s.ei : b; v > lo && ((lo, rlo) = (v, can ? s.ei : 0.0))
    lo, hi = min(lo, x0), max(hi, x0)                                    # the state is inside up to the rounding of Float32
    i1, i2 = netin(s, x0 - a), netin(s, b - x0)
    dz(T) = (T >= 0 || !can) ? -T / s.eo : -T * s.ei                     # d at which the node receives T
    m = points!(B.X, lo, hi, (a, b, a + dz(i1 - r1), b - dz(i2 - r2)))
    for i in 1:m
        y = B.X[i]; j1, j2 = netin(s, y - a), netin(s, b - y)
        B.G[i] = -bdt * (s.smc * (abs(j1) + abs(j2)) + phi(r1 - i1 + j1, cs, cd) + phi(r2 - i2 + j2, cs, cd))
    end
    return lo, hi, rlo, rhi, isE, m, logZ(B, m)
end

# ---- problem and states ----
struct Problem
    d::NamedTuple; R::BR.Dispatch; beta::Float64
    gas::Vector{Int}                    # positions in R.units
    stores::Vector{Store}               # as R.stores; empty for the form that burns
end
function problem(size, form)
    d = deserialize(joinpath(DATA[], "$size.jls")); R = BR.real_system(d; burn=form == "burn"); beta = BR.weigh(R.sys, "zero").beta
    all(b -> isapprox(b, beta), d.beta) || error("beta: sampler $beta, data $(d.beta)")
    gas = [i for (i, g) in enumerate(R.units) if d.ucar[g] == "gas"]; allunique(d.unode[R.units[gas]]) || error("two gas units at a node")
    st = form == "burn" ? Store[] : [Store(d.ks[q], d.ks[q] * d.h[q] / d.dt, d.etain[q], d.etaout[q], d.smc[q], d.ks[q] * d.qt[q], d.h[q] / d.dt) for q in R.stores]
    return Problem(d, R, beta, gas, st)
end
residual(P, x) = (y = BR.physical(P.R, x); reshape(y[P.R.block[:dump]] .- y[P.R.block[:shed]], P.d.N, P.d.T))
"values of one state: gas score, node price (per gas unit), rating part and energy part (per store)"
function scores!(out, P, x, B)
    d, R = P.d, P.R; T = d.T; bdt = P.beta * d.dt; ng, ns = length(P.gas), length(P.stores); r = residual(P, x); unit = 1 / (P.beta * CAPEX)
    for (j, i) in enumerate(P.gas)
        g = R.units[i]; n = d.unode[g]; k = d.Acap[g]; mc = d.mc[g]; sk = price = 0.0
        for t in 1:T
            p = clamp(x[R.idx.unit[i, t]], 0.0, k); m, Z = gas_line!(B, r[n, t] - x[R.idx.unit[i, t]], k, mc, bdt, d.c_shed, d.c_dump)
            fk, f0 = exp(B.G[m] - Z), exp(B.G[1] - Z); sk += fk; price += mc + (fk - f0) / bdt
        end
        out[j] = sk * unit; out[ng+j] = price * d.dt / CAPEX
    end
    for (i, s) in enumerate(P.stores)
        n = d.snode[R.stores[i]]; rating = energy = 0.0; lev = R.idx.lev
        for t in 1:T
            a = t == 1 ? T : t - 1; z = t == T ? 1 : t + 1
            lo, hi, rlo, rhi, isE, m, Z = store_line!(B, s, x[lev[i, a]], x[lev[i, t]], x[lev[i, z]], r[n, a], r[n, t], bdt, d.c_shed, d.c_dump)
            hi > lo || continue
            fl, fh = exp(B.G[1] - Z), exp(B.G[m] - Z); rating += (fh * rhi + fl * rlo) / 2; isE && (energy += fh * s.dE)
        end
        out[2ng+i] = rating * unit; out[2ng+ns+i] = energy * unit
    end
    return out
end
ncoordinates(P) = BR.ncoord(P.R.sys.P)
statesfile(f) = joinpath(dirname(f), "snapshot_" * splitext(basename(f))[1] * ".states.f32")
nstates(P, f) = (s = statesfile(f); isfile(s) ? filesize(s) ÷ (4 * ncoordinates(P)) : 0)
readstate!(x, io, k) = (seek(io, 4 * length(x) * (k - 1)); buf = Vector{Float32}(undef, length(x)); read!(io, buf); x .= buf)
"values x states of a run, from the cache and the states file"
function values_of(P, f)
    cache = joinpath(CACHE, basename(dirname(f)) * "_" * basename(f)); nv = 2length(P.gas) + 2length(P.stores); n = nstates(P, f)
    V = isfile(cache) ? deserialize(cache) : zeros(nv, 0); size(V, 1) == nv || error("$cache: other layout")
    done = min(size(V, 2), n); n == done && return V[:, 1:n]
    W = zeros(nv, n); W[:, 1:done] .= V[:, 1:done]; todo = Channel{Int}(n); foreach(k -> put!(todo, k), done+1:n); close(todo)
    @sync for _ in 1:Threads.nthreads()
        Threads.@spawn open(statesfile(f)) do io
            x = zeros(ncoordinates(P)); B = Buf(); for k in todo; readstate!(x, io, k); scores!(view(W, :, k), P, x, B); end
        end
    end
    mkpath(CACHE); serialize(cache * ".tmp", W); mv(cache * ".tmp", cache; force=true); return W
end

# ---- statistics ----
"the reported quantities of a run: (group, name, values x states)"
function quantities(P, V)
    d, R = P.d, P.R; ng, ns = length(P.gas), length(P.stores); node = d.unode[R.units[P.gas]]; Y = Vector{Float64}[]; G = String[]; nm = String[]
    add(g, n, v) = (push!(G, g); push!(nm, n); push!(Y, v))
    for j in 1:ng; add("gas", "gas n$(node[j])", V[j, :]); end
    for j in 1:ng; add("price", "price n$(node[j])", V[ng+j, :]); end
    for c in unique(d.scar[R.stores[1:ns]]), i in 1:ns
        q = R.stores[i]; d.scar[q] == c || continue
        add("$c rating", "$c n$(d.snode[q])", V[2ng+i, :] .+ V[2ng+ns+i, :]); add("$c energy", "$c n$(d.snode[q])", V[2ng+ns+i, :])
    end
    for (c, (A, D)) in enumerate(d.cuts)
        a, b = findall(in(A), node), findall(in(D), node); (isempty(a) || isempty(b)) && continue
        add("contrast gas", "gas cut$c", vec(mean(V[a, :]; dims=1) .- mean(V[b, :]; dims=1))); add("contrast price", "price cut$c", vec(mean(V[ng.+a, :]; dims=1) .- mean(V[ng.+b, :]; dims=1)))
    end
    return G, nm, permutedims(reduce(hcat, Y))
end
const EVERY = Ref(10)                  # rounds between the states used
const THIN = Ref(1)
const OUT = Ref("")
const LIST = Ref(false)                # list=1: every contrast by itself (cut numbers: d.cuts of the problem)
const WINDOW = Ref(0)                  # 0: up to lag 50 rounds; w: up to the first lag of at least w tau
const ENDS = Ref(false)                # tau=ends
const WITHOUT = Ref("")
lags() = 50 ÷ EVERY[]
"""
One quantity: the states of start A and of start B as lists of unbroken pieces. Variance pooled over both starts, correlations from lag
differences (mean over the starts), tau in rounds (floor EVERY), difference of the starts in standard errors.
"""
function stat(A, B)
    all_ = vcat(A..., B...); v = var(all_); v > 0 || return (sd=0.0, ρ=zeros(lags()), τ=float(EVERY[]), gap=0.0)
    msd(S, j) = (s = 0.0; n = 0; for x in S, t in 1:length(x)-j; s += abs2(x[t+j] - x[t]); n += 1; end; s / n)
    m = mean(all_); function ends(j); c = e = 0.0; for S in (A, B), x in S, t in 1:length(x)-j; p, q = x[t] - m, x[t+j] - m; c += p * q; e += (p^2 + q^2) / 2; end; return e > 0 ? c / e : 0.0; end
    rho(j) = ENDS[] ? ends(j) : 1 - (msd(A, j) + msd(B, j)) / 2 / (2v); ρ = [rho(j) for j in 1:lags()]; s = 1 + 2sum(ρ)
    if WINDOW[] > 0
        s = 1.0; top = minimum(sum(length, S) for S in (A, B)) ÷ 4
        for j in 1:top; s += 2 * (j <= lags() ? ρ[j] : rho(j)); j >= WINDOW[] * max(s, 1.0) && break; end
    end
    τ = EVERY[] * max(1.0, s)
    a, b = vcat(A...), vcat(B...); gap = (mean(a) - mean(b)) / sqrt(v * τ / EVERY[] * (1 / length(a) + 1 / length(b)))
    return (; sd=sqrt(v), ρ, τ, gap)
end
"pieces of a series of n states without block b of 5 (b = 0: all)"
pieces(n, b) = b == 0 ? [1:n] : filter(!isempty, [1:(b-1)*(n÷5), b*(n÷5)+1:n])
stats(YA, YB, b) = [stat([view(YA, i, r) for r in pieces(size(YA, 2), b)], [view(YB, i, r) for r in pieces(size(YB, 2), b)]) for i in axes(YA, 1)]
q90(v) = quantile(v, 0.9)
"table of one seed; returns group => (q90 of tau, jackknife error)"
function report(seed, G, nm, YA, YB)
    S = stats(YA, YB, 0); J = [stats(YA, YB, b) for b in 1:5]
    live = [any(>(ZERO) ∘ abs, view(YA, i, :)) || any(>(ZERO) ∘ abs, view(YB, i, :)) for i in eachindex(nm)]
    @printf("  seed %d: states A %d, B %d\n", seed, size(YA, 2), size(YB, 2))
    @printf("  %-16s %4s %4s | %-21s | %-7s | %-28s | %-28s | %-33s | %s\n", "group", "n", "zero", "mean score med, max", "", "noise sd: med, q90, max", "corr med/q90 at 10, 20, 50", "tau rounds: med, q90, max", "starts: share>3, n>5, largest")
    out = Dict{String,Tuple{Float64,Float64}}()
    rest = "all but $(WITHOUT[])"
    for g in vcat(unique(G), "all scores", isempty(WITHOUT[]) ? String[] : [rest])
        ids = findall(i -> g in ("all scores", rest) ? !endswith(G[i], "energy") && !startswith(G[i], "contrast") && (g != rest || G[i] != "$(WITHOUT[]) rating") : G[i] == g, eachindex(G)); l = [i for i in ids if live[i]]
        isempty(l) && (@printf("  %-16s %4d %4d |\n", g, length(ids), length(ids)); continue)
        med(f) = median([f(S[i]) for i in l]); q(f) = q90([f(S[i]) for i in l]); mn = [mean(vcat(YA[i, :], YB[i, :])) for i in l]
        τm = l[argmax([S[i].τ for i in l])]; gm = l[argmax([abs(S[i].gap) for i in l])]
        τq = q(s -> s.τ); js = [q90([J[b][i].τ for i in l]) for b in 1:5]; se = sqrt(4 / 5 * sum(abs2, js .- mean(js))); out[g] = (τq, se)
        @printf("  %-16s %4d %4d | %10.3g %10.3g | %-7s | %8.2g %8.2g %8.2g  | %4.2f/%4.2f %5.2f/%4.2f %5.2f/%4.2f | %5.1f %5.1f±%-4.1f %5.1f (%s) | %.3f %d %+.1f (%s)\n", g, length(ids), length(ids) - length(l), median(mn), maximum(mn), "",
                med(s -> s.sd), q(s -> s.sd), maximum(S[i].sd for i in l), med(s -> s.ρ[10÷EVERY[]]), q(s -> s.ρ[10÷EVERY[]]), med(s -> s.ρ[20÷EVERY[]]), q(s -> s.ρ[20÷EVERY[]]), med(s -> s.ρ[50÷EVERY[]]), q(s -> s.ρ[50÷EVERY[]]),
                med(s -> s.τ), τq, se, S[τm].τ, nm[τm], count(i -> abs(S[i].gap) > 3, l) / length(l), count(i -> abs(S[i].gap) > 5, l), S[gm].gap, nm[gm])
    end
    scores = [i for i in eachindex(G) if live[i] && !endswith(G[i], "energy") && !startswith(G[i], "contrast")]; con = [i for i in eachindex(G) if live[i] && startswith(G[i], "contrast")]
    share = count(i -> abs(S[i].gap) > 3, scores) / length(scores); c3 = count(i -> abs(S[i].gap) > 3, con); five = count(i -> abs(S[i].gap) > 5, vcat(scores, con))
    @printf("  verdict seed %d: scores beyond 3: %.1f %% of %d, contrasts beyond 3: %d of %d, beyond 5: %d  ->  mixing %s\n", seed, 100share, length(scores), c3, length(con), five, share <= 0.02 && c3 == 0 && five == 0 ? "SHOWN" : "not shown")
    isempty(OUT[]) || serialize(OUT[], [(; group=G[i], name=nm[i], tau=S[i].τ, less=[J[b][i].τ for b in 1:5], S[i].gap, mean=mean(vcat(YA[i, :], YB[i, :])), se=S[i].sd * sqrt(S[i].τ / EVERY[] / (size(YA, 2) + size(YB, 2)))) for i in vcat(scores, con)])
    LIST[] && for i in sort(con; by=i -> -S[i].τ); @printf("    %-14s tau %6.1f (without a fifth of the run: %.1f to %.1f), starts %+.1f errors apart\n", nm[i], S[i].τ, extrema(J[b][i].τ for b in 1:5)..., S[i].gap); end
    return out
end

"runs of DIR: (size, form, k, reach) => seed => start => result file"
function runs(dir)
    G = Dict{Any,Dict{Int,Dict{String,String}}}()
    for (p, _, fs) in walkdir(dir), f in fs
        m = match(r"^C_([AB])_k([\d.]+)_np1_s(\d+)(net)?(?:L(\d+)|(G[\d.]+T?D?(?:W[\d.]+n?(?:[tsa][pm])?)?(?:Z[\d.]+)?(?:C\d+)?(?:K\d+H?)?(?:Q\d+)?R?S?(?:P0)?))_((?:n\d+|all)_t\d+)\.jls$", f); m === nothing && continue
        form = (m[4] === nothing ? "burn" : "net") * something(m[6], "")    # Gaussian rounds: the form carries alpha and the start, as in table_r.jl; they have no reach
        get!(get!(get!(G, (String(m[7]), form, parse(Float64, m[2]), m[5] === nothing ? 99 : parse(Int, m[5])), Dict()), parse(Int, m[3]), Dict()), String(m[1]), joinpath(p, f))
    end
    return G
end
const ORDER = ["n40_t24", "n76_t24", "n256_t24", "n40_t3", "n256_t3", "all_t24"]
function main(dir, sizes, reaches)
    G = runs(dir); S = Dict(); P = Dict{Any,Problem}()
    keys_ = [k for k in keys(G) if (isempty(sizes) || k[1] in sizes) && (isempty(reaches) || k[4] in reaches)]
    for key in sort!(keys_; by=k -> (findfirst(==(k[1]), ORDER), k[2], k[3], -k[4]))
        size_, form, k, reach = key; p = get!(() -> problem(size_, startswith(form, "net") ? "net" : "burn"), P, (size_, form))
        @printf("\n== %s, form %s, k %g, reach %d  (%s)\n", size_, form, k, reach, dir); outs = []
        for (seed, f) in sort!(collect(G[key]); by=first)
            length(f) == 2 && all(x -> nstates(p, x) >= 15, values(f)) || (println("  seed $seed: fewer than 15 states in a start: ", join(("$s $(nstates(p, x))" for (s, x) in sort!(collect(f); by=first)), ", ")); continue)
            a, b = quantities(p, values_of(p, f["A"])[:, THIN[]:THIN[]:end]), quantities(p, values_of(p, f["B"])[:, THIN[]:THIN[]:end]); push!(outs, report(seed, a[1], a[2], a[3], b[3])); flush(stdout)
        end
        isempty(outs) || (S[key] = outs)
    end
    println("\ngrowth of the 90 % quantile of tau (mean over seeds; error: larger of seed spread and jackknife); a verdict needs an error below R/4")
    for (x, y, lo, hi, what) in (("n40_t24", "n76_t24", NaN, NaN, "N 40 -> 76"), ("n40_t24", "n256_t24", 1.7, 2.5, "N 40 -> 256"), ("n40_t24", "n40_t3", 1.8, 2.8, "steps 365 -> 2920"))
        for key in sort!([k for k in keys(S) if k[1] == x]; by=string)
            key2 = (y, key[2:4]...); haskey(S, key2) || continue
            println("$what, form $(key[2]), k $(key[3]), reach $(key[4])")
            mm(o, g) = (v = [z[g][1] for z in o if haskey(z, g)]; e = [z[g][2] for z in o if haskey(z, g)]; (mean(v), max(length(v) > 1 ? std(v) / sqrt(length(v)) : 0.0, sqrt(sum(abs2, e)) / length(e))))
            for g in sort!(collect(intersect(Base.keys(S[key][1]), Base.keys(S[key2][1]))))
                (a, ea), (b, eb) = mm(S[key], g), mm(S[key2], g); R = b / a; e = R * hypot(ea / a, eb / b)
                @printf("  %-16s %6.1f±%-4.1f -> %6.1f±%-4.1f  R %.2f ± %.2f  %s\n", g, a, ea, b, eb, R, e, isnan(lo) ? "" : e >= R / 4 ? "undecided (error)" : R <= lo ? "compatible with logarithmic growth" : R >= hi ? "FAILS" : "undecided")
            end
        end
    end
end

# ---- checks ----
"nodes and weights of Gauss-Legendre on [-1, 1]"
function gauss(n)
    E = eigen(SymTridiagonal(zeros(n), [i / sqrt(4i^2 - 1) for i in 1:n-1])); return E.values, 2 .* abs2.(E.vectors[1, :])
end
"log density at both ends of exp(g) on [lo, hi] by quadrature: pieces graded towards the ends of every part"
function quad(g, lo, hi, cuts)
    X, W = gauss(24); P = sort!(unique!(vcat(lo, hi, filter(c -> lo < c < hi, cuts), range(lo, hi, 201))))
    pts = Float64[]; for i in 1:length(P)-1; a, L = P[i], P[i+1] - P[i]; append!(pts, a, P[i+1]); for j in 1:50; push!(pts, a + L * 0.5^j, P[i+1] - L * 0.5^j); end; end
    sort!(unique!(pts)); top = maximum(g, pts); s = 0.0
    for i in 1:length(pts)-1; c, h = (pts[i] + pts[i+1]) / 2, (pts[i+1] - pts[i]) / 2; for q in eachindex(X); s += h * W[q] * exp(g(c + h * X[q]) - top); end; end
    return g(lo) - top - log(s), g(hi) - top - log(s)
end
function check_quad(; n=400)
    B = Buf(); rng = BR.Random.Xoshiro(5); U(a, b) = a + (b - a) * rand(rng); L(a, b) = 10.0^U(a, b); bdt(dt) = 4e-5 * dt; cs, cd = 3000.0, 5.0
    worst = Dict("gas" => 0.0, "store" => 0.0); len = Dict("gas" => [Inf, 0.0], "store" => [Inf, 0.0])
    note(kind, l, errs...) = (worst[kind] = max(worst[kind], errs...); len[kind] .= (min(len[kind][1], l), max(len[kind][2], l)))
    rel(lf, lq) = lq < -600 ? 0.0 : abs(expm1(lf - lq))                 # below exp(-600) the density is zero to any score
    for q in 1:n
        k = L(-6, 7); z = rand(rng, Bool) ? -k * U(-0.2, 1.2) : U(-5000, 5000); mc = U(0.01, 150); b = bdt(rand(rng, (3.0, 24.0)))
        m, Z = gas_line!(B, z, k, mc, b, cs, cd); g(p) = -b * (mc * p + phi(z + p, cs, cd)); l0, l1 = quad(g, 0.0, k, B.X[1:m]); note("gas", k, rel(B.G[1] - Z, l0), rel(B.G[m] - Z, l1))
        k = L(-6, 6); can = q % 3 != 0; ei = can ? U(0.5, 1) : 0.0; eo = U(0.5, 1); infl = can ? 0.0 : k * U(0, 1)
        d() = can ? U(-k / eo, k * ei) : U(-k / eo, 0); d1, d2 = d(), d(); es = cumsum([0.0, d1 + infl, d2 + infl]); es .+= -minimum(es) + (rand(rng, Bool) ? k * U(0, 3) : 0.0)
        ep, x0, en = es; E = maximum(es) + (rand(rng, Bool) ? k * U(0, 3) : k * 1e-6); s = Store(k, E, ei, eo, U(0, 1), infl, 1.0)
        r1, r2 = (rand(rng, Bool) ? U(-1, 1) * k : U(-5000, 5000) for _ in 1:2); b = bdt(rand(rng, (3.0, 24.0)))
        lo, hi, _, _, _, m, Z = store_line!(B, s, ep, x0, en, r1, r2, b, cs, cd); hi > lo || continue
        a, c = ep + infl, en - infl; i1, i2 = netin(s, x0 - a), netin(s, c - x0)
        gs(y) = -b * (s.smc * (abs(netin(s, y - a)) + abs(netin(s, c - y))) + phi(r1 - i1 + netin(s, y - a), cs, cd) + phi(r2 - i2 + netin(s, c - y), cs, cd))
        l0, l1 = quad(gs, lo, hi, B.X[1:m]); note("store", hi - lo, rel(B.G[1] - Z, l0), rel(B.G[m] - Z, l1))
    end
    for kind in ("gas", "store"); @printf("(a) %-5s %d random lines, lengths %.2g to %.2g: largest relative error of the density at an end %.1e  %s\n", kind, n, len[kind]..., worst[kind], worst[kind] < 1e-6 ? "passes" : "FAILS"); end
end
"""
(b) for a few units with the largest scores: the mean score against the share of states within delta of the limit over delta (in score units),
and against the mean conditional probability of that set on the lines, over delta. The counts and the conditional probabilities agree in
expectation for any delta; both tend to the score as delta goes to 0.
"""
function check_counts(dir)
    G = runs(dir); key = only(k for k in keys(G) if k[1] == "n40_t24" && k[2] == "net" && k[4] == 99); P = problem("n40_t24", "net"); d, R = P.d, P.R; T = d.T
    files = sort!([f for s in values(G[key]) for f in values(s)]); V = [values_of(P, f) for f in files]; M = reduce(hcat, V); ng, ns = length(P.gas), length(P.stores)
    top(rows, n) = sortperm([mean(view(M, r, :)) for r in rows]; rev=true)[1:n]
    cases = vcat([("gas", j, M[j, :]) for j in top(1:ng, 6)], [("energy", i, M[2ng+ns+i, :]) for i in top(2ng+ns+1:2ng+2ns, 4)], [("rating", i, M[2ng+i, :]) for i in top(2ng+1:2ng+ns, 4)])
    deltas(kind, i) = kind == "gas" ? (1.0, 0.01d.Acap[R.units[P.gas[i]]]) : kind == "energy" ? (1.0, 0.01P.stores[i].E) : (1.0, 0.01P.stores[i].k)
    obs = [zeros(size(M, 2)) for _ in cases, _ in 1:2]; exp_ = [zeros(size(M, 2)) for _ in cases, _ in 1:2]; B = Buf(); x = zeros(ncoordinates(P)); at = 0; bdt = P.beta * d.dt; unit = 1 / (P.beta * CAPEX)
    for (f, v) in zip(files, V), k in axes(v, 2)
        open(io -> readstate!(x, io, k), statesfile(f)); at += 1; r = residual(P, x)
        for (c, (kind, i, _)) in enumerate(cases), (h, δ) in enumerate(deltas(kind, i))
            o = e = 0.0
            if kind == "gas"
                u = R.units[P.gas[i]]; n = d.unode[u]; cap = d.Acap[u]
                for t in 1:T
                    p = x[R.idx.unit[P.gas[i], t]]; m, Z = gas_line!(B, r[n, t] - p, cap, d.mc[u], bdt, d.c_shed, d.c_dump); o += p > cap - δ; e += mass(B, m, Z, cap - δ, cap)
                end
                w = unit / δ
            else
                s = P.stores[i]; n = d.snode[R.stores[i]]; lev = R.idx.lev
                for t in 1:T
                    a = t == 1 ? T : t - 1; z = t == T ? 1 : t + 1; ep, y, en = x[lev[i, a]], x[lev[i, t]], x[lev[i, z]]
                    lo, hi, _, _, _, m, Z = store_line!(B, s, ep, y, en, r[n, a], r[n, t], bdt, d.c_shed, d.c_dump); P_(l, h) = max(l, lo) < min(h, hi) ? mass(B, m, Z, l, h) : 0.0
                    if kind == "energy"; o += y > s.E - δ; e += P_(s.E - δ, Inf)
                    else
                        u = s.k - δ; dt_ = en - y - s.inflow; o += (s.ei > 0 && dt_ > u * s.ei) + (-s.eo * dt_ > u)        # charge and release of step t
                        p1, p2 = ep + s.inflow, en - s.inflow; q = P_(-Inf, p1 - u / s.eo) + P_(p2 + u / s.eo, Inf)
                        s.ei > 0 && (q += P_(p1 + u * s.ei, Inf) + P_(-Inf, p2 - u * s.ei)); e += q / 2
                    end
                end
                w = unit / δ * (kind == "energy" ? s.dE : 1.0)
            end
            obs[c, h][at] = o * w; exp_[c, h][at] = e * w
        end
    end
    blocks = Vector{UnitRange{Int}}(); at = 0; for v in V; n = size(v, 2); append!(blocks, [at+(b-1)*(n÷5)+1:at+(b == 5 ? n : b * (n÷5)) for b in 1:5]); at += n; end
    se(v) = (m = [mean(view(v, b)) for b in blocks]; std(m) / sqrt(length(m)))
    @printf("(b) n40_t24, %d states of %d runs, score units (CAPEX per MW); delta in MW (energy: MW x step)\n", size(M, 2), length(files))
    println("    case            unit     mean score       | delta     counts/delta      conditional/delta  (counts-conditional)/se | delta     counts/delta      conditional/delta  (counts-conditional)/se")
    for (c, (kind, i, sc)) in enumerate(cases)
        name = kind == "gas" ? "n$(d.unode[R.units[P.gas[i]]])" : "$(d.scar[R.stores[i]]) n$(d.snode[R.stores[i]])"
        @printf("    %-7s %-14s %8.4g ± %-7.2g", kind, name, mean(sc), se(sc))
        for (h, δ) in enumerate(deltas(kind, i)); z = obs[c, h] .- exp_[c, h]; @printf(" | %-8.3g %8.4g ± %-7.2g %8.4g ± %-7.2g %+5.1f", δ, mean(obs[c, h]), se(obs[c, h]), mean(exp_[c, h]), se(exp_[c, h]), mean(z) / se(z)); end
        println()
    end
end

let a = copy(ARGS)
    for z in filter(startswith("data="), a); DATA[] = z[6:end]; end; filter!(!startswith("data="), a)
    z = filter(startswith("tau="), a); filter!(!startswith("tau="), a); all(in(("tau=lag", "tau=ends")), z) || error("tau=lag or ends"); ENDS[] = "tau=ends" in z
    for z in filter(startswith("without="), a); WITHOUT[] = z[9:end]; end; filter!(!startswith("without="), a)
    for z in filter(startswith("out="), a); OUT[] = z[5:end]; end; filter!(!startswith("out="), a)
    num(k, v) = (z = filter(startswith(k), a); filter!(!startswith(k), a); isempty(z) ? v : parse(Int, split(z[end], "=")[2])); THIN[] = num("thin=", 1); WINDOW[] = num("window=", 0); LIST[] = num("list=", 0) == 1; EVERY[] = num("every=", 10) * THIN[]; 50 % EVERY[] == 0 && 10 % EVERY[] == 0 || error("every x thin: 1, 2, 5 or 10")
    reaches = Int[]; for z in filter(startswith("reach="), a); append!(reaches, parse.(Int, split(z[7:end], ","))); end; filter!(!startswith("reach="), a)
    chk = !isempty(a) && a[1] == "check"; chk && popfirst!(a)
    dir = !isempty(a) && isdir(a[1]) ? popfirst!(a) : "/p/tmp/hellmann/esm/runs/H36"
    chk ? (check_quad(); check_counts(dir)) : main(dir, a, reaches)
end
