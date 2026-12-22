# Power of the start-memory verdict of campaign H30 (design calculation, before the data): 8 and 16 chains
# (4 sources) against a 16-chain baseline, over 800 + 3 000 steps, the solar coefficients, the estimator and
# stretch tests of start_memory_lib.jl. Truth: all relaxation times times k (k = 1: flat; 2: moderate; 6.4:
# proportional to N at 256 nodes; 4: proportional to T at 6 h; 1.9: proportional to N at 76). Data models,
# all built on H28 (baseline: the same model at k = 1, drawn anew every time):
#   resid    x = a_sj m(t/k) + a residual of H28 (chain minus its source's mean, any chain, random sign,
#            times √(4/3)); m: a mixture of exponentials fitted to H28's A(t);
#   resid_k  the same with the residuals slowed too, e(t/k);
#   modes    Gaussian: coefficient j loses 0.3 at once and relaxes with one time of its own (500, 1 500 or
#            5 000 steps, times k), noise an AR(1) of H28's late residual sd of j and time 500 k steps;
#   single   one exponential of exactly 1 300 k steps after a loss of 0.28 at once, residuals as resid.
# Also H28 itself: every 8-chain subset with 2 chains of each source against the other 8 chains and against
# all 16 (overlapping, optimistic).
#   julia --project=. -t 4 campaigns/H30/power_memory.jl <H28 run dir> <H28 run dir>   (repository root; ~5 min)
using Printf, Random, Statistics, LinearAlgebra
include(joinpath(@__DIR__, "..", "..", "scripts", "replicas", "start_memory.jl"))

const TT = collect(10.0:10:3800)
const NREC = length(TT)

"Non-negative weights of exponentials of the times `τs` fitted to A (coordinate descent)."
function mixture(A, τs)
    E = [exp(-t / τ) for t in TT, τ in τs]
    w = zeros(length(τs))
    for _ in 1:20000, i in eachindex(w)
        r = A .- E * w .+ E[:, i] .* w[i]
        w[i] = max(0.0, dot(E[:, i], r) / dot(E[:, i], E[:, i]))
    end
    return w
end

curve(w, τs, k) = [sum(w[i] * exp(-t / (k * τs[i])) for i in eachindex(w)) for t in TT]

"A simulated or real set of chains as `stretch_test` takes it."
data(X, src, a0) = (; z=chain_terms(X, src, a0, late_scale(X)), src, t=TT, T=TT[end], ref=100)
tau_of(d) = (j = memory_jackknife(d.z, d.src, TT, TT[end]; ref=100); tau_of_memory(j.value, TT[end] - 55.0))

const WORDS = ["flat", "grows", "undecided"]

function main(args)
    runs = [read_memory_run(d) for d in args]
    D = assemble(runs)
    idx = findall(==("solar"), D.carrier)
    X = [x[idx, 1:NREC] for x in D.X]; a0 = D.a0[idx, :]; src = D.src
    nj = length(idx)
    ac = a0 .- mean(a0; dims=2)                                    # the sources' planted values, centred
    means = [mean(X[src.==s]) for s in 1:4]
    resid = [X[c] .- means[src[c]] for c in eachindex(X)]
    all16 = data(X, src, a0)
    A = memory_curve(all16.z, src)
    τs = [5.0, 100.0, 500.0, 1500.0, 5000.0, 30000.0]
    w = mixture(A, τs)
    H = TT[end] - 55.0
    τstar(k) = tau_of_memory(mean_memory(curve(w, τs, k), TT, TT[end]; ref=100), H)
    @printf("H28: τ %.0f. Mixture fit: weights %s at times %s (rest lost at once); the estimator on it at k = 1, 1.9, 2, 4, 6.4: %s\n",
            tau_of(all16), join((@sprintf("%.2f", v) for v in w), " "), join((@sprintf("%.0f", v) for v in τs), " "),
            join((@sprintf("%.0f", τstar(k)) for k in (1, 1.9, 2, 4, 6.4)), " "))

    # H28's own subsets
    pick = [findall(==(s), src) for s in 1:4]
    pairs(v) = [[v[i], v[j]] for i in 1:length(v) for j in i+1:length(v)]
    τsub = Float64[]; cnt = zeros(Int, 3, 2); n = 0
    for p1 in pairs(pick[1]), p2 in pairs(pick[2]), p3 in pairs(pick[3]), p4 in pairs(pick[4])
        cs = vcat(p1, p2, p3, p4); co = setdiff(1:16, cs)
        r = data(X[cs], src[cs], a0)
        push!(τsub, tau_of(r)); n += 1
        for (i, b) in enumerate((data(X[co], src[co], a0), all16))
            cnt[findfirst(==(verdict(r, b, 1.5, 6.4).word), WORDS), i] += 1
        end
    end
    @printf("H28 8-chain subsets (%d): τ quantiles 5/50/95 %%: %.0f %.0f %.0f; flat/grows/undecided (log 1.5, prop. 6.4) against the other 8: %.2f %.2f %.2f; against all 16: %.2f %.2f %.2f\n",
            n, quantile(τsub, 0.05), median(τsub), quantile(τsub, 0.95), (cnt[:, 1] ./ n)..., (cnt[:, 2] ./ n)...)

    lateres = TT .> TT[end] * 2 / 3
    σj = [sqrt(4 / 3 * mean(abs2, reduce(vcat, [r[j, lateres] for r in resid]))) for j in 1:nj]
    function simulate(rng, model, nc, k)
        s = repeat(1:4, nc ÷ 4)
        if model == :modes
            τj = [rand(rng, (500.0, 1500.0, 5000.0)) for _ in 1:nj]
            M = [0.7 * exp(-t / (k * τj[j])) for j in 1:nj, t in TT]
            ρ = exp(-10 / (500 * k))
            Y = map(s) do q
                e = zeros(nj, NREC); y = zeros(nj)
                for i in 1:NREC
                    y = ρ .* y .+ sqrt(1 - ρ^2) .* σj .* randn(rng, nj); e[:, i] = y
                end
                ac[:, q] .* M .+ e
            end
            return Y, s
        end
        m = model == :single ? 0.72 .* exp.(-TT ./ (1300 * k)) : curve(w, τs, k)
        Y = map(s) do q
            e = resid[rand(rng, 1:length(resid))]
            model == :resid_k && (e = e[:, [clamp(round(Int, i / k), 1, NREC) for i in 1:NREC]])
            ac[:, q] .* m' .+ rand(rng, (-1.0, 1.0)) .* sqrt(4 / 3) .* e
        end
        return Y, s
    end

    TL, TL4 = log(58400) / log(14600), 4.0
    cases = []
    for model in (:resid, :resid_k, :modes, :single), nc in (8, 16), k in (1.0, 2.0, 6.4)
        push!(cases, ("256 x 24 h", model, nc, k, 1.5, 6.4))
    end
    for model in (:resid, :modes), nc in (8, 16), k in (1.0, 2.0, 4.0)
        push!(cases, ("40 x 6 h", model, nc, k, TL, TL4))
    end
    for model in (:resid, :modes), nc in (8, 16), k in (1.0, 1.9)
        push!(cases, ("76 x 24 h", model, nc, k, log(76) / log(40), 1.9))
    end
    out = Vector{String}(undef, length(cases))
    Threads.@threads for i in eachindex(cases)
        name, model, nc, k, Fl, Fp = cases[i]
        rng = MersenneTwister(i)
        nrep = 1000
        τ = zeros(nrep); τb = zeros(nrep); c = zeros(Int, 3); ab = 0; bp = 0
        for m in 1:nrep
            Yb, sb = simulate(rng, model, 16, 1.0); b = data(Yb, sb, a0)
            Y, s = simulate(rng, model, nc, k); r = data(Y, s, a0)
            v = verdict(r, b, Fl, Fp)
            τ[m] = tau_of(r); τb[m] = tau_of(b)
            c[findfirst(==(v.word), WORDS)] += 1
            ab += v.above_log; bp += v.below_prop
        end
        q(p) = (x = quantile(min.(τ, 1e9), p); x > 1e8 ? Inf : x)
        out[i] = @sprintf("%-11s %-8s %3d %4.1f | %5.0f %5.0f %6.0f (%5.0f) | %.2f %.2f %.2f | %.2f %.2f", name, model, nc, k,
                          q(0.05), q(0.5), q(0.95), median(τb), (c ./ nrep)..., ab / nrep, bp / nrep)
    end
    println("\nrung        model    n     k |  τ 5/50/95 % (baseline median) | flat grows undecided | log rejected, proportional rejected")
    foreach(println, out)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main(ARGS)
end
