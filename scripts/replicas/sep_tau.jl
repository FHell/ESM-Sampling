# Sweeps per independent capacity sample (the method of results/k_haar/sep.jl, worklog 2026-12-04): SEP_RUNS (space-separated run dirs relative to SEP_ARCH, default the archive), SEP_CRIT (criterion.jl output dir), SEP_OUT (output dir: sep.txt, tau_table.txt). Run from the repository root.
using Statistics, Printf, Random
import ESMSampling
const ML = ESMSampling
include(joinpath(@__DIR__, "criterion.jl"))
const A = get(ENV, "SEP_ARCH", "/p/projects/coen/esm/archive")
const RUNS = split(ENV["SEP_RUNS"])
function iat(X; c=5.0)
    nch, n = size(X); maxlag = n ÷ 2; ρ = zeros(maxlag + 1)
    for ch in 1:nch
        x = X[ch, :] .- mean(X[ch, :])
        for l in 0:maxlag; ρ[l+1] += sum(@view(x[1:n-l]) .* @view(x[1+l:n])) / n; end
    end
    ρ[1] <= 0 && return (NaN, false)
    ρ ./= ρ[1]; τ = 1.0
    for M in 1:maxlag
        τ = max(1 + 2 * sum(@view ρ[2:M+1]), 0.5)
        M >= c * τ && return (τ, true)
    end
    return (max(τ, 1.0), false)
end
io = open(joinpath(ENV["SEP_OUT"], "sep.txt"), "w"); both(a...) = (println(io, a...); println(a...))
tio = open(joinpath(ENV["SEP_OUT"], "tau_table.txt"), "w")
Pc = Dict{String,Any}()
println(tio, "run N T carrier | τ_max level-median (lower bound if *) [level] | τ_max any coefficient | inner_prod | sweeps/indep sample (level-median τmax x inner) | η_w | ε | ")
for rn in RUNS
    R = read_run(joinpath(A, rn))
    P = get!(Pc, R.cfg.data * string(R.cfg.levels)) do; first(ML.setup(R.cfg; rng=MersenneTwister(R.cfg.seed))); end
    E = P.E; sys = E.sys
    supports = [s.B.support for s in E.kspecs]
    bases = field_bases(E.parts, supports, ML.transfer_edges(sys))
    off = vcat(0, cumsum(length.(supports)))
    nw = R.cfg.mlda_warmup ÷ R.spc; spc = R.spc
    starts = [c.start for c in R.chains]; ord, nl = start_order(starts)
    wall = R.chains[1].time[1, :]
    κs = ML.HDF5.h5open(joinpath(A, rn, "out.h5")) do f; read(f["replicas/kappa_s"]); end
    EPS = ML.HDF5.h5open(joinpath(A, rn, "out.h5")) do f; [read(f["replicas/$c/eps"]) for c in 1:length(R.chains)]; end
    nrec = size(R.chains[1].ktot, 2); np = nrec - nw
    N, T = R.cfg.levels[end][1], 8760 ÷ R.cfg.levels[end][2]
    both("\n#### $rn  N=$N T=$T  chains(order low..high)=$(starts[ord])")
    # inner_prod, D~ from lag.csv of the criterion dir
    lag = readlines(joinpath(ENV["SEP_CRIT"], basename(rn), "lag.csv"))[2:end]
    inner = mean(parse(Float64, split(l, ",")[9]) for l in lag if split(l, ",")[3] == "onwind")
    dts = [parse(Float64, split(l, ",")[6]) for l in lag if split(l, ",")[3] == "onwind"]
    cost = split(readlines(joinpath(ENV["SEP_CRIT"], basename(rn), "cost.csv"))[2], ",")
    for (f, nm) in enumerate(R.carriers)
        B = bases[f]
        K = [c.knodes[off[f]+1:off[f+1], :] for c in R.chains]
        Ck = [B.U' * k for k in K]                                  # criterion's coefficients (k-space)
        Cw = [B.U' * log.(k[:, nw+1:end] .+ κs[f]) for k in K]       # w-space (production)
        # --- part 1: separated coarse coefficients (z > 2) in k-space as the criterion
        for j in eachindex(B.labels)
            kind = space_kind(B.labels[j]); kind == "node" && continue
            X = reduce(vcat, [reshape(Ck[c][j, :], 1, :) for c in 1:length(K)])
            sm = series_meeting(X, starts, spc, wall; nwarm=nw)
            sm.z > 2 || continue
            Xo = X[ord, nw+1:end]
            mc = vec(mean(Xo; dims=2)); s = sm.s_pool
            wsd = sqrt(mean(var(Xo[c, :]) for c in 1:size(Xo, 1)))
            gap = vec(mean(Xo[1:nl, :]; dims=1) .- mean(Xo[nl+1:end, :]; dims=1))
            t = (1:np) .* spc
            b = sum((t .- mean(t)) .* (gap .- mean(gap))) / sum((t .- mean(t)) .^ 2)
            se = sqrt(sum(abs2, gap .- mean(gap) .- b .* (t .- mean(t))) / (np - 2) / sum((t .- mean(t)) .^ 2))
            nb = np ÷ 30
            bm = [mean(Xo[c, (bb-1)*30+1:bb*30]) for c in 1:size(Xo, 1), bb in 1:nb]
            # crossing: blocks where some low chain's block mean is on the high side of some high chain's (sign of gap flips)
            cross = count(bb -> maximum(bm[1:nl, bb]) > minimum(bm[nl+1:end, bb]) && minimum(bm[1:nl, bb]) < maximum(bm[nl+1:end, bb]) , 1:nb)
            sgn = sign(mean(mc[1:nl]) - mean(mc[nl+1:end]))
            nover = count(bb -> maximum(bm[1:nl, bb]) >= minimum(bm[nl+1:end, bb]) && maximum(bm[nl+1:end, bb]) >= minimum(bm[1:nl, bb]), 1:nb)
            within = (abs(mc[1] - mc[2]) / s, abs(mc[nl+1] - mc[nl+2]) / s)
            nodes = findall(!iszero, B.U[:, j])
            both(@sprintf("%-8s %-3s coef#%d (z %.2f, offset %.2f s_pool, %s)  chain means (low..high, in s_pool from grand mean): %s  |  within-start diff (low, high) %.2f %.2f s_pool; blocks of 300 steps with ranges overlapping: %d/%d; gap trend %.3g ± %.2g s_pool per 1000 steps (gap now %.2f); τ-blind: within-chain sd %.2f s_pool",
                          nm, B.labels[j], j, sm.z, abs(sm.m_low - sm.m_high) / s, B.labels[j], join([@sprintf("%+.2f", (m - mean(mc)) / s) for m in mc], " "),
                          within..., nover, nb, 1000 * b / s, 1000 * se / s, gap[end] / s, wsd / s))
            if rn in RUNS[1:2]
                both("   chain block means (300 steps), s_pool units from grand mean:")
                for c in 1:size(bm, 1); both("     chain(order $c, $(starts[ord][c])): ", join([@sprintf("%+.2f", (x - mean(mc)) / s) for x in bm[c, :]], " ")); end
                U = B.U[:, j]; pos = findall(x -> x > 1e-12, U); neg = findall(x -> x < -1e-12, U)
                nm_(idx) = join(["$(sys.nodes[supports[f][i]])($(sys.country[supports[f][i]]))" for i in idx], " ")
                both("   Haar function: + half ($(length(pos)) nodes, weight $(round(U[pos[1]], digits=3))): ", nm_(pos))
                isempty(neg) || both("                  − half ($(length(neg)) nodes, weight $(round(U[neg[1]], digits=3))): ", nm_(neg))
                both("   zero on the other ", length(U) - length(pos) - length(neg), " support nodes (of $(length(U)))")
            end
        end
        # --- part 2: τ per level
        labs = unique(B.labels); lt = Dict{String,Tuple{Float64,Float64,Bool}}()
        for l in labs
            js = findall(==(l), B.labels)
            ts = [iat(reduce(vcat, [reshape(C[j, :], 1, :) for C in Cw])) for j in js]
            lt[l] = (median(first.(ts)) * spc, maximum(first.(ts)) * spc, mean(last.(ts)) >= 0.5)
        end
        lm = argmax(l -> lt[l][1], labs); la = maximum(lt[l][2] for l in labs)
        η = mean(mean(c.eta_w[f, nw+1:end]) for c in R.chains); ε = mean(mean(e[f, nw+1:end]) for e in EPS)
        @printf(tio, "%s N=%d T=%d %-8s | %6.0f%s [%s] | %6.0f | inner %.2f | %7.0f | η=%.3g | ε=%.3g | D~ %.2f\n", basename(rn), N, T, nm, lt[lm][1], lt[lm][3] ? "" : "*", lm, la, inner, lt[lm][1] * inner, η, ε, mean(dts))
    end
end
close(io); close(tio)
