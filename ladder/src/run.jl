# Sweeps of an arm, mixing runs, cooling runs, diagnostics.

"""
Arms: "smoother", "addwin", "tilt" (twin / scell), "nested", "traj16", "traj32", "traj16+tilt", "rpair".
Every arm contains the smoother (pair; level for storage).
"""
struct Sampler
    r::Rung
    ws::Workspace
    tr::Tree
    tw::Union{Nothing,TrajWork}
    traj_h::Vector{Float64}
    ord::Vector{Int}
    cyc::Vector{Int}
    add::Bool
    tilt::Bool
    nested::Bool
    rpair::Bool
    seg::SegTree
    rtime::Int                        # random pairs in time per unit and sweep (0: off; -1: T)
    rtdyadic::Bool
    traj_hs::Vector{Vector{Float64}}  # per store: lattice steps, one drawn per application (empty: traj_h)
    rfollow::Symbol                   # :none, :share, :share32, :gas (controls, sweep_rfollow!)
end

function Sampler(r::Rung, arm::String)
    s = r.sys
    parts = split(arm, '+')
    all(p -> p in ("smoother", "addwin", "tilt", "nested", "traj16", "traj32", "traj64", "rpair", "rtime", "rtimed", "rtime32", "rslong", "rslong32", "rgas", "rgas32"), parts) ||
        error("unknown arm $arm")
    cap = 8 * max(s.T * (length(s.node_units[1]) + 1), 2 * nunits(s) + s.N) + 16
    K = "traj16" in parts ? 16 : "traj32" in parts ? 32 : "traj64" in parts ? 64 : 0
    rt = "rtime32" in parts ? 32 : ("rtime" in parts || "rtimed" in parts) ? -1 : 0
    ord = sort(1:nunits(s); by=u -> (trunkpos(s, s.unode[u]), s.unode[u]))
    return Sampler(r, Workspace(cap), Tree(s.N), K == 0 ? nothing : TrajWork(K, s.T),
                   [0.25 * (s.sphi[q] - s.splo[q]) / 2 for q in 1:nstore(s)], ord, vcat(ord, ord),
                   "addwin" in parts, "tilt" in parts, "nested" in parts, "rpair" in parts,
                   SegTree(max(s.T, 1)), rt, "rtimed" in parts, r.name == "R3r" ? real_traj_hs(s) : Vector{Float64}[],
                   "rslong" in parts ? :share : "rslong32" in parts ? :share32 : "rgas" in parts ? :gas : "rgas32" in parts ? :gas32 : :none)
end

function sweep!(rng, sm::Sampler, st::State, β)
    s = sm.r.sys
    if sm.rpair
        sweep_rpair!(rng, s, st, β)
    else
        sweep_pair!(rng, s, st, β)
    end
    if nstore(s) > 0
        sweep_level!(rng, s, st)
        sm.add && sweep_twin!(rng, sm.ws, s, st, β, :add)
        sm.rtime == 0 || sweep_rtime!(rng, sm.ws, sm.seg, s, st, β; ndraw=sm.rtime < 0 ? s.T : sm.rtime, dyadic=sm.rtdyadic)
        sm.rfollow === :none || sweep_rfollow!(rng, sm.ws, sm.seg, s, st, β; share=sm.rfollow in (:share, :share32),
                                               ndraw=sm.rfollow in (:share32, :gas32) ? 32 : s.T)
        sm.tw === nothing || for q in 1:nstore(s)
            h = isempty(sm.traj_hs) ? sm.traj_h[q] : rand(rng, sm.traj_hs[q])
            move_traj!(rng, sm.tw, sm.ws, s, st, q, h, β)
        end
        sm.tilt && sweep_twin!(rng, sm.ws, s, st, β, :tilt)
    else
        for t in 1:s.T
            sm.add && sweep_cells!(rng, sm.ws, s, st, sm.ord, sm.cyc, t, β, :add)
            sm.tilt && sweep_cells!(rng, sm.ws, s, st, sm.ord, sm.cyc, t, β, :tilt)
            sm.nested && sweep_nested!(rng, sm.ws, sm.tr, s, st, t, β)
        end
    end
    return
end

# ---- diagnostics ----

"""
Integrated autocorrelation time from several chains (columns), with the within-chain autocovariance around the
POOLED mean (so chains that have not met show up as a long time), Sokal window c = 5.
Returns (tau, closed): closed = the window closed and the chain length is at least 50 tau.
"""
function iat(X::AbstractMatrix; c=5.0)
    n, m = size(X)
    n < 16 && return (NaN, false)
    μ = mean(X)
    Y = X .- μ
    v = sum(abs2, Y) / (n * m)
    v <= 1e-20 * (1 + μ^2) && return (NaN, false)
    τ = 1.0
    for M in 1:n÷3
        a = 0.0
        @inbounds for j in 1:m
            @simd for i in 1:n-M
                a += Y[i, j] * Y[i+M, j]
            end
        end
        τ += 2 * a / (m * (n - M)) / v
        M >= c * τ && return (τ, n >= 50 * τ)
    end
    return (τ, false)
end

function split_rhat(X::AbstractMatrix)
    n, m = size(X)
    h = n ÷ 2
    h < 4 && return NaN
    ch = [view(X, (k-1)*h+1:k*h, j) for k in 1:2 for j in 1:m]
    W = mean(var.(ch))
    B = h * var(mean.(ch))
    return sqrt(((h - 1) / h * W + B / h) / W)
end

function smooth_first(g, thr)
    for i in eachindex(g)
        g[i] <= thr && return i
    end
    return -1
end

"""
Mixing run at the rung's beta: `nchain` chains from each of the two starts, up to `maxsweeps` sweeps or `wall`
seconds. The first 25% are discarded for tau and R-hat.
"""
function mix_run(r, arm::String; maxsweeps=20000, wall=60.0, nchain=2, seed=1, starts=nothing)
    a, b = starts === nothing ? far_starts(r) : starts
    s = r.sys
    sm = Sampler(r, arm)
    nobs = length(r.obs)
    nc = 2nchain
    sts = [copy(j <= nchain ? a : b) for j in 1:nc]
    rngs = [Xoshiro(7919 * seed + j) for j in 1:nc]
    O = zeros(maxsweeps + 1, nc, nobs)
    tmp = zeros(3)
    for j in 1:nc
        observe!(tmp, r, sts[j])
        O[1, j, :] .= tmp[1:nobs]
    end
    n = 0
    t0 = time()
    while n < maxsweeps
        for j in 1:nc
            sweep!(rngs[j], sm, sts[j], r.beta)
            observe!(tmp, r, sts[j])
            @inbounds for k in 1:nobs
                O[n+2, j, k] = tmp[k]
            end
        end
        n += 1
        (n % 4 == 0 && time() - t0 > wall) && break
    end
    secs = (time() - t0) / (n * nc)
    viol = maximum(violation(s, st) for st in sts)
    burn = max(1, n ÷ 4)
    res = Dict{String,Any}("rung" => r.name, "variant" => r.variant, "size" => r.n, "arm" => arm, "beta" => r.beta,
        "sweeps" => n, "chains" => nc, "seconds_per_sweep" => secs, "slot_evals_per_sweep" => sm.ws.slot_evals / (n * nc),
        "slice_evals_per_draw" => sm.ws.draws == 0 ? 0.0 : sm.ws.slice_evals / sm.ws.draws, "violation" => viol)
    obs = []
    for k in 1:nobs
        X = O[burn+2:n+1, :, k]
        τ, closed = iat(X)
        gap = [abs(mean(@view O[i, 1:nchain, k]) - mean(@view O[i, nchain+1:nc, k])) for i in 1:n+1]
        sd = std(vec(@view X[size(X, 1)÷2+1:end, :]))
        g0 = gap[1]
        meaningful = g0 > 3sd
        ef = meaningful ? smooth_first(gap, g0 / ℯ) - 1 : -1
        mt = meaningful ? smooth_first(gap, sd) - 1 : -1
        push!(obs, Dict("name" => r.obs[k], "tau" => τ, "closed" => closed, "rhat" => split_rhat(X), "mean" => mean(X),
                        "sd" => std(X), "gap0" => g0, "efold" => ef, "meet" => mt))
    end
    res["obs"] = obs
    extra_stats!(res, sm)
    return res
end

"Excess cost over the LP optimum after cooling beta0 -> beta1 (doubling every s sweeps), mean over the chains."
function cool_once(sm, starts, opt; s, beta0, beta1, seed, nchain=2)
    exc = 0.0
    n = 0
    for j in 1:2nchain
        st = copy(starts[j <= nchain ? 1 : 2])
        rng = Xoshiro(104729 * seed + j)
        β = beta0
        while true
            β = min(β, beta1)
            for i in 1:s
                sweep!(rng, sm, st, β)
                if β >= beta1 && i > s - max(1, s ÷ 4)
                    exc += cost(sm.r.sys, st) - opt
                    n += 1
                end
            end
            β >= beta1 && break
            β *= 2
        end
    end
    return exc / n
end

"""
Equilibrium excess at beta1 (long run from an interior point next to the LP optimum with the strongest arm, second
half; also the first quarter of that half against the last, as a plateau check), then the smallest s whose final
excess is within 1.5x.
"""
function cool_run(r, arm::String, eqarm::String; beta0=1.0, beta1=256.0, eqsweeps=2000, eqwall=40.0, smax=1024, wall=90.0, seed=1)
    s = r.sys
    _, opt = lp_optimum(s)
    near = near_start(r, 0.5 / beta1 / 4)
    starts = far_starts(r)
    sm = Sampler(r, eqarm)
    rng = Xoshiro(seed)
    st = copy(near)
    ex = Float64[]
    t0 = time()
    while length(ex) < eqsweeps && (time() - t0 < eqwall || length(ex) < 16)
        sweep!(rng, sm, st, beta1)
        push!(ex, cost(s, st) - opt)
    end
    n = length(ex)
    half = ex[n÷2+1:end]
    q = max(1, length(half) ÷ 4)
    eq, eq_early, eq_late = mean(half), mean(half[1:q]), mean(half[end-q+1:end])
    sm2 = Sampler(r, arm)
    ss = Int[]
    exs = Float64[]
    k = 1
    best = -1
    t1 = time()
    while k <= smax && time() - t1 < wall
        e = cool_once(sm2, starts, opt; s=k, beta0, beta1, seed)
        push!(ss, k)
        push!(exs, e)
        if e <= 1.5eq
            best = k
            break
        end
        k *= 2
    end
    return Dict{String,Any}("rung" => r.name, "variant" => r.variant, "size" => r.n, "arm" => arm, "eqarm" => eqarm,
        "beta0" => beta0, "beta1" => beta1, "lp_optimum" => opt, "eq_excess" => eq, "eq_early" => eq_early,
        "eq_late" => eq_late, "eq_sweeps" => n, "s" => ss, "excess" => exs, "smin" => best,
        "timed_out" => best < 0 && k <= smax)
end

near_start(r::Rung, δ) = lp_solve(r.sys, (x, p, f) -> costexpr(r.sys, x); margin=δ)[1]

extra_stats!(res, sm) = res
