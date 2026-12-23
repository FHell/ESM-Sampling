# Loop flows over the DC links (`:gloop`), array form on host node arrays (C chains), the ground truth of a possible
# device version. Not scheduled in any driver. Models without line and link losses only (as `:gpair`).
# Check: device/test/test_gloop.jl; the idea: theory/03_certificate.md §3.4.
#
# A loop sends power over DC links and back over other links and the AC lines. Its direction d per MW is a change of link
# utilizations du (every AC component keeps a zero net link exchange) with the angle change dθ that carries the links'
# injections back, so that no unit output and no nodal residual changes. One draw: (θ, u)(c, τ) += t·d.
#
# Target on the line and invariance. F(t) is the line overload (the hinge sum of the model; the link walls vanish on the
# region below). The region R = {t : |u_k + t du_k| ≤ 1 for every link k of the loop} is a property of the line
# (R(s + t′d) = R(s) − t′), on R the links deliver what the angles carry, so the residuals do not change. A state with 0
# inside R draws t from exp(−β F(t)) on R (piecewise linear, exact inverse CDF, `pl_invcdf`); a state outside stays (the
# first-exit rule of the box-limited families). Loop, step and order are chosen without looking at the state.
#
# Bases (`loop_set`):
#   :all       a fundamental cycle basis of the graph of AC components with the links as edges (a link inside one component
#              is a loop by itself, returned over the lines): every link on a cycle moves.
#   :template  an independent set among the differences of two `:gpair` template columns of one node: only the links the
#              templates use move. Not used by the driver (it spans 9 of 22 loops at 76 nodes, 1 of 7 at 40): every +O arm
#              of ladder_real.jl takes :all.
#
# Cost per draw O(lines + links) (dense line direction). A sweep draws every loop once per step: O(T r L) with r loops.
# r ≤ number of links, which does not grow with the grids used here (8, 27, 4 links at 40, 76, 256 nodes): O(T N). Were
# the links to grow with N, this is O(T N²), outside the scaling rule (docs/system/moves/README.md): a loop would then have
# to be returned locally (the AC solve on a domain around its links) or only a bounded number of loops drawn per step.

struct LoopSet
    G::GridTemplates          # template table: columns 1…K are the loops' directions, column K + 1 is zero
    K::Int
end

"Columns du (link utilizations per MW) of the chosen basis."
function loop_utilizations(G::GridTemplates, comp::Vector{Int}, basis::Symbol)
    Ul = length(G.cap)
    if basis === :template
        D = Vector{Float64}[]
        for cols in G.cols, (i, a) in enumerate(cols), b in cols[i+1:end]
            d = G.Du[:, a] .- G.Du[:, b]
            maximum(abs, d; init=0.0) > 1e-12 && push!(D, d)
        end
        sort!(D; by=d -> (count(x -> abs(x) > 1e-12, d), findfirst(x -> abs(x) > 1e-12, d)))     # short loops first
        out = Vector{Float64}[]; Q = Vector{Float64}[]
        for d in D                                       # Gram–Schmidt: keep what raises the rank
            v = d .* G.cap                               # in MW per link
            v ./= norm(v)
            for q in Q
                v .-= dot(q, v) .* q
            end
            norm(v) > 1e-8 && (push!(Q, v ./ norm(v)); push!(out, d))
        end
        return out
    end
    basis === :all || error("gloop: basis $basis (:all or :template)")
    lk = [k for k in 1:Ul if G.cap[k] > 0]
    nc = maximum(comp)
    # spanning forest of the component graph by breadth-first search: parent link and parent component
    plink, pcomp, depth = zeros(Int, nc), zeros(Int, nc), fill(-1, nc)
    for root in 1:nc
        depth[root] >= 0 && continue
        depth[root] = 0
        queue = [root]
        while !isempty(queue)
            c = popfirst!(queue)
            for k in lk, (x, y) in ((G.lbus0[k], G.lbus1[k]), (G.lbus1[k], G.lbus0[k]))
                if comp[x] == c && depth[comp[y]] < 0
                    depth[comp[y]] = depth[c] + 1; plink[comp[y]] = k; pcomp[comp[y]] = c
                    push!(queue, comp[y])
                end
            end
        end
    end
    out = Vector{Float64}[]
    for k in lk
        plink[comp[G.lbus0[k]]] == k && continue
        plink[comp[G.lbus1[k]]] == k && continue
        flow = zeros(Ul)                                 # MW from lbus0 to lbus1
        flow[k] = 1.0
        a, b = comp[G.lbus1[k]], comp[G.lbus0[k]]        # return from a to b through the forest
        up(c) = (l = plink[c]; (l, comp[G.lbus0[l]] == c ? 1.0 : -1.0, pcomp[c]))     # one step towards the root
        while a != b
            if depth[a] >= depth[b]
                l, s, p = up(a); flow[l] += s; a = p     # the flow goes a → parent
            else
                l, s, p = up(b); flow[l] -= s; b = p     # the flow goes parent → b
            end
        end
        push!(out, flow ./ max.(G.cap, floatmin()))
    end
    return out
end

"The loop directions of a grid (`G = grid_templates(M, sys)`)."
function loop_set(G::GridTemplates, M, sys; basis::Symbol=:all)
    GS = ML.GridSolver(sys)
    N, L = M.N, length(G.lb)
    dus = loop_utilizations(G, GS.comp, basis)
    K = length(dus)
    Dθ, Df, Du = zeros(N, K + 1), zeros(L, K + 1), zeros(length(G.cap), K + 1)
    x = zeros(N)
    for (j, du) in enumerate(dus)
        inj = zeros(N)                                   # what the links put into the AC grid per MW of the loop
        for k in eachindex(G.cap)
            inj[G.lbus0[k]] -= G.cap[k] * du[k]; inj[G.lbus1[k]] += G.cap[k] * du[k]
        end
        for c in 1:maximum(GS.comp)
            nodes = GS.nodes[c]
            abs(sum(inj[n] for n in nodes)) < 1e-9 || error("gloop: loop $j does not close in component $c")
            for n in nodes[2:end]
                inj[n] == 0 && continue
                fill!(x, 0.0); ML.reroute!(x, GS, n, nodes[1])
                Dθ[:, j] .+= inj[n] .* x
            end
        end
        Du[:, j] .= du
        for e in 1:L
            f = G.lb[e] * (Dθ[G.bus0[e], j] - Dθ[G.bus1[e], j])
            Df[e, j] = abs(f) < 1e-10 ? 0.0 : f
        end
    end
    GL = GridTemplates(Dθ, Df, Du, [[j] for j in 1:K], G.bus0, G.bus1, G.lb, G.ls, G.cap, G.lbus0, G.lbus1, G.ψU, G.ψd, G.ψs0)
    return LoopSet(GL, K)
end

"Work arrays of one thread."
struct LoopWork
    W::LineFn; ts::Vector{Float64}; F::Vector{Float64}; lw::Vector{Float64}
end
function LoopWork(O::LoopSet)
    G = O.G; L, U = length(G.ls), length(G.cap)
    nb = 2((length(G.ψU) + 1) * L + U) + 4
    return LoopWork(LineFn(L, U, length(G.ψU) + 1), zeros(nb), zeros(nb), zeros(nb))
end

"""
The line of loop k at (c, τ): breakpoints (region ends and the kinks inside) and F into W.ts, W.F; returns (n, lo, hi),
n = 0 when the state is outside the region or the region is a point.
"""
function loop_line!(W::LoopWork, O::LoopSet, θ, u, c::Int, τ::Int, k::Int, cvdt)
    linefn!(W.W, O.G, θ, u, c, τ, k, O.K + 1, cvdt)
    lo, hi = -Inf, Inf
    for (l, d) in W.W.links
        x, y = (-1 - W.W.u0[l]) / d, (1 - W.W.u0[l]) / d
        lo = max(lo, min(x, y)); hi = min(hi, max(x, y))
    end
    (lo <= 1e-9 && hi >= -1e-9) || return (0, 0.0, 0.0)       # a state outside (beyond round-off) stays
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    (isfinite(hi - lo) && hi - lo > 1e-9) || return (0, lo, hi)
    n = 1; W.ts[1] = lo; W.F[1] = W.W(lo)
    @inbounds for i in 1:W.W.n
        lo < W.W.x[i] < hi && (n += 1; W.ts[n] = W.W.x[i]; W.F[n] = W.W.v[i])
    end
    n += 1; W.ts[n] = hi; W.F[n] = W.W(hi)
    return (n, lo, hi)
end

"Draws, held draws, Σ|t| (MWh per step length) and the cost change per chain."
struct LoopStats
    draws::Int; held::Int; moved::Float64; dcost::Vector{Float64}
end

"""
    gloop_sweep!(θ, u, M, O, β, rngs) -> LoopStats

Every loop of `O` once per step τ and chain, in turn. θ (C,T,N) and u (C,T,U_l) updated in place; `rngs`: one generator
per chain.
"""
function gloop_sweep!(θ, u, M, O::LoopSet, β, rngs)
    C, T = size(θ, 1), size(θ, 2)
    cvdt = M.c_viol * M.Δt
    draws, held, moved, dc = zeros(Int, C), zeros(Int, C), zeros(C), zeros(C)
    Threads.@threads for c in 1:C
        rng = rngs[c]; W = LoopWork(O)
        for τ in 1:T, k in 1:O.K
            v = rand(rng)
            n, lo, hi = loop_line!(W, O, θ, u, c, τ, k, cvdt)
            draws[c] += 1
            n == 0 && (held[c] += 1; continue)
            t = clamp(pl_invcdf(W.ts, W.F, n, 0.0, 0.0, β, v, W.lw), lo, hi)
            dc[c] += W.W(t) - W.W(0.0); moved[c] += abs(t) * M.Δt
            @inbounds for i in axes(O.G.Dθ, 1)
                θ[c, τ, i] += t * O.G.Dθ[i, k]
            end
            @inbounds for l in axes(O.G.Du, 1)
                d = O.G.Du[l, k]
                d != 0 && (u[c, τ, l] += t * d)
            end
        end
    end
    return LoopStats(sum(draws), sum(held), sum(moved), dc)
end
