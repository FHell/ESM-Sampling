# `:gpair` with partners drawn from the cells of a node tree (near pairs), array form. Not scheduled in any driver.
# Check: device/scripts/gcomb_check.jl; test: device/test/test_gnear.jl (the local operator).
#
# Law of a draw: the node n uniform over the gas nodes; one of the tree cells containing n with probability ∝ 1/size; the
# partner m uniform among the other gas nodes of that cell. P(n, m) is not symmetric in (n, m) (the normalisation of the
# cell weights depends on n). It does not have to be: the pair is drawn without looking at the state, each draw is an
# exact draw from the conditional of exp(−β F) on the line of that pair (a Gibbs step), so any state-independent law of
# pairs, steps and columns leaves the target invariant. The move itself is that of `gpair_sweep!` (global re-routing:
# O(lines + nodes) per draw).

struct NearLaw
    cells::Vector{Vector{Int}}          # gas nodes of each tree cell (at least two)
    of::Vector{Vector{Int}}             # per node: the cells that contain it
    cum::Vector{Vector{Float64}}        # per node: cumulative probability of those cells
end

"The law of the tree with the given merges (`gas_merges`); `cellid` of a drawn cell is its merge index."
function near_law(N::GasNodes, merges)
    nn = length(N.g)
    cells = [filter(n -> N.g[n] > 0, vcat(A, B)) for (A, B) in merges]
    of = [Int[i for i in eachindex(cells) if n in cells[i] && length(cells[i]) > 1] for n in 1:nn]
    cum = [isempty(o) ? Float64[] : cumsum([1 / length(cells[i]) for i in o]) for o in of]
    foreach(c -> isempty(c) || (c ./= c[end]), cum)
    return NearLaw(cells, of, cum)
end

"(n, m, merge index of the cell)."
function near_draw(rng, law::NearLaw, N::GasNodes)
    n = rand(rng, N.nodes)
    i = law.of[n][min(searchsortedfirst(law.cum[n], rand(rng)), length(law.of[n]))]
    cl = law.cells[i]
    m = n
    while m == n
        m = rand(rng, cl)
    end
    return n, m, i
end

"""
    gnear_sweep!(θ, u, ω, r, M, G, N, law, β, rngs; ndraw, touched) -> (GStats, work)

`ndraw` near-pair draws per step and chain. `work`: Σ over draws of `touched[merge index of the drawn cell]`.
"""
function gnear_sweep!(θ, u, ω, r, M, G::GridTemplates, N::GasNodes, law::NearLaw, β, rngs; ndraw::Int, touched::Vector{Int})
    C, T = size(θ, 1), size(θ, 2)
    sts = [GStats(1) for _ in 1:C]
    work = zeros(Int, C)
    Threads.@threads for c in 1:C
        rng = rngs[c]; st = sts[c]; W = GpairWork(G)
        for τ in 1:T, _ in 1:ndraw
            n, m, i = near_draw(rng, law, N)
            work[c] += touched[i]
            cn, cm = rand(rng, G.cols[n]), rand(rng, G.cols[m])
            l = gpair_line!(W, G, N, θ, u, ω, r, M, c, τ, n, m, cn, cm)
            nb = gpair_breaks!(W, M, l)
            t = pl_invcdf(W.ts, W.F, nb, W.sl, W.sr, β, rand(rng), W.lw)
            st.draws += 1
            st.moved += abs(t) * M.Δt
            st.dcost[1] += gpair_F(M, W, l, t) - gpair_F(M, W, l, 0.0)
            gpair_commit!(θ, u, ω, r, G, N, l, c, cn, cm, t)
        end
    end
    return gmerge(sts, C), sum(work)
end

# ---------------------------------------------------------------------------
# the local operator
# ---------------------------------------------------------------------------
# A near pair drawn from a cell inside one AC component is re-routed on the cell plus one line hop (`gas_tree(...; d0=0,
# halo=1)`, the local cells of `:gcell`): the Dirichlet solve of e_n − e_m, the flow that leaves the domain taken by the
# gas units of the ring nodes (y + q t/κ). Every quantity is linear in t along a direction that does not depend on the
# state, so F is piecewise linear, the Jacobian is 1 and the draw from exp(−β F(t)) is an exact Gibbs step; beyond a
# unit's box the residual takes what the clamped output does not, as in `:gpair`. Pairs of a cell across AC components,
# or whose domain is a whole component, use the global move. Cost per draw O(|D| log |D|), |D| the domain.

"Knots (position, slope jump) of a sum of piecewise linear functions of t, its value at 0 and its slope at −∞."
mutable struct Knots
    k::Vector{Tuple{Float64,Float64}}
    v0::Float64
    sl::Float64
    ts::Vector{Float64}; F::Vector{Float64}; lw::Vector{Float64}
    y::Vector{Float64}; dθ::Vector{Float64}; q::Vector{Float64}
end
Knots(N) = Knots(Tuple{Float64,Float64}[], 0.0, 0.0, Float64[], Float64[], Float64[], zeros(N), zeros(N), zeros(N))

"Add t ↦ g(a t), g piecewise linear with kinks at `xs`."
@inline function add_pl!(K::Knots, g, xs::NTuple{n,Float64}, a) where {n}
    a == 0 && return nothing
    x = sort(collect(xs))
    u = Float64[x[1]]
    for v in x
        v - u[end] > 1e-6 && push!(u, v)
    end
    gu = map(g, u)
    left = (gu[1] - g(u[1] - 1000.0)) / 1000.0
    right = (g(u[end] + 1000.0) - gu[end]) / 1000.0
    prev = left
    for i in eachindex(u)
        next = i < length(u) ? (gu[i+1] - gu[i]) / (u[i+1] - u[i]) : right
        push!(K.k, (u[i] / a, abs(a) * (next - prev)))
        prev = next
    end
    K.v0 += g(0.0)
    K.sl += a > 0 ? a * left : a * right
    return nothing
end

"Add the overload of line e along flow f + t d."
@inline function add_line!(K::Knots, G::GridTemplates, e, f, d, cvdt)
    s = G.ls[e]
    K.v0 += cvdt * line_over(G, e, f)
    abs(d) > 1e-9 || return nothing
    tot = 0.0
    @inbounds for h in eachindex(G.ψU)
        j = cvdt * G.ψd[h] * abs(d)
        push!(K.k, ((-G.ψU[h] * s - f) / d, j), ((G.ψU[h] * s - f) / d, j))
        tot += 2j
    end
    if G.ψs0 != 0
        j = 2cvdt * G.ψs0 * abs(d)
        push!(K.k, (-f / d, j))
        tot += j
    end
    K.sl -= tot / 2
    return nothing
end

"Breakpoints and values of F into K.ts, K.F; returns (n, outward slope left, right)."
function knots_eval!(K::Knots)
    sort!(K.k; alg=QuickSort, by=first)
    n = length(K.k)
    resize!(K.ts, n); resize!(K.F, n); resize!(K.lw, n)
    i0 = 0; s0 = K.sl
    @inbounds for i in 1:n
        K.ts[i] = K.k[i][1]
        K.ts[i] < 0 || continue
        i0 = i; s0 += K.k[i][2]
    end
    x, v, s = 0.0, K.v0, s0
    @inbounds for i in i0+1:n
        v += s * (K.ts[i] - x); x = K.ts[i]; K.F[i] = v
        s += K.k[i][2]
    end
    sr = s
    x, v, s = 0.0, K.v0, s0
    @inbounds for i in i0:-1:1
        v -= s * (x - K.ts[i]); x = K.ts[i]; K.F[i] = v
        s -= K.k[i][2]
    end
    return n, -s, sr
end

"The direction of a transfer n − m on the local cell's domain: angle changes per MW (K.dθ) and ring gas changes (K.q)."
function local_direction!(K::Knots, G::GridTemplates, cell::GCell, n, m)
    d = cell.doms[1]
    nd = length(d.nodes)
    y = view(K.y, 1:nd)
    @inbounds for j in 1:nd
        y[j] = (d.nodes[j] == n) - (d.nodes[j] == m)
    end
    ldiv!(LowerTriangular(d.L), y)
    ldiv!(UpperTriangular(transpose(d.L)), y)
    @inbounds for j in 1:nd
        K.dθ[d.nodes[j]] = y[j]
    end
    @inbounds for j in eachindex(cell.ring)
        K.q[j] = 0.0
    end
    @inbounds for (j, e) in cell.ringlines
        other = G.bus0[e] == cell.ring[j] ? G.bus1[e] : G.bus0[e]
        K.q[j] -= G.lb[e] * K.dθ[other]
    end
    return nothing
end

"Terms of the line of pair (n, m) at (c, τ) into K (after `local_direction!`)."
function local_knots!(K::Knots, G::GridTemplates, N::GasNodes, cell::GCell, M, θ, ω, r, c, τ, n, m)
    empty!(K.k); K.v0 = 0.0; K.sl = 0.0
    Δt, cvdt = M.Δt, M.c_viol * M.Δt
    for (node, a) in ((n, 1.0), (m, -1.0))
        p = N.p[c, node]; y = ω[c, τ, N.g[node]]; rr = r[c, τ, node]
        add_pl!(K, x -> gas_bal(M, p, y, rr, x, x), gas_kinks(p, y, rr), a)
    end
    @inbounds for (j, node) in enumerate(cell.ring)
        a = K.q[j]
        abs(a) > 1e-12 || continue
        rr = r[c, τ, node]; g = N.g[node]
        if g > 0
            p = N.p[c, node]; y = ω[c, τ, g]
            add_pl!(K, x -> gas_bal(M, p, y, rr, x, x), gas_kinks(p, y, rr), a)
        else
            add_pl!(K, x -> bal_val(Δt, M.c_shed, M.c_dump, rr + x), (-rr,), a)
        end
    end
    @inbounds for e in cell.doms[1].lines
        i, j = G.bus0[e], G.bus1[e]
        add_line!(K, G, e, G.lb[e] * (θ[c, τ, i] - θ[c, τ, j]), G.lb[e] * (K.dθ[i] - K.dθ[j]), cvdt)
    end
    return nothing
end

"F(t) of the prepared local line, term by term (for bookkeeping and tests)."
function local_F(K::Knots, G, N, cell, M, θ, ω, r, c, τ, n, m, t)
    Δt, cvdt = M.Δt, M.c_viol * M.Δt
    v = gas_bal(M, N.p[c, n], ω[c, τ, N.g[n]], r[c, τ, n], t, t) + gas_bal(M, N.p[c, m], ω[c, τ, N.g[m]], r[c, τ, m], -t, -t)
    for (j, node) in enumerate(cell.ring)
        abs(K.q[j]) > 1e-12 || continue
        x = K.q[j] * t; g = N.g[node]
        v += g > 0 ? gas_bal(M, N.p[c, node], ω[c, τ, g], r[c, τ, node], x, x) : bal_val(Δt, M.c_shed, M.c_dump, r[c, τ, node] + x)
    end
    for e in cell.doms[1].lines
        i, j = G.bus0[e], G.bus1[e]
        v += cvdt * line_over(G, e, G.lb[e] * (θ[c, τ, i] - θ[c, τ, j]) + t * G.lb[e] * (K.dθ[i] - K.dθ[j]))
    end
    return v
end

function local_commit!(K::Knots, G, N, cell, θ, ω, r, c, τ, n, m, t)
    for (node, x) in ((n, t), (m, -t))
        p = N.p[c, node]; g = N.g[node]; y = ω[c, τ, g]
        r[c, τ, node] += x - gas_dp(p, y, x)
        ω[c, τ, g] = y + x / p.κ
    end
    for (j, node) in enumerate(cell.ring)
        abs(K.q[j]) > 1e-12 || continue
        x = K.q[j] * t; g = N.g[node]
        if g > 0
            p = N.p[c, node]; y = ω[c, τ, g]
            r[c, τ, node] += x - gas_dp(p, y, x)
            ω[c, τ, g] = y + x / p.κ
        else
            r[c, τ, node] += x
        end
    end
    for v in cell.doms[1].nodes
        θ[c, τ, v] += t * K.dθ[v]
    end
    return nothing
end

"Zero the direction."
function local_clear!(K::Knots, cell::GCell)
    for v in cell.doms[1].nodes
        K.dθ[v] = 0.0
    end
    return nothing
end

"""
    gnear_local_sweep!(θ, u, ω, r, M, G, N, law, tr, β, rngs; ndraw, touched) -> (GStats, work)

As `gnear_sweep!` with the local operator: `tr = gas_tree(...; d0=0, halo=1)` on the law's merges (cell i of the law is
cell i of the tree); pairs of a global cell of `tr` take the move of `:gpair`. `touched[i]`: the work of a draw of cell i.
"""
function gnear_local_sweep!(θ, u, ω, r, M, G::GridTemplates, N::GasNodes, law::NearLaw, tr::GasTree, β, rngs; ndraw::Int,
                            touched::Vector{Int})
    C, T = size(θ, 1), size(θ, 2)
    sts = [GStats(1) for _ in 1:C]
    work = zeros(Int, C)
    Threads.@threads for c in 1:C
        rng = rngs[c]; st = sts[c]; W = GpairWork(G); K = Knots(size(θ, 3))
        for τ in 1:T, _ in 1:ndraw
            n, m, i = near_draw(rng, law, N)
            work[c] += touched[i]
            cell = tr.cells[i]
            if cell.isglobal
                cn, cm = rand(rng, G.cols[n]), rand(rng, G.cols[m])
                l = gpair_line!(W, G, N, θ, u, ω, r, M, c, τ, n, m, cn, cm)
                nb = gpair_breaks!(W, M, l)
                t = pl_invcdf(W.ts, W.F, nb, W.sl, W.sr, β, rand(rng), W.lw)
                st.dcost[1] += gpair_F(M, W, l, t) - gpair_F(M, W, l, 0.0)
                gpair_commit!(θ, u, ω, r, G, N, l, c, cn, cm, t)
            else
                local_direction!(K, G, cell, n, m)
                local_knots!(K, G, N, cell, M, θ, ω, r, c, τ, n, m)
                nb, sl, sr = knots_eval!(K)
                (sl > 0 && sr > 0) || error("gnear: a tail that does not rise (slopes $sl, $sr)")
                t = pl_invcdf(K.ts, K.F, nb, sl, sr, β, rand(rng), K.lw)
                st.dcost[1] += local_F(K, G, N, cell, M, θ, ω, r, c, τ, n, m, t) - local_F(K, G, N, cell, M, θ, ω, r, c, τ, n, m, 0.0)
                local_commit!(K, G, N, cell, θ, ω, r, c, τ, n, m, t)
                local_clear!(K, cell)
            end
            st.draws += 1
            st.moved += abs(t) * M.Δt
        end
    end
    return gmerge(sts, C), sum(work)
end
