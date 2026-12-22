# Exact lattice (embedded-HMM) draw of a storage trajectory at fixed K (device/src/ehmm.jl; Neal, Beal and Roweis
# 2003). Pools at instant t != cut: e_t + h (k - J_t), k = 1..K, J_t uniform; the cut keeps e. The node's active units
# follow at every step by the tilt with total - delta_t (delta_t the change of the release), so the step density is
# exp(-beta cost_F(delta) + J_F(delta) - J_F(0)): the tilts compose, so every member of the pool product generates the
# same orbit, and drawing with these weights is exact. delta depends on the pool indices through k' - k only, so the
# follower tilts cost O(T K) per unit; the filtering is O(T K^2).

mutable struct TrajWork
    K::Int
    J::Vector{Int}           # per instant (cycle order)
    phi::Matrix{Float64}     # (2K-1, T): log step weight as a function of k' - k
    mask::Matrix{Bool}       # (K, T): pool entry within the energy box
    alpha::Matrix{Float64}   # (K, T)
    path::Vector{Int}
    weights::Vector{Float64}
    ord::Vector{Int}
end
TrajWork(K, T) = TrajWork(K, zeros(Int, T), zeros(2K - 1, T), falses(K, T), zeros(K, T), zeros(Int, T), zeros(K), zeros(Int, T))

"Log step weight of step t when the release changes by d; -Inf if infeasible."
function traj_step!(ws::Workspace, s::System, st::State, q, t, g, d, β)
    p = st.p[q, t] + d
    s.splo[q] <= p <= s.sphi[q] || return -Inf
    if g == 0
        return d == 0 ? 0.0 : -Inf
    end
    d == 0 && return -β * group_cost_x0(ws, g)
    J = tilt!(ws, g, -d)
    J == -Inf && return -Inf
    return J - β * group_cost(ws, g)
end
@inline function group_cost_x0(ws::Workspace, g)
    c = 0.0
    @inbounds for i in ws.g1[g]:ws.g2[g]
        c += ws.c[i] * ws.x0[i]
    end
    return c
end

"Pools, step weights and forward messages. h is the lattice step (energy), cut the held instant, J0 the offsets."
function traj_forward!(tw::TrajWork, ws::Workspace, s::System, st::State, q, cut, h, β)
    T, K = s.T, tw.K
    us = s.node_units[s.snode[q]]
    for i in 1:T
        tw.ord[i] = mod1(cut + i - 1, T)
    end
    for i in 1:T
        t = tw.ord[i]
        e = st.e[q, t]
        J = i == 1 ? 1 : tw.J[i]
        for k in 1:K
            v = e + h * (k - J)
            tw.mask[k, i] = i == 1 ? k == 1 : (0 <= v <= s.Emax[q])
        end
    end
    for i in 1:T
        t = tw.ord[i]
        reset!(ws)
        for u in us
            add_slot!(ws, st.x[u, t], s.ulo[u, t], s.uhi[u, t], s.ucost[u], u)
        end
        g = close_group!(ws, 1)
        J = i == 1 ? 1 : tw.J[i]
        J1 = i == T ? 1 : tw.J[i+1]
        # offsets o = k - J, o' = k' - J1; delta = -h (o' - o)
        for m in -(K - 1):(K-1)
            tw.phi[m+K, i] = traj_step!(ws, s, st, q, t, g, -h * (m - J1 + J), β)
        end
    end
    a = tw.alpha
    fill!(a, -Inf)
    a[1, 1] = 0.0
    for i in 2:T
        for k1 in 1:K
            tw.mask[k1, i] || continue
            mx = -Inf
            @inbounds for k in 1:K
                v = a[k, i-1] + tw.phi[k1-k+K, i-1]
                tw.weights[k] = v
                mx = max(mx, v)
            end
            mx == -Inf && continue
            acc = 0.0
            @inbounds for k in 1:K
                acc += exp(tw.weights[k] - mx)
            end
            a[k1, i] = mx + log(acc)
        end
    end
    return
end

"Log normaliser over the paths (back to entry 1 of the cut)."
function traj_logZ(tw::TrajWork, T)
    K = tw.K
    v = [tw.alpha[k, T] + tw.phi[1-k+K, T] for k in 1:K]
    mx = maximum(v)
    return mx + log(sum(exp.(v .- mx)))
end

"Log weight of a path of pool indices (cycle order; path[1] == 1)."
function traj_path_logw(tw::TrajWork, path, T)
    K = tw.K
    all(tw.mask[path[i], i] for i in 1:T) || return -Inf
    return sum(tw.phi[path[mod1(i + 1, T)]-path[i]+K, i] for i in 1:T)
end

function pick_index(rng, w::Vector{Float64})
    mx = maximum(w)
    tot = 0.0
    @inbounds for k in eachindex(w)
        w[k] = exp(w[k] - mx)
        tot += w[k]
    end
    u = rand(rng) * tot
    acc = 0.0
    @inbounds for k in eachindex(w)
        acc += w[k]
        acc > u && return k
    end
    return findlast(>(0), w)
end

function traj_backward!(rng, tw::TrajWork, T)
    K = tw.K
    next = 1
    for i in T:-1:2
        @inbounds for k in 1:K
            tw.weights[k] = tw.alpha[k, i] + tw.phi[next-k+K, i]
        end
        next = pick_index(rng, tw.weights)
        tw.path[i] = next
    end
    tw.path[1] = 1
    return tw.path
end

"Write the path: energies, releases, followers. Returns the follower log-Jacobian sum."
function traj_commit!(tw::TrajWork, ws::Workspace, s::System, st::State, q, h)
    T = s.T
    us = s.node_units[s.snode[q]]
    off(i) = i == 1 ? 0 : tw.path[i] - tw.J[i]
    Jsum = 0.0
    for i in 1:T
        t = tw.ord[i]
        i1 = mod1(i + 1, T)
        d = -h * (off(i1) - off(i))
        if d != 0
            reset!(ws)
            for u in us
                add_slot!(ws, st.x[u, t], s.ulo[u, t], s.uhi[u, t], s.ucost[u], u)
            end
            g = close_group!(ws, 1)
            Jsum += tilt!(ws, g, -d)
            for j in ws.g1[g]:ws.g2[g]
                st.x[ws.id[j], t] = ws.xn[j]
            end
            st.p[q, t] += d
        end
    end
    for i in 2:T
        st.e[q, tw.ord[i]] += h * off(i)
    end
    return Jsum
end

function move_traj!(rng, tw::TrajWork, ws::Workspace, s::System, st::State, q, h, β)
    T = s.T
    cut = rand(rng, 1:T)
    for i in 1:T
        tw.J[i] = rand(rng, 1:tw.K)
    end
    traj_forward!(tw, ws, s, st, q, cut, h, β)
    traj_backward!(rng, tw, T)
    traj_commit!(tw, ws, s, st, q, h)
    return
end
