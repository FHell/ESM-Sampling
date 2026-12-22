# System and state. N nodes, T cyclic steps. Every output is a "unit" (dispatchables, shedding, dumping: bounds per
# step and a linear cost); storage units have a release p (positive = discharge), stored energy e and cyclic balance;
# lines carry flows from `lfrom` to `lto`. Balance at (n,t):
#   sum(x units at n) + sum(p storage at n) + sum(inflow flows) - sum(outflow flows) = load[n,t].
# Storage: e[s,t+1] = e[s,t] + inflow[s,t] - p[s,t] (cyclic, lossless), 0 <= e <= Emax[s].
# The tree/cell moves here need a chain or a comb (the data are general, for R5-R7). Chain: line l runs l -> l+1.
# Comb (teeth = M > 0, N = 2M): trunk nodes 1..M in a chain (lines 1..M-1), node M+j hangs from trunk node j by line
# M-1+j (trunk -> tooth).

struct System
    N::Int
    T::Int
    unode::Vector{Int}
    ulo::Matrix{Float64}          # (nu, T)
    uhi::Matrix{Float64}          # (nu, T)
    ucost::Vector{Float64}
    node_units::Vector{Vector{Int}}
    snode::Vector{Int}
    splo::Vector{Float64}
    sphi::Vector{Float64}
    Emax::Vector{Float64}
    inflow::Matrix{Float64}       # (ns, T)
    lfrom::Vector{Int}
    lto::Vector{Int}
    lcap::Vector{Float64}
    load::Matrix{Float64}         # (N, T)
    teeth::Int
end

nunits(s::System) = length(s.unode)
nstore(s::System) = length(s.snode)
nlines(s::System) = length(s.lfrom)

function System(N, T, unode, ulo, uhi, ucost, load; snode=Int[], splo=Float64[], sphi=Float64[], Emax=Float64[],
                inflow=zeros(length(snode), T), lfrom=Int[], lto=Int[], lcap=Float64[], teeth=0)
    M = teeth > 0 ? teeth : N
    ok = isempty(lfrom) || (teeth == 0 && lfrom == collect(1:N-1) && lto == collect(2:N)) ||
         (N == 2teeth && lfrom == vcat(1:M-1, 1:M) && lto == vcat(2:M, M+1:N))
    ok || error("lines must form a chain or a comb")
    node_units = [findall(==(n), unode) for n in 1:N]
    return System(N, T, unode, ulo, uhi, ucost, node_units, snode, splo, sphi, Emax, inflow, lfrom, lto, lcap, load, teeth)
end

struct State
    x::Matrix{Float64}            # (nu, T)
    p::Matrix{Float64}            # (ns, T)
    e::Matrix{Float64}            # (ns, T): stored energy at the start of step t
    f::Matrix{Float64}            # (nl, T)
end
State(s::System) = State(zeros(nunits(s), s.T), zeros(nstore(s), s.T), zeros(nstore(s), s.T), zeros(nlines(s), s.T))
Base.copy(a::State) = State(copy(a.x), copy(a.p), copy(a.e), copy(a.f))

function cost(s::System, st::State)
    c = 0.0
    @inbounds for t in 1:s.T, u in 1:nunits(s)
        c += s.ucost[u] * st.x[u, t]
    end
    return c
end

"Largest violation of balances, storage recursion, boxes."
function violation(s::System, st::State)
    v = 0.0
    for t in 1:s.T
        inj = -s.load[:, t]
        for u in 1:nunits(s)
            inj[s.unode[u]] += st.x[u, t]
            v = max(v, s.ulo[u, t] - st.x[u, t], st.x[u, t] - s.uhi[u, t])
        end
        for q in 1:nstore(s)
            inj[s.snode[q]] += st.p[q, t]
            v = max(v, s.splo[q] - st.p[q, t], st.p[q, t] - s.sphi[q], -st.e[q, t], st.e[q, t] - s.Emax[q])
            v = max(v, abs(st.e[q, mod1(t + 1, s.T)] - st.e[q, t] - s.inflow[q, t] + st.p[q, t]))
        end
        for l in 1:nlines(s)
            inj[s.lfrom[l]] -= st.f[l, t]
            inj[s.lto[l]] += st.f[l, t]
            v = max(v, abs(st.f[l, t]) - s.lcap[l])
        end
        v = max(v, maximum(abs, inj))
    end
    return v
end

"Number of positions along the trunk (chain: the nodes)."
ntrunk(s::System) = s.teeth > 0 ? s.teeth : s.N
"Trunk position of a node."
trunkpos(s::System, n) = (s.teeth > 0 && n > s.teeth) ? n - s.teeth : n

"""
Line changes when the units ids[1:n] (ordered by trunk position, contiguous positions, zero total) change by
delta(i): calls visit(line, change) and stops at the first `false`.
"""
@inline function walk_flows(visit::V, delta::D, s::System, ids, n) where {V,D}
    acc = 0.0        # injection change of the positions so far
    tacc = 0.0       # injection change of the current position's tooth
    prev = trunkpos(s, s.unode[ids[1]])
    @inbounds for i in 1:n
        nd = s.unode[ids[i]]
        j = trunkpos(s, nd)
        if j != prev
            if tacc != 0.0
                visit(s.teeth - 1 + prev, -tacc) || return false
                tacc = 0.0
            end
            for l in prev:j-1
                visit(l, acc) || return false
            end
            prev = j
        end
        d = delta(i)
        acc += d
        nd != j && (tacc += d)
    end
    tacc != 0.0 && return visit(s.teeth - 1 + prev, -tacc)
    return true
end

"Flows from the injections of units (and storage) at step t (chain or comb)."
function chain_flows!(s::System, st::State, t)
    nlines(s) == 0 && return st
    inj = [-s.load[n, t] for n in 1:s.N]
    for u in 1:nunits(s)
        inj[s.unode[u]] += st.x[u, t]
    end
    for q in 1:nstore(s)
        inj[s.snode[q]] += st.p[q, t]
    end
    acc = 0.0
    for j in 1:ntrunk(s)
        acc += inj[j]
        if s.teeth > 0
            acc += inj[s.teeth+j]
            st.f[s.teeth-1+j, t] = -inj[s.teeth+j]
        end
        j < ntrunk(s) && (st.f[j, t] = acc)
    end
    return st
end
