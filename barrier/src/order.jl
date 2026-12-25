# Elimination orders. The core takes any permutation; a good one has little fill and, above all, a low tree.

"Graph on the coordinates: i ~ j if a limit contains both. A: limits x coordinates."
function coordinate_graph(A::SparseMatrixCSC)
    B = SparseMatrixCSC(size(A)..., A.colptr, A.rowval, ones(length(A.nzval)))
    P = B' * B
    return [[i for i in view(P.rowval, nzrange(P, j)) if i != j] for j in 1:size(A, 2)]
end

"The lists of `coordinate_graph`, made when they are asked for; Ap, Ai: the rows of A."
struct Neighbours; A::SparseMatrixCSC{Float64,Int}; Ap::Vector{Int}; Ai::Vector{Int}; end
Base.getindex(G::Neighbours, j) = (o = Int[]; for z in nzrange(G.A, j); a = G.A.rowval[z]; append!(o, view(G.Ai, G.Ap[a]:G.Ap[a+1]-1)); end; filter!(!=(j), unique!(sort!(o))))

"Minimum degree among `which`; other coordinates are neighbours but are not eliminated. Ties: lowest height, then index."
function min_degree(adj, which=1:length(adj))
    G = Dict{Int,Set{Int}}(i => Set(adj[i]) for i in which)
    height = Dict{Int,Int}(i => 0 for i in which)
    alive = Set(which); order = Int[]
    buckets = Dict{Int,Set{Int}}()
    put(i) = push!(get!(() -> Set{Int}(), buckets, length(G[i])), i)
    foreach(put, which)
    lo = 0
    while !isempty(alive)
        while !haskey(buckets, lo) || isempty(buckets[lo]); lo += 1; end
        j = argmin(i -> (height[i], i), buckets[lo])
        delete!(buckets[lo], j); delete!(alive, j); push!(order, j)
        nb = G[j]
        for i in nb
            i in alive || continue
            delete!(buckets[length(G[i])], i)
            union!(G[i], nb); delete!(G[i], i); delete!(G[i], j)
            height[i] = max(height[i], height[j] + 1)
            put(i); lo = min(lo, length(G[i]))
        end
    end
    return order
end

"Nested dissection by coordinate bisection: pos (2, n); separators are the vertices of one half that touch the other."
function dissect(adj, pos, which=collect(1:length(adj)); leaf=12)
    n = length(adj); side = zeros(Int8, n); out = Int[]
    function rec(V)
        length(V) <= leaf && return min_degree_local(adj, V, out)
        best = nothing
        for ax in 1:2
            for q in (0.4, 0.45, 0.5, 0.55, 0.6)
                c = quantile(pos[ax, V], q)
                L = [v for v in V if pos[ax, v] <= c]; R = [v for v in V if pos[ax, v] > c]
                (isempty(L) || isempty(R)) && continue
                side[L] .= 1; side[R] .= 2
                sl = [v for v in L if any(w -> side[w] == 2, adj[v])]
                sr = [v for v in R if any(w -> side[w] == 1, adj[v])]
                side[V] .= 0
                S = length(sl) <= length(sr) ? sl : sr
                (best === nothing || length(S) < length(best[1])) && (best = (S, L, R))
            end
        end
        best === nothing && return min_degree_local(adj, V, out)
        S = Set(best[1])
        rec([v for v in best[2] if !(v in S)]); rec([v for v in best[3] if !(v in S)])
        min_degree_local(adj, collect(S), out)
        return
    end
    rec(collect(which))
    return out
end
min_degree_local(adj, V, out) = (append!(out, min_degree(adj, V)); nothing)

"Times in elimination order for a cycle 1..T: time 1 last, the rest by bisection."
function bisect_cycle(T)
    out = Int[]
    function rec(a, b)
        a > b && return
        m = (a + b) ÷ 2
        rec(a, m - 1); rec(m + 1, b); push!(out, m)
    end
    rec(2, T); push!(out, 1)
    return out
end

"""
Steps first, then the coupling coordinates (stored energies) by bisection in time. step[i]: the step of coordinate i;
couples[i]: it is a stored energy. The within-step order is minimum degree or dissection, whichever gives the lower tree.
"""
function time_order(adj, step, couples, pos=nothing)
    T = maximum(step)
    inner = [Int[] for _ in 1:T]; level = [Int[] for _ in 1:T]
    for i in eachindex(step); push!(couples[i] ? level[step[i]] : inner[step[i]], i); end
    # a step whose graph is that of the step before, shifted, gets the same order: minimum degree looks at the numbers of a step only to break ties
    here = zeros(Int, length(step)); count_ = zeros(Int, T); for i in eachindex(step); here[i] = (count_[step[i]] += 1); end
    seen(i) = sort!([(mod(step[j] - step[i], T), here[j]) for j in adj[i]]); same(a, b) = length(a) == length(b) && all(here[i] == here[j] && was[q] == seen(j) for (q, (i, j)) in enumerate(zip(a, b)))
    out = Int[]; last_ = Int[]; from = 0; was = Vector{Tuple{Int,Int}}[]      # was: seen by step `from`
    for t in 1:T
        isempty(inner[t]) && continue
        if pos === nothing && from > 0 && same(inner[from], inner[t]); append!(out, inner[t][last_])
        else
            o = pos === nothing ? min_degree(adj, inner[t]) : dissect(adj, pos, inner[t]); append!(out, o)
            from = t; was = pos === nothing ? seen.(inner[t]) : was; at = Dict(i => k for (k, i) in enumerate(inner[t])); last_ = [at[i] for i in o]
        end
    end
    for t in bisect_cycle(T); append!(out, level[t]); end
    return out
end

# ---- symbolic analysis

struct Symbolic
    perm::Vector{Int}                 # position -> coordinate
    parent::Vector{Int}               # elimination tree (positions, postordered)
    first::Vector{Int}                # the subtree of j is first[j]:j
    depth::Vector{Int}                # 1 at a root
    levels::Vector{Vector{Int}}
    Lp::Vector{Int}; Li::Vector{Int}  # pattern of L by columns, rows ascending, diagonal first
    Rp::Vector{Int}; Rj::Vector{Int}; Rpos::Vector{Int}   # pattern by rows (without the diagonal), and where in Lx
end

function etree(adjp)
    n = length(adjp); parent = zeros(Int, n); anc = zeros(Int, n)
    for k in 1:n, i0 in adjp[k]
        i = i0
        while i != 0 && i < k
            nx = anc[i]; anc[i] = k
            nx == 0 && (parent[i] = k)
            i = nx
        end
    end
    return parent
end

function analyse(adj, order)
    n = length(adj); isperm(order) && length(order) == n || error("order is not a permutation")
    ipos = invperm(order)
    relabel(ord, ip) = [sort!([ip[i] for i in adj[ord[k]]]) for k in 1:n]
    parent = etree(relabel(order, ipos))
    kids = [Int[] for _ in 1:n]; roots = Int[]
    for j in 1:n; parent[j] == 0 ? push!(roots, j) : push!(kids[parent[j]], j); end
    post = Int[]; stack = [(r, 1) for r in reverse(roots)]
    while !isempty(stack)
        (v, c) = pop!(stack)
        if c <= length(kids[v]); push!(stack, (v, c + 1)); push!(stack, (kids[v][c], 1)); else push!(post, v); end
    end
    perm = order[post]; ip = invperm(perm); ap = relabel(perm, ip)
    parent = etree(ap)
    fst = collect(1:n); depth = zeros(Int, n)
    for j in 1:n; p = parent[j]; p != 0 && (fst[p] = min(fst[p], fst[j])); end
    for j in n:-1:1; depth[j] = parent[j] == 0 ? 1 : depth[parent[j]] + 1; end
    pat = Vector{Vector{Int}}(undef, n); acc = [Int[] for _ in 1:n]
    for j in 1:n
        s = sort!(unique!(append!([i for i in ap[j] if i > j], acc[j]))); pat[j] = s
        acc[j] = Int[]
        parent[j] != 0 && append!(acc[parent[j]], (i for i in s if i != parent[j]))
    end
    Lp = ones(Int, n + 1); for j in 1:n; Lp[j+1] = Lp[j] + 1 + length(pat[j]); end
    Li = zeros(Int, Lp[end] - 1); cnt = zeros(Int, n)
    for j in 1:n
        Li[Lp[j]] = j; Li[Lp[j]+1:Lp[j+1]-1] .= pat[j]
        for i in pat[j]; cnt[i] += 1; end
    end
    Rp = cumsum(vcat(1, cnt)); Rj = zeros(Int, Rp[end] - 1); Rpos = similar(Rj); nxt = copy(Rp)
    for j in 1:n, p in Lp[j]+1:Lp[j+1]-1
        i = Li[p]; Rj[nxt[i]] = j; Rpos[nxt[i]] = p; nxt[i] += 1
    end
    levels = [Int[] for _ in 1:maximum(depth)]
    for j in 1:n; push!(levels[depth[j]], j); end
    return Symbolic(perm, parent, fst, depth, levels, Lp, Li, Rp, Rj, Rpos)
end

height(S::Symbolic) = length(S.levels)
"Multiply-adds of one factorisation, and of computing all directions once."
function op_counts(S::Symbolic)
    c = diff(S.Lp)
    return (factor = sum(abs2, c) / 2, directions = sum(float(c[i]) * S.depth[i] for i in eachindex(c)), nnzL = sum(c))
end
