# Directions of parts of the system instead of the full elimination tree of the year (theory/NEXT_EXPERIMENTS.md X5, theory/reviews/02 §3).
# With M = sum_a r_a^2/(b_a+k) a_a a_a' of the round, one pass is
#   steps   for every step t the conjugate directions of M among that step's coordinates, all levels held (own elimination tree); the steps
#           touch disjoint limits and run side by side;
#   chains  for every node with stores the conjugate directions of what is left of M for the levels of these stores when the other coordinates
#           of each step answer with least energy ("followers"): a cyclic block-tridiagonal matrix over the year, nested dissection in time.
# Everything here is a function of r and of fixed data, so every draw is a heat bath of pi_r, whatever the answer looks like: an incomplete or
# inaccurate answer costs speed, never exactness (the distances move by A w of the w that is used).
# A level acts on a step only through its difference d = e(t) - e(t+1), and on its own two limits. So the answer of step t to one unit of d is
# all that is needed per store. The answers of up to NB stores are held at a time: memory O(NB N T).
# reach h: followers are the coordinates of the nodes within h hops of the store's node over lines and links (a link needs both ends there),
# h >= 99: of the whole step.
# Random reach (`RandomReach`): in every pass each store node draws the reach of its own chains from seed, round, pass and node (key pass
# (1 << 26) + pass, index node), never from the state. So every direction is still a function of r and of independent random numbers, and every
# draw stays an exact heat bath. A node with a finite class uses its prebuilt group (one node, own follower plan); the nodes that drew 99 are
# merged into full groups of up to NB stores. Order of the groups in a pass: the finite ones by node, then the full ones by node.
#
# Positions (Plan of `LocalPlan`): step by step the step's coordinates and limits in the order of the step's own plan (all steps have the same
# matrix, checked), then store by store the levels, and the two limits of each level.

"Cyclic chain of T steps with b levels each: elimination by bisection in time."
struct TimeTree
    b::Int; T::Int; S::Symbolic
    t::Vector{Int}; q::Vector{Int}                        # position -> step, store
    from::Vector{Int}; to::Vector{Int}                    # steps whose levels direction j moves
    own::Array{Int,3}; next::Array{Int,3}                 # place in L of (t,q)-(t,p) and (t,q)-(t+1,p)
end
function TimeTree(b, T)
    T >= 3 || error("a chain needs at least 3 steps")
    id(t, q) = (mod1(t, T) - 1) * b + q
    S = analyse([[id(s, p) for s in t-1:t+1 for p in 1:b if (s, p) != (t, q)] for t in 1:T for q in 1:b], [id(t, q) for t in bisect_cycle(T) for q in 1:b])
    ip = invperm(S.perm); t = [fld1(i, b) for i in S.perm]; q = [mod1(i, b) for i in S.perm]
    at(i, j) = (c = min(i, j); r = max(i, j); S.Lp[c] - 1 + searchsortedfirst(view(S.Li, S.Lp[c]:S.Lp[c+1]-1), r))
    ext(f) = [f(view(t, S.first[j]:j)) for j in eachindex(t)]
    return TimeTree(b, T, S, t, q, ext(minimum), ext(maximum), [at(ip[id(s, i)], ip[id(s, p)]) for i in 1:b, p in 1:b, s in 1:T], [at(ip[id(s, i)], ip[id(s + 1, p)]) for i in 1:b, p in 1:b, s in 1:T])
end

"The stores of one node: stores o+1, ..., o+b of their group."
struct StoreNode; node::Int; o::Int; tree::TimeTree; end
"Stores whose answers are computed together. With followers anywhere: up to NB stores of several nodes; else those of one node, with a plan of their own."
struct Group
    nodes::Vector{StoreNode}; stores::Vector{Int}
    full::Bool; pl::Plan                                  # of the followers alone
    F::Vector{Int}; R::Vector{Int}                        # their coordinates and all limits that move, as positions within a step
    g::Vector{Vector{Tuple{Int,Float64}}}                 # per store: change of the limits (index into R) for one unit of d
end

"Reach drawn per node and pass from `reach` (hops; 99: anywhere), probability proportional to (b of the smallest / b)^a, b the limits a node's directions touch."
struct RandomReach; reach::Vector{Int}; a::Float64; end
Base.show(io::IO, r::RandomReach) = print(io, "r", isinteger(r.a) ? Int(r.a) : r.a)
"`99` or `r0.5`: a fixed reach, or the random one with that exponent over the reaches 2, 4, 8, anywhere (scripts)"
parse_reach(s) = startswith(s, "r") ? RandomReach([2, 4, 8, 99], parse(Float64, s[2:end])) : parse(Int, s)

"The classes of a random reach that are kept, and what each store node needs for each of them."
struct Classes
    reach::Vector{Int}; b::Vector{Float64}; prob::Vector{Float64}
    node::Vector{Int}                                     # the store nodes
    group::Matrix{Group}                                  # (class, store node): that node alone at that reach
end

struct LocalPlan
    pl::Plan                                              # positions and limits of the whole system; no elimination tree
    T::Int; nx::Int; mx::Int; reach::Union{Int,RandomReach}      # nx, mx: coordinates and limits per step
    step::Plan; groups::Vector{Group}                     # the groups of a pass; random reach: all of `random.group`
    random::Union{Nothing,Classes}
    ops::NamedTuple                                       # multiply-adds per round: factorisation and directions, of steps and chains
    kink::Vector{Float64}; inflow::Vector{Float64}        # form without burning: the density has the factor exp(kink |d|) per store and step; else empty
end

"Node of every coordinate of a step (0: a link) and hops between nodes over lines and links, read off the dump limits: dump = own - outflow."
function step_graph(A1, kind1)
    dump = findall(==(:dump), kind1); N = length(dump); D = A1[dump, :]; line = vec(sum(abs, A1[findall(==(:line), kind1), :]; dims=1)) .> 0; n = size(A1, 2)
    at = zeros(Int, n); ends = [Int[] for _ in 1:n]; hop = fill(99, N, N); for i in 1:N; hop[i, i] = 0; end
    for j in 1:n
        I, V = findnz(D[:, j])
        if line[j]; own = I[argmin(V)]; at[j] = own; for i in I; i != own && (hop[i, own] = hop[own, i] = 1); end
        elseif length(I) == 2; ends[j] = I; hop[I[1], I[2]] = hop[I[2], I[1]] = 1
        else at[j] = only(I); end
    end
    for k in 1:N, i in 1:N, j in 1:N; hop[i, j] = min(hop[i, j], hop[i, k] + hop[k, j]); end
    return at, ends, hop
end

function LocalPlan(sys, P::Polytope; reach=99)
    T = sys.T; n, m = ncoord(P), nlimit(P); ns = length(sys.stores); A = P.A
    lev = falses(n); for s in sys.stores; lev[s] .= true; end
    X = reshape(findall(!, lev), :, T); nx = size(X, 1); stepof = zeros(Int32, n); for t in 1:T, j in view(X, :, t); stepof[j] = t; end
    all(sys.lines[q].lev == sys.stores[q] for q in 1:ns) || error("stores and store lines in different orders")
    place = zeros(Int32, m)                                # step of every limit; -1: a level's own
    for S in sys.lines, t in 1:T; place[S.lim[1:2, t]] .= -1; for a in S.lim[3:end, t]; a > 0 && (place[a] = t); end; end
    has = falses(m)
    for j in 1:n, z in nzrange(A, j); t = stepof[j]; t == 0 && continue; a = A.rowval[z]; place[a] in (0, t) || error("limit $a lies in two steps"); place[a] = t; has[a] = true; end
    all(!=(0), place) || error("a limit of levels only that belongs to no store")
    rows = [Int[] for _ in 1:T]; for h in (true, false), a in 1:m; place[a] > 0 && has[a] == h && push!(rows[place[a]], a); end      # limits without a coordinate of the step last
    mx = length(rows[1]); m0 = count(has[rows[1]]); A1 = A[rows[1], X[:, 1]]; G1 = A[rows[1], [z[1] for z in sys.stores]]; g1 = [G1[:, q] for q in 1:ns]; row = zeros(Int32, m); for r in rows; row[r] .= eachindex(r); end
    acts(j, t, s) = sort!([(Int(row[A.rowval[z]]), s * A.nzval[z]) for z in nzrange(A, j) if place[A.rowval[z]] == t]); gq = [acts(sys.stores[q][1], 1, 1.0) for q in 1:ns]      # a level on the limits of step t
    like(i, j) = (r = nzrange(A, i); o = nzrange(A, j); length(r) == length(o) && (all(row[A.rowval[p]] == row[A.rowval[q]] && A.nzval[p] == A.nzval[q] for (p, q) in zip(r, o)) || acts(i, stepof[i], 1.0) == acts(j, stepof[j], 1.0)))      # two coordinates at the same place of their steps
    for t in 1:T
        length(rows[t]) == mx && all(i -> like(X[i, 1], X[i, t]) && P.c[X[i, t]] == P.c[X[i, 1]], 1:nx) || error("step $t differs from step 1")
        for q in 1:ns; e = sys.stores[q]; T > 1 && (acts(e[t], t, 1.0) == gq[q] && acts(e[mod1(t + 1, T)], t, -1.0) == gq[q] || error("store $q acts on step $t by more than the change of its level")); end
    end
    for (q, S) in enumerate(sys.lines), t in 1:T; (A[S.lim[1, t], S.lev[t]], A[S.lim[2, t], S.lev[t]]) == (1.0, -1.0) || error("level limits of store $q"); end
    first_ = X[:, 1]; order = invperm(sortperm(first_))[[searchsortedfirst(first_, j) for j in sys.order if stepof[j] == 1]]
    sub(r, c) = Polytope(A1[r, c], zeros(length(r)), P.c[first_[c]], P.b[rows[1][r]], P.beta)
    st = Plan(sub(1:m0, 1:nx); order); sperm = vcat(st.lperm, m0+1:mx); spos = invperm(sperm); xpos = invperm(st.S.perm)
    perm = zeros(Int, n); lperm = zeros(Int, m); for t in 1:T; for i in 1:nx; perm[(t-1)*nx+i] = X[st.S.perm[i], t]; end; for a in 1:mx; lperm[(t-1)*mx+a] = rows[t][sperm[a]]; end; end
    for q in 1:ns, t in 1:T; l = (q - 1) * T + t; perm[nx*T+l] = sys.stores[q][t]; lperm[mx*T+2l-1:mx*T+2l] .= sys.lines[q].lim[1:2, t]; end
    isperm(perm) && isperm(lperm) || error("positions"); e_ = Int[]
    pl = Plan(P, Symbolic(perm, e_, e_, e_, Vector{Int}[], e_, e_, e_, e_, e_), lperm, e_, e_, Float64[], P.a0[lperm], P.b[lperm], P.beta .* P.c[perm], e_, e_, e_, e_, e_, e_, year_matrix(sys, A, rows, X, sperm, xpos))
    # groups
    trees = Dict{Int,TimeTree}(); nodes = sort(unique(S.node for S in sys.lines)); mine(v) = [q for q in 1:ns if sys.lines[q].node == v]
    gs(q, where_) = [(where_[spos[a]], v) for (a, v) in zip(findnz(g1[q])...)]
    tree(b) = get!(() -> TimeTree(b, T), trees, b); Fa, Ra = collect(1:nx), collect(1:mx)
    whole(v) = (s = mine(v); length(s) <= NB || error("$(length(s)) stores at node $v"); Group([StoreNode(v, 0, tree(length(s)))], s, true, st, Fa, Ra, [gs(q, Ra) for q in s]))
    graph = Ref{Any}(nothing)
    function ball(v, h)                                   # the group of node v with followers within h hops
        h >= 99 && return whole(v)
        graph[] === nothing && (graph[] = step_graph(A1, sys.kind[rows[1]])); at, ends, hop = graph[]
        s = mine(v); b = length(s); b <= NB || error("$b stores at node $v"); near(i) = hop[i, v] <= h
        c = [j for j in st.S.perm if (at[j] > 0 ? near(at[j]) : all(near, ends[j]))]                    # in the order of the step's plan
        r = sort(unique(findnz(A1[:, c])[1])); p = Plan(sub(r, c); order=collect(1:length(c)))
        extra = setdiff(unique(a for q in s for a in findnz(g1[q])[1]), r); R = spos[vcat(r[p.lperm], extra)]; inR = zeros(Int, mx); inR[R] .= eachindex(R)
        return Group([StoreNode(v, 0, tree(b))], s, false, p, xpos[c[p.S.perm]], R, [gs(q, inR) for q in s])
    end
    random = nothing; weight = Float64[]                  # of every group: the probability of its class
    if reach isa RandomReach
        hs = sort(unique(min.(reach.reach, 99))); all_ = [ball(v, h) for h in hs, v in nodes]
        b = [sum(length(G.R) for G in all_[i, :]) / length(nodes) for i in eachindex(hs)]
        keep = [length(hs)]; for i in length(hs)-1:-1:1; b[first(keep)] > 1.1b[i] && pushfirst!(keep, i); end      # within 10 %: the larger reach stands for both
        w = (b[keep[1]] ./ b[keep]) .^ reach.a; random = Classes(hs[keep], b[keep], w ./ sum(w), nodes, all_[keep, :])
        groups = vec(random.group); weight = repeat(random.prob, length(nodes))
    elseif reach >= 99; groups = full_groups([whole(v) for v in nodes])
    else; groups = [ball(v, reach) for v in nodes]
    end
    isempty(weight) && (weight = ones(length(groups)))
    o = op_counts(st.S); rowlen = nnz(A1) / m0
    dirs(p::Plan) = op_counts(p.S).directions + sum(diff(p.offd)) * rowlen
    answer(G) = T * length(G.stores) * (2op_counts(G.pl.S).nnzL + 2length(G.pl.Ai) + length(G.R))
    touched(G) = sum(length(G.R) * sum(min(v.tree.to[j] - v.tree.from[j] + 2, T) for j in eachindex(v.tree.t)) + 2sum(j - v.tree.S.first[j] + 1 for j in eachindex(v.tree.t)) for v in G.nodes)
    each = zip(weight, groups)                            # expected values under the classes' probabilities
    ops = (step_factor=T * o.factor, step_directions=T * dirs(st), step_touched=float(T * st.offd[end]), height=height(st.S),
           chain_factor=sum(G.full ? 0.0 : w * T * op_counts(G.pl.S).factor for (w, G) in each; init=0.0) + sum(w * op_counts(v.tree.S).factor for (w, G) in each for v in G.nodes; init=0.0),
           answers=float(sum(w * answer(G) for (w, G) in each; init=0.0)), chain_touched=float(sum(w * touched(G) for (w, G) in each; init=0.0)))
    net = any(S.kink != 0 for S in sys.lines)
    return LocalPlan(pl, T, nx, mx, reach, st, groups, random, ops, net ? [-P.beta * S.kink for S in sys.lines] : Float64[], net ? [S.inflow for S in sys.lines] : Float64[])
end

"The entries of one step for the products of a LocalPlan; the steps are the same (checked there). sperm: position -> limit of a step (index into rows), xpos: coordinate of a step -> position"
function year_matrix(sys, A, rows, X, sperm, xpos)
    T = sys.T; nx = size(X, 1); mx = length(sperm); ns = length(sys.stores)
    function step_rows(t)                                 # the coordinates in the order of the polytope
        c = vcat(X[:, t], [s[t] for s in sys.stores], T > 1 ? [s[mod1(t + 1, T)] for s in sys.stores] : Int[]); code = vcat(xpos, nx+1:nx+length(c)-nx); o = sortperm(c); B = permutedims(A[rows[t][sperm], c[o]]); return Rows(B.colptr, code[o][B.rowval], B.nzval)
    end
    R = step_rows(1); B = SparseMatrixCSC(nx + 2ns, mx, Int.(R.p), Int.(R.i), copy(R.v)); for a in 1:mx; r = nzrange(B, a); o = sortperm(B.rowval[r]); B.rowval[r] .= B.rowval[r][o]; B.nzval[r] .= B.nzval[r][o]; end
    Q = permutedims(B); part(c) = (r = Q.colptr[first(c)]:Q.colptr[last(c)+1]-1; Rows(Q.colptr[first(c):last(c)+1] .- (first(r) - 1), Q.rowval[r], Q.nzval[r]))
    nnz(A) == T * length(R.v) + 2ns * T || error("a level limit with other coordinates")
    return Year(T, nx, mx, ns, (R, step_rows(T)), part(1:nx), part(nx+1:nx+ns), part(nx+ns+1:nx+2ns), -1.0, Ref{Any}(nothing))
end

"Groups of one node with followers anywhere, merged in their order into groups of up to NB stores."
function full_groups(one)
    groups = Group[]; i = 1
    while i <= length(one)
        j = i; n = length(one[i].stores)
        while j < length(one) && n + length(one[j+1].stores) <= NB; j += 1; n += length(one[j].stores); end
        part = view(one, i:j); o = cumsum([0; [length(G.stores) for G in part]])
        push!(groups, Group([StoreNode(G.nodes[1].node, o[l], G.nodes[1].tree) for (l, G) in enumerate(part)], reduce(vcat, [G.stores for G in part]), true, one[i].pl, one[i].F, one[i].R, reduce(vcat, [G.g for G in part])))
        i = j + 1
    end
    return groups
end

"The class of every store node in this pass: a function of seed, round, pass and node."
draw_classes(seed, round, pass, R::Classes) = (c = cumsum(R.prob); [min(searchsortedfirst(c, rand(keyed(seed, round, (1 << 26) + pass, v))), length(c)) for v in R.node])

"The groups of this pass."
function pass_groups(C::Chain, lp::LocalPlan)
    R = lp.random; R === nothing && return lp.groups
    drawn = [R.group[c, i] for (i, c) in enumerate(draw_classes(C.seed, C.round, C.pass, R))]
    return vcat(filter(G -> !G.full, drawn), full_groups(filter(G -> G.full, drawn)))
end

"Positions, limits and costs only: what the moves of pi itself, the records and the recomputation of the distances use."
function bare_plan(P::Polytope, perm, lperm)
    ip = invperm(perm); At = sparse(P.A'); Ap = [1]; Ai = Int[]; Av = Float64[]; e = Int[]
    sizehint!(Ai, nnz(At)); sizehint!(Av, nnz(At))
    for a in lperm; for q in nzrange(At, a); push!(Ai, ip[At.rowval[q]]); push!(Av, At.nzval[q]); end; push!(Ap, length(Ai) + 1); end
    return Plan(P, Symbolic(perm, e, e, e, Vector{Int}[], e, e, e, e, e), lperm, Ap, Ai, Av, P.a0[lperm], P.b[lperm], P.beta .* P.c[perm], e, e, e, e, e, e)
end

"Per task: right-hand sides (NB, coordinates), the levels of a direction (NB, steps + 1), and a factor for followers of finite reach."
struct Scratch
    V::Matrix{Float64}; E::Matrix{Float64}
    Mx::Vector{Float64}; Lx::Vector{Float64}; dropped::Vector{Bool}; row::Vector{Float64}
    P::Matrix{Float64}; off::Vector{Int}; cnt::Vector{Int}; s::Vector{Float64}      # a line by steps: sums, places, numbers of large terms, slopes
    tests::Matrix{Int}                                    # (accepted, tested) by the number of steps moved (`bin`); form without burning
end

mutable struct Local <: Directions
    lp::LocalPlan
    steps::Vector{Chain}                                  # one per step, on the step's part of the state
    pool::Vector{Chain}                                   # per task: what the steps use in turn (M, blocks of directions, work)
    scratch::Vector{Scratch}; work::Vector{Work}          # per task, for the chains
    Y::Vector{Float64}; Z::Vector{Float64}                # answers: (followers, store, step), (limits, store, step)
    c::Matrix{Float64}                                    # (store, step + T (group's store)): slope of log pi_r along an answer; see answer!
    H::Array{Float64,3}                                   # energies of the answers (store, store, step)
    cM::Vector{Vector{Float64}}; cL::Vector{Vector{Float64}}; cdrop::Vector{Vector{Bool}}      # chains of a group, by node
    moved::Matrix{Float64}                                # (store, step): sum of the draws in units of d, for the followers' coordinates
    roots::Vector{Int}                                    # chain!: the subtrees
    time::Vector{Float64}                                 # seconds: factors of the steps, their draws, answers, factors of the chains, their draws, coordinates
    sizes::NTuple{4,Int}                                  # of Y, Z, and per task of directions and of lines (`room!`)
end

function Chain(lp::LocalPlan, x0; k=8, seed=1, ntask=Threads.nthreads(), shifts=Vector{Float64}[])
    pl, T, st = lp.pl, lp.T, lp.step; n, m = length(pl.bc), length(pl.a0); x = x0[pl.S.perm]; k isa Number || error("one k for all limits"); nx, m0 = lp.nx, length(st.a0)
    all(==(0.0), pl.b) || error("local directions: b = 0 only"); ks = fill(float(k), m); q = pl.b .+ ks; e = Int[]
    sh = Shifts(pl, shifts); wk = [Work(Float64[], Float64[], zeros(z == 1 ? maximum(s -> length(s.a), sh; init=0) : 0), 0, 0, 0, Envelope(), 0.0) for z in 1:ntask]      # for the shifts, made by the first task
    C = Chain(pl, ks, q, float(k), seed, 0, 0, x, zeros(m), zeros(m), Float64[], Float64[], Bool[], Float64[], Float64[], false, ntask, wk, Vector{UnitRange{Int}}[],
              sh, 0, 0, e, e, zeros(0, 0), zeros(0, 0), e, e, Vector{Float64}[], 0.0, zeros(3), nothing)
    slack!(C.u, pl, x, ntask); minimum(C.u) > 0 || error("the start is not interior: smallest distance $(minimum(C.u))")
    part(v, o, len) = unsafe_wrap(Array, pointer(v, o + 1), len)                  # a window of the state; C keeps the state alive
    one_ = stepchain(st, k)                                                        # symbolic parts, shared by all steps
    steps = [Chain(st, part(C.k, (t - 1) * lp.mx, m0), part(C.q, (t - 1) * lp.mx, m0), float(k), mix(UInt64(seed) * 0x9e3779b97f4a7c15 + UInt64(t)), 0, 0, part(C.x, (t - 1) * nx, nx), part(C.u, (t - 1) * lp.mx, m0), part(C.r, (t - 1) * lp.mx, m0),
                   Float64[], zeros(length(st.S.Li)), zeros(Bool, nx), Float64[], Float64[], false, 1, Work[], one_.chunks, Shift[], 0, 0, one_.head, one_.slot, zeros(0, 0), zeros(0, 0), e, one_.rest, Vector{Float64}[], 0.0, zeros(3), nothing) for t in 1:T]
    pool = [stepchain(st, k) for _ in 1:ntask]
    big = [G.pl for G in lp.groups if !G.full]; nl = maximum(length(p.S.Li) for p in big; init=0); nb = maximum(length(p.bc) for p in big; init=0)
    ne = maximum(length(v.tree.t) for G in lp.groups for v in G.nodes; init=1); nr = maximum(length(G.R) for G in lp.groups; init=0); nf = maximum(length(G.F) for G in lp.groups; init=0)
    scr = [Scratch(zeros(NB, nx), zeros(NB, T + 1), zeros(nl), zeros(nl), zeros(Bool, nb), zeros(max(nb, ne)), zeros(10, T + 1), zeros(Int, T + 1), zeros(Int, T + 1), zeros(T + 1), zeros(Int, 2, NBIN)) for _ in 1:ntask]; ng = maximum(length(G.stores) for G in lp.groups; init=0)
    mn = maximum(length(G.nodes) for G in lp.groups; init=0)
    if lp.random !== nothing; q = min(NB, length(unique(q for G in lp.groups for q in G.stores))); ng = max(ng, q); mn = max(mn, min(q, length(lp.random.node))); end      # a merged group
    nc = maximum(length(v.tree.S.Li) for G in lp.groups for v in G.nodes; init=0)
    C.loc = Local(lp, steps, pool, scr, [Work(Float64[], Float64[], Float64[], 0, 0, 0, Envelope(), 0.0) for _ in 1:ntask], Float64[], Float64[], zeros(ng, T), zeros(ng, ng, T),
                  [zeros(nc) for _ in 1:mn], [zeros(nc) for _ in 1:mn], [zeros(Bool, ne) for _ in 1:mn], zeros(ng, T), Int[], zeros(6), (nf * ng * T, nr * ng * T, ne, T * nr + 2ne))
    return C
end
"The large arrays of the line draws, made at the first pass: the Gaussian rounds (cg.jl) use the steps' factors only, and per task these take several times the state."
function room!(L::Local)
    y, z, ne, n = L.sizes; (length(L.Y), length(L.Z)) == (y, z) && all(W -> length(W.w) == ne && length(W.rho) == n, L.work) && return
    L.Y, L.Z = zeros(y), zeros(z); for W in L.work; W.w = zeros(ne); W.rho = zeros(n); resize!(W.env.big, n); end
end
"A chain on the step's own polytope moved to an interior point of its own: only for the symbolic parts and the work arrays."
stepchain(st::Plan, k) = Chain(Plan(st.P, st.S, st.lperm, st.Ap, st.Ai, st.Av, ones(length(st.a0)), st.b, st.bc, st.la, st.lb, st.asm_ptr, st.asm, st.offw, st.offd), zeros(length(st.bc)); k, ntask=1)

function local_pass!(C::Chain, L::Local)
    lp = L.lp; T = lp.T; tm = L.time
    tm[1] += @elapsed run_chunks(min(C.ntask, T), T) do t, z
        D = L.steps[t]; B = L.pool[z]; D.p = C.p; D.round = C.round; D.pass = C.pass - 1
        D.Mx = B.Mx; D.rows = B.rows; D.BW = B.BW; D.BD = B.BD; D.work = B.work; D.lost = factor!(D)
    end
    for D in L.steps; C.lost += D.lost; end
    tm[2] += @elapsed run_chunks(min(C.ntask, T), T) do t, z
        D = L.steps[t]; B = L.pool[z]; D.BW = B.BW; D.BD = B.BD; D.work = B.work; pass!(D)
    end
    for G in pass_groups(C, lp)
        prepare!(C, L, G)
        tm[5] += @elapsed for (i, v) in enumerate(G.nodes); chain!(C, L, G, v, L.cL[i]); end
        tm[6] += @elapsed run_chunks(min(C.ntask, T), T) do t, _; follow!(C, L, G, t); end
    end
    return C
end

"The answers of a group and the factors of its chains: functions of r only."
function prepare!(C::Chain, L::Local, G::Group)
    T = L.lp.T; room!(L); L.moved .= 0
    L.time[3] += @elapsed run_chunks(min(C.ntask, T), T) do t, z; answer!(C, L, G, t, L.scratch[z]); end
    L.time[4] += @elapsed run_chunks(min(C.ntask, length(G.nodes)), length(G.nodes)) do i, z; chain_factor!(C, L, G, G.nodes[i], L.cM[i], L.cL[i], L.cdrop[i], L.scratch[z].row); end
    for (i, v) in enumerate(G.nodes); C.lost += count(view(L.cdrop[i], eachindex(v.tree.t))); end
end

"y = -M_FF^-1 A_F' H g for every store of the group at step t, z = g + A_F y; also z'H z' within nodes and the slope beta c.y + r.z."
function answer!(C::Chain, L::Local, G::Group, t, Q::Scratch)
    pl = G.pl; S = pl.S; R = G.R; nF, nR, m0, ng = length(G.F), length(R), length(pl.a0), length(G.stores); ox, ou = (t - 1) * L.lp.nx, (t - 1) * L.lp.mx; V = Q.V; r = C.r; k = C.p
    Ap, Ai, Av = pl.Ap, pl.Ai, pl.Av
    if G.full; Lx = L.steps[t].Lx
    else
        Lx = Q.Lx; Mx = Q.Mx; @inbounds for i in 1:length(S.Li); Mx[i] = 0.0; end
        @inbounds for a in 1:m0
            h = r[ou+R[a]]^2 / k; z = pl.asm_ptr[a]
            for q in Ap[a]:Ap[a+1]-1; hv = h * Av[q]; for p in q:Ap[a+1]-1; Mx[pl.asm[z]] += hv * Av[p]; z += 1; end; end
        end
        factor_rows!(S, Mx, Lx, Q.dropped, 1:nF, Q.row)
    end
    @inbounds begin
        for i in 1:nF, q in 1:NB; V[q, i] = 0.0; end
        for q in 1:ng, (a, g) in G.g[q]; a <= m0 || continue
            h = r[ou+R[a]]^2 / k * g; for z in Ap[a]:Ap[a+1]-1; V[q, Ai[z]] += h * Av[z]; end
        end
        for j in 1:nF                                     # L v = b
            o = NB * (j - 1); any_ = false; Base.Cartesian.@nexprs 8 q -> (any_ |= V[o+q] != 0.0); any_ || continue
            d = 1 / Lx[S.Lp[j]]; Base.Cartesian.@nexprs 8 q -> (s_q = V[o+q] * d; V[o+q] = s_q)
            for p in S.Lp[j]+1:S.Lp[j+1]-1; l = -Lx[p]; i = NB * (S.Li[p] - 1); Base.Cartesian.@nexprs 8 q -> (V[i+q] = muladd(l, s_q, V[i+q])); end
        end
        for j in nF:-1:1                                  # L'y = v
            o = NB * (j - 1); Base.Cartesian.@nexprs 8 q -> (s_q = V[o+q])
            for p in S.Lp[j]+1:S.Lp[j+1]-1; l = -Lx[p]; i = NB * (S.Li[p] - 1); Base.Cartesian.@nexprs 8 q -> (s_q = muladd(l, V[i+q], s_q)); end
            d = 1 / Lx[S.Lp[j]]; Base.Cartesian.@nexprs 8 q -> (V[o+q] = s_q * d)
        end
        Y, Z = L.Y, L.Z; oy, oz = nF * ng * (t - 1), nR * ng * (t - 1)
        for q in 1:ng; s = 0.0; for i in 1:nF; y = -V[q, i]; Y[oy+nF*(q-1)+i] = y; s += y * C.pl.bc[ox+G.F[i]]; end; L.c[q, t] = s; end
        for a in 1:m0
            Base.Cartesian.@nexprs 8 q -> (s_q = 0.0)
            for z in Ap[a]:Ap[a+1]-1; l = -Av[z]; i = NB * (Ai[z] - 1); Base.Cartesian.@nexprs 8 q -> (s_q = muladd(l, V[i+q], s_q)); end
            Base.Cartesian.@nexprs 8 q -> (q <= ng && (Z[oz+nR*(q-1)+a] = s_q))
        end
        for q in 1:ng; o = oz + nR * (q - 1); for a in m0+1:nR; Z[o+a] = 0.0; end; for (a, g) in G.g[q]; Z[o+a] += g; end; end
        for v in G.nodes, i in v.o+1:v.o+v.tree.b
            o = oz + nR * (i - 1); s = 0.0
            if G.full; @simd for a in 1:nR; s += r[ou+a] * Z[o+a]; end; else; for a in 1:nR; s += r[ou+R[a]] * Z[o+a]; end; end
            L.c[i, t] += s
            for p in i:v.o+v.tree.b
                e = oz + nR * (p - 1); s = 0.0
                if G.full; @simd for a in 1:nR; s += r[ou+a]^2 * Z[o+a] * Z[e+a]; end; else; for a in 1:nR; s += r[ou+R[a]]^2 * Z[o+a] * Z[e+a]; end; end
                L.H[i, p, t] = L.H[p, i, t] = s / k
            end
        end
    end
    return
end

"The position of level (store q, step t) and of its lower limit."
level_at(lp::LocalPlan, q, t) = lp.nx * lp.T + (q - 1) * lp.T + t
limit_at(lp::LocalPlan, q, t) = lp.mx * lp.T + 2 * ((q - 1) * lp.T + t) - 1

"M of the levels of one node with the followers eliminated, and its factor"
function chain_factor!(C::Chain, L::Local, G::Group, v::StoreNode, M, Lx, dropped, row)
    K = v.tree; T, b, o = K.T, K.b, v.o; H = L.H
    @inbounds begin
        for i in eachindex(K.S.Li); M[i] = 0.0; end
        for t in 1:T, i in 1:b
            s = t == 1 ? T : t - 1; a = limit_at(L.lp, G.stores[o+i], t)
            for p in 1:i; M[K.own[i, p, t]] = H[o+i, o+p, t] + H[o+i, o+p, s]; end
            M[K.own[i, i, t]] += (C.r[a]^2 + C.r[a+1]^2) / C.p
            for p in 1:b; M[K.next[i, p, t]] = -H[o+i, o+p, t]; end
        end
    end
    return factor_rows!(K.S, M, Lx, dropped, eachindex(K.t), row)
end

const SPAWN, LONG = 20000, 40000                          # limits touched: below SPAWN per task a tree is not split over the tasks; above LONG a single line is
"""
All directions of one node's stores. Intervals that do not contain each other touch disjoint steps, so the order matters only from an interval to
those inside it: first the long intervals (single lines split over the tasks), then subtrees side by side, each one depth first, which keeps
the answers of its steps in the cache.
"""
function chain!(C::Chain, L::Local, G::Group, v::StoreNode, Lx)
    K = v.tree; S = K.S; n = length(K.t); nR = length(G.R); nt = K.T * nR * height(S) < SPAWN * C.ntask ? 1 : C.ntask; cut = cld(K.T, nt); len(j) = K.to[j] - K.from[j] + 1
    nt == 1 && (for j in n:-1:1; chain_move!(C, L, G, v, Lx, j, 1, 1); end; return)
    roots = L.roots; empty!(roots)
    for j in n:-1:1
        if len(j) > cut; chain_move!(C, L, G, v, Lx, j, 1, len(j) * nR > LONG ? nt : 1); elseif len(S.parent[j]) > cut; push!(roots, j); end
    end
    next = Threads.Atomic{Int}(1)
    @sync for z in 1:nt
        Threads.@spawn while (i = Threads.atomic_add!(next, 1)) <= length(roots); for j in roots[i]:-1:S.first[roots[i]]; chain_move!(C, L, G, v, Lx, j, z, 1); end; end
    end
    return
end

# The form without burning (real.jl): d = change of the level less the inflow, and pi = (linear polytope density) x prod exp(a |d|), a = `kink` per
# store (> 0 where dumping is dearer than storing). The line draws are for the linear density, exact given r; the kinks are an acceptance test of the
# drawn point. Steps' directions hold all d: no test.
netto(C::Chain, lp::LocalPlan, q, t) = C.x[level_at(lp, q, t == lp.T ? 1 : t + 1)] - C.x[level_at(lp, q, t)] - lp.inflow[q]
"change of the sum of a |d| if the levels of node v move by h E"
function kink_change(C::Chain, L::Local, G::Group, v::StoreNode, E, steps, h)
    lp = L.lp; s = 0.0
    @inbounds for p in 1:v.tree.b
        q = G.stores[v.o+p]; a = lp.kink[q]; a == 0 && continue
        for t in steps; y = h * (E[p, t+1] - E[p, t]); y == 0 && continue; d = netto(C, lp, q, t); s += a * (abs(d + y) - abs(d)); end
    end
    return s
end
"the sum itself; for the tests"
kink_total(C::Chain, L::Local) = sum(a * abs(netto(C, L.lp, q, t)) for (q, a) in enumerate(L.lp.kink) for t in 1:L.lp.T)

"Steps that direction j moves: one more than levels, or the whole cycle."
moved_steps(K::TimeTree, j) = K.from[j] == 1 ? (1:K.T) : (K.from[j]-1:K.to[j])

"Levels of direction j into E (store, step); E[:, T+1] repeats step 1"
function levels!(E, w, K::TimeTree, Lx, j)
    f = K.S.first[j]; column!(w, 1 - f, K.S, Lx, j)
    @inbounds for i in f:j; E[K.q[i], K.t[i]] = w[i-f+1]; end
    @inbounds for q in 1:K.b; E[q, K.T+1] = E[q, 1]; end
end

const TMAX = 8.0                                          # the series holds for |t| <= TMAX; the draws are of order 1, as w'Mw = 1. Beyond it every limit is evaluated.

"One step's limits on a line: rho = A w / u to rho[o+1:...], then its sums, and the step's part of the slope of log pi_r."
function line_part!(C::Chain, L::Local, G::Group, v::StoreNode, E, Q::Scratch, W::Work, i, t)
    nR = length(G.R); n = (i - 1) * nR; ng = length(G.stores); Z = L.Z; u = C.u; ou = (t - 1) * L.lp.mx; rho = W.rho; R = G.R; s = 0.0
    @inbounds begin
        for q in 1:v.tree.b
            d = E[q, t] - E[q, t+1]; p = v.o + q; s += d * L.c[p, t]; o = nR * (ng * (t - 1) + p - 1)
            if q == 1; @simd ivdep for a in 1:nR; rho[n+a] = d * Z[o+a]; end; else; @simd ivdep for a in 1:nR; rho[n+a] += d * Z[o+a]; end; end
        end
        if G.full; @simd ivdep for a in 1:nR; rho[n+a] /= u[ou+a]; end; else; @simd ivdep for a in 1:nR; rho[n+a] /= u[ou+R[a]]; end; end
        Q.off[i] = n; Q.cnt[i] = piece!(Q.P, i, W.env.big, rho, n, nR, SMALL / TMAX); Q.s[i] = s
    end
    return
end
"The distances of one step after the draw h"
function line_done!(C::Chain, L::Local, G::Group, v::StoreNode, E, rho, i, t, h)
    nR = length(G.R); n = (i - 1) * nR; u = C.u; ou = (t - 1) * L.lp.mx; R = G.R
    @inbounds for q in 1:v.tree.b; L.moved[v.o+q, t] += h * (E[q, t] - E[q, t+1]); end
    @inbounds if G.full; @simd ivdep for a in 1:nR; u[ou+a] *= 1 + h * rho[n+a]; end; else; @simd ivdep for a in 1:nR; u[ou+R[a]] *= 1 + h * rho[n+a]; end; end
    return
end

function chain_move!(C::Chain, L::Local, G::Group, v::StoreNode, Lx, j, z, nt)
    lp = L.lp; K = v.tree; W = L.work[z]; Q = L.scratch[z]; E = Q.E; f = K.S.first[j]; u, r = C.u, C.r; rho = W.rho; w = W.w
    levels!(E, w, K, Lx, j); steps = moved_steps(K, j); m = length(steps); n0 = n = m * length(G.R)
    nt == 1 ? (for i in 1:m; line_part!(C, L, G, v, E, Q, W, i, steps[i]); end) : run_chunks((i, _) -> line_part!(C, L, G, v, E, Q, W, i, steps[i]), min(nt, m), m)
    s = 0.0; for i in 1:m; s += Q.s[i]; end
    @inbounds for i in f:j
        q = G.stores[v.o+K.q[i]]; a = limit_at(lp, q, K.t[i]); y = w[i-f+1]; s += y * (C.pl.bc[level_at(lp, q, K.t[i])] + r[a] - r[a+1])
        rho[n+1] = y / u[a]; rho[n+2] = -y / u[a+1]; n += 2
    end
    Q.off[m+1] = n0; Q.cnt[m+1] = piece!(Q.P, m + 1, W.env.big, rho, n0, n - n0, SMALL / TMAX)
    h, ev = draw_pieces!(keyed(C.seed, C.round, (1 << 27) + C.pass, v.node << 32 + j), W.env, rho, n, C.p, s, Q.P, Q.off, Q.cnt, m + 1, TMAX)
    W.evals += ev; W.draws += 1; W.terms += ev * n; dl = 0.0
    if !isempty(lp.kink) && any(p -> lp.kink[G.stores[v.o+p]] != 0, 1:K.b)
        dl = kink_change(C, L, G, v, E, steps, h); ok = -randexp(keyed(C.seed, C.round, (1 << 25) + C.pass, v.node << 32 + j)) < dl
        Q.tests[1, bin(m)] += ok; Q.tests[2, bin(m)] += 1; ok || (h = 0.0)
    end
    h == 0.0 || (nt == 1 ? (for i in 1:m; line_done!(C, L, G, v, E, rho, i, steps[i], h); end) : let h = h; run_chunks((i, _) -> line_done!(C, L, G, v, E, rho, i, steps[i], h), min(nt, m), m); end)
    @inbounds for i in f:j
        q = G.stores[v.o+K.q[i]]; a = limit_at(lp, q, K.t[i]); C.x[level_at(lp, q, K.t[i])] += h * w[i-f+1]
        u[a] *= 1 + h * rho[n0+1]; u[a+1] *= 1 + h * rho[n0+2]; n0 += 2; E[K.q[i], K.t[i]] = 0.0
    end
    return h, dl
end

"The coordinates of step t after all draws of the group"
function follow!(C::Chain, L::Local, G::Group, t)
    nF, ng = length(G.F), length(G.stores); ox = (t - 1) * L.lp.nx
    @inbounds for q in 1:ng
        h = L.moved[q, t]; o = nF * (ng * (t - 1) + q - 1); h == 0.0 && continue
        for i in 1:nF; C.x[ox+G.F[i]] += h * L.Y[o+i]; end
    end
end

"Direction j of a node's chain in the positions of the plan (dense, after prepare!); for the tests."
function chain_direction(C::Chain, L::Local, G::Group, i, j)
    v = G.nodes[i]; K = v.tree; lp = L.lp; E = zeros(NB, K.T + 1); w = zeros(length(K.t)); levels!(E, w, K, L.cL[i], j); x = zeros(length(C.x)); nF, ng = length(G.F), length(G.stores)
    for t in 1:K.T, q in 1:K.b
        x[level_at(lp, G.stores[v.o+q], t)] = E[q, t]; o = nF * (ng * (t - 1) + v.o + q - 1)
        for a in 1:nF; x[(t-1)*lp.nx+G.F[a]] += (E[q, t] - E[q, t+1]) * L.Y[o+a]; end
    end
    return x
end

"Acceptance in the form without burning: (accepted, tested) by length (`bin`), of the chains' directions."
chain_tests(C::Chain) = sum(Q.tests for Q in C.loc.scratch)

"Operations of the runs so far: draws, evaluations per draw and limits x evaluations, of steps and chains"
function local_counts(C::Chain)
    f(W) = (draws=sum(w.draws for w in W), evals=sum(w.evals for w in W) / max(1, sum(w.draws for w in W)), terms=float(sum(w.terms for w in W)))
    return (steps=f([w for B in C.loc.pool for w in B.work]), chains=f(C.loc.work))
end
