# Dispatch and capacities together (theory/28, experiment E68): a real system whose capacities are coordinates too, at one temperature, and the solver of cg.jl for it.
#
# The polytope: the dispatch u = A x + a0 of real.jl, whose distances are linear in the capacities c (upper limits of units, charge, release and level; the output of
# renewables, availability x capacity, in the dump), and lo <= c <= hi. Capacities, bounds and costs are those of the reference LP (barrier/scripts/extract_capacity.jl), and so is
# the cost: operation plus capital. A capacity touches every step of the year, but in each step only the limits of its own node.
#
# The matrix M = A'diag(h) A is applied as it is, with all coordinates. Preconditioner: every step's own coordinates eliminated exactly (as in cg.jl), then one block per region for the
# levels of its stores AND the capacities of its nodes: F_t = G'H G - |L^-1 A_x'H G|^2 over both kinds of columns G, summed over the steps. The levels are the chain over the year of
# cg.jl, the capacities a dense border: S = P - K'C^-1 K, C the chain, K its coupling to the capacities, P their own part. Whole principal blocks of the eliminated matrix, so
# positive definite (theory/28, Prop. 24); nothing inside a region is left out. separate = true: levels and capacities as two blocks, K = 0 (for comparison).
# Digits: a joint block of a step with a pivot below LOSS of its diagonal comes from the full answers, as a sum of squares, as in cg.jl. No weight is capped.
# tiny = true: no dense answers (coordinates x stores and columns, per step). In a step that lost digits the few limits that act as equations are capped in the factor and come back as an exact small
# correction (`Tiny` in cg.jl), whose X has the capacities' columns too: joint energies F = Fc + X'X, Fc with the capped weights. The levels' own limits are never capped.

struct FreeSystem
    R::Dispatch; P::Polytope                              # P: coordinates of R, then the capacities; limits of R, then c >= lo, then c <= hi
    caps::Vector{NamedTuple}                              # carrier, node, lo, hi, cost (EUR/MW/a), store (of R, or 0), k (reference LP)
    lim::Vector{Vector{Tuple{Int,Float64}}}               # per capacity: limits of step 1 it moves, but for the level's, and by how much per MW
    prof::Vector{Vector{Float64}}                         # that times this factor per step; empty: 1
    depth::Vector{Float64}                                # stores: upper level limit per MW, MW x step
    x0::Vector{Float64}; const_::Float64                  # an interior point; the cost that no coordinate moves, EUR
    width::Vector{Float64}; scale::Vector{Float64}
end
"d: fields of extract_c.jl and `free` (extract_capacity.jl). start: capacities of the interior point, as a share of the way from lo to hi."
function free_system(d; start=0.5, factor=1.0)
    f = d.free; T, N = d.T, d.N; caps = NamedTuple[(; g.carrier, g.node, g.lo, g.hi, g.cost, unit=g.unit, store=0, g.k) for g in f.gens]; append!(caps, [(; s.carrier, s.node, s.lo, s.hi, s.cost, unit=0, s.store, s.k) for s in f.stores])
    c0 = [q.lo + start * (q.hi - q.lo) for q in caps]; minimum(c0) > 1e-3 || error("a capacity without room: $(caps[argmin(c0)])"); kg, Acap, ks, net = copy(d.kg), copy(d.Acap), copy(d.ks), copy(f.load)
    for (j, q) in enumerate(caps)
        if q.store > 0; d.qt[q.store] == 0 && d.etain[q.store] > 0 || error("free capacity of a store with inflow"); ks[q.store] = c0[j]
        elseif q.unit > 0; all(==(1), f.gens[j].avail) || error("a unit with availability"); kg[q.unit] = Acap[q.unit] = c0[j]
        else; net[q.node, :] .-= c0[j] .* f.gens[j].avail; end
    end
    R = real_system(merge(d, (; kg, Acap, ks, dnet=reshape(permutedims(net), 1, T, N)))); sys = R.sys; A = sys.P.A; n, m = ncoord(sys.P), nlimit(sys.P); ms = m ÷ T; dumps = findall(==(:dump), sys.kind[1:ms])
    lim = Vector{Tuple{Int,Float64}}[]; prof = Vector{Float64}[]; depth = Float64[]; own = Int[]; cost = Float64[]; at = Int[]
    for (j, q) in enumerate(caps)
        i = q.store > 0 ? findfirst(==(q.store), R.stores) : q.unit > 0 ? findfirst(==(q.unit), R.units) : 0
        if q.store > 0; s = sys.lines[i].lim; push!(lim, [(s[4, 1], 1.0), (s[6, 1], 1.0)]); push!(prof, Float64[]); push!(cost, q.cost)
        elseif q.unit > 0; a = only(a for (a, v) in zip(findnz(A[:, R.idx.unit[i, 1]])...) if endswith(String(sys.kind[a]), "_hi")); push!(lim, [(a, 1.0)]); push!(prof, Float64[]); push!(cost, q.cost)
        else; g = f.gens[j]; push!(lim, [(dumps[q.node], 1.0)]); push!(prof, g.avail); push!(cost, q.cost + d.dt * (g.mc + d.c_dump) * sum(g.avail)); end
        push!(at, q.store > 0 ? i : 0); push!(depth, q.store > 0 ? d.h[q.store] / d.dt : 0.0)
    end
    I, J, V = Int[], Int[], Float64[]; for j in eachindex(caps), t in 1:T; for (a, v) in lim[j]; push!(I, a + (t - 1) * ms); push!(J, j); push!(V, v * (isempty(prof[j]) ? 1.0 : prof[j][t])); end; at[j] > 0 && (push!(I, sys.lines[at[j]].lim[2, t]); push!(J, j); push!(V, depth[j])); end
    k = length(caps); Ac = sparse(I, J, V, m, k); Id = sparse(1.0LinearAlgebra.I, k, k); beta = factor * weigh(sys, "zero").beta
    P = Polytope([A Ac; spzeros(k, n) Id; spzeros(k, n) -Id], [sys.P.a0 .- Ac * c0; [-q.lo for q in caps]; [q.hi for q in caps]], [sys.P.c; cost], zeros(m + 2k), beta)
    # the interior point: levels half full and constant, charging at half the rating, units at half, no flows, shed as needed
    x = zeros(n); for t in 1:T; for (i, g) in enumerate(R.units); x[R.idx.unit[i, t]] = R.d.Acap[g] * available(R.d, t, g) / 2; end; for (i, q) in enumerate(R.stores); x[R.idx.lev[i, t]] = R.d.ks[q] * d.h[q] / d.dt / 2; R.idx.ch[i, t] > 0 && (x[R.idx.ch[i, t]] = R.d.ks[q] / 2); end; end
    du = physical(R, x)[R.block[:dump]]; for t in 1:T, i in 1:N; x[R.idx.shed[i, t]] = max(-du[(t-1)*N+i], 0.0) + 1000; end
    y = physical(R, x); v(b) = @view y[R.block[b]]; ns, nu = length(R.stores), length(R.units); w = d.dt * (d.c_shed * sum(v(:shed)) + d.c_dump * sum(v(:dump)) + sum(d.mc[R.units[mod1(p, nu)]] * z for (p, z) in enumerate(v(:unit))) + sum(d.smc[R.stores[mod1(p, ns)]] * (v(:charge)[p] + v(:release)[p]) for p in eachindex(v(:charge))))
    w += sum(q.cost * c0[j] + (q.store + q.unit == 0 ? d.dt * f.gens[j].mc * sum(f.gens[j].avail) * c0[j] : 0.0) for (j, q) in enumerate(caps)); x0 = [x; c0]
    caps = [(; q.carrier, q.node, q.lo, q.hi, q.cost, store=at[j], q.k) for (j, q) in enumerate(caps)]
    return FreeSystem(R, P, caps, lim, prof, depth, x0, w - dot(P.c, x0), [sys.width; [q.hi - q.lo for q in caps]; [q.hi - q.lo for q in caps]], [sys.scale; [q.hi - q.lo for q in caps]])
end
"operation and capital, EUR/a"
total_cost(F::FreeSystem, x) = dot(F.P.c, x) + F.const_
capacities(F::FreeSystem, x) = x[end-length(F.caps)+1:end]

"The capacities of one region as a border of its chain of levels."
struct CapBlock
    caps::Vector{Int}; rows::Vector{Int}                  # capacities; coordinates the half solves of the region's columns reach
    g::Vector{Vector{Tuple{Int,Float64}}}                 # columns: change of the step's limits by the stores (e(t) - e(t+1)), then by the capacities; those that change the same limits, the renewables of a node, share one
    who::Vector{Int}; col::Vector{Int}                    # the shared columns among all (Joint.g); column of each capacity of the block, times its F.prof
    shared::Vector{Tuple{Int,Int,Int,Float64}}            # columns i >= j, a limit that both change, the product of their changes
    own::Vector{Tuple{Int,Int,Float64}}                   # capacity (of the block), store (of the block), upper level limit per MW
    F::Array{Float64,3}                                   # joint energy of the columns per step
    K::Matrix{Float64}; CK::Matrix{Float64}; S::Matrix{Float64}; w::Vector{Float64}      # (place in the chain, capacity), C^-1 K, lower Cholesky factor of S, work
end
mutable struct Joint <: Centre
    F::FreeSystem; pl::Plan; C::Chain; K::Cheap; blocks::Vector{CapBlock}; separate::Bool
    g::Vector{Vector{Tuple{Int,Float64}}}; col::Vector{Int}      # distinct changes of a step's limits (positions) by capacities (K.more); that of each capacity, times its F.prof
    Y::Vector{Matrix{Float64}}                            # per step: the answers to the capacities (columns) where cg.jl keeps those to the stores, else empty
    c::Matrix{Float64}                                    # (column, step): work
    B::Matrix2; n::Int; tol::Float64; rel::Float64; lag::Int; most::Int
    R::Vector{Float64}; z::Vector{Float64}; q::Vector{Float64}; Aq::Vector{Float64}; h::Vector{Float64}
    its::Vector{Int}; gave::Int; lost::Int; matrices::Int; range::NTuple{2,Float64}; again::Int      # again: joint blocks from full answers, last matrix
    project::Bool                                         # the coarse space projected, not added
    time::Vector{Float64}                                 # seconds: matrices, solves, of the matrices: borders
end
plan(V::Joint) = V.pl
"for every node the nearest one with a store, over lines and links (itself, if it has one): capacities at nodes without stores go with its block"
function store_homes(d, nodes)
    home = zeros(Int, d.N); home[nodes] .= nodes; near = [Int[] for _ in 1:d.N]; for (a, b) in Iterators.flatten((zip(d.bus0, d.bus1), zip(d.lbus0, d.lbus1))); push!(near[a], b); push!(near[b], a); end
    front = sort(nodes); while !isempty(front); next_ = Int[]; for a in front, b in near[a]; home[b] == 0 && (home[b] = home[a]; push!(next_, b)); end; front = next_; end; return home
end
"region: store nodes per block; ntask: threads; tiny: capped limits in place of dense answers; zones, split, few: the coarse space of cg.jl for the levels, added to the blocks (a sum of two positive parts);
project: z = y + Q (b - S y) after the blocks' answer y as in cg.jl, S y with the capacities, and solves start from Q b (`first_guess!`): also the large eigenvalues go, which many blocks that answer one change together make (H82)"
function Joint(F::FreeSystem; region=4, separate=false, tol=1e-2, rel=0.1, lag=5, most=2000, tiny=false, zones=0, split=false, few=4, project=false, ntask=Threads.nthreads())
    project && !(split && tiny && !separate) && error("project: needs split, tiny, not separate"); sys = F.R.sys; n, m = ncoord(sys.P), nlimit(sys.P); k = length(F.caps); lp = LocalPlan(sys, Polytope(sys.P.A, sys.P.a0, sys.P.c, zeros(m), F.P.beta)); C = Chain(lp, F.x0[1:n]; k=1, ntask)
    pl = bare_plan(F.P, [lp.pl.S.perm; n+1:n+k], [lp.pl.lperm; m+1:m+2k]); pos = invperm(lp.pl.lperm); st = lp.step; m0 = length(st.a0); all_ = [[(pos[a], v) for (a, v) in G] for G in F.lim]; gu = unique(all_); cu = [findfirst(==(G), gu) for G in all_]; all(a <= lp.mx for G in gu for (a, _) in G) || error("limits of step 1"); K = Cheap(C, sys, region; tiny, more=gu, zones, split, few, zsums=split, forces=split); blocks = CapBlock[]; seen = Int[]
    home = store_homes(F.R.d, unique(q.node for q in sys.lines))
    for Q in K.regions
        who = K.stores[Q.o+1:Q.o+Q.tree.b]; nodes = unique(sys.lines[q].node for q in who); caps = [j for j in 1:k if home[F.caps[j].node] in nodes]; append!(seen, caps); b = length(who); d = length(caps); cols = unique(cu[caps]); nc = b + length(cols)
        g = vcat(K.g[Q.o+1:Q.o+b], gu[cols]); D = Dict.(g)
        shared = [(i, j, a, v * D[j][a]) for i in eachindex(g) for (a, v) in g[i] for j in 1:i if haskey(D[j], a)]
        push!(blocks, CapBlock(caps, reached(st, m0, g), g, cols, [findfirst(==(cu[j]), cols) for j in caps], shared, [(i, findfirst(==(F.caps[j].store), who), F.depth[j]) for (i, j) in enumerate(caps) if F.caps[j].store > 0],
                               zeros(nc, nc, lp.T), zeros(b * lp.T, d), zeros(b * lp.T, d), zeros(d, d), zeros(d)))
    end
    sort(seen) == 1:k || error("a capacity at a node without stores")
    N, M = n + k, m + 2k; z(l) = zeros(l); return Joint(F, pl, C, K, blocks, separate, gu, cu, [zeros(0, 0) for _ in 1:lp.T], zeros(length(gu), lp.T), Matrix2(pl), ntask, tol, rel, lag, most, z(N), z(N), z(N), z(M), z(M), Int[], 0, 0, 0, (NaN, NaN), 0, project, zeros(3))
end
at(prof, t) = isempty(prof) ? 1.0 : prof[t]

"The joint energies of a region's columns in step t: g'H g - |L^-1 A'H g|^2; true if they came from the full answers instead, which also gives V.Y where cg.jl has K.Y. A step with capped limits: with the capped weights, `add_tiny!` brings the rest. X, z: the task's right-hand sides and number"
function joint_block!(V::Joint, B::CapBlock, t, X, z)
    C, lp = V.C, V.K.lp; st = lp.step; m0, nx = length(st.a0), lp.nx; ou = (t - 1) * lp.mx; Lx = (C.loc::Local).steps[t].Lx; F = view(B.F, :, :, t); nc = length(B.g); b = nc - length(B.who); worst = !isempty(V.K.Y[t]); r = weights(V.K, C, t); h(a) = @inbounds r[a]^2 / C.q[ou+a]
    Ap, Ai, Av = st.Ap, st.Ai, st.Av; room(l, n) = reshape(view(vec(columns_of!(V.K, z, cld(l * n, lp.mx))), 1:l*n), l, n)      # the task's memory: new arrays were 83 GB per matrix at 1 730 nodes daily
    if !worst
        Z = room(length(B.rows), nc); gg = zeros(nc); fill!(X, 0.0)
        @inbounds for q0 in 0:NB:nc-1
            nq = min(NB, nc - q0); for q in 1:nq, (a, g) in B.g[q0+q]; a <= m0 || continue; e = h(a) * g; for z in Ap[a]:Ap[a+1]-1; X[q, Ai[z]] += e * Av[z]; end; end
            half_block!(X, st.S, Lx, B.rows); for (i, j) in enumerate(B.rows); for q in 1:nq; Z[i, q0+q] = X[q, j]; end; for q in 1:NB; X[q, j] = 0.0; end; end
        end
        mul!(F, Z', Z); F .*= -1; for (i, j, a, g) in B.shared; e = h(a) * g; F[i, j] += e; i == j ? (gg[i] += e) : (F[j, i] += e); end
        sound(F, gg) && return false
    end
    Z = room(lp.mx, nc); y, v = zeros(nx), zeros(nx)
    for q in 1:nc
        fill!(y, 0.0); u = view(Z, :, q)
        for _ in 1:2                                       # the answer, then once more with the forces that are left
            fill!(u, 0.0); @inbounds for a in 1:m0, z in Ap[a]:Ap[a+1]-1; u[a] += Av[z] * y[Ai[z]]; end; for (a, g) in B.g[q]; u[a] += g; end
            fill!(v, 0.0); @inbounds for a in 1:m0; e = h(a) * u[a]; for z in Ap[a]:Ap[a+1]-1; v[Ai[z]] -= e * Av[z]; end; end; solve_columns!(v, st.S, Lx); y .+= v
        end
        fill!(u, 0.0); @inbounds for a in 1:m0, z in Ap[a]:Ap[a+1]-1; u[a] += Av[z] * y[Ai[z]]; end; for (a, g) in B.g[q]; u[a] += g; end
        for a in 1:lp.mx; u[a] *= sqrt(h(a)); end; worst && q > b && (V.Y[t][:, B.who[q-b]] .= y)
    end
    mul!(F, Z', Z); return true
end

"the correction of step t, or nothing"
tiny_of(K::Cheap, t) = isempty(K.tiny) ? nothing : K.tiny[t]
"The borders, after the chains of the levels. Returns the pivots lost."
function borders!(V::Joint)
    C, K, lp = V.C, V.K, V.K.lp; T = lp.T; m = length(C.r); k = length(V.F.caps); f(j, t) = at(V.F.prof[j], t); again = zeros(Int, T); lost = zeros(Int, length(V.blocks))
    run_chunks(min(V.n, T), T) do t, z; V.Y[t] = isempty(K.Y[t]) ? zeros(0, 0) : zeros(lp.nx, length(V.g)); X = tiny_of(K, t); for (B, Q) in zip(V.blocks, K.regions); again[t] += joint_block!(V, B, t, K.V[z], z); X === nothing || add_tiny!(view(B.F, :, :, t), X, [Q.o+1:Q.o+Q.tree.b; length(K.stores) .+ B.who]); end; end
    run_chunks(min(V.n, length(V.blocks)), length(V.blocks)) do i, _
        B, Q = V.blocks[i], K.regions[i]; J = Q.tree; b = J.b; d = length(B.caps); S, KK, CK = B.S, B.K, B.CK
        w(s, t) = (a = limit_at(lp, K.stores[Q.o+s], t) + 1; C.r[a]^2 / C.q[a])      # of the upper level limit
        fill!(S, 0.0); for t in 1:T, j in 1:d, l in 1:d; S[l, j] += B.F[b+B.col[l], b+B.col[j], t] * f(B.caps[l], t) * f(B.caps[j], t); end; for (j, s, e) in B.own; S[j, j] += e^2 * sum(w(s, t) for t in 1:T); end; for (j, c) in enumerate(B.caps); S[j, j] += V.h[m+c] + V.h[m+k+c]; end; d0 = diag(S)
        if !V.separate
            for j in 1:d
                a, l = B.caps[j], b + B.col[j]; for p in eachindex(J.t); q, t = J.q[p], J.t[p]; s = t == 1 ? T : t - 1; KK[p, j] = B.F[q, l, t] * f(a, t) - B.F[q, l, s] * f(a, s); end
            end
            for (j, s, e) in B.own, p in eachindex(J.t); J.q[p] == s && (KK[p, j] -= e * w(s, J.t[p])); end
            CK .= KK; for j in 1:d; solve_columns!(view(CK, :, j), J.S, Q.Lx); end; mul!(S, KK', CK, -1.0, 1.0); S .= (S .+ S') ./ 2
        end
        for j in 1:d                                       # Cholesky by columns; a pivot without digits is dropped, as in the chains
            ok = S[j, j] > 1e-12 * d0[j]; ok || (lost[i] += 1; S[j, j] = d0[j]; S[j+1:d, j] .= 0); S[j, j] = sqrt(S[j, j]); S[j+1:d, j] ./= S[j, j]; for l in j+1:d; @views S[l:d, l] .-= S[l:d, j] .* S[l, j]; end
        end
    end
    V.again = sum(again); return sum(lost)
end
"A'diag(h) A and what the solves need of it"
function matrix!(V::Joint, h)
    V.time[1] += @elapsed begin
        C = V.C; m = length(C.r); V.h .= h; C.r .= sqrt.(C.q .* view(h, 1:m)); V.range = extrema(h); V.matrices += 1; V.lost += setup!(V.K, C, zeros(0, 0)); V.time[3] += @elapsed (V.lost += borders!(V))
    end
end
"z = P^-1 R: the steps, then levels and capacities of every region, then the steps' answer to them (`precondition!` of cg.jl, with the capacities). start: the coarse space in place of the blocks"
function approx!(z, V::Joint, R; start=false)
    C, K = V.C, V.K; L = C.loc::Local; lp = K.lp; st = lp.step; T, nx, m0 = lp.T, lp.nx, length(st.a0); nt = min(V.n, T); ns = length(K.stores); n = length(C.x); k = length(V.col); f(j, t) = at(V.F.prof[j], t); c, cc = K.c, V.c
    Ap, Ai, Av = st.Ap, st.Ai, st.Av
    run_chunks(nt, T) do t, _
        o, ou = (t - 1) * nx, (t - 1) * lp.mx; v = view(z, o+1:o+nx); @inbounds for i in 1:nx; v[i] = R[o+i]; end; r = weights(K, C, t); X = tiny_of(K, t)
        X === nothing || (mul!(X.y, X.U', v); small_solve!(X.y, X.L); for (l, a) in enumerate(X.a), y in Ap[a]:Ap[a+1]-1; v[Ai[y]] -= Av[y] * X.y[l]; end)      # y: the forces of the capped limits
        solve_columns!(v, st.S, L.steps[t].Lx)
        isempty(K.Y[t]) || (mul!(view(c, :, t), K.Y[t]', view(R, o+1:o+nx), -1.0, 0.0); mul!(view(cc, :, t), V.Y[t]', view(R, o+1:o+nx), -1.0, 0.0); return)
        force(G) = (s = 0.0; @inbounds for (a, g) in G; a <= m0 || continue; e = 0.0; for y in Ap[a]:Ap[a+1]-1; e += Av[y] * v[Ai[y]]; end; s += r[a]^2 / C.q[ou+a] * g * e; end; s)
        for q in 1:ns; c[q, t] = force(K.g[q]); end; for j in eachindex(V.g); cc[j, t] = force(V.g[j]); end
        X === nothing && return; for (l, G) in enumerate(X.g), (q, g) in G; q <= ns ? (c[q, t] += g * X.y[l]) : (cc[q-ns, t] += g * X.y[l]); end
        for (l, a) in enumerate(X.a); X.s[l] = X.Di[l] * X.y[l] - row_dot(st, a, v); end; add_answers!(v, X.U, small_solve!(X.s, X.L))
    end
    start && (z[lp.nx*T+1:end] .= 0.0)
    start || run_chunks(min(V.n, length(V.blocks)), length(V.blocks)) do i, _
        B, G = V.blocks[i], K.regions[i]; J = G.tree; v, w = G.v, B.w; S = LowerTriangular(B.S)
        @inbounds for j in eachindex(v); q, t = G.o + J.q[j], J.t[j]; v[j] = R[level_at(lp, K.stores[q], t)] - c[q, t] + c[q, t == 1 ? T : t - 1]; end
        for (j, a) in enumerate(B.caps); w[j] = R[n+a] - sum(cc[V.col[a], t] * f(a, t) for t in 1:T); end
        solve_columns!(v, J.S, G.Lx); V.separate || mul!(w, B.K', v, -1.0, 1.0); ldiv!(S, w); ldiv!(S', w); V.separate || mul!(v, B.CK, w, -1.0, 1.0)
        for (j, a) in enumerate(B.caps); z[n+a] = w[j]; end; @inbounds for j in eachindex(v); z[level_at(lp, K.stores[G.o+J.q[j]], J.t[j])] = v[j]; end
    end
    if V.project
        Q = K.coarse::Coarse; lv(q, t) = level_at(lp, K.stores[q], t); run_chunks(nt, T) do t, _; @inbounds for q in 1:ns; Q.y[q, t] = z[lv(q, t)]; Q.b[q, t] = R[lv(q, t)] - c[q, t] + c[q, t == 1 ? T : t - 1]; end; fill!(view(cc, :, t), 0.0); start || for j in 1:k; cc[V.col[j], t] += z[n+j] * f(j, t); end; end
        start || for (B, G) in zip(V.blocks, K.regions), (j, s, e) in B.own, t in 1:T; a = limit_at(lp, K.stores[G.o+s], t) + 1; Q.b[G.o+s, t] += e * C.r[a]^2 / C.q[a] * z[n+B.caps[j]]; end      # the upper level limit moves with the capacity
        Q.time[2] += @elapsed correct!(Q, K, C; start, cols=start ? nothing : cc); run_chunks(nt, T) do t, _; @inbounds for q in 1:ns; z[lv(q, t)] = Q.y[q, t]; end; end
    elseif K.coarse !== nothing
        D = K.coarse::Coarse; D.time[2] += @elapsed begin
            fill!(D.y, 0.0); run_chunks(nt, T) do t, _; @inbounds for q in 1:ns; D.b[q, t] = R[level_at(lp, K.stores[q], t)] - c[q, t] + c[q, t == 1 ? T : t - 1]; end; end
            isempty(D.h) ? correct!(D, nt) : correct!(D, K, C; start=true); run_chunks(nt, T) do t, _; @inbounds for q in 1:ns; z[level_at(lp, K.stores[q], t)] += D.y[q, t]; end; end
        end
    end
    run_chunks(nt, T) do t, i
        o, ou = (t - 1) * nx, (t - 1) * lp.mx; b = view(K.V[i], 1:nx); fill!(b, 0.0); worst = !isempty(K.Y[t]); r = weights(K, C, t); X = tiny_of(K, t); X === nothing || fill!(view(cc, :, t), 0.0)      # c, cc from here on: the way of stores and columns
        move(G, d) = @inbounds for (a, g) in G; a <= m0 || continue; h = r[a]^2 / C.q[ou+a] * g * d; for y in Ap[a]:Ap[a+1]-1; b[Ai[y]] += h * Av[y]; end; end
        for q in 1:ns; d = z[level_at(lp, K.stores[q], t)] - z[level_at(lp, K.stores[q], t == T ? 1 : t + 1)]; worst ? axpy!(-d, view(K.Y[t], :, q), b) : move(K.g[q], d); X === nothing || (c[q, t] = d); end
        for j in 1:k; d = z[n+j] * f(j, t); worst ? axpy!(-d, view(V.Y[t], :, V.col[j]), b) : move(V.g[V.col[j]], d); X === nothing || (cc[V.col[j], t] += d); end
        worst || solve_columns!(b, st.S, L.steps[t].Lx)
        X === nothing || (for (l, a) in enumerate(X.a); X.s[l] = sum(g * (q <= ns ? c[q, t] : cc[q-ns, t]) for (q, g) in X.g[l]; init=0.0) - row_dot(st, a, b); end; add_answers!(b, X.U, small_solve!(X.s, X.L)))
        @inbounds for i in 1:nx; z[o+i] -= b[i]; end
    end
    return z
end

"where a solve starts (z): the coarse space's exact answer; false: at 0"
first_guess!(z, V::Joint, R) = V.project && (approx!(z, V, R; start=true); true)

"Iterations until the error is u times the first one, in the norm of the matrix, for each u: a solve of its own, to `rel`, that leaves no trace in the counts and times"
function iterations_to(V::Centre, b, us=(0.1, 1e-4); rel=1e-6)
    i, g, t, lag = length(V.its), V.gave, copy(V.time), V.lag; V.lag = 6; gains = Float64[]; solve(V, b; tol=0.0, rel, gains); ok = V.gave == g; resize!(V.its, i); V.gave = g; V.time .= t; V.lag = lag
    left = reverse(cumsum(reverse(gains))); return [(j = findfirst(j -> left[j] <= u^2 * left[1], eachindex(left)); j === nothing ? length(left) : j - 1) for u in us], ok
end
