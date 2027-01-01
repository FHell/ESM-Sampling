# lists of (number, value) by rows: p, i, v
rows_of(l) = (; p=cumsum([1; length.(l)]), i=Int[x[1] for r in l for x in r], v=Float64[x[2] for r in l for x in r])
"lists of pairs of whole numbers by rows: p, i, j"
pairs_of(l) = (; p=cumsum([1; length.(l)]), i=Int[x[1] for r in l for x in r], j=Int[x[2] for r in l for x in r])
transposed(M, n) = (l = [Tuple{Int,Float64}[] for _ in 1:n]; for a in 1:length(M.p)-1, p in M.p[a]:M.p[a+1]-1; push!(l[M.i[p]], (a, M.v[p])); end; rows_of(l))
pick(M, which) = rows_of([[(M.i[p], M.v[p]) for p in M.p[a]:M.p[a+1]-1] for a in which])
gpu(M::NamedTuple) = map(gpu, M); gpu(x::AbstractArray{<:Integer}) = CuArray(Int32.(x)); gpu(x::Array{<:AbstractFloat}) = CuArray(x); gpu(x) = x
bytes(x) = x isa NamedTuple || x isa Tuple ? sum(bytes, x; init=0) : x isa CuArray ? sizeof(x) : x isa Vector ? sum(bytes, x; init=0) : 0
"numbers of the lanes of a step's kernel that are left over at a chunk"
chunks(n, k) = [a:min(a + k - 1, n) for a in 1:k:n]

"""
Limits of a step whose rows are the same up to a factor (upper and lower limit of a flow, ...) act as one with the sum of their weights: rows k over the coordinates (c) and over the changes of stores (s), first the `on` rows that both share; member: k -> (limit, factor^2).
Only limits with coordinates; one that stores alone change must have a single store, and goes into that store's own energy (`alone`: store -> (limit, change^2)).
"""
function merge_rows(st, g, m0, mx, ns)
    users = transposed(g, mx); D = Dict{Any,Int}(); rows = Tuple[]; members = Vector{Tuple{Int,Float64}}[]
    for a in 1:m0
        c = [(st.Ai[p], st.Av[p]) for p in st.Ap[a]:st.Ap[a+1]-1]; s = [(users.i[p], users.v[p]) for p in users.p[a]:users.p[a+1]-1]; f = c[1][2]; key = ([(i, v / f) for (i, v) in c], [(q, v / f) for (q, v) in s])
        k = get!(() -> (push!(rows, key); push!(members, Tuple{Int,Float64}[]); length(rows)), D, key); push!(members[k], (a, f^2))
    end
    o = sortperm([isempty(r[2]) for r in rows]; alg=MergeSort); alone = [Tuple{Int,Float64}[] for _ in 1:ns]
    for a in m0+1:mx; u = users.p[a]:users.p[a+1]-1; length(u) <= 1 || error("limit $a: several stores and no coordinate"); for p in u; push!(alone[users.i[p]], (a, users.v[p]^2)); end; end
    return (; n=length(rows), on=count(r -> !isempty(r[2]), rows), c=rows_of([rows[k][1] for k in o]), s=rows_of([rows[k][2] for k in o]), member=rows_of(members[o]), alone=rows_of(alone))
end

"""
How the stores act on a step (theory/33_gpu.md §33.8, Lemma 118): merged rows with the same coordinates o (a group; found from the pattern) act as one limit on o'x with the weight beta = sum W, the changes abar = sum W g / beta, and a small form R in the stores alone. Per group its coordinates (o); the numbers of a step, one after the other in one column:
beta (rows beta), abar (a: per number its rows and their g), R (r: per number the pairs of rows, W W' (g_i - g_i')(g_j - g_j') / beta: differences, so no digits are lost); of: the group of a number abar or R. By group (bygroup: number, store), by store (bystore: number, group; pairs: number, other store).
"""
function groups_of(M, ns)
    D = Dict{Any,Int}(); rows = Vector{Int}[]; for k in 1:M.on; P = M.c.p[k]:M.c.p[k+1]-1; n = get!(() -> (push!(rows, Int[]); length(rows)), D, (M.c.i[P], round.(M.c.v[P]; sigdigits=11))); push!(rows[n], k); end
    ng = length(rows); g = [Dict(M.s.i[p] => M.s.v[p] for p in M.s.p[k]:M.s.p[k+1]-1) for k in 1:M.on]; who = [sort!(unique(i for k in K for i in keys(g[k]))) for K in rows]; of = Int[]; a = Vector{Tuple{Int,Float64}}[]; r = Vector{Tuple{Int,Int,Float64}}[]
    bygroup = [Tuple{Int,Int}[] for _ in 1:ng]; bystore = [Tuple{Int,Int}[] for _ in 1:ns]; pairs = [Tuple{Int,Int}[] for _ in 1:ns]
    for (n, I) in enumerate(who), i in I; push!(a, [(k, g[k][i]) for k in rows[n] if haskey(g[k], i)]); push!(of, n); push!(bygroup[n], (ng + length(a), i)); push!(bystore[i], (ng + length(a), n)); end
    for (n, I) in enumerate(who), (x, i) in enumerate(I), j in I[x:end]
        c(k, l, i) = get(g[k], i, 0.0) - get(g[l], i, 0.0); l = [(k, l, c(k, l, i) * c(k, l, j)) for (y, k) in enumerate(rows[n]) for l in rows[n][y+1:end] if c(k, l, i) * c(k, l, j) != 0]; isempty(l) && continue; push!(r, l); push!(of, n); z = ng + length(a) + length(r); push!(pairs[i], (z, j)); i == j || push!(pairs[j], (z, i))
    end
    o = pick(M.c, first.(rows)); ends(l) = cumsum([1; length.(l)]); flat(l, k) = [x[k] for v in l for x in v]
    return (; ng, na=length(a), n=ng + length(a) + length(r), of, o, col=transposed(o, maximum(M.c.i)), beta=rows_of([[(k, 1.0) for k in K] for K in rows]), a=rows_of(a), r=(; p=ends(r), k=Int.(flat(r, 1)), l=Int.(flat(r, 2)), v=Float64.(flat(r, 3))), bygroup=pairs_of(bygroup), bystore=pairs_of(bystore), pairs=pairs_of(pairs))
end
"uppermost coordinates of the elimination tree whose part of the half solves is one dense product with all right-hand sides: up to so many and an eighth of all; none where these are fewer than 32 (40 nodes: 164 coordinates), not worth the call"
const TOP = 256
unit_(u) = (isempty(u) ? 0 : u[end]) + 1
"""
The half solves L^-1 o of the groups. Rows: for every bin of the blocks' chains w places for the groups of its stores (0: none), so that a bin has its rows side by side, then the groups of single stores: one row for all stores of a group, but rows of its own for a store with several. ent: per row of the chains the numbers abar of its store with their groups and rows.
The answer in the uppermost K coordinates `top` (by their height above the leaves) stands in the first K columns; the coordinates below them that the rows of a bin reach have common places, counted from the last column on. low: per row the coordinates that it reaches, their places (to), their numbers of L (pos, the diagonal first) and the places these belong to (from); up: per row the coordinates of the top (T: which) that get something from below.
at: the triangle of the top in L.
"""
function half_rows(st, N, R, nx, most_top=TOP)
    up = [st.Lp[j+1] - st.Lp[j] > 1 ? Int(st.Li[st.Lp[j]+1]) : 0 for j in 1:nx]; high = ones(Int, nx); for j in 1:nx; up[j] == 0 || (high[up[j]] = max(high[up[j]], high[j] + 1)); end; K = min(most_top, nx ÷ 8); K >= 32 || (K = 0); top = sort!(sortperm(high; rev=true, alg=MergeSort)[1:K]); intop = zeros(Int, nx); intop[top] .= 1:K
    mine(q) = q == 0 ? Int[] : [N.bystore.j[p] for p in N.bystore.p[q]:N.bystore.p[q+1]-1]; bins = [unique(reduce(vcat, mine.(R.who[(k-1)*R.b+1:k*R.b]); init=Int[])) for k in 1:R.nb]; w = maximum(length, bins; init=0); who = zeros(Int, w * R.nb); for (k, l) in enumerate(bins); who[(k-1)*w+1:(k-1)*w+length(l)] .= l; end
    unit = [cld(z, w) for z in eachindex(who)]; row = zeros(Int, N.ng); for (z, n) in enumerate(who); n > 0 && row[n] == 0 && (row[n] = z); end
    own = Dict{Int,Int}(); for q in R.who[R.b*R.nb+1:end]; l = mine(q); if length(l) == 1; row[l[1]] == 0 && (push!(who, l[1]); push!(unit, unit_(unit)); row[l[1]] = length(who)); else; own[q] = length(who); u = unit_(unit); append!(who, l); append!(unit, fill(u, length(l))); end; end
    ent = [q == 0 ? Tuple{Int,Int,Int}[] : [(N.bystore.i[p], N.bystore.j[p], c <= R.b * R.nb ? (k = (c - 1) ÷ R.b + 1; (k - 1) * w + findfirst(==(N.bystore.j[p]), bins[k])) : haskey(own, q) ? own[q] + p - N.bystore.p[q] + 1 : row[N.bystore.j[p]]) for p in N.bystore.p[q]:N.bystore.p[q+1]-1] for (c, q) in enumerate(R.who)]
    low = [begin on = Set{Int}(); if n > 0; for p in N.o.p[n]:N.o.p[n+1]-1; j = N.o.i[p]; while j != 0 && intop[j] == 0; push!(on, j); j = up[j]; end; end; end; sort!(collect(on)); end for n in who]; common = [Int[] for _ in 1:unit_(unit)-1]; for (z, l) in enumerate(low); union!(common[unit[z]], l); end; foreach(sort!, common); m = K + maximum(length, common; init=0)
    p = [1]; to = Int[]; start = [1]; pos = Int[]; from = Int[]; b = Float64[]; tp = [1]; T = Int[]; tb = Float64[]; ts = [1]; tpos = Int[]; tfrom = Int[]
    for (z, n) in enumerate(who)
        I = low[z]; at = Dict(j => m - length(common[unit[z]]) + x for (x, j) in enumerate(common[unit[z]])); append!(to, [at[j] for j in I]); f = n == 0 ? Dict{Int,Float64}() : Dict(N.o.i[p] => N.o.v[p] for p in N.o.p[n]:N.o.p[n+1]-1); get_ = Dict(i => Tuple{Int,Int}[] for i in keys(f)); for j in I; get!(get_, j, []); end
        for j in I, q in st.Lp[j]+1:st.Lp[j+1]-1; push!(get!(() -> Tuple{Int,Int}[], get_, Int(st.Li[q])), (q, at[j])); end
        for j in I; l = reverse(get_[j]); push!(pos, st.Lp[j]); push!(from, 0); append!(pos, first.(l)); append!(from, last.(l)); push!(start, length(pos) + 1); push!(b, get(f, j, 0.0)); end; push!(p, length(start))
        for i in sort!([i for i in keys(get_) if intop[i] > 0]); l = get_[i]; push!(T, intop[i]); push!(tb, get(f, i, 0.0)); append!(tpos, first.(l)); append!(tfrom, last.(l)); push!(ts, length(tpos) + 1); end; push!(tp, length(T) + 1)
    end
    at = zeros(Int, K, K); for (y, j) in enumerate(top), q in st.Lp[j]:st.Lp[j+1]-1; at[intop[st.Li[q]], y] = q; end
    return (; K, m, w, nq=length(who), top, at=vec(at), ent=(; p=cumsum([1; length.(ent)]), e=Int[x[1] for l in ent for x in l], n=Int[x[2] for l in ent for x in l], z=Int[x[3] for l in ent for x in l]), low=(; p, to, start, pos, from, b), up=(; p=tp, T, b=tb, start=ts, pos=tpos, from=tfrom))
end

"Rows for the stores of the blocks (sizes b, one after the other; ids: their numbers): bins of B rows, small blocks side by side in one; single stores after the bins. slot: store -> row, who: row -> store or 0, part: row -> block"
function block_rows(b, ids=1:sum(b))
    B = maximum(b); at = zeros(Int, length(b)); room = Int[]; single = 0; first_ = cumsum([0; b])
    for i in sortperm(b; rev=true, alg=MergeSort)
        if b[i] == 1 && B > 1; single += 1; at[i] = -single; continue; end; k = something(findfirst(>=(b[i]), room), 0); k == 0 && (push!(room, B); k = length(room)); at[i] = (k - 1) * B + B - room[k]; room[k] -= b[i]
    end
    nb = length(room); who = zeros(Int, B * nb + single); part = zeros(Int, length(who)); slot = zeros(Int, sum(b)); for i in eachindex(b), j in 1:b[i]; r = at[i] < 0 ? B * nb - at[i] : at[i] + j; q = ids[first_[i]+j]; slot[q] = r; who[r] = q; part[r] = i; end
    return (; b=B, nb, n1=single, slot, who, part)
end

"""
Energies of the coarse vectors for n steps, r labels: from half solves with their test, or from full answers (nothing: the cheaper, by this estimate)? Both go through the numbers g of a step's factor. Half solves save a part of a solve for each of 2r right-hand sides, but the test adds two solves of 16, too few to fill a block,
and a factorisation: worth nothing below about 80 labels; and the longest chain of kernels one after the other is longer, by a time that grows with g alone. So g drops out. Measured on an H100 (ms for full, half): 1 730 nodes, 394 labels, 2 920 steps: 2 906, 1 129; 365 steps: 53 labels 56, 58, 181 labels 165, 127;
256 nodes, 2 920 steps: 159 labels 107, 67, 240 labels 153, 112; 40 nodes, 62 labels, 8 760 steps: 22, 37.
"""
worth_half(n, r) = n * (r - 80) >= 30_000
"""
window: nothing, or (; stores, hours, least, most[, given]), the blocks of window.jl; given: a list of short windows (; steps, stores). The fixed data of a problem on the GPU. d: what scripts/export.jl writes (dims, rows, stores, g, step, blocks, zone, bc, a0, ref, k, kap, tol, lag, most). room: GB for what the set-up makes in pieces of the year (answers to many right-hand sides, blocks of the chains that are eliminated): less memory for more time; piece: steps at a time at most. loss: energies of a block that lost more digits than this come from full answers (`LOSS` of cg.jl; 1: all). Tc: precision in which the coarse chain is kept and used, Tf: in which it is factored; Tc single is not safe at hourly steps (the solve may need several times the iterations); its energies are made in double, the chains of the blocks are factored in double. mixed: the coarse chain in the difference form with single matrices and double vectors, factored in Tf, whatever Tc. diff: the chains of the blocks are kept in the difference form with single matrices (`diff_down!`), else in double (single without that form gives no answer). rounds: the order of the elimination of the chains, `ring_rounds`. half: energies of the coarse vectors from the forward half of the solves where their test allows it (true), all from full answers (false), or the cheaper of the two (nothing: `worth_half`). top: `TOP`. digits: how far above its round-off a pivot has to stay (`threshold` of levels.jl); need: that threshold itself, a number (test/check.jl: the CPU's), or a vector with one for each step of the year, to have capped limits where a test wants them (test/split.jl). link: the place in a split year (split.jl): d is that of the whole year, the problem that of the stretch. shared: KB of shared memory up to which a step's solve keeps the forces of the groups there.
"""
struct Problem{S,M,N,E,C,G,V}
    dims::NamedTuple; S::S; M::M; N::N; E::E; C::C; G::G; V::V         # S: pattern of a step and its tables; M: merged rows; N: their groups; E: half solves of the groups; C: columns of right-hand sides; G: products with the limits; V: vectors
    host::NamedTuple; opts::NamedTuple
end
function Problem(d; room=4.0, piece=typemax(Int), loss=1e-9, Tc=Float64, Tf=Float64, mixed=true, diff=true, rounds=nothing, half=nothing, top=TOP, shared=80, digits=10.0, need=nothing, window=nothing, link=nothing)
    (; nx, mx, ns, m0, r) = d.dims; (; T, Th, Ta, from) = sizes_of(link, d.dims.T); rounds = something(rounds, link === nothing ? ring_rounds(T) : stretch_rounds(T)); link === nothing || mixed && diff && Tc === Tf === Float64 || error("a split year: chains in the difference form only"); st = d.step; back = invperm(d.stores); nnz_ = length(st.Li); lanes = lanes_of(nx)
    asm = [Tuple{Int,Float64}[] for _ in 1:nnz_]; asmlo = [Float64[] for _ in 1:nnz_]; for a in 1:m0; z = st.asm_ptr[a]; for i in st.Ap[a]:st.Ap[a+1]-1, p in i:st.Ap[a+1]-1; x, y = st.Av[i], st.Av[p]; push!(asm[st.asm[z]], (a, x * y)); push!(asmlo[st.asm[z]], fma(x, y, -(x * y))); z += 1; end; end
    A = (; p=st.Ap, i=st.Ai, v=st.Av); several = [st.Ap[a+1] - st.Ap[a] >= 2 for a in 1:m0]; M = merge_rows(st, d.g, m0, mx, ns); on = 1:M.on; users = transposed(d.g, mx)
    f = factor_table(st); X = layered(st, nx, lanes)
    S = (; nx, m0, nnz=nnz_, Lp=st.Lp, Li=st.Li, first=st.first, asm=rows_of(asm), asmlo=reduce(vcat, asmlo), f=(; at=invperm(f.ents), f.n, f.ep, f.ents, f.pp, a=f.a, b=f.b, f.cp, f.cols, f.op, f.off, f.oc), A, wide=rows_of([[(a, 1.0) for a in col if several[a]] for col in columns_of(A, nx)]), users, X=Base.structdiff(X, (; sizes=0, price=0)), G=column_groups(st))
    byrow = transposed(M.s, ns); force = [[(M.c.i[p], byrow.i[z], byrow.v[z] * M.c.v[p]) for z in byrow.p[q]:byrow.p[q+1]-1 for p in M.c.p[byrow.i[z]]:M.c.p[byrow.i[z]+1]-1] for q in 1:ns]
    M_ = (; M.n, M.on, M.c, M.member, M.alone, con=pick(M.c, on), son=pick(M.s, on), col=transposed(pick(M.c, on), nx), all=transposed(M.c, nx), q=byrow, fp=cumsum([1; length.(force)]), fi=Int[x[1] for l in force for x in l], fk=Int[x[2] for l in force for x in l], fv=Float64[x[3] for l in force for x in l])
    N = groups_of(M, ns); parts = (; st=(; st.Lp, st.Li), M, N, nx, ns, top); (; R, E, C) = grouping(parts, block_rows(d.blocks), d.zone)
    here(i) = i <= nx ? i : i <= nx + ns ? nx + back[i-nx] : nx + ns + back[i-nx-ns]; rows = (; d.rows.p, i=here.(d.rows.i), d.rows.v); At = transposed(rows, nx + 2ns); G = (; rows, cols=pick(At, 1:nx+ns), next=pick(At, nx+ns+1:nx+2ns))
    dims = (; T, Th, Ta, from, nx, mx, ns, m0, r, ml=mx + 3ns, R.b, R.nb, R.n1, nr=length(R.who)); host = (; parts, d.stores, back, gone=rounds.gone, keep=rounds.keep, rest=rounds.rest, G=d.g, d.zone, layers=X.sizes, link)
    vec_(x) = link === nothing ? [reshape(x[1:nx*T], nx, T); permutedims(reshape(x[nx*T+1:end], T, ns))[d.stores, :]] : part_here(link, dims, d.stores, x); V = (; bc=vec_(d.bc), ref=vec_(d.ref))
    return Problem(dims, gpu(S), gpu(M_), gpu(N), gpu(E), gpu(C), gpu(G), gpu(V), host, (; lanes=Val(lanes), shared, room, piece=min(piece, T), loss, Tc, Tf, mixed, diff, half, digits, need, window, d.tol, d.lag, d.most, two=get(d, :two, false), again=get(d, :again, AGAIN), c=1 + 1 / d.kap, d.kap, d.k))
end
"what depends on the blocks (rows R) and labels (zone) alone"
function grouping(parts, R, zone)
    (; st, M, N, nx, ns, top) = parts; r = maximum(zone); labels = [[(q, 1.0) for q in 1:ns if zone[q] == j] for j in 1:r]
    return (; R, E=half_rows(st, N, R, nx, top), C=(; stores=rows_of([q == 0 ? Tuple{Int,Float64}[] : [(q, 1.0)] for q in R.who]), coarse=rows_of([labels; labels]), rows=label_rows(M, zone, r), zone, R.slot, R.who, R.part))
end
"the same problem with other blocks (lists of its stores) and labels: the order of the stores and all other tables stay"
function Problem(P::Problem, lists, zone)
    h = P.host; (; R, E, C) = grouping(h.parts, block_rows(length.(lists), reduce(vcat, lists)), zone); return Problem(merge(P.dims, (; r=maximum(zone), R.b, R.nb, R.n1, nr=length(R.who))), P.S, P.M, P.N, gpu(E), gpu(C), P.G, P.V, merge(h, (; zone)), P.opts)
end
columns_of(A, n) = (l = [Int[] for _ in 1:n]; for a in 1:length(A.p)-1, p in A.p[a]:A.p[a+1]-1; push!(l[A.i[p]], a); end; l)
"the stretch of a split year, with the levels' next step, of such a vector of the whole year"
part_here(K::Link, dims, stores, x) = ((; nx, ns, Ta) = dims; J = columns(K, true); X = zeros(nx + ns, length(J)); L = reshape(view(x, nx*Ta+1:length(x)), Ta, ns); for (s, t) in enumerate(J); @views X[1:nx, s] .= x[nx*(t-1)+1:nx*t]; for q in 1:ns; X[nx+q, s] = L[t, stores[q]]; end; end; X)
"a vector of the CPU (coordinates step by step, then levels store by store) as (coordinate or store, step), and back; of a split year the first card alone has the whole one, the others nothing"
to_here(P::Problem, x) = ((; nx, T, ns) = P.dims; P.host.link === nothing || return part_here(P.host.link, P.dims, P.host.stores, x); [reshape(x[1:nx*T], nx, T); permutedims(reshape(x[nx*T+1:end], T, ns))[P.host.stores, :]])
to_cpu(P::Problem, X) = (nx = P.dims.nx; Y = whole(P, X); Y === nothing && return nothing; [vec(Y[1:nx, :]); vec(permutedims(Y[nx+1:end, :][P.host.back, :]))])

"""
What a round gives the solver, limits of a step in the order: the mx of the grid, then per store the lower and the upper limit of its level and the wall of its kink. w: energies r^2 / q (walls: k rho^2), b: 2 sqrt(k) + 2 s / kap with the noise s, a0: distances at x = 0.
A wall with sign s has s U and s b in place of U and b, so that its row is x[t+1] - x[t] for every store.
"""
function round_state(P::Problem, d)
    (; T, mx, ns) = P.dims; o = P.host.stores; lim(x, w) = (y = reshape(x[mx*T+1:end], 2, T, ns); [reshape(x[1:mx*T], mx, T); permutedims(y[1, :, o]); permutedims(y[2, :, o]); w[o, :]]); hw, sw, aw = (d.walls[:, :, i] for i in 1:3); sg = sign.(hw)
    return gpu((; w=lim(d.r .^ 2 ./ d.q, hw .^ 2), b=lim(2 .* sqrt.(d.q) .+ 2 .* d.s ./ d.kap, sg .* (2sqrt(d.k) .+ 2 .* sw ./ d.kap)), a0=lim(d.a0, sg .* aw)))
end
