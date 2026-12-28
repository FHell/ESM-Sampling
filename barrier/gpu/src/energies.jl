# Energies of the levels' changes, for many right-hand sides per step: one block of NL lanes per step of a piece and NL right-hand sides, every lane its own; all lanes read the same numbers of the factor, so no barriers.
# The blocks: from the half solves of the groups of limits (`groups_of`, `half_rows` of problem.jl; theory/33_gpu.md, Lemma 118), where `half_blocks!` of barrier/src/cg.jl has one per store; digits are lost where the step answers with nearly the whole energy: then from full answers as sums of squares (`answers_kernel!`, `changes_kernel!`).
# The coarse vectors: half energies with a test of their own (`probe_kernel!`), because neither the pivots nor the round-off of the energy held show every error; full answers where it fails, or everywhere where that is cheaper (`worth_half`).
"right-hand side c at a place s: its stores are which(cols, p), p in those(cols, c, s). cols: (p, i), sums of stores, the same at every place; or (who, first): the store in row first[s] + c of the blocks' chains, if there is one"
@inline those(cols, c, s) = @inbounds haskey(cols, :first) ? (r = cols.first[s] + c; r <= length(cols.who) && cols.who[r] > 0 ? (Int(cols.who[r]):Int(cols.who[r])) : (1:0)) : Int(cols.p[c]):Int(cols.p[c+1])-1
@inline which(cols, p) = haskey(cols, :first) ? p : @inbounds Int(cols.i[p])
"""
V (right-hand side, coordinate, place in the list `steps`) <- the step's answer to the changes that the right-hand sides ask for: a unit of e(t) - e(t+1) of a store (Z = nothing), or a sum of stores with the coarse space's weights: columns 1:r Z_t, r+1:2r Z_t - Z_(t+1).
given: to the forces that V holds already. J: the factor by groups of columns (`column_groups`), its numbers for these steps.
"""
function answers_kernel!(V, given, steps, cols, Z, J, wm, S, M, r)
    c = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); c <= size(V, 1) || return; given || asked!(V, c, s_, Int(@inbounds steps[s_]), cols, Z, wm, M, r); down_all!(V, c, s_, J, S.G); up_all!(V, c, s_, J, S.G); return
end
"V <- the forces of the changes U that are left, on the coordinates: for a second solve, or for right-hand sides in which all stores change (`all_change_kernel!`). A block makes ROWS rows, as in `changes_kernel!`"
function left_kernel!(V, U, roots, M)
    c = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; g = Int(blockIdx().y); s_ = Int(blockIdx().z); c <= size(V, 1) || return; @inbounds for i in ROWS*(g-1)+1:min(ROWS * g, size(V, 2)); V[c, i, s_] = -long_row(p -> M.all.v[p] * roots[M.all.i[p], s_], p -> M.all.i[p], U, c, s_, Int(M.all.p[i]), Int(M.all.p[i+1]) - 1); end; return
end
"roots of the weights of the merged rows for a list of steps"
function roots_kernel!(R, wm, steps); k = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); @inbounds k <= size(R, 1) && (R[k, s_] = CUDA.sqrt(wm[k, steps[s_]])); return; end
"U <- the changes at the merged rows that the right-hand sides ask for, all stores in each, times the roots of the weights"
function all_change_kernel!(U, steps, Z, wm, M, r)
    c = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; g = Int(blockIdx().y); s_ = Int(blockIdx().z); c <= size(U, 1) || return; @inbounds begin; t = Int(steps[s_]); for k in ROWS*(g-1)+1:min(ROWS * g, M.n); x = 0.0; if k <= M.on; for p in M.son.p[k]:M.son.p[k+1]-1; x = muladd(M.son.v[p], weight(Z, Int(M.son.i[p]), c, r, t), x); end; end; U[c, k, s_] = x * CUDA.sqrt(wm[k, t]); end; end; return
end
"only the forward half, L^-1 of the forces, so that V V' is what the steps' answers take from the energies"
function forward_kernel!(V, steps, cols, Z, J, wm, S, M, r); c = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); c <= size(V, 1) || return; asked!(V, c, s_, Int(@inbounds steps[s_]), cols, Z, wm, M, r); down_all!(V, c, s_, J, S.G); return; end
"V <- the forces on the coordinates that hold them while the levels change"
@inline function asked!(V, c, s_, t, cols, Z, wm, M, r); @inbounds for i in axes(V, 2); V[c, i, s_] = 0.0; end; @inbounds for p in those(cols, c, s_); q = which(cols, p); z = weight(Z, q, c, r, t); for e in M.fp[q]:M.fp[q+1]-1; V[c, M.fi[e], s_] -= wm[M.fk[e], t] * M.fv[e] * z; end; end; return; end
@inline down_all!(V, c, s_, J, G) = (@inbounds for g in 1:G.n; w = Int(G.w[g]); w == 1 ? down_!(Val(1), V, c, s_, J, G, g) : w == 2 ? down_!(Val(2), V, c, s_, J, G, g) : w == 4 ? down_!(Val(4), V, c, s_, J, G, g) : down_!(Val(8), V, c, s_, J, G, g); end; nothing)
@inline up_all!(V, c, s_, J, G) = (@inbounds for g in G.n:-1:1; w = Int(G.w[g]); w == 1 ? up_!(Val(1), V, c, s_, J, G, g) : w == 2 ? up_!(Val(2), V, c, s_, J, G, g) : w == 4 ? up_!(Val(4), V, c, s_, J, G, g) : up_!(Val(8), V, c, s_, J, G, g); end; nothing)
"""
The factor by groups of 1, 2, 4 or 8 columns, each a path of the elimination tree upwards: together they have hardly more rows than the lowest alone, so a lane reads and writes a row's number once for all of them (1 730 nodes: 0.4 of the traffic of column after column).
Per group (from the leaves to the root): width w, first of its columns, first of its rows, first of its numbers: the triangle row by row with inverse diagonals, then w per row. code: place in L, 0: no entry, negative: inverse of a diagonal.
"""
function column_groups(st)
    nx = length(st.Lp) - 1; rows(j) = view(st.Li, st.Lp[j]+1:st.Lp[j+1]-1); up(j) = isempty(rows(j)) ? 0 : Int(first(rows(j))); done = falses(nx); sets = Vector{Int}[]
    for j in 1:nx
        done[j] && continue; I = [j]; R = Set{Int}(rows(j)); best = 1; while length(I) < 8; k = up(I[end]); (k == 0 || done[k]) && break; own = length(rows(k)); left = length(setdiff(R, k)); push!(I, k); union!(R, rows(k)); delete!(R, k); length(R) < left + own || (pop!(I); break); end
        w = 2^floor(Int, log2(length(I))); push!(sets, I[1:w]); done[I[1:w]] .= true
    end
    sort!(sets; by=last); place(i, j) = (p = searchsortedfirst(rows(j), i); p <= length(rows(j)) && rows(j)[p] == i ? st.Lp[j] + p : 0); w = Int[]; cols = Int[]; row = Int[]; code = Int[]; cp = Int[]; rp = [1]; vp = Int[]
    for I in sets; push!(w, length(I)); push!(cp, length(cols)); push!(vp, length(code)); append!(cols, I); for (a, i) in enumerate(I), b in 1:a; push!(code, a == b ? -st.Lp[i] : place(i, I[b])); end; for i in setdiff(sort!(unique(reduce(vcat, rows.(I)))), I); push!(row, i); append!(code, place.(i, I)); end; push!(rp, length(row) + 1); end
    return (; n=length(sets), w, cols, row, code, cp, rp, vp)
end
"the numbers of these groups for the steps of a list"
function groups_kernel!(J, L, code, steps); i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); @inbounds if i <= length(code); c = Int(code[i]); t = Int(steps[s_]); J[i, s_] = c == 0 ? 0.0 : c > 0 ? L[c, t] : 1 / L[-c, t]; end; return; end
"one group of W columns of  v <- L^-1 v  (down_!) and  v <- L^-T v  (up_!): the triangle in registers, the rows four at a time"
@generated function down_!(::Val{W}, V, c, s_, J, G, g) where W
    y(k) = Symbol(:y, k); n = W * (W + 1) ÷ 2; tri = Expr(:block); for k in 1:W; e = y(k); for l in 1:k-1; e = :(muladd(-J[o+$(k * (k - 1) ÷ 2 + l), s_], $(y(l)), $e)); end; push!(tri.args, :($(y(k)) = $e * J[o+$(k * (k + 1) ÷ 2), s_]), :(V[c, G.cols[q+$k], s_] = $(y(k)))); end
    some_rows(m) = (b = Expr(:block); for u in 1:m; push!(b.args, :($(Symbol(:i, u)) = Int(G.row[p+$(u - 1)]))); end; for u in 1:m, k in 1:W; push!(b.args, :($(Symbol(:f, u, :_, k)) = J[a+$((u - 1) * W + k), s_])); end; for u in 1:m; push!(b.args, :($(Symbol(:v, u)) = V[c, $(Symbol(:i, u)), s_])); end;
        for u in 1:m; e = Symbol(:v, u); for k in 1:W; e = :(muladd(-$(Symbol(:f, u, :_, k)), $(y(k)), $e)); end; push!(b.args, :(V[c, $(Symbol(:i, u)), s_] = $e)); end; b)
    return quote
        @inbounds begin
            o = Int(G.vp[g]); q = Int(G.cp[g]); $((:($(y(k)) = V[c, G.cols[q+$k], s_]) for k in 1:W)...); $(foldl((a, b) -> :($a & $b), (:($(y(k)) == 0) for k in 1:W))) && return; $tri; a = o + $n; p = Int(G.rp[g]); z = Int(G.rp[g+1]) - 1      # nothing here: only the few coordinates between the stores and the root have any
            while p + 3 <= z; $(some_rows(4)); p += 4; a += $(4W); end; while p <= z; $(some_rows(1)); p += 1; a += $W; end
        end
        return
    end
end
@generated function up_!(::Val{W}, V, c, s_, J, G, g) where W
    y(k) = Symbol(:y, k); n = W * (W + 1) ÷ 2; tri = Expr(:block); for k in W:-1:1; e = y(k); for l in k+1:W; e = :(muladd(-J[o+$(l * (l - 1) ÷ 2 + k), s_], $(y(l)), $e)); end; push!(tri.args, :($(y(k)) = $e * J[o+$(k * (k + 1) ÷ 2), s_]), :(V[c, G.cols[q+$k], s_] = $(y(k)))); end
    some_rows(m) = (b = Expr(:block); for u in 1:m; push!(b.args, :($(Symbol(:i, u)) = Int(G.row[p+$(u - 1)]))); end; for u in 1:m, k in 1:W; push!(b.args, :($(Symbol(:f, u, :_, k)) = J[a+$((u - 1) * W + k), s_])); end; for u in 1:m; push!(b.args, :($(Symbol(:v, u)) = V[c, $(Symbol(:i, u)), s_])); end;
        for u in 1:m, k in 1:W; push!(b.args, :($(y(k)) = muladd(-$(Symbol(:f, u, :_, k)), $(Symbol(:v, u)), $(y(k))))); end; b)
    return quote
        @inbounds begin
            o = Int(G.vp[g]); q = Int(G.cp[g]); $((:($(y(k)) = V[c, G.cols[q+$k], s_]) for k in 1:W)...); a = o + $n; p = Int(G.rp[g]); z = Int(G.rp[g+1]) - 1
            while p + 3 <= z; $(some_rows(4)); p += 4; a += $(4W); end; while p <= z; $(some_rows(1)); p += 1; a += $W; end; $tri
        end
        return
    end
end
@inline weight(::Nothing, q, c, r, t) = 1.0
@inline weight(Z, q, c, r, t) = @inbounds c <= r ? Z[q, t] : Z[q, t] - Z[q, after(t, size(Z, 2))]
@inline weight(P::NamedTuple, q, c, r, t) = (Z = P.Z; @inbounds (j = Int(P.zone[q]); x = Z[q, t]; y = x - Z[q, after(t, size(Z, 2))]; c <= P.p && return muladd(P.signs[c, j], x, P.signs[c, r+j] * y); k = size(P.pick, 1); c -= P.p; c <= k ? (P.pick[c, t] == j ? x : 0.0) : P.pick[c-k, t] == j ? y : 0.0))      # a probe: all labels at once; after the p probes the labels picked, Z_t, then Z_t - Z_(t+1)
const ROWS = 256                                           # rows that a block of lanes makes one after the other: a lane waits for memory most of the time, so many blocks side by side
"""
U (right-hand side, row, place) <- what these answers leave of the changes, for the merged rows times the roots of their weights, then the rows X of the capped limits; so the energies are U U'. more: V are second answers, added to U.
"""
function changes_kernel!(U, V, steps, cols, Z, wm, M, Y, r, more)
    c = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; g = Int(blockIdx().y); s_ = Int(blockIdx().z); c <= size(U, 1) || return; k0 = ROWS * (g - 1) + 1; k1 = min(ROWS * g, M.n); t = Int(steps[s_]); mine_ = those(cols, c, s_)
    @inbounds begin
        if more; for k in k0:k1; U[c, k, s_] = muladd(CUDA.sqrt(wm[k, t]), long_row(p -> M.c.v[p], p -> M.c.i[p], V, c, s_, Int(M.c.p[k]), Int(M.c.p[k+1]) - 1), U[c, k, s_]); end; return; end
        for k in k0:min(k1, M.on); U[c, k, s_] = 0.0; end; k0 <= M.on && for p in mine_; q = which(cols, p); z = weight(Z, q, c, r, t); for e in M.q.p[q]:M.q.p[q+1]-1; k0 <= M.q.i[e] <= k1 && (U[c, M.q.i[e], s_] += M.q.v[e] * z); end; end
        for k in k0:k1; x = long_row(p -> M.c.v[p], p -> M.c.i[p], V, c, s_, Int(M.c.p[k]), Int(M.c.p[k+1]) - 1); k <= M.on && (x += U[c, k, s_]); U[c, k, s_] = x * CUDA.sqrt(wm[k, t]); end
        g == 1 || return; n = Int(Y.n[t]); o = Int(Y.at[t]); for j in 1:size(U, 2)-M.n; s = 0.0; if j <= n; for p in mine_; q = which(cols, p); s = muladd(Y.X[q, o+j], weight(Z, q, c, r, t), s); end; end; U[c, M.n+j, s_] = s; end
    end
    return
end
"W (label, j-th capped limit, place) <- X'(changes that the labels ask for), 0 beyond the step's own number of them"
function caps_kernel!(W, steps, cols, Z, Y, r); c = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); c <= size(W, 1) || return; @inbounds begin; t = Int(steps[s_]); n = Int(Y.n[t]); o = Int(Y.at[t]); for j in axes(W, 2); s = 0.0; if j <= n; for p in those(cols, c, s_); q = which(cols, p); s = muladd(Y.X[q, o+j], weight(Z, q, c, r, t), s); end; end; W[c, j, s_] = s; end; end; return; end
# The energies of the coarse vectors from the forward half: what the labels' changes cost with the coordinates held, less V V'. The error is of first order in that of the factor, where the factor was made with ordinary digits up to 1e5 times what is allowed (so all steps are factored with twice the digits), and no bound on single numbers shows it. So the matrix F (2r, 2r) of a step is tried
# on PROBES vectors with entries +-1 / sqrt(own energy of the label): F times them must be what their own answers (two solves) say by the forces, as in `same_energies!` of barrier/src/cg.jl, but for the whole matrix and not its diagonal alone. If one entry of F is off by more than is allowed, each
# probe shows it with probability 1/2 or more (of two vectors that differ in one sign one shows it at least), fewer than SEEN of them with 0.03 % at most, and an entry off the diagonal stands in two rows. One probe alone in SEEN's place would find many steps whose errors are only
# many, each below what is allowed.
const PROBES = 16; const SEEN = 2; const LARGE = 4             # one probe is enough where it shows more than LARGE times what is allowed: such an error is missed with probability 2^-16 at most
# Where the half energies are wrong (factors with twice the digits), all wrong entries mostly stand in the row of one label: one that has so much with the coordinates held that its round-off comes near what is allowed. So the rows of the PICKS labels with the most of it are made from their own answers, in the same solves
# as the probes: with the other labels by the forces, among themselves as squares (the forces on such a label have its round-off again).
const PICKS = 8
"E (label, 1, place) <- what a label has with the coordinates held in parts of its own energy (scale: 1 / that, 0: none)"
function share_kernel!(E, X, F, scale); j = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); @inbounds if j <= length(scale); a = b = 0.0; for z in F.p[j]:F.p[j+1]-1; a = muladd(X[1, z, s_], X[1, z, s_], a); b = muladd(X[2, z, s_], X[2, z, s_], b); end; E[j, 1, s_] = max(a, b) * scale[j]; end; return; end
"pick (rank, step) <- the labels with the largest of these"
function pick_kernel!(pick, steps, E, r)
    s_ = Int(blockIdx().x); t = Int(steps[s_]); @inbounds for i in 1:size(pick, 1); k = 0; for j in 1:r; new = true; for x in 1:i-1; new &= pick[x, t] != j; end; new && (k == 0 || E[j, 1, s_] > E[k, 1, s_]) && (k = j); end; pick[i, t] = k; end; return
end
"rows and columns of the picked labels in A, B, C from their answers U (after the p probes); H: the products of these. One block per label, one lane per right-hand side"
function own_rows!(A, B, C, U, H, X, F, steps, pick, p)
    c = Int(threadIdx().x); i = Int(blockIdx().x); s_ = Int(blockIdx().y); k = size(pick, 1); @inbounds begin; t = Int(steps[s_]); one_ = c <= k; j = Int(pick[one_ ? c : c-k, t]); z = 0; for x in 1:k; pick[x, t] == i && (z = x); end
        if z > 0; z1, z2 = H[z, c, s_], H[k+z, c, s_]      # both picked
        else; z1 = z2 = 0.0; for y in F.p[i]:F.p[i+1]-1; u = U[p+c, F.row[y], s_]; z1 = muladd(X[1, y, s_], u, z1); z2 = muladd(X[2, y, s_], u, z2); end; end
        if one_; A[i, j, t] = z1; z > 0 || (A[j, i, t] = z1; B[j, i, t] = z2); else; B[i, j, t] = z1; C[i, j, t] = z2; z > 0 || (C[j, i, t] = z2); end
    end; return
end
"""
F: per label j (p) the merged rows that it changes (row), of each its stores (e.i) and their changes (e.v). And per pair of labels that change a row together (at: i + r (j - 1)) the places of the two in this list, for all such rows (pp, z1, z2).
"""
function label_rows(M, zone, r)
    l = [Dict{Int,Vector{Tuple{Int,Float64}}}() for _ in 1:r]; for k in 1:M.on, p in M.s.p[k]:M.s.p[k+1]-1; push!(get!(() -> Tuple{Int,Float64}[], l[zone[M.s.i[p]]], k), (M.s.i[p], M.s.v[p])); end; o = [(k, d[k]) for d in l for k in sort!(collect(keys(d)))]; p = cumsum([1; length.(l)])
    here = [Tuple{Int,Int}[] for _ in 1:M.on]; for j in 1:r, z in p[j]:p[j+1]-1; push!(here[first(o[z])], (j, z)); end; D = Dict{Int,Vector{Tuple{Int,Int}}}(); for h in here, (j, z2) in h, (i, z1) in h; push!(get!(() -> Tuple{Int,Int}[], D, i + r * (j - 1)), (z1, z2)); end; at = sort!(collect(keys(D))); w = [D[a] for a in at]
    return (; p, row=first.(o), e=rows_of(last.(o)), at, pp=cumsum([1; length.(w)]), z1=Int[x[1] for v in w for x in v], z2=Int[x[2] for v in w for x in v])
end
"X (1: Z_t, 2: Z_t - Z_(t+1); row of a label; place) <- the changes that the labels ask for, times the roots of the weights"
function rows_kernel!(X, steps, F, Z, wm); z = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); z <= size(X, 2) || return; @inbounds begin; t = Int(steps[s_]); t2 = after(t, size(Z, 2)); a = b = 0.0; for p in F.e.p[z]:F.e.p[z+1]-1; x = Z[F.e.i[p], t]; a = muladd(F.e.v[p], x, a); b = muladd(F.e.v[p], x - Z[F.e.i[p], t2], b); end; g = CUDA.sqrt(wm[F.row[z], t]); X[1, z, s_] = g * a; X[2, z, s_] = g * b; end; return; end
"bad <- 1: the round-off of these energies is above `most` for some label (`small_roundoff`): known before any answer"
function rough_kernel!(bad, X, F, most); j = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); @inbounds if j <= length(most); a = b = 0.0; for z in F.p[j]:F.p[j+1]-1; a = muladd(X[1, z, s_], X[1, z, s_], a); b = muladd(X[2, z, s_], X[2, z, s_], b); end; max(a, b) * eps() / 2 <= most[j] || (bad[s_] = Int32(1)); end; return; end
"A, B, C += what the labels' changes cost with the coordinates held, X X' over the rows that two labels share"
function held_kernel!(A, B, C, X, steps, F); n = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); n <= length(F.at) || return; @inbounds begin; r = size(A, 1); t = Int(steps[s_]); x = Int(F.at[n]); j = (x - 1) ÷ r + 1; i = x - (j - 1) * r; a = b = c = 0.0; for p in F.pp[n]:F.pp[n+1]-1; z, y = F.z1[p], F.z2[p]; a = muladd(X[1, z, s_], X[1, y, s_], a); b = muladd(X[1, z, s_], X[2, y, s_], b); c = muladd(X[2, z, s_], X[2, y, s_], c); end; A[i, j, t] += a; B[i, j, t] += b; C[i, j, t] += c; end; return; end
"bad <- 2: for SEEN probes (or for one, LARGE times as far) F times the probe, Y (label, probe, place), is further from the forces that its answer U leaves than `least` times the root of the label's own energy (signs: its inverse). One lane per probe, one block per label"
function probe_kernel!(bad, Y, U, X, F, signs, least)
    c = Int(threadIdx().x); j = Int(blockIdx().x); s_ = Int(blockIdx().y); r = size(Y, 1) ÷ 2; a = b = 0.0
    @inbounds begin; for z in F.p[j]:F.p[j+1]-1; u = U[c, F.row[z], s_]; a = muladd(X[1, z, s_], u, a); b = muladd(X[2, z, s_], u, b); end; g = abs(signs[c, j]); n = max(CUDA.sync_threads_count(abs(a - Y[j, c, s_]) * g > least), CUDA.sync_threads_count(abs(b - Y[r+j, c, s_]) * g > least)); f = CUDA.sync_threads_count(max(abs(a - Y[j, c, s_]), abs(b - Y[r+j, c, s_])) * g > LARGE * least); c == 1 && (n >= SEEN || f > 0) && (bad[s_] = Int32(2)); end; return
end
"Q (number, step) <- the numbers of the groups: beta, abar, R"
function group_numbers!(Q, wm, N)
    n = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); n <= N.n || return; s = 0.0
    @inbounds begin
        n > N.ng && (g = Int(N.of[n-N.ng]); be = 0.0; for p in N.beta.p[g]:N.beta.p[g+1]-1; be += wm[N.beta.i[p], t]; end)
        if n <= N.ng; for p in N.beta.p[n]:N.beta.p[n+1]-1; s += wm[N.beta.i[p], t]; end
        elseif n <= N.ng + N.na; for p in N.a.p[n-N.ng]:N.a.p[n-N.ng+1]-1; s = muladd(wm[N.a.i[p], t], N.a.v[p], s); end; s = be > 0 ? s / be : 0.0
        else; for p in N.r.p[n-N.ng-N.na]:N.r.p[n-N.ng-N.na+1]-1; s = muladd(wm[N.r.k[p], t] * (wm[N.r.l[p], t] / be), N.r.v[p], s); end; be > 0 || (s = 0.0); end
        Q[n, t] = s
    end; return
end
"V (row of `half_rows`, place, step - o) <- the lower part of L^-1 o, and in the first K places what is left of o for the top"
function low_kernel!(V, L, E, o)
    c = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); t = o + s_; c <= E.nq || return
    @inbounds begin
        for j in 1:E.m; V[c, j, s_] = 0.0; end; (; low, up) = E; for j in Int(low.p[c]):Int(low.p[c+1])-1; e = Int(low.start[j]); V[c, low.to[j], s_] = (low.b[j] - long_row(p -> L[low.pos[p], t], p -> low.from[p], V, c, s_, e + 1, Int(low.start[j+1]) - 1)) / L[low.pos[e], t]; end
        for j in Int(up.p[c]):Int(up.p[c+1])-1; V[c, up.T[j], s_] = up.b[j] - long_row(p -> L[up.pos[p], t], p -> up.from[p], V, c, s_, Int(up.start[j]), Int(up.start[j+1]) - 1); end
    end; return
end
"D <- the triangle of the top"
function top_kernel!(D, L, at, o); i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); @inbounds i <= length(at) && (p = Int(at[i]); D[i, s_] = p == 0 ? 0.0 : L[p, o+s_]); return; end
"R of two stores, and what a store has with the coordinates held"
@inline rest(Q, N, p, q, t) = (s = 0.0; @inbounds (for z in N.pairs.p[p]:N.pairs.p[p+1]-1; N.pairs.j[z] == q && (s += Q[N.pairs.i[z], t]); end); s)
@inline held(Q, N, ent, r, q, t) = (s = rest(Q, N, q, q, t); @inbounds (for e in ent.p[r]:ent.p[r+1]-1; s = muladd(Q[ent.n[e], t], Q[ent.e[e], t]^2, s); end); s)
"H <- the energies of the pairs of a bin from the half solves' products B (row, row, bin, place): R + abar_n abar_m (beta_n [n = m] - beta_n beta_m y_n'y_m); A: H scaled by what the stores have with the coordinates held, for the test of the pivots"
function bins_groups!(H, A, Q, B, N, E, C, o)
    b = size(H, 1); x = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; k = Int(blockIdx().y); s_ = Int(blockIdx().z); t = o + s_; x <= b * b || return; ent = E.ent
    @inbounds begin; i, j, p, q = pair(x, b, k, C); if p == 0; H[i, j, k, t] = 0.0; A[i, j, k, s_] = i == j ? 1.0 : 0.0
        else; h = rest(Q, N, p, q, t); r1, r2 = (k - 1) * b + i, (k - 1) * b + j; z0 = (k - 1) * E.w
            for e in ent.p[r1]:ent.p[r1+1]-1, f in ent.p[r2]:ent.p[r2+1]-1; n, m = ent.n[e], ent.n[f]; be = Q[n, t]; h = muladd(Q[ent.e[e], t] * Q[ent.e[f], t], (n == m ? be : 0.0) - be * Q[m, t] * B[ent.z[e]-z0, ent.z[f]-z0, k, s_], h); end
            H[i, j, k, t] = h; A[i, j, k, s_] = i == j ? h / held(Q, N, ent, r1, p, t) : h / CUDA.sqrt(held(Q, N, ent, r1, p, t) * held(Q, N, ent, r2, q, t)); end; end; return
end
"the same for the single stores, H1 <- their energies; groups of b of them stand after the bins in bad"
function singles_groups!(H1, bad, Q, V, N, E, C, m, o, loss)
    b, nb, n1 = m; c = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); t = o + s_; c <= n1 || return; ent = E.ent; r = b * nb + c
    @inbounds begin; P = ent.p[r]:ent.p[r+1]-1; s = 0.0; for j in axes(V, 2); x = 0.0; for e in P; x = muladd(Q[ent.n[e], t] * Q[ent.e[e], t], V[ent.z[e], j, s_], x); end; s = muladd(x, x, s); end
        e = held(Q, N, ent, r, Int(C.who[r]), t); H1[c, t] = e - s; e - s > loss * e || (bad[nb+(c-1)÷b+1, t] = true); end; return
end
"place x (of b * b) in the matrix of a bin k: row, column and their stores (0: none, or of different blocks)"
@inline pair(x, b, k, C) = (j = (x - 1) ÷ b + 1; i = x - (j - 1) * b; p = (k - 1) * b + i; q = (k - 1) * b + j; @inbounds C.part[p] == C.part[q] && C.who[p] > 0 && C.who[q] > 0 ? (i, j, Int(C.who[p]), Int(C.who[q])) : (i, j, 0, 0))
"bad: a pivot of a bin (after its factorisation in A; info of the library) is below `loss`: the energies need full answers"
function bins_test!(bad, A, info, o, loss); b = size(A, 1); k = Int(blockIdx().x); s_ = Int(blockIdx().y); t = o + s_; if threadIdx().x == 1; @inbounds begin; y = info[(s_-1)*size(A, 3)+k] != 0; for i in 1:b; y |= !(A[i, i, k, s_]^2 > loss); end; bad[k, t] = y; end; end; return; end
"sum of f(p) V[c, idx(p), s] over p in a:b, eight or four at a time: the lane waits for memory once in place of eight times"
@inline function long_row(f, idx, V, c, s, a, b)
    y = 0.0; p = a
    @inbounds begin
        while p + 7 <= b; y = some(y, f, idx, V, c, s, p, Val(8)); p += 8; end
        while p + 3 <= b; y = some(y, f, idx, V, c, s, p, Val(4)); p += 4; end
        while p <= b; y = muladd(f(p), V[c, idx(p), s], y); p += 1; end
    end
    return y
end
@inline some(y, f, idx, V, c, s, p, m) = (i = ntuple(k -> idx(p + k - 1), m); g = ntuple(k -> f(p + k - 1), m); chain_(y, g, ntuple(k -> (@inbounds V[c, i[k], s]), m)))
@inline chain_(y, ::Tuple{}, ::Tuple{}) = y
@inline chain_(y, g, v) = chain_(muladd(g[1], v[1], y), Base.tail(g), Base.tail(v))
"H1 <- energies of single stores from their answers U; first, t: the row before the first one and the step of every place"
function singles_kernel!(H1, U, first_, t, o); c = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); @inbounds if c <= size(U, 1); i = first_[s_] + c - o; i <= size(H1, 1) || return; s = 0.0; for k in axes(U, 2); s = muladd(U[c, k, s_], U[c, k, s_], s); end; H1[i, t[s_]] = s; end; return; end
"the last part, by (place in a bin, bin, step): nothing between blocks that share a bin; capped limits (they are in the full answers already: bad), the stores' own energies; own2: the whole energy of every store alone"
function bins_kernel!(H, own2, own, bad, C, Y, o)
    b = size(H, 1); x = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; k = Int(blockIdx().y); t = o + Int(blockIdx().z); x <= b * b || return
    @inbounds begin; i, j, p, q = pair(x, b, k, C); e = p == 0 ? 0.0 : H[i, j, k, t]; p == 0 || bad[k, t] || (e = capped(e, Y, p, q, t)); i == j && p > 0 && (e += own[q, t]; own2[q, t] = e); H[i, j, k, t] = e; end; return
end
@inline capped(e, Y, p, q, t) = (@inbounds begin; o = Int(Y.at[t]); for j in o+1:o+Int(Y.n[t]); e = muladd(Y.X[p, j], Y.X[q, j], e); end; end; e)
function singles_own!(H1, own2, own, bad, C, Y, m, o); b, nb = m; c = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = o + Int(blockIdx().y); @inbounds if c <= size(H1, 1); q = Int(C.who[b*nb+c]); e = H1[c, t]; bad[nb+(c-1)÷b+1, t] || (e = capped(e, Y, q, q, t)); e += own[q, t]; H1[c, t] = e; own2[q, t] = e; end; return; end
"own <- energy of a store at limits that it alone changes, and its wall"
function own_kernel!(own, w, alone, o); q = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); @inbounds if q <= size(own, 1); s = w[o+q, t]; for p in alone.p[q]:alone.p[q+1]-1; s = muladd(w[alone.i[p], t], alone.v[p], s); end; own[q, t] = s; end; return; end

"Z <- 1 / (F_ii(t) + F_ii(t-1) + Lambda_i(t)), the largest of a label and step 1. One lane per label"
function weights_kernel!(Z, own2, lam, labels)
    j = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); t0 = before(t, size(Z, 2)); 2j <= length(labels.p) - 1 || return
    @inbounds begin; top = 0.0; for p in labels.p[j]:labels.p[j+1]-1; q = labels.i[p]; z = 1 / (own2[q, t] + own2[q, t0] + lam[q, t]); Z[q, t] = z; top = max(top, z); end; for p in labels.p[j]:labels.p[j+1]-1; Z[labels.i[p], t] /= top; end; end; return
end
"per label and step: the stores' own level limits, sum lam Z^2"
function label_own!(g, Z, lam, labels); j = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); @inbounds if j <= size(g, 1); s = 0.0; for p in labels.p[j]:labels.p[j+1]-1; q = labels.i[p]; s = muladd(lam[q, t], Z[q, t]^2, s); end; g[j, t] = s; end; return; end
"the stores' own energies onto the diagonals of A = Z'F Z, B = Z'F D, C = D'F D, D = Z_t - Z_(t+1), and these diagonals apart"
function coarse_own!(A, B, C, diag_, steps, Z, own, labels)
    j = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y)
    @inbounds if j <= size(diag_, 1); t = Int(steps[s_]); t2 = after(t, size(Z, 2)); a = b = c = 0.0; for p in labels.p[j]:labels.p[j+1]-1; q = labels.i[p]; x = Z[q, t]; y = x - Z[q, t2]; e = own[q, t]; a += e * x^2; b += e * x * y; c += e * y^2; end
        diag_[j, 1, t] = (A[j, j, t] += a); diag_[j, 2, t] = (B[j, j, t] += b); diag_[j, 3, t] = (C[j, j, t] += c); end; return
end
"from these energies the couplings K_t = Z_t'F_t Z_(t+1) and the row sums g_t: barrier/src/cg.jl, `even!`. Summed in double, then rounded to the chain's precision"
function coarse_couple!(K, A, B, C); r = size(A, 1); i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); @inbounds if i <= r * r; j = (i - 1) ÷ r + 1; k = i - (j - 1) * r; b = B[k, j, t]; C[k, j, t] -= b; K[k, j, 1, t] = A[k, j, t] - b; end; return; end
function coarse_rows!(g, B, C, own); r = size(B, 1); i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); @inbounds if i <= r * r; j = (i - 1) ÷ r + 1; k = i - (j - 1) * r; s = B[k, j, t] + C[k, j, before(t, size(B, 3))]; k == j && (s += own[j, t]); g[k, j, 1, t] = s; end; return; end
"""
Which steps are stiff (`heavy` there): some label's energy times the round-off above 0.01 of its own energy in the mean of the year; then the weights are made equal at both ends of such a step. On the CPU, rare: Z, stiff and the diagonals as arrays there.
Returns the steps whose energies have to be made again (none: done), and changes Z.
"""
function even!(Z, stiff, zone, r)
    ns, T = size(Z); first_ = something(findfirst(!, stiff), T); t = first_; todo = zeros(Bool, T); top = zeros(r)      # from a step that is not stiff once around; all stiff: one run
    for _ in 1:T
        u = after(t, T); t = u; (stiff[u] && (!stiff[before(u, T)] || u == after(first_, T))) || continue; I = [u]; while stiff[I[end]] && length(I) < T; push!(I, after(I[end], T)); end
        fill!(top, 0.0); w = [minimum(@view Z[q, I]) for q in 1:ns]; for q in 1:ns; top[zone[q]] = max(top[zone[q]], w[q]); end; w ./= view(top, zone)
        for l in I; view(Z, :, l) == w && continue; Z[:, l] .= w; todo[l] = todo[before(l, T)] = true; end
    end
    return findall(todo)
end
function heavy_kernel!(stiff, diag_, own); t = Int(blockIdx().x); s = Int32(0); @inbounds for j in axes(diag_, 1); e = diag_[j, 1, t]; e = max(e, e - 2diag_[j, 2, t] + diag_[j, 3, t]); e * eps() / 2 > 0.01 * own[j] && (s = Int32(1)); end; @inbounds stiff[t] = s; return; end
