# Energies of the levels' changes, for many right-hand sides per step: one block of NL lanes per step of a piece and NL right-hand sides, every lane its own; all lanes read the same numbers of the factor, so no barriers.
# From the forward half of the solves (`half_kernel!`), as `half_blocks!` of barrier/src/cg.jl: a tenth of the numbers, but digits are lost where the step answers with nearly the whole energy; or from full answers as sums of squares (`answers_kernel!`, `changes_kernel!`).
# The coarse vectors have full answers in every step: their half energies were off by up to 1e4 of what is allowed in steps where neither the pivots nor the round-off of the energy held show it. Theirs are half energies with a test of their own (`probe_kernel!`), full answers where it fails.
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
@inline weight(P::NamedTuple, q, c, r, t) = (Z = P.Z; @inbounds (j = Int(P.zone[q]); x = Z[q, t]; muladd(P.signs[c, j], x, P.signs[c, r+j] * (x - Z[q, after(t, size(Z, 2))]))))      # a probe: all labels at once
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
# The energies of the coarse vectors from the forward half: what the labels' changes cost with the coordinates held, less V V'. The error is of first order in that of the factor, in some steps 1e4 times what is allowed, and no bound on single numbers shows it. So the matrix F (2r, 2r) of a step is tried
# on PROBES vectors with entries +-1 / sqrt(own energy of the label): F times them must be what their own answers (two solves) say by the forces, as in `same_energies!` of barrier/src/cg.jl, but for the whole matrix and not its diagonal alone. If one entry of F is off by more than is allowed, each
# probe shows it with probability 1/2 or more (of two vectors that differ in one sign one shows it at least), fewer than SEEN of them with 0.03 % at most, and an entry off the diagonal stands in two rows. One probe alone in SEEN's place would find many steps whose errors are only
# many, each below what is allowed.
const PROBES = 16; const SEEN = 2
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
"bad <- 2: for SEEN probes F times the probe, Y (label, probe, place), is further from the forces that its answer U leaves than `least` times the root of the label's own energy (signs: its inverse). One lane per probe, one block per label"
function probe_kernel!(bad, Y, U, X, F, signs, least)
    c = Int(threadIdx().x); j = Int(blockIdx().x); s_ = Int(blockIdx().y); r = size(Y, 1) ÷ 2; a = b = 0.0
    @inbounds begin; for z in F.p[j]:F.p[j+1]-1; u = U[c, F.row[z], s_]; a = muladd(X[1, z, s_], u, a); b = muladd(X[2, z, s_], u, b); end; g = abs(signs[c, j]); n = max(CUDA.sync_threads_count(abs(a - Y[j, c, s_]) * g > least), CUDA.sync_threads_count(abs(b - Y[r+j, c, s_]) * g > least)); c == 1 && n >= SEEN && (bad[s_] = Int32(2)); end; return
end
"V (row of the blocks' chains, place, step - o) <- L^-1 of the force of every store on the coordinates; the places: those coordinates that the store's block reaches (tables H, `reached`), the same for all its stores"
function half_kernel!(V, L, wm, M, H, C, o)
    c = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); t = o + s_; c <= size(V, 1) || return
    @inbounds begin
        for j in axes(V, 2); V[c, j, s_] = 0.0; end; q = Int(C.who[c]); q == 0 && return; b = Int(C.part[c]); a = Int(H.p[b+1]) - 1 - size(V, 2); n = Int(H.p[b+1] - H.p[b])
        for e in M.fp[q]:M.fp[q+1]-1; V[c, H.force[e], s_] += wm[M.fk[e], t] * M.fv[e]; end
        for j in axes(V, 2)                                # all lanes at the same place, most of them at the same coordinate
            j > size(V, 2) - n || continue; e = Int(H.start[a+j]); V[c, j, s_] = (V[c, j, s_] - long_row(p -> L[H.pos[p], t], p -> H.from[p], V, c, s_, e + 1, Int(H.start[a+j+1]) - 1)) / L[H.pos[e], t]
        end
    end
    return
end
"energy that stores p and q have in common at the merged rows, the coordinates held"
@inline function in_common(M, wm, p, q, t)
    s = 0.0; @inbounds begin; i, j = Int(M.q.p[p]), Int(M.q.p[q]); while i < M.q.p[p+1] && j < M.q.p[q+1]; a, b = M.q.i[i], M.q.i[j]; a == b && (s = muladd(wm[a, t] * M.q.v[i], M.q.v[j], s)); i += a <= b; j += b <= a; end; end; return s
end
"place x (of b * b) in the matrix of a bin k: row, column and their stores (0: none, or of different blocks)"
@inline pair(x, b, k, C) = (j = (x - 1) ÷ b + 1; i = x - (j - 1) * b; p = (k - 1) * b + i; q = (k - 1) * b + j; @inbounds C.part[p] == C.part[q] && C.who[p] > 0 && C.who[q] > 0 ? (i, j, Int(C.who[p]), Int(C.who[q])) : (i, j, 0, 0))
"H <- what the coordinates held give - H (V V' of `half_kernel!`); A: H scaled by what the stores have with the coordinates held, for the test of the pivots"
function bins_half!(H, A, wm, M, C, o)
    b = size(H, 1); x = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; k = Int(blockIdx().y); s_ = Int(blockIdx().z); t = o + s_; x <= b * b || return
    @inbounds begin; i, j, p, q = pair(x, b, k, C); if p == 0; H[i, j, k, t] = 0.0; A[i, j, k, s_] = i == j ? 1.0 : 0.0
        else; e = in_common(M, wm, p, q, t); h = H[i, j, k, t] = e - H[i, j, k, t]; A[i, j, k, s_] = i == j ? h / e : h / CUDA.sqrt(in_common(M, wm, p, p, t) * in_common(M, wm, q, q, t)); end; end; return
end
"bad: a pivot of a bin (after its factorisation in A; info of the library) is below `loss`: the energies need full answers"
function bins_test!(bad, A, info, o, loss); b = size(A, 1); k = Int(blockIdx().x); s_ = Int(blockIdx().y); t = o + s_; if threadIdx().x == 1; @inbounds begin; y = info[(s_-1)*size(A, 3)+k] != 0; for i in 1:b; y |= !(A[i, i, k, s_]^2 > loss); end; bad[k, t] = y; end; end; return; end
"the same for the single stores, H1 <- their energies; groups of b of them stand after the bins in bad"
function singles_half!(H1, bad, V, wm, M, C, m, o, loss)
    b, nb, n1 = m; c = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); t = o + s_; c <= n1 || return
    @inbounds begin; s = 0.0; for j in axes(V, 2); s = muladd(V[b*nb+c, j, s_], V[b*nb+c, j, s_], s); end; q = Int(C.who[b*nb+c]); e = in_common(M, wm, q, q, t); H1[c, t] = e - s; e - s > loss * e || (bad[nb+(c-1)÷b+1, t] = true); end; return
end
"""
The tables of the forward half, per block of stores: the coordinates that they reach (from place p of the lists on), for each its numbers of L (pos, from `start` on, the diagonal first) and the places of the coordinates that these belong to (from), and the places of the
stores' forces. The places count from the root of the elimination, the last of `most`: near it the blocks reach the same coordinates, which then have the same place, so that lanes side by side read the same numbers (nearest places first).
"""
function reached(st, blocks, fp, fi)
    nx = length(st.Lp) - 1; p = [1]; start = Int[]; pos = Vector{Int}[]; from = Vector{Int}[]; n = 1; force = zeros(Int, length(fi)); first_ = cumsum([0; blocks]); place = zeros(Int, nx)
    for b in eachindex(blocks)
        E = fp[first_[b]+1]:fp[first_[b+1]+1]-1; on = Set(@view fi[E]); I = Int[]; todo = collect(on); while !isempty(todo); j = pop!(todo); push!(I, j); for i in @view st.Li[st.Lp[j]+1:st.Lp[j+1]-1]; i in on || (push!(on, i); push!(todo, i)); end; end
        sort!(I); place[I] .= eachindex(I) .- length(I); force[E] .= place[@view fi[E]]; rows = [Tuple{Int,Int}[(st.Lp[j], 0)] for j in I]; for j in I, q in st.Lp[j]+1:st.Lp[j+1]-1; push!(rows[place[st.Li[q]]+length(I)], (q, place[j])); end
        for l in rows; reverse!(@view l[2:end]); push!(start, n); n += length(l); push!(pos, first.(l)); push!(from, last.(l)); end; push!(p, length(start) + 1)
    end
    most = maximum(diff(p)); return (; p, start=[start; n], pos=reduce(vcat, pos), from=reduce(vcat, from) .+ most, force=force .+ most, most)
end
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
