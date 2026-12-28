# Energies of the levels' changes, for many right-hand sides per step: one block of NL lanes per step of a piece and NL right-hand sides, every lane its own; all lanes read the same numbers of the factor, so no barriers.
# From the forward half of the solves (`half_kernel!`), as `half_blocks!` of barrier/src/cg.jl: a tenth of the numbers, but digits are lost where the step answers with nearly the whole energy; or from full answers as sums of squares (`answers_kernel!`, `changes_kernel!`).
# The coarse vectors have full answers in every step: their half energies were off by up to 1e4 of what is allowed in steps where neither the pivots nor the round-off of the energy held show it.
"right-hand side c at a place s: its stores are which(cols, p), p in those(cols, c, s). cols: (p, i), sums of stores, the same at every place; or (who, first): the store in row first[s] + c of the blocks' chains, if there is one"
@inline those(cols, c, s) = @inbounds haskey(cols, :first) ? (r = cols.first[s] + c; r <= length(cols.who) && cols.who[r] > 0 ? (Int(cols.who[r]):Int(cols.who[r])) : (1:0)) : Int(cols.p[c]):Int(cols.p[c+1])-1
@inline which(cols, p) = haskey(cols, :first) ? p : @inbounds Int(cols.i[p])
"""
V (right-hand side, coordinate, place in the piece) <- the step's answer to the changes that the right-hand sides ask for: a unit of e(t) - e(t+1) of a store (Z = nothing), or a sum of stores with the coarse space's weights: columns 1:r Z_t, r+1:2r Z_t - Z_(t+1).
"""
function answers_kernel!(V, steps, cols, Z, L, wm, S, M, r)
    c = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); c <= size(V, 1) || return; nx = S.nx
    @inbounds begin
        t = Int(steps[s_]); for i in 1:nx; V[c, i, s_] = 0.0; end
        for p in those(cols, c, s_); q = which(cols, p); z = weight(Z, q, c, r, t); for e in M.fp[q]:M.fp[q+1]-1; V[c, M.fi[e], s_] -= wm[M.fk[e], t] * M.fv[e] * z; end; end
        for j in 1:nx; s = V[c, j, s_]; s == 0 && continue; a = Int(S.Lp[j]); s /= L[a, t]; V[c, j, s_] = s; long_column!(s, p -> L[p, t], p -> S.Li[p], V, c, s_, a + 1, Int(S.Lp[j+1]) - 1); end      # only the few coordinates between the stores and the root
        for j in nx:-1:1; a = Int(S.Lp[j]); V[c, j, s_] = (V[c, j, s_] - long_row(p -> L[p, t], p -> S.Li[p], V, c, s_, a + 1, Int(S.Lp[j+1]) - 1)) / L[a, t]; end
    end
    return
end
@inline weight(::Nothing, q, c, r, t) = 1.0
@inline weight(Z, q, c, r, t) = @inbounds c <= r ? Z[q, t] : Z[q, t] - Z[q, after(t, size(Z, 2))]
const ROWS = 256                                           # rows that a block of lanes makes one after the other: a lane waits for memory most of the time, so many blocks side by side
"""
U (right-hand side, row, place) <- what these answers leave of the changes, for the merged rows times the roots of their weights, then the rows X of the capped limits; so the energies are U U'.
"""
function changes_kernel!(U, V, steps, cols, Z, wm, M, Y, r)
    c = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; g = Int(blockIdx().y); s_ = Int(blockIdx().z); c <= size(U, 1) || return; k0 = ROWS * (g - 1) + 1; k1 = min(ROWS * g, M.n); t = Int(steps[s_]); mine_ = those(cols, c, s_)
    @inbounds begin
        for k in k0:k1; U[c, k, s_] = long_row(p -> M.c.v[p], p -> M.c.i[p], V, c, s_, Int(M.c.p[k]), Int(M.c.p[k+1]) - 1); end
        k0 <= M.on && for p in mine_; q = which(cols, p); z = weight(Z, q, c, r, t); for e in M.q.p[q]:M.q.p[q+1]-1; k0 <= M.q.i[e] <= k1 && (U[c, M.q.i[e], s_] += M.q.v[e] * z); end; end
        for k in k0:k1; U[c, k, s_] *= CUDA.sqrt(wm[k, t]); end
        g == 1 || return; n = Int(Y.n[t]); o = Int(Y.at[t]); for j in 1:size(U, 2)-M.n; s = 0.0; if j <= n; for p in mine_; q = which(cols, p); s = muladd(Y.X[q, o+j], weight(Z, q, c, r, t), s); end; end; U[c, M.n+j, s_] = s; end
    end
    return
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
"V[c, to(p), s] -= f(p) x for p in a:b, all places different; four at a time as in `long_row`"
@inline function long_column!(x, f, to, V, c, s, a, b)
    p = a
    @inbounds begin
        while p + 3 <= b
            i1, i2, i3, i4 = to(p), to(p + 1), to(p + 2), to(p + 3); f1, f2, f3, f4 = f(p), f(p + 1), f(p + 2), f(p + 3); v1, v2, v3, v4 = V[c, i1, s], V[c, i2, s], V[c, i3, s], V[c, i4, s]
            V[c, i1, s] = muladd(-f1, x, v1); V[c, i2, s] = muladd(-f2, x, v2); V[c, i3, s] = muladd(-f3, x, v3); V[c, i4, s] = muladd(-f4, x, v4); p += 4
        end
        while p <= b; V[c, to(p), s] -= f(p) * x; p += 1; end
    end
    return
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
