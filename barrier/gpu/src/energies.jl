# Answers of the steps to many right-hand sides: one block of NL lanes per step of a piece and NL right-hand sides, every lane its own; all lanes read the same numbers of the factor, so no barriers.
"""
U (right-hand side, row, place in the piece): the changes of the merged rows times the roots of their weights that are left after the step's answer, then the rows X of the capped limits; so the energies are U U'. A right-hand side: a unit of
e(t) - e(t+1) of a store (Z = nothing), or a sum of stores with the coarse space's weights: columns 1:r Z_t, r+1:2r Z_t - Z_(t+1). V: work (right-hand side, coordinate, place).
"""
function answers_kernel!(U, V, steps, cols, Z, L, wm, S, M, Y, r, extra)
    c = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); c <= size(U, 1) || return; nx = S.nx
    @inbounds begin
        t = Int(steps[s_]); t2 = after(t, size(L, 2)); mine_ = cols.p[c]:cols.p[c+1]-1; weight(q) = Z === nothing ? 1.0 : c <= r ? Z[q, t] : Z[q, t] - Z[q, t2]
        for i in 1:nx; V[c, i, s_] = 0.0; end
        for p in mine_; q = cols.i[p]; z = weight(q); for e in M.fp[q]:M.fp[q+1]-1; V[c, M.fi[e], s_] -= wm[M.fk[e], t] * M.fv[e] * z; end; end
        for j in 1:nx; s = V[c, j, s_]; s == 0 && continue; s /= L[S.Lp[j], t]; V[c, j, s_] = s; for p in S.Lp[j]+1:S.Lp[j+1]-1; V[c, S.Li[p], s_] -= L[p, t] * s; end; end      # only the few coordinates between the stores and the root
        for j in nx:-1:1; a = Int(S.Lp[j]); V[c, j, s_] = (V[c, j, s_] - long_row(p -> L[p, t], S.Li, V, c, s_, a + 1, Int(S.Lp[j+1]) - 1)) / L[a, t]; end
        for k in 1:M.n; U[c, k, s_] = long_row(p -> M.c.v[p], M.c.i, V, c, s_, Int(M.c.p[k]), Int(M.c.p[k+1]) - 1); end
        for p in mine_; q = cols.i[p]; z = weight(q); for e in M.q.p[q]:M.q.p[q+1]-1; U[c, M.q.i[e], s_] += M.q.v[e] * z; end; end
        for k in 1:M.n; U[c, k, s_] *= CUDA.sqrt(wm[k, t]); end
        n = Int(Y.n[t]); o = Int(Y.at[t]); for j in 1:extra; s = 0.0; if j <= n; for p in mine_; q = cols.i[p]; s = muladd(Y.X[q, o+j], weight(q), s); end; end; U[c, M.n+j, s_] = s; end
    end
    return
end
"sum of f(p) V[c, idx[p], s] over p in a:b, four at a time: the lane waits for memory once in place of four times"
@inline function long_row(f, idx, V, c, s, a, b)
    y = 0.0; p = a
    @inbounds begin
        while p + 3 <= b
            i1, i2, i3, i4 = idx[p], idx[p+1], idx[p+2], idx[p+3]; f1, f2, f3, f4 = f(p), f(p + 1), f(p + 2), f(p + 3); v1, v2, v3, v4 = V[c, i1, s], V[c, i2, s], V[c, i3, s], V[c, i4, s]
            y = muladd(f1, v1, y); y = muladd(f2, v2, y); y = muladd(f3, v3, y); y = muladd(f4, v4, y); p += 4
        end
        while p <= b; y = muladd(f(p), V[c, idx[p], s], y); p += 1; end
    end
    return y
end
"H1 <- energies of the single stores (rows from o + 1 of U)"
function singles_kernel!(H1, U, steps, o)
    c = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); @inbounds if c <= size(H1, 1); s = 0.0; for k in axes(U, 2); s = muladd(U[o+c, k, s_], U[o+c, k, s_], s); end; H1[c, steps[s_]] = s; end; return
end
"after the products: nothing between blocks that share a bin, the stores' own energies on the diagonal; own2: the whole energy of every store alone"
function bins_kernel!(H, own2, own, who, part, o)      # o: steps before the first
    b = size(H, 1); x = Int(threadIdx().x); i = (x - 1) % b + 1; j = (x - 1) ÷ b + 1; k = Int(blockIdx().x); t = o + Int(blockIdx().y); @inbounds if j <= b; ri = (k - 1) * b + i; rj = (k - 1) * b + j; e = part[ri] == part[rj] && who[ri] > 0 ? H[i, j, k, t] : 0.0; if i == j && who[ri] > 0; q = who[ri]; e += own[q, t]; own2[q, t] = e; end; H[i, j, k, t] = e; end; return
end
function singles_own!(H1, own2, own, who, o, o2); c = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = o2 + Int(blockIdx().y); @inbounds if c <= size(H1, 1); q = who[o+c]; e = H1[c, t] + own[q, t]; H1[c, t] = e; own2[q, t] = e; end; return; end
"own <- energy of a store at limits that it alone changes, and its wall"
function own_kernel!(own, w, alone, o); q = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); @inbounds if q <= size(own, 1); s = w[o+q, t]; for p in alone.p[q]:alone.p[q+1]-1; s = muladd(w[alone.i[p], t], alone.v[p], s); end; own[q, t] = s; end; return; end

"Z <- 1 / (F_ii(t) + F_ii(t-1) + Lambda_i(t)), the largest of a label and step 1. One lane per label; o: steps before the first"
function weights_kernel!(Z, own2, lam, labels, o)
    j = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = o + Int(blockIdx().y); t0 = before(t, size(Z, 2)); 2j <= length(labels.p) - 1 || return
    @inbounds begin; top = 0.0; for p in labels.p[j]:labels.p[j+1]-1; q = labels.i[p]; z = 1 / (own2[q, t] + own2[q, t0] + lam[q, t]); Z[q, t] = z; top = max(top, z); end; for p in labels.p[j]:labels.p[j+1]-1; Z[labels.i[p], t] /= top; end; end; return
end
"""
What the steps leave of the changes that the coarse vectors ask for, C (columns 1:r Z_t, r+1:2r Z_t - Z_(t+1); row; place), from the stores' answers U of the same steps (`answers_kernel!`): the changes of the limits are added up over the stores of a label, and the energies are
made of the sums. Not the same as adding up energies between stores: at stiff exchanges those cancel. o: steps before the first of C, o2: places before it in U.
"""
function label_sums!(C, U, Z, labels, slot, o, o2, ::Val{H}) where H
    x_ = Int(threadIdx().x); n = Int(blockDim().x); s_ = Int(blockIdx().y); t = o + s_; t2 = after(t, size(Z, 2)); r = size(C, 1) ÷ 2; nr = size(U, 1); w = CuDynamicSharedArray(Float64, H ? nr : 1)
    @inbounds for k in Int(blockIdx().x):Int(gridDim().x):size(C, 2)
        if H; sync_threads(); for i in x_:n:nr; w[i] = U[i, k, o2+s_]; end; sync_threads(); end
        for j in x_:n:r; x = y = 0.0; for p in labels.p[j]:labels.p[j+1]-1; q = labels.i[p]; e = H ? w[slot[q]] : U[slot[q], k, o2+s_]; z = Z[q, t]; x = muladd(z, e, x); y = muladd(z - Z[q, t2], e, y); end; C[j, k, s_] = x; C[r+j, k, s_] = y; end
    end; return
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
