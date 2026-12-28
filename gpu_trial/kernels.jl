# Kernels of one iteration. The steps' kernels run one block of NL threads ("lanes") per time step, with the step's numbers in shared memory: all steps in one launch, and levels of a factor
# cost a barrier instead of a launch. The rings' kernels run one block per chain step that takes part in a round, one thread per row.
using CUDA
@inline shared(n, at) = @inbounds CuDynamicSharedArray(Float64, n, 8at)      # n numbers from number at + 1 of the block's shared memory
"the i in 1:n of this thread, m threads in all (while, not a range with a stride: that is slow in a kernel)"
macro mine(i, n, m, body); esc(quote; local $i = Int(threadIdx().x); while $i <= $n; $body; $i += $m; end; end); end
"sum over the lanes, always in the same order; the same for all lanes. buf: NL shared numbers"
@inline function lane_sum(x, buf)
    l = Int(threadIdx().x); @inbounds begin
        buf[l] = x; sync_threads(); if l <= 8; s = 0.0; for j in 0:7; s += buf[l+8j]; end; end; sync_threads(); l <= 8 && (buf[l] = s); sync_threads()
        if l == 1; s = 0.0; for j in 1:8; s += buf[j]; end; end; sync_threads(); l == 1 && (buf[1] = s); sync_threads(); s = buf[1]; sync_threads()
    end; return s
end
"v <- the passes of the tables X (passes.jl), numbers val of step t"
@inline function run!(v, X, val, t)
    l = Int(threadIdx().x)
    @inbounds for q in 1:X.n
        c = Int(X.at[q]); i = c + q - 1
        if l <= X.count[c]
            s = 0.0
            if X.sums[q]; for k in 1:X.w[q]; l <= X.count[c+k] && (s -= v[X.idx[l, i+1+k]]); end
            else; for k in 1:X.w[q]; l <= X.count[c+k] && (s = muladd(val[X.start[c+k]+l, t], v[X.idx[l, i+1+k]], s)); end; end
            v[X.idx[l, i]] = (v[X.idx[l, i+1]] - s) * val[X.start[c]+l, t]
        end
        sync_threads()
    end
end
"y <- (L L')^-1 y, n <= NL, L from place o of all"
@inline function small!(y, all, o, n)
    l = Int(threadIdx().x)
    @inbounds for k in 1:n; l == k && (y[k] /= all[o+(k-1)*n+k]); sync_threads(); k < l <= n && (y[l] -= all[o+(k-1)*n+l] * y[k]); sync_threads(); end
    @inbounds for k in n:-1:1; l == k && (y[k] /= all[o+(k-1)*n+k]); sync_threads(); l < k && (y[l] -= all[o+(l-1)*n+k] * y[k]); sync_threads(); end
end
@inline row(M, a, v) = (s = 0.0; @inbounds for p in M.p[a]:M.p[a+1]-1; s = muladd(M.v[p], v[M.i[p]], s); end; s)      # M: rows (p, i, v)
"v <- v + e (row a of M), the entries spread over the lanes; a barrier follows"
@inline function add_row!(v, M, a, e, col...); o = Int(M.p[a]) - 1; n = Int(M.p[a+1]) - 1 - o; @inbounds @mine k n NL (v[M.i[o+k], col...] += M.v[o+k] * e); sync_threads(); end

"steps, first part: z = H^-1 R on the step's coordinates, c = G'W A z (what the levels feel of it). Y: the capped limits of the steps (`Tiny` of barrier/src/cg.jl)"
function first!(z, c, R, w, S, Y)
    l = Int(threadIdx().x); t = Int(blockIdx().x); nx, no, ns = S.nx, S.no, S.ns; nv = nx + NL + 1; v = shared(nv, 0); u = shared(no, nv); buf = shared(NL, nv + no); y = shared(NL, nv + no + NL); e = shared(NL, nv + no + 2NL)
    @inbounds begin
        @mine i nv NL (v[i] = i <= nx ? R[i, t] : 0.0); sync_threads(); n = Int(Y.n[t]); o = Int(Y.at[t]); ol = Int(Y.lat[t])
        if n > 0
            for j in 1:n; s = 0.0; @mine i nx NL (s = muladd(Y.U[i, o+j], v[i], s)); s = lane_sum(s, buf); l == 1 && (y[j] = s); end; sync_threads(); small!(y, Y.L, ol, n)
            for j in 1:n; add_row!(v, S.A, Y.a[o+j], -y[j]); end
        end
        run!(v, S.F, S.Fv, t); run!(v, S.B, S.Bv, t)
        @mine a no NL (u[a] = w[a, t] * row(S.Aon, a, v)); sync_threads(); @mine q ns NL (c[q, t] = row(S.Gq, q, u)); sync_threads()
        if n > 0
            for j in 1:n; add_row!(c, S.users, Y.a[o+j], y[j], t); end
            l <= n && (e[l] = Y.Di[o+l] * y[l] - row(S.A, Y.a[o+l], v)); sync_threads(); small!(e, Y.L, ol, n); @mine i nx NL begin; s = 0.0; for j in 1:n; s = muladd(Y.U[i, o+j], e[j], s); end; v[i] += s; end; sync_threads()
        end
        @mine i nx NL (z[i, t] = v[i])
    end
    return
end
"steps, for the coarse chain: h = F (y_t - y_(t+1))"
function stiffness!(h, y, w, own, S, Y)
    l = Int(threadIdx().x); t = Int(blockIdx().x); t2 = t == S.T ? 1 : t + 1; nx, no, ns = S.nx, S.no, S.ns; nv = nx + NL + 1; v = shared(nv, 0); u = shared(no, nv); buf = shared(NL, nv + no); e = shared(NL, nv + no + NL); d = shared(ns, nv + no + 3NL)
    @inbounds begin
        @mine q ns NL (d[q] = y[q, t] - y[q, t2]); sync_threads(); @mine a no NL (u[a] = row(S.Ga, a, d)); sync_threads()
        @mine i nv NL begin; s = 0.0; if i <= nx; for p in S.Acol.p[i]:S.Acol.p[i+1]-1; a = S.Acol.i[p]; s -= S.Acol.v[p] * (w[a, t] * u[a]); end; end; v[i] = s; end; sync_threads()
        run!(v, S.F, S.Fv, t); run!(v, S.B, S.Bv, t); @mine a no NL (u[a] = w[a, t] * (u[a] + row(S.Aon, a, v))); n = Int(Y.n[t]); o = Int(Y.at[t])
        for j in 1:n; s = 0.0; @mine q ns NL (s = muladd(Y.X[q, o+j], d[q], s)); s = lane_sum(s, buf); l == 1 && (e[j] = s); end; sync_threads()
        @mine q ns NL begin; s = row(S.Gq, q, u) + own[q, t] * d[q]; for j in 1:n; s = muladd(Y.X[q, o+j], e[j], s); end; h[q, t] = s; end
    end
    return
end
"steps, last part: z <- z - (their answer to the levels y), and the levels themselves; out: z.R of the step"
function last!(z, y, R, w, S, Y, out)
    l = Int(threadIdx().x); t = Int(blockIdx().x); t2 = t == S.T ? 1 : t + 1; nx, no, ns = S.nx, S.no, S.ns; nv = nx + NL + 1; v = shared(nv, 0); u = shared(no, nv); buf = shared(NL, nv + no); e = shared(NL, nv + no + NL); d = shared(ns, nv + no + 3NL)
    @inbounds begin
        @mine q ns NL (d[q] = y[q, t] - y[q, t2]); sync_threads(); @mine a no NL (u[a] = w[a, t] * row(S.Ga, a, d)); sync_threads()
        @mine i nv NL (v[i] = i <= nx ? row(S.Acol, i, u) : 0.0); sync_threads(); run!(v, S.F, S.Fv, t); run!(v, S.B, S.Bv, t); n = Int(Y.n[t]); o = Int(Y.at[t])
        if n > 0
            l <= n && (e[l] = row(S.users, Y.a[o+l], d) - row(S.A, Y.a[o+l], v)); sync_threads(); small!(e, Y.L, Int(Y.lat[t]), n)
            @mine i nx NL begin; s = 0.0; for j in 1:n; s = muladd(Y.U[i, o+j], e[j], s); end; v[i] += s; end; sync_threads()
        end
        s = 0.0; @mine i nx NL begin; x = z[i, t] - v[i]; z[i, t] = x; s = muladd(x, R[i, t], s); end; @mine q ns NL begin; x = y[q, t]; z[nx+q, t] = x; s = muladd(x, R[nx+q, t], s); end
        s = lane_sum(s, buf); l == 1 && (out[t] = s)
    end
    return
end

# ---- products. Limits of a step: mx of the grid, then per store the lower and the upper limit of the level and the wall of the kink, whose sign is taken into g, b and a0 (see load.jl)
"d = A p; out: sum (g d)^2 of the step"
function product!(d, p, g, S, out)
    l = Int(threadIdx().x); t = Int(blockIdx().x); t2 = t == S.T ? 1 : t + 1; nx, ns, mx = S.nx, S.ns, S.mx; x = shared(nx + 2ns, 0); buf = shared(NL, nx + 2ns)
    @inbounds begin
        @mine i (nx + ns) NL (x[i] = p[i, t]); @mine q ns NL (x[nx+ns+q] = p[nx+q, t2]); sync_threads(); s = 0.0
        @mine a mx NL begin; e = row(S.rows, a, x); d[a, t] = e; s += (g[a, t] * e)^2; end
        @mine q ns NL begin; e = x[nx+q]; f = x[nx+ns+q] - e; d[mx+q, t] = e; d[mx+ns+q, t] = -e; d[mx+2ns+q, t] = f; s += (g[mx+q, t] * e)^2 + (g[mx+ns+q, t] * e)^2 + (g[mx+2ns+q, t] * f)^2; end
        s = lane_sum(s, buf); l == 1 && (out[t] = s)
    end
    return
end
"R = A'e - 2 beta c"
function forces!(R, e, bc, S)
    t = Int(blockIdx().x); t0 = t == 1 ? S.T : t - 1; nx, ns, mx = S.nx, S.ns, S.mx; x = shared(mx, 0)
    @inbounds begin
        @mine a mx NL (x[a] = e[a, t]); sync_threads(); @mine i nx NL (R[i, t] = row(S.cols, i, x) - 2bc[i, t])
        @mine q ns NL begin
            s = row(S.cols, nx + q, x); for p in S.next.p[q]:S.next.p[q+1]-1; s = muladd(S.next.v[p], e[S.next.i[p], t0], s); end
            R[nx+q, t] = s + e[mx+q, t] - e[mx+ns+q, t] - e[mx+2ns+q, t] + e[mx+2ns+q, t0] - 2bc[nx+q, t]
        end
    end
    return
end
"U <- U + al d, e = g (b - c g U)"
function move!(U, e, d, g, b, al, c)
    i = Int(blockIdx().x - 1) * Int(blockDim().x) + Int(threadIdx().x)
    @inbounds if i <= length(U); u = muladd(al, d[i], U[i]); U[i] = u; e[i] = g[i] * (b[i] - c * g[i] * u); end; return
end
function step_up!(x, y, a, b)                              # x <- a x + b y
    i = Int(blockIdx().x - 1) * Int(blockDim().x) + Int(threadIdx().x); @inbounds i <= length(x) && (x[i] = a * x[i] + b * y[i]); return
end

# ---- cyclic chains (`DenseRing` with row sums): nb full blocks of b rows each and n1 stores of their own, all in one kernel. V (row, step)
"V <- b on the chain's rows, b = R - c_t + c_(t-1), which is kept for the coarse chain"
function ring_side!(V, b, R, c, slot, nx, T)
    q = Int(threadIdx().x); t = Int(blockIdx().x); @inbounds if q <= size(b, 1); x = R[nx+q, t] - c[q, t] + c[q, t == 1 ? T : t - 1]; b[q, t] = x; slot[q] > 0 && (V[slot[q], t] = x); end; return
end
function ring_take!(y, V, slot); q = Int(threadIdx().x); t = Int(blockIdx().x); @inbounds q <= size(y, 1) && (y[q, t] = V[slot[q], t]); return; end
"x <- U'^-1 x (trans) or U^-1 x for step p, all blocks at once, number after number"
@inline function substitute!(x, A, p, trans)
    i = Int(threadIdx().x); b = A.b; m = b * A.nb
    @inbounds begin
        i > m && (x[i] /= A.H1[i-m, p]); k = i <= m ? (i - 1) ÷ b + 1 : 0; j = i - (k - 1) * b
        if trans; for s in 1:b; k > 0 && j == s && (x[i] /= A.H[s, s, k, p]); sync_threads(); k > 0 && j > s && (x[i] -= A.H[s, j, k, p] * x[(k-1)*b+s]); sync_threads(); end
        else; for s in b:-1:1; k > 0 && j == s && (x[i] /= A.H[s, s, k, p]); sync_threads(); k > 0 && j < s && (x[i] -= A.H[j, s, k, p] * x[(k-1)*b+s]); sync_threads(); end; end
    end
end
function ring_gone!(V, A, list)
    i = Int(threadIdx().x); n = A.b * A.nb + A.n1; x = shared(n, 0); @inbounds begin; p = Int(list[1, blockIdx().x]); x[i] = V[i, p]; sync_threads(); substitute!(x, A, p, true); V[i, p] = x[i]; end; return
end
"the steps that stay take in what their neighbours that go leave them"
function ring_down!(V, A, list)
    i = Int(threadIdx().x); b = A.b; m = b * A.nb; n = m + A.n1; x = shared(n, 0); y = shared(n, n)
    @inbounds begin
        B = blockIdx().x; k, p, q = Int(list[1, B]), Int(list[2, B]), Int(list[3, B]); p > 0 && (x[i] = V[i, p]); q > 0 && (y[i] = V[i, q]); sync_threads(); s = 0.0
        if i <= m; r = (i - 1) ÷ b; j = i - r * b; p > 0 && for c in 1:b; s = muladd(A.E[c, j, r+1, p], x[r*b+c], s); end; q > 0 && for c in 1:b; s = muladd(A.F[c, j, r+1, q], y[r*b+c], s); end
        else; p > 0 && (s += A.E1[i-m, p] * x[i]); q > 0 && (s += A.F1[i-m, q] * y[i]); end; V[i, k] += s
    end
    return
end
"the steps that went, from their neighbours; inverse: H is the inverse of the step's matrix and E, F have it in them, V the right-hand side; else U, and V is U'^-1 times that"
function ring_up!(V, A, list, ::Val{inverse}) where {inverse}
    i = Int(threadIdx().x); b = A.b; m = b * A.nb; n = m + A.n1; x = shared(n, 0); y = shared(n, n); z = shared(n, 2n)
    @inbounds begin
        B = blockIdx().x; k, p, q = Int(list[1, B]), Int(list[2, B]), Int(list[3, B]); x[i] = V[i, p]; y[i] = V[i, q]; z[i] = V[i, k]; sync_threads(); r = (i - 1) ÷ b; j = i - r * b; s = 0.0
        if i <= m; for c in 1:b; s = muladd(A.F[j, c, r+1, k], x[r*b+c], s); end; for c in 1:b; s = muladd(A.E[j, c, r+1, k], y[r*b+c], s); end; inverse && for c in 1:b; s = muladd(A.H[c, j, r+1, k], z[r*b+c], s); end
        else; s = A.F1[i-m, k] * x[i] + A.E1[i-m, k] * y[i]; inverse && (s += A.H1[i-m, k] * z[i]); end
        inverse ? (V[i, k] = s) : (sync_threads(); z[i] += s; sync_threads(); substitute!(z, A, k, false); V[i, k] = z[i])
    end
    return
end
"the last step that is left"
function ring_rest!(V, A, k, ::Val{inverse}) where {inverse}
    i = Int(threadIdx().x); b = A.b; m = b * A.nb; z = shared(m + A.n1, 0)
    @inbounds begin
        z[i] = V[i, k]; sync_threads(); inverse || (substitute!(z, A, k, true); sync_threads(); substitute!(z, A, k, false); V[i, k] = z[i]; return)
        if i <= m; r = (i - 1) ÷ b; j = i - r * b; s = 0.0; for c in 1:b; s = muladd(A.H[c, j, r+1, k], z[r*b+c], s); end; V[i, k] = s; else; V[i, k] = A.H1[i-m, k] * z[i]; end
    end
    return
end
"right-hand side of the coarse chain: Z'(b - lam y - h_t + h_(t-1)) per label"
function coarse_side!(V, b, y, h, C, start, T)
    j = Int(threadIdx().x); t = Int(blockIdx().x); t0 = t == 1 ? T : t - 1
    @inbounds if j <= size(V, 1); s = 0.0; for p in C.list.p[j]:C.list.p[j+1]-1; q = C.list.i[p]; e = b[q, t]; start || (e = e - C.lam[q, t] * y[q, t] - h[q, t] + h[q, t0]); s = muladd(C.Z[q, t], e, s); end; V[j, t] = s; end
    return
end
function coarse_add!(y, V, C, start); q = Int(threadIdx().x); t = Int(blockIdx().x); @inbounds q <= size(y, 1) && (y[q, t] = (start ? 0.0 : y[q, t]) + C.Z[q, t] * V[C.zone[q], t]); return; end

# ---- the steps' parts around a solve by a library (cudss_steps.jl): v (coordinate, step) takes the right-hand sides and gives back the answers; the formulas are those of first!, stiffness! and last! above
function before_first!(v_, y_, R, S, Y)
    l = Int(threadIdx().x); t = Int(blockIdx().x); nx = S.nx; v = shared(nx, 0); buf = shared(NL, nx); y = shared(NL, nx + NL)
    @inbounds begin
        @mine i nx NL (v[i] = R[i, t]); sync_threads(); n = Int(Y.n[t]); o = Int(Y.at[t])
        if n > 0
            for j in 1:n; s = 0.0; @mine i nx NL (s = muladd(Y.U[i, o+j], v[i], s)); s = lane_sum(s, buf); l == 1 && (y[j] = s); end; sync_threads(); small!(y, Y.L, Int(Y.lat[t]), n); l <= n && (y_[l, t] = y[l])
            for j in 1:n; add_row!(v, S.A, Y.a[o+j], -y[j]); end
        end
        @mine i nx NL (v_[i, t] = v[i])
    end
    return
end
function after_first!(z, c, v_, y_, w, S, Y)
    l = Int(threadIdx().x); t = Int(blockIdx().x); nx, no, ns = S.nx, S.no, S.ns; v = shared(nx, 0); u = shared(no, nx); e = shared(NL, nx + no)
    @inbounds begin
        @mine i nx NL (v[i] = v_[i, t]); sync_threads(); @mine a no NL (u[a] = w[a, t] * row(S.Aon, a, v)); sync_threads(); @mine q ns NL (c[q, t] = row(S.Gq, q, u)); sync_threads(); n = Int(Y.n[t]); o = Int(Y.at[t])
        if n > 0
            for j in 1:n; add_row!(c, S.users, Y.a[o+j], y_[j, t], t); end; l <= n && (e[l] = Y.Di[o+l] * y_[l, t] - row(S.A, Y.a[o+l], v)); sync_threads(); small!(e, Y.L, Int(Y.lat[t]), n)
        end
        @mine i nx NL begin; s = v[i]; for j in 1:n; s = muladd(Y.U[i, o+j], e[j], s); end; z[i, t] = s; end
    end
    return
end
"v <- -A'W G (y_t - y_(t+1)); u keeps G (y_t - y_(t+1)) on the limits that coordinates share"
function before_levels!(v, u_, y, w, S)
    t = Int(blockIdx().x); t2 = t == S.T ? 1 : t + 1; nx, no, ns = S.nx, S.no, S.ns; u = shared(no, 0); d = shared(ns, no)
    @inbounds begin
        @mine q ns NL (d[q] = y[q, t] - y[q, t2]); sync_threads(); @mine a no NL begin; s = row(S.Ga, a, d); u_[a, t] = s; u[a] = w[a, t] * s; end; sync_threads(); @mine i nx NL (v[i, t] = -row(S.Acol, i, u))
    end
    return
end
function after_stiffness!(h, v_, u_, y, w, own, S, Y)
    l = Int(threadIdx().x); t = Int(blockIdx().x); t2 = t == S.T ? 1 : t + 1; nx, no, ns = S.nx, S.no, S.ns; v = shared(nx, 0); u = shared(no, nx); buf = shared(NL, nx + no); e = shared(NL, nx + no + NL); d = shared(ns, nx + no + 2NL)
    @inbounds begin
        @mine i nx NL (v[i] = v_[i, t]); @mine q ns NL (d[q] = y[q, t] - y[q, t2]); sync_threads(); @mine a no NL (u[a] = w[a, t] * (u_[a, t] + row(S.Aon, a, v))); n = Int(Y.n[t]); o = Int(Y.at[t])
        for j in 1:n; s = 0.0; @mine q ns NL (s = muladd(Y.X[q, o+j], d[q], s)); s = lane_sum(s, buf); l == 1 && (e[j] = s); end; sync_threads()
        @mine q ns NL begin; s = row(S.Gq, q, u) + own[q, t] * d[q]; for j in 1:n; s = muladd(Y.X[q, o+j], e[j], s); end; h[q, t] = s; end
    end
    return
end
function after_last!(z, v_, y, R, S, Y, out)               # v_ is minus the steps' answer to the levels
    l = Int(threadIdx().x); t = Int(blockIdx().x); t2 = t == S.T ? 1 : t + 1; nx, ns = S.nx, S.ns; v = shared(nx, 0); d = shared(ns, nx); buf = shared(NL, nx + ns); e = shared(NL, nx + ns + NL)
    @inbounds begin
        @mine i nx NL (v[i] = v_[i, t]); @mine q ns NL (d[q] = y[q, t] - y[q, t2]); sync_threads(); n = Int(Y.n[t]); o = Int(Y.at[t])
        if n > 0; l <= n && (e[l] = row(S.users, Y.a[o+l], d) + row(S.A, Y.a[o+l], v)); sync_threads(); small!(e, Y.L, Int(Y.lat[t]), n); end
        s = 0.0; @mine i nx NL begin; b = -v[i]; for j in 1:n; b = muladd(Y.U[i, o+j], e[j], b); end; x = z[i, t] - b; z[i, t] = x; s = muladd(x, R[i, t], s); end; @mine q ns NL begin; x = y[q, t]; z[nx+q, t] = x; s = muladd(x, R[nx+q, t], s); end
        s = lane_sum(s, buf); l == 1 && (out[t] = s)
    end
    return
end
