# Kernels of the steps: one block of NL threads ("lanes") per time step (or per right-hand side of one), with the step's numbers in shared memory; a pass of a factor costs a barrier instead of a launch.
@inline shared(::Type{F}, n, at) where F = @inbounds CuDynamicSharedArray(F, n, 8at)      # n numbers from number at + 1 (of 8 bytes) of the block's shared memory
@inline shared(n, at) = shared(Float64, n, at)
"n numbers of the block: shared (W nothing), or column t of the work W on the card, where they do not fit; `apart`: how many of them are shared"
@inline place(::Nothing, n, at, t) = shared(n, at)
@inline place(W, n, at, t) = @inbounds CuDeviceVector{Float64,CUDA.AS.Global}(pointer(W, (Int(t) - 1) * size(W, 1) + 1), (n,))
@inline apart(W, n) = W === nothing ? n : 0
"launch f with so many bytes of shared memory: up to 48 KB as usual, more if the kernel asks for it by name (an H100 has 227 KB, but then fewer blocks run side by side)"
function large(f, a...; threads, blocks, shmem)
    k = @cuda launch=false f(a...); shmem > 48 * 1024 && (CUDA.attributes(k.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = shmem); k(a...; threads, blocks, shmem); return
end
"the i in 1:n of this lane, m lanes in all (while, not a range with a stride: that is slow in a kernel)"
macro mine(i, n, m, body); esc(quote; local $i = Int(threadIdx().x); while $i <= $n; $body; $i += $m; end; end); end
"the same for i in a:b"
macro mine(i, a, b, m, body); esc(quote; local $i = Int($a) - 1 + Int(threadIdx().x); while $i <= $b; $body; $i += $m; end; end); end
"sum over the lanes, always in the same order; the same for all lanes. buf: NL shared numbers"
@inline function lane_sum(x, buf)
    l = Int(threadIdx().x); @inbounds begin
        buf[l] = x; sync_threads(); if l <= 8; s = 0.0; for j in 0:7; s += buf[l+8j]; end; end; sync_threads(); l <= 8 && (buf[l] = s); sync_threads()
        if l == 1; s = 0.0; for j in 1:8; s += buf[j]; end; end; sync_threads(); l == 1 && (buf[1] = s); sync_threads(); s = buf[1]; sync_threads()
    end; return s
end
@inline function lane_max(x, buf)
    l = Int(threadIdx().x); @inbounds begin; buf[l] = x; sync_threads(); s = buf[1]; for j in 2:NL; s = max(s, buf[j]); end; sync_threads(); end; return s
end
@inline row(M, a, v) = (s = 0.0; @inbounds for p in M.p[a]:M.p[a+1]-1; s = muladd(M.v[p], v[M.i[p]], s); end; s)      # M: rows (p, i, v)
@inline after(t, T) = t == T ? 1 : t + 1
@inline before(t, T) = t == 1 ? T : t - 1
"v <- v + e (row a of M), the entries spread over the lanes; a barrier follows"
@inline function add_row!(v, M, a, e, col...); o = Int(M.p[a]) - 1; n = Int(M.p[a+1]) - 1 - o; @inbounds @mine k n NL (v[M.i[o+k], col...] += M.v[o+k] * e); sync_threads(); end

# ---- factors
"""
The factors L of all steps from the energies w of their limits (lower triangle on the pattern Lp, Li), D: the diagonals of the matrices, wc: the weights that the factors have. Where a pivot is short of digits, below `need` of its diagonal, the limits with
several coordinates are capped until none is, as in `cap_step!` of barrier/src/cg.jl; need: what `threshold` gives there. A pivot below 1e-12 decouples its column. info: factorisations, capped limits, pivots dropped.
"""
function factor_kernel!(L, D, wc, info, w, S, need_, W)
    l = Int(threadIdx().x); t = Int(blockIdx().x); nx = S.nx; buf = shared(NL, 0); low = place(W, nx, NL, t); mark = shared(Int32, nx, NL + apart(W, nx)); f = S.f; aim = 1e-9; n = 0
    @inbounds begin
        need(j) = max(1e-9, need_ * CUDA.sqrt(D[j, t])); @mine a S.m0 NL (wc[a, t] = w[a, t])
        while true
            sync_threads(); @mine e S.nnz NL begin; s = 0.0; for p in S.asm.p[e]:S.asm.p[e+1]-1; s = muladd(wc[S.asm.i[p], t], S.asm.v[p], s); end; L[e, t] = s; end; sync_threads()
            @mine j nx NL (D[j, t] = L[S.Lp[j], t]); sync_threads()
            for q in 1:f.n
                @mine i f.ep[q] f.ep[q+1] - 1 NL begin; e = f.ents[i]; s = L[e, t]; for p in f.pp[i]:f.pp[i+1]-1; s = muladd(-L[f.a[p], t], L[f.b[p], t], s); end; L[e, t] = s; end; sync_threads()
                @mine i f.cp[q] f.cp[q+1] - 1 NL begin; j = f.cols[i]; e = S.Lp[j]; d = L[e, t]; ok = d > 1e-12 * D[j, t]; low[j] = ok ? d / D[j, t] : 0.0; L[e, t] = CUDA.sqrt(ok ? d : D[j, t]); end; sync_threads()
                @mine i f.op[q] f.op[q+1] - 1 NL begin; j = f.oc[i]; L[f.off[i], t] = low[j] == 0 ? 0.0 : L[f.off[i], t] / L[S.Lp[j], t]; end; sync_threads()
            end
            n += 1; s = 0.0; @mine j nx NL (low[j] < need(j) && (s += 1)); lane_sum(s, buf) == 0 && break; n > 80 && break
            @mine j nx NL (mark[j] = 0); sync_threads()
            @mine j nx NL begin; if low[j] < need(j); for i in S.first[j]:j; low[i] < aim / 1e-9 * need(i) && (mark[i] = 1); end; end; end; sync_threads()
            for j in 1:nx
                mark[j] == 1 || continue; a0 = Int(S.wide.p[j]); a1 = Int(S.wide.p[j+1]) - 1; top = 0.0; @mine z a0 a1 NL (top = max(top, wc[S.wide.i[z], t])); top = lane_max(top, buf) / 10
                @mine z a0 a1 NL (wc[S.wide.i[z], t] > top && (wc[S.wide.i[z], t] = top)); sync_threads()
            end
            aim *= 2
        end
        s = 0.0; @mine j nx NL (low[j] == 0 && (s += 1)); s = lane_sum(s, buf); c = 0.0; @mine a S.m0 NL (w[a, t] > wc[a, t] && (c += 1)); c = lane_sum(c, buf)
        l == 1 && (info[1, t] = n; info[2, t] = unsafe_trunc(Int32, c); info[3, t] = unsafe_trunc(Int32, s))
    end
    return
end
"a number of twice the digits, hi + lo, as in barrier/src/cg.jl"
struct Twice; hi::Float64; lo::Float64; end
@inline tidy(a, b) = (s = a + b; Twice(s, b - (s - a)))      # |a| >= |b|
@inline function plus(x::Twice, y::Twice)
    s = x.hi + y.hi; z = s - x.hi; e = (x.hi - (s - z)) + (y.hi - z); t = x.lo + y.lo; z = t - x.lo; f = (x.lo - (t - z)) + (y.lo - z); w = tidy(s, e + t); return tidy(w.hi, w.lo + f)
end
@inline minus(x::Twice) = Twice(-x.hi, -x.lo)
@inline times(x::Twice, y::Twice) = (p = x.hi * y.hi; tidy(p, fma(x.hi, y.hi, -p) + (x.hi * y.lo + x.lo * y.hi)))
@inline over(x::Twice, y::Twice) = (a = x.hi / y.hi; r = plus(x, minus(times(y, Twice(a, 0.0)))); b = r.hi / y.hi; r = plus(r, minus(times(y, Twice(b, 0.0)))); plus(tidy(a, b), Twice(r.hi / y.hi, 0.0)))
@inline root(x::Twice) = (a = CUDA.sqrt(x.hi); r = plus(x, minus(times(Twice(a, 0.0), Twice(a, 0.0)))); tidy(a, r.hi / 2a))
"the factors of the steps with capped limits (a list) again with twice the digits, from the weights wc that `factor_kernel!` left; L gets them rounded, lo: work, the second halves (place in L, place in the list)"
function twice_kernel!(L, lo, info, wc, S, list)
    k = Int(blockIdx().x); t = Int(list[k]); nx = S.nx; f = S.f; buf = shared(NL, 0); full(e) = @inbounds Twice(L[e, t], lo[e, k]); put(e, x) = (@inbounds L[e, t] = x.hi; @inbounds lo[e, k] = x.lo; nothing); n = 0.0
    @inbounds begin
        @mine e S.nnz NL begin; s = Twice(0.0, 0.0); for p in S.asm.p[e]:S.asm.p[e+1]-1; s = plus(s, times(Twice(wc[S.asm.i[p], t], 0.0), Twice(S.asm.v[p], S.asmlo[p]))); end; put(e, s); end; sync_threads()
        for q in 1:f.n
            @mine i f.cp[q] f.cp[q+1] - 1 NL begin; e = Int(S.Lp[f.cols[i]]); d0 = L[e, t]; s = pairs_off(full, f, Int(f.at[e]), e); ok = s.hi > 1e-26 * d0; ok || (n += 1); s = root(ok ? s : Twice(d0, 0.0)); put(e, ok ? s : Twice(-s.hi, 0.0)); end; sync_threads()      # a pivot that is lost: negative until its column is done
            @mine i f.op[q] f.op[q+1] - 1 NL begin; e = Int(f.off[i]); d = full(Int(S.Lp[f.oc[i]])); put(e, d.hi < 0 ? Twice(0.0, 0.0) : over(pairs_off(full, f, Int(f.at[e]), e), d)); end; sync_threads()
            @mine i f.cp[q] f.cp[q+1] - 1 NL (L[S.Lp[f.cols[i]], t] = abs(L[S.Lp[f.cols[i]], t])); sync_threads()
        end
        n = lane_sum(n, buf); threadIdx().x == 1 && (info[3, t] = unsafe_trunc(Int32, n))
    end
    return
end
"entry e less the products of the columns below; i: its place in the list of the table f"
@inline pairs_off(full, f, i, e) = (s = full(e); @inbounds for p in f.pp[i]:f.pp[i+1]-1; s = plus(s, minus(times(full(Int(f.a[p])), full(Int(f.b[p]))))); end; s)
"per store the energies of its own two level limits over the year (sum) and per step"
function own_limits!(lam, sums, w, mx, ns)
    q = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * Int(blockDim().x); T = size(lam, 2)
    @inbounds if q <= ns; s = 0.0; for t in 1:T; e = w[mx+q, t] + w[mx+ns+q, t]; lam[q, t] = e; s += e; end; sums[q] = s; end; return
end
"numbers of the tables of the solves: the factor along the lanes, F forward and B backward"
function gather_kernel!(V, L, code)
    i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * Int(blockDim().x); t = Int(blockIdx().y); @inbounds if i <= length(code); c = Int(code[i]); V[i, t] = c == 0 ? 1.0 : c > 0 ? L[c, t] : 1 / L[-c, t]; end; return
end
"W of the blocks: the inverses of their triangles of L, mirrored; one lane per column"
function invert_kernel!(W, L, X)
    c = Int(threadIdx().x); t = Int(blockIdx().x); b = Int(blockIdx().y); n = Int(X.size[b]); x = shared(NL * NL, 0)
    @inbounds if c <= n
        o = Int(X.start[b])
        for i in c:n; s = i == c ? 1.0 : 0.0; for k in c:i-1; p = X.pos[o+(k-1)*n+i]; p > 0 && (s = muladd(-L[p, t], x[(c-1)*NL+k], s)); end; s /= L[X.pos[o+(i-1)*n+i], t]; x[(c-1)*NL+i] = s; W[o+(c-1)*n+i, t] = s; W[o+(i-1)*n+c, t] = s; end
    end
    return
end

# ---- solves
"v <- the passes of the tables X, numbers val of step t, matrices W of its blocks"
@inline function run!(v, X, val, W, t)
    l = Int(threadIdx().x)
    @inbounds for q in 1:X.n
        c = Int(X.at[q]); i = c + q - 1; kind = X.kind[q]; m = Int(X.count[c])
        if kind >= DOWN
            s = 0.0; o = Int(X.start[c]) + l - m
            if l <= m; if kind == DOWN; for k in 1:l; s = muladd(W[o+k*m, t], v[X.idx[k, i]], s); end; else; for k in l:m; s = muladd(W[o+k*m, t], v[X.idx[k, i]], s); end; end; end
            sync_threads(); l <= m && (v[X.idx[l, i]] = s)
        elseif l <= m
            s = 0.0
            if kind == SUMS; for k in 1:X.w[q]; l <= X.count[c+k] && (s -= v[X.idx[l, i+1+k]]); end
            else; for k in 1:X.w[q]; l <= X.count[c+k] && (s = muladd(val[X.start[c+k]+l, t], v[X.idx[l, i+1+k]], s)); end; end
            v[X.idx[l, i]] = (v[X.idx[l, i+1]] - s) * val[X.start[c]+l, t]
        end
        sync_threads()
    end
end
"v <- (L L')^-1 v; K: the factors along the lanes (Fv, Bv, W)"
@inline solve_step!(v, S, K, t) = (run!(v, S.F, K.Fv, K.W, t); run!(v, S.B, K.Bv, K.W, t))
"y <- (L L')^-1 y (both), or L^-1 y; L (n, n) from place o of all"
@inline function small!(y, all, o, n, both=true)
    l = Int(threadIdx().x)
    @inbounds for k in 1:n; l == 1 && (y[k] /= all[o+(k-1)*n+k]); sync_threads(); e = y[k]; @mine i k + 1 n NL (y[i] -= all[o+(k-1)*n+i] * e); sync_threads(); end
    both && @inbounds for k in n:-1:1; l == 1 && (y[k] /= all[o+(k-1)*n+k]); sync_threads(); e = y[k]; @mine i k - 1 NL (y[i] -= all[o+(i-1)*n+k] * e); sync_threads(); end
end

# ---- capped limits (`Tiny` of barrier/src/cg.jl). Y: most: the largest number in a step; per step their number n, the place at of the first in the lists over all steps, lat in L; per limit a, step, Di = 1 / D, U (coordinate, limit), X (store, limit)
function cap_list!(a, step, Di, w, wc, at, m0)
    t = Int(blockIdx().x); o = Int(at[t]); @inbounds for i in 1:m0; w[i, t] > wc[i, t] || continue; o += 1; a[o] = i; step[o] = t; Di[o] = 1 / (w[i, t] - wc[i, t]); end; return
end
"U: the steps' answers to unit forces on the capped limits, one block per limit"
function cap_answers!(U, S, K, Y)
    j = Int(blockIdx().x); nx = S.nx; nv = nx + NL + 1; v = shared(nv, 0); @inbounds begin; t = Int(Y.step[j]); @mine i nv NL (v[i] = 0.0); sync_threads(); add_row!(v, S.A, Y.a[j], 1.0); solve_step!(v, S, K, t); @mine i nx NL (U[i, j] = v[i]); end; return
end
"L: factor of M = D^-1 + b U; X = L^-1 J, J = g_b - U'Gc; bad: pivots of M raised to 1e-14 of their diagonal"
function cap_matrix!(L, X, bad, wm, S, M, Y)
    l = Int(threadIdx().x); t = Int(blockIdx().x); n = Int(Y.n[t]); n == 0 && return; o = Int(Y.at[t]); ol = Int(Y.lat[t]); no = M.on; ns = size(X, 1); u = shared(no, 0); d = shared(Y.most, no); lost = 0
    @inbounds begin
        times(i, k) = (s = 0.0; for p in S.A.p[Y.a[o+i]]:S.A.p[Y.a[o+i]+1]-1; s = muladd(S.A.v[p], Y.U[S.A.i[p], o+k], s); end; s)
        @mine z n * n NL begin; k = (z - 1) ÷ n + 1; i = z - (k - 1) * n; L[ol+z] = i < k ? 0.0 : (times(i, k) + times(k, i)) / 2 + (i == k ? Y.Di[o+k] : 0.0); end; sync_threads(); @mine i n NL (d[i] = L[ol+(i-1)*n+i]); sync_threads()
        for k in 1:n
            if l == 1; p = L[ol+(k-1)*n+k]; p > 1e-14 * d[k] || (lost += 1; p = 1e-14 * d[k]); L[ol+(k-1)*n+k] = CUDA.sqrt(p); end; sync_threads(); @mine i k + 1 n NL (L[ol+(k-1)*n+i] /= L[ol+(k-1)*n+k]); sync_threads()
            @mine i k + 1 n NL (for j in k+1:i; L[ol+(j-1)*n+i] -= L[ol+(k-1)*n+i] * L[ol+(k-1)*n+j]; end); sync_threads()
        end
        for i in 1:n
            @mine k no NL begin; s = 0.0; for p in M.con.p[k]:M.con.p[k+1]-1; s = muladd(M.con.v[p], Y.U[M.con.i[p], o+i], s); end; u[k] = -wm[k, t] * s; end; sync_threads(); @mine q ns NL (X[q, o+i] = row(M.q, q, u)); sync_threads(); add_row!(X, S.users, Y.a[o+i], 1.0, o + i)
        end
        @mine q ns NL begin; for i in 1:n; s = X[q, o+i]; for k in 1:i-1; s = muladd(-L[ol+(k-1)*n+i], X[q, o+k], s); end; X[q, o+i] = s / L[ol+(i-1)*n+i]; end; end; l == 1 && (bad[t] = lost)
    end
    return
end
"weights of the merged rows"
function merge_kernel!(wm, wc, member)
    k = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * Int(blockDim().x); t = Int(blockIdx().y); @inbounds if k <= size(wm, 1); s = 0.0; for p in member.p[k]:member.p[k+1]-1; s = muladd(wc[member.i[p], t], member.v[p], s); end; wm[k, t] = s; end; return
end

# ---- the parts of an iteration
"z = H^-1 R on the steps' coordinates, c = G'W A z (what the levels feel of it)"
function first_kernel!(z, c, R, wm, S, M, K, Y, W)
    l = Int(threadIdx().x); t = Int(blockIdx().x); nx, no, ns = S.nx, M.on, size(c, 1); nv = nx + NL + 1; v = shared(nv, 0); u = place(W, no, nv, t); nv += apart(W, no); buf = shared(NL, nv); y = shared(Y.most, nv + NL); e = shared(Y.most, nv + NL + Y.most); nv = nx + NL + 1
    @inbounds begin
        @mine i nv NL (v[i] = i <= nx ? R[i, t] : 0.0); sync_threads(); n = Int(Y.n[t]); o = Int(Y.at[t]); ol = Int(Y.lat[t])
        if n > 0
            for j in 1:n; s = 0.0; @mine i nx NL (s = muladd(Y.U[i, o+j], v[i], s)); s = lane_sum(s, buf); l == 1 && (y[j] = s); end; sync_threads(); small!(y, Y.L, ol, n)      # y: the forces of the capped limits
            for j in 1:n; add_row!(v, S.A, Y.a[o+j], -y[j]); end
        end
        solve_step!(v, S, K, t); @mine a no NL (u[a] = wm[a, t] * row(M.con, a, v)); sync_threads(); @mine q ns NL (c[q, t] = row(M.q, q, u)); sync_threads()
        if n > 0
            for j in 1:n; add_row!(c, S.users, Y.a[o+j], y[j], t); end
            @mine j n NL (e[j] = Y.Di[o+j] * y[j] - row(S.A, Y.a[o+j], v)); sync_threads(); small!(e, Y.L, ol, n); @mine i nx NL begin; s = 0.0; for j in 1:n; s = muladd(Y.U[i, o+j], e[j], s); end; v[i] += s; end; sync_threads()
        end
        @mine i nx NL (z[i, t] = v[i])
    end
    return
end
"h = F_t (y_t - y_(t+1)): the limits' changes, the step's answer to their forces, what is left of the changes, its forces on the stores. own: a store's energy at limits that it alone changes, and its wall"
function stiffness_kernel!(h, y, wm, own, S, M, K, Y, W)
    l = Int(threadIdx().x); t = Int(blockIdx().x); t2 = after(t, size(y, 2)); nx, no, ns = S.nx, M.on, size(y, 1); nv = max(nx + NL + 1, ns); v = shared(nv, 0); u = place(W, no, nv, t); nv += apart(W, no); buf = shared(NL, nv); e = shared(Y.most, nv + NL)
    @inbounds begin
        @mine q ns NL (v[q] = y[q, t] - y[q, t2]); sync_threads(); @mine a no NL (u[a] = row(M.son, a, v)); n = Int(Y.n[t]); o = Int(Y.at[t])
        for j in 1:n; s = 0.0; @mine q ns NL (s = muladd(Y.X[q, o+j], v[q], s)); s = lane_sum(s, buf); l == 1 && (e[j] = s); end; sync_threads()
        @mine i nx + NL + 1 NL begin; s = 0.0; if i <= nx; for p in M.col.p[i]:M.col.p[i+1]-1; a = M.col.i[p]; s = muladd(-M.col.v[p], wm[a, t] * u[a], s); end; end; v[i] = s; end; sync_threads()
        solve_step!(v, S, K, t); @mine a no NL (u[a] = wm[a, t] * (u[a] + row(M.con, a, v))); sync_threads()
        @mine q ns NL begin; s = muladd(own[q, t], y[q, t] - y[q, t2], row(M.q, q, u)); for j in 1:n; s = muladd(Y.X[q, o+j], e[j], s); end; h[q, t] = s; end
    end
    return
end
"z <- z - (the steps' answer to the levels y)"
function last_kernel!(z, y, wm, S, M, K, Y, W)
    l = Int(threadIdx().x); t = Int(blockIdx().x); t2 = after(t, size(y, 2)); nx, no, ns = S.nx, M.on, size(y, 1); nv = max(nx + NL + 1, ns); v = shared(nv, 0); u = place(W, no, nv, t); e = shared(Y.most, nv + apart(W, no))
    @inbounds begin
        @mine q ns NL (v[q] = y[q, t] - y[q, t2]); sync_threads(); @mine a no NL (u[a] = wm[a, t] * row(M.son, a, v)); n = Int(Y.n[t]); o = Int(Y.at[t]); @mine j n NL (e[j] = row(S.users, Y.a[o+j], v)); sync_threads()
        @mine i nx + NL + 1 NL (v[i] = i <= nx ? row(M.col, i, u) : 0.0); sync_threads(); solve_step!(v, S, K, t)
        if n > 0
            @mine j n NL (e[j] -= row(S.A, Y.a[o+j], v)); sync_threads(); small!(e, Y.L, Int(Y.lat[t]), n)
        end
        @mine i nx NL begin; s = v[i]; for j in 1:n; s = muladd(Y.U[i, o+j], e[j], s); end; z[i, t] -= s; end
    end
    return
end
"row a of the products with the limits times the vector f of a step; coordinates after nx + ns: the levels at the end of the step"
@inline row_at(M, a, f, t, t2, n, ns) = (s = 0.0; @inbounds for p in M.p[a]:M.p[a+1]-1; i = Int(M.i[p]); s = muladd(M.v[p], i <= n ? f[i, t] : f[i-ns, t2], s); end; s)
"s + v y, every operation rounded by itself (the compiler fuses them otherwise): at rooms near the round-off of A x every bit counts, and these are the CPU's bits"
@inline dot_on(s, v, y) = CUDA.add_rn(s, CUDA.mul_rn(v, y))
"row a of the grid's limits times x at step t, from s on, in the CPU's order"
@inline plain(M, a, x, t, t2, n, ns, s) = (@inbounds for p in M.p[a]:M.p[a+1]-1; i = Int(M.i[p]); s = dot_on(s, M.v[p], i <= n ? x[i, t] : x[i-ns, t2]); end; s)
"""
U = A f + 2 a0 and the force e = g (b - c g U), g = sqrt(w), of one limit, from f itself. The only place where they are made: the residual (`fresh!`) and the test of the round (`test_kernel!`) take them from here.
"""
@inline function force_of(f, w, b, a0, G, c, nx, ns, mx, a, t, t2)
    k = (a - mx - 1) ÷ ns; q = a - mx - k * ns; @inbounds u = a <= mx ? plain(G.rows, a, f, t, t2, nx + ns, ns, 0.0) : k == 0 ? f[nx+q, t] : k == 1 ? -f[nx+q, t] : f[nx+q, t2] - f[nx+q, t]
    U = u + 2far_off(a0, a, t); g = CUDA.sqrt(@inbounds w[a, t]); return U, g * (side(b, w, a, t) - c * g * U)
end
"""
The residual R = A'e - 2 beta c, e = g (b - c g U), U = A f + 2 a0, g = sqrt(w), from f itself, for the steps o + 1, ...: first the forces of their limits, e (limit, place), then R from them; e holds a piece of the year, nothing over the limits is kept.
up: what a step gives the levels at its end (`residual_ends!` adds it).
"""
function forces_kernel!(e, f, w, b, a0, G, c, nx, ns, mx, o)
    a = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); t = o + s_; t2 = after(t, size(f, 2)); a <= size(e, 1) || return
    @inbounds e[a, s_] = w[a, t] == 0 ? 0.0 : force_of(f, w, b, a0, G, c, nx, ns, mx, a, t, t2)[2]; return
end
@inline side(b::AbstractMatrix, w, a, t) = @inbounds b[a, t]          # b and a0 as arrays, or made where they are used (round.jl)
@inline far_off(a0::AbstractMatrix, a, t) = @inbounds a0[a, t]
function residual_kernel!(R, up, e, bc, G, nx, ns, mx, o)
    i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); t = o + s_; i <= nx + ns || return; sum_(M, j) = (local r_ = 0.0; for p in M.p[j]:M.p[j+1]-1; r_ = muladd(M.v[p], e[M.i[p], s_], r_); end; r_)
    @inbounds begin; s = sum_(G.cols, i) - 2bc[i, t]; if i > nx; q = i - nx; x = e[mx+2ns+q, s_]; s += e[mx+q, s_] - e[mx+ns+q, s_] - x; up[q, t] = sum_(G.next, q) + x; end; R[i, t] = s; end; return
end
function residual_ends!(R, up, nx); q = Int(threadIdx().x); t = Int(blockIdx().x); @inbounds while q <= size(up, 1); R[nx+q, t] += up[q, before(t, size(up, 2))]; q += Int(blockDim().x); end; return; end
"f'M f of every step's limits"
function energy_kernel!(part, f, w, G, nx, ns, mx)
    l = Int(threadIdx().x); t = Int(blockIdx().x); t2 = after(t, size(f, 2)); buf = shared(NL, 0); s = 0.0
    @inbounds begin
        @mine a mx NL (s = muladd(w[a, t], row_at(G.rows, a, f, t, t2, nx + ns, ns)^2, s))
        @mine q ns NL begin; y = f[nx+q, t]; d = f[nx+q, t2] - y; s += (w[mx+q, t] + w[mx+ns+q, t]) * y^2 + w[mx+2ns+q, t] * d^2; end; s = lane_sum(s, buf); l == 1 && (part[t] = s)
    end
    return
end
