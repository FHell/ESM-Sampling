# Kernels of the steps: one block of NL threads ("lanes"), in the solves `lanes_of`, per time step (or per right-hand side of one), with the step's numbers in shared memory; a pass of a factor costs a barrier instead of a launch.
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
"sum over the m lanes, always in the same order; the same for all lanes. buf: m shared numbers"
@inline function lane_sum(x, buf, ::Val{m}=Val(NL)) where m
    l = Int(threadIdx().x); w = m == NL ? 8 : 16; @inbounds begin
        buf[l] = x; sync_threads(); if l <= w; s = 0.0; for j in 0:m÷w-1; s += buf[l+w*j]; end; end; sync_threads(); l <= w && (buf[l] = s); sync_threads()
        if l == 1; s = 0.0; for j in 1:w; s += buf[j]; end; end; sync_threads(); l == 1 && (buf[1] = s); sync_threads(); s = buf[1]; sync_threads()
    end; return s
end
@inline function lane_max(x, buf)
    l = Int(threadIdx().x); @inbounds begin; buf[l] = x; sync_threads(); s = buf[1]; for j in 2:NL; s = max(s, buf[j]); end; sync_threads(); end; return s
end
@inline row(M, a, v) = (s = 0.0; @inbounds for p in M.p[a]:M.p[a+1]-1; s = muladd(M.v[p], v[M.i[p]], s); end; s)      # M: rows (p, i, v)
@inline after(t, T) = t == T ? 1 : t + 1
@inline before(t, T) = t == 1 ? T : t - 1
"v <- v + e (row a of M), the entries spread over the m lanes; a barrier follows"
@inline function add_row!(v, M, a, e, m, col...); o = Int(M.p[a]) - 1; n = Int(M.p[a+1]) - 1 - o; @inbounds @mine k n m (v[M.i[o+k], col...] += M.v[o+k] * e); sync_threads(); end

# ---- factors
"x of the step t; a number is that of all steps"
@inline at_step(x::Number, t) = x
@inline at_step(x, t) = @inbounds x[t]
"""
The factors L of all steps from the energies w of their limits (lower triangle on the pattern Lp, Li), D: the diagonals of the matrices, wc: the weights that the factors have. Where a pivot is short of digits, below `need` of its diagonal, the limits with
several coordinates are capped until none is, as in `cap_step!` of barrier/src/cg.jl; need: what `threshold` gives there, a number or one per step. A pivot below 1e-12 decouples its column. info: factorisations, capped limits, pivots dropped.
"""
function factor_kernel!(L, D, wc, info, w, S, need_, W)
    l = Int(threadIdx().x); t = Int(blockIdx().x); nx = S.nx; buf = shared(NL, 0); low = place(W, nx, NL, t); mark = shared(Int32, nx, NL + apart(W, nx)); f = S.f; aim = 1e-9; n = 0
    @inbounds begin
        need(j) = max(1e-9, at_step(need_, t) * CUDA.sqrt(D[j, t])); @mine a S.m0 NL (wc[a, t] = w[a, t])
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
"the factors of the steps of a list again with twice the digits (all steps: with ordinary digits a pivot near `need_` leaves errors that the half solves of the coarse vectors show), from the weights wc that `factor_kernel!` left; L gets them rounded, lo: work, the second halves (place in L, place in the list)"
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
function own_limits!(lam, w, mx, ns)
    q = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * Int(blockDim().x); T = size(lam, 2)
    @inbounds if q <= ns; for t in 1:T; lam[q, t] = w[mx+q, t] + w[mx+ns+q, t]; end; end; return
end
"P (number, place) <- the columns of the products of the layers for the steps o + 1, ...: one lane per column, which goes up its path"
function products!(P, L, S, o)
    X = S.X; j = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); t = o + s_; j < length(X.p) || return
    @inbounds begin; a = Int(X.p[j]) - 1; for z in a+1:X.p[j+1]-1; P[z, s_] = 0.0; end; P[a+1, s_] = 1.0; for (k, z) in enumerate(X.pp[j]:X.pp[j+1]-1); q = Int(X.path[z]); d = Int(S.Lp[q]); x = P[a+k, s_] / L[d, t]; P[a+k, s_] = x; m = Int(X.mp[z]) - d; for e in d+1:S.Lp[q+1]-1; i = a + X.map[m+e]; P[i, s_] = muladd(-L[e, t], x, P[i, s_]); end; end; end; return
end
"numbers of the slices of one direction"
function along!(V, P, from, o); i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); @inbounds i <= length(from) && (z = Int(from[i]); V[i, o+s_] = z == 0 ? 0.0 : P[z, s_]); return; end

# ---- solves
@inline eight(r, val, v, idx, o, a, n, t) = (i = ntuple(b -> (@inbounds idx[a+(b-1)*n]), Val(8)); g = ntuple(b -> (@inbounds val[o+(b-1)*n, t]), Val(8)); chain_(r, g, ntuple(b -> (@inbounds v[i[b]]), Val(8))))
"one direction, m lanes: x[i, t] <- the results of the lanes' rows with out = -i. back: every layer first takes what the forward direction left of it (x), and its results, then in x and v, are read by the layers after it"
@inline function sweep!(v, x, X, G, val, t, m, back)
    l = Int(threadIdx().x); q = 1; k = 1; c = 1
    @inbounds while k <= G.nl
        if back; @mine i G.op[k] G.op[k+1] - 1 m (v[G.order[i]] = x[G.order[i], t]); sync_threads(); end
        while X.pass[q+1] != 0; e = Int(X.pass[q+1]); while c < e; if l <= X.count[c]; n = Int(X.count[c]); w = Int(X.width[c]); a = Int(X.at[c]) + l; o = Int(X.num[c]) + l; sums = X.num[c] < 0; r = 0.0; h = 0
                    if sums; while h < w; X.idx[a+h*n] > 1 && (r += v[X.idx[a+h*n]]); h += 1; end
                    else; while h + 7 < w; r = eight(r, val, v, X.idx, o + h * n, a + h * n, n, t); h += 8; end; while h < w; r = muladd(val[o+h*n, t], v[X.idx[a+h*n]], r); h += 1; end; end
                    i = Int(X.out[(c-1)*m+l]); i < 0 ? (x[-i, t] = r) : i > size(x, 1) ? (v[i] = r) : (v[i] += r); end; c += 1; end; q += 1; sync_threads(); end
        q += 1; if back; @mine i G.op[k] G.op[k+1] - 1 m (v[G.order[i]] = x[G.order[i], t]); sync_threads(); end; k += 1
    end; return
end
"v <- (L L')^-1 v by m lanes; K: the products along the lanes (F, B) and the work x; v has S.X.nv places"
@inline solve_step!(v, S, K, t, m) = (sweep!(v, K.x, S.X.F, S.X, K.F, t, m, false); sweep!(v, K.x, S.X.B, S.X, K.B, t, m, true))
"y <- (L L')^-1 y; L (n, n) from place o of all; m lanes"
@inline function small!(y, all, o, n, m)
    l = Int(threadIdx().x)
    @inbounds for k in 1:n; l == 1 && (y[k] /= all[o+(k-1)*n+k]); sync_threads(); e = y[k]; @mine i k + 1 n m (y[i] -= all[o+(k-1)*n+i] * e); sync_threads(); end
    @inbounds for k in n:-1:1; l == 1 && (y[k] /= all[o+(k-1)*n+k]); sync_threads(); e = y[k]; @mine i k - 1 m (y[i] -= all[o+(i-1)*n+k] * e); sync_threads(); end
end

# ---- capped limits (`Tiny` of barrier/src/cg.jl). Y: most: the largest number in a step; per step their number n, the place at of the first in the lists over all steps, lat in L; per limit a, Di = 1 / D, X (store, limit). The steps' answers to unit forces on them are not kept: a further solve each at the start and the end
function cap_list!(a, Di, w, wc, at, m0)
    t = Int(blockIdx().x); o = Int(at[t]); @inbounds for i in 1:m0; w[i, t] > wc[i, t] || continue; o += 1; a[o] = i; Di[o] = 1 / (w[i, t] - wc[i, t]); end; return
end
"U (limit, coordinate, place): the answers of the steps of a list to unit forces on their capped limits, a lane per limit; J: `groups!`"
function cap_answers!(U, steps, J, S, Y)
    c = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); @inbounds begin; t = Int(steps[s_]); c <= Y.n[t] || return; for i in axes(U, 2); U[c, i, s_] = 0.0; end; a = Y.a[Y.at[t]+c]; for p in S.A.p[a]:S.A.p[a+1]-1; U[c, S.A.i[p], s_] = S.A.v[p]; end; end
    down_all!(U, c, s_, J, S.G); up_all!(U, c, s_, J, S.G); return
end
"L: factor of M = D^-1 + b U; X = L^-1 J, J = g_b - U'Gc; bad: pivots of M raised to 1e-14 of their diagonal"
function cap_matrix!(L, X, bad, wm, U, steps, S, M, Y)
    l = Int(threadIdx().x); s_ = Int(blockIdx().x); t = Int(steps[s_]); n = Int(Y.n[t]); o = Int(Y.at[t]); ol = Int(Y.lat[t]); no = M.on; ns = size(X, 1); u = shared(no, 0); d = shared(Y.most, no); lost = 0
    @inbounds begin
        times(i, k) = (s = 0.0; for p in S.A.p[Y.a[o+i]]:S.A.p[Y.a[o+i]+1]-1; s = muladd(S.A.v[p], U[k, S.A.i[p], s_], s); end; s)
        @mine z n * n NL begin; k = (z - 1) ÷ n + 1; i = z - (k - 1) * n; L[ol+z] = i < k ? 0.0 : (times(i, k) + times(k, i)) / 2 + (i == k ? Y.Di[o+k] : 0.0); end; sync_threads(); @mine i n NL (d[i] = L[ol+(i-1)*n+i]); sync_threads()
        for k in 1:n
            if l == 1; p = L[ol+(k-1)*n+k]; p > 1e-14 * d[k] || (lost += 1; p = 1e-14 * d[k]); L[ol+(k-1)*n+k] = CUDA.sqrt(p); end; sync_threads(); @mine i k + 1 n NL (L[ol+(k-1)*n+i] /= L[ol+(k-1)*n+k]); sync_threads()
            @mine i k + 1 n NL (for j in k+1:i; L[ol+(j-1)*n+i] -= L[ol+(k-1)*n+i] * L[ol+(k-1)*n+j]; end); sync_threads()
        end
        for i in 1:n
            @mine k no NL begin; s = 0.0; for p in M.con.p[k]:M.con.p[k+1]-1; s = muladd(M.con.v[p], U[i, M.con.i[p], s_], s); end; u[k] = -wm[k, t] * s; end; sync_threads(); @mine q ns NL (X[q, o+i] = row(M.q, q, u)); sync_threads(); add_row!(X, S.users, Y.a[o+i], 1.0, NL, o + i)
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
# The stores act on a step by the groups of limits (Lemma 118, `groups_of`): N, numbers Q of a step: beta, abar, R
"sum over the groups of store q (abar u), over the stores of group n (abar v), over the stores that share R with q (R v)"
@inline by_store(N, Q, q, t, u) = (s = 0.0; @inbounds for p in N.bystore.p[q]:N.bystore.p[q+1]-1; s = muladd(Q[N.bystore.i[p], t], u[N.bystore.j[p]], s); end; s)
@inline by_group(N, Q, n, t, v) = (s = 0.0; @inbounds for p in N.bygroup.p[n]:N.bygroup.p[n+1]-1; s = muladd(Q[N.ng+p, t], v[N.bygroup.j[p]], s); end; s)      # the numbers abar stand group by group
@inline by_pair(N, Q, q, t, v) = (s = 0.0; @inbounds for p in N.pairs.p[q]:N.pairs.p[q+1]-1; s = muladd(Q[N.pairs.i[p], t], v[N.pairs.j[p]], s); end; s)
"z = H^-1 R on the steps' coordinates, c = G'W A z (what the levels feel of it)"
function first_kernel!(z, c, R, Q, S, N, K, Y, W, ::Val{m}) where m
    t = Int(blockIdx().x); nx, ng, ns = S.nx, N.ng, size(c, 1); nv = Int(S.X.nv); v = shared(nv, 0); u = place(W, ng, nv, t); nv += apart(W, ng); y = shared(Y.most, nv); e = shared(Y.most, nv + Y.most)
    @inbounds begin
        n = Int(Y.n[t]); o = Int(Y.at[t]); ol = Int(Y.lat[t]); @mine i nx m (v[i] = R[i, t]); sync_threads()
        if n > 0
            solve_step!(v, S, K, t, m); @mine j n m (y[j] = row(S.A, Y.a[o+j], v)); sync_threads(); small!(y, Y.L, ol, n, m)      # y: the forces of the capped limits
            @mine i nx m (v[i] = R[i, t]); sync_threads(); for j in 1:n; add_row!(v, S.A, Y.a[o+j], -y[j], m); end
        end
        solve_step!(v, S, K, t, m); @mine n_ ng m (u[n_] = Q[n_, t] * row(N.o, n_, v)); sync_threads(); @mine q ns m (c[q, t] = by_store(N, Q, q, t, u)); @mine i nx m (z[i, t] = v[i]); sync_threads()
        if n > 0
            for j in 1:n; add_row!(c, S.users, Y.a[o+j], y[j], m, t); end
            @mine j n m (e[j] = Y.Di[o+j] * y[j] - row(S.A, Y.a[o+j], v)); sync_threads(); add_caps!(z, v, e, S, K, Y, n, o, ol, t, m, 1.0)
        end
    end
    return
end
"z <- z + f (the steps' answer to the forces M^-1 e on the capped limits)"
@inline function add_caps!(z, v, e, S, K, Y, n, o, ol, t, m, f)
    nx = S.nx; small!(e, Y.L, ol, n, m); @inbounds @mine i nx m (v[i] = 0.0); sync_threads(); for j in 1:n; add_row!(v, S.A, (@inbounds Y.a[o+j]), (@inbounds e[j]), m); end
    solve_step!(v, S, K, t, m); @inbounds @mine i nx m (z[i, t] += f * v[i]); return
end
"h = F_t (y_t - y_(t+1)) = own d + R d + X X'd + abar beta (abar'd + o'x), x the step's answer to the forces -o beta abar'd. own: a store's energy at limits that it alone changes, and its wall"
function stiffness_kernel!(h, y, Q, own, S, N, K, Y, W, ::Val{m}) where m
    l = Int(threadIdx().x); t = Int(blockIdx().x); t2 = after(t, size(y, 2)); nx, ng, ns = S.nx, N.ng, size(y, 1); nv = max(Int(S.X.nv), ns); v = shared(nv, 0); u = place(W, ng, nv, t); nv += apart(W, ng); buf = shared(m, nv); e = shared(Y.most, nv + m)
    @inbounds begin
        @mine q ns m (v[q] = y[q, t] - y[q, t2]); sync_threads(); @mine n_ ng m (u[n_] = by_group(N, Q, n_, t, v)); n = Int(Y.n[t]); o = Int(Y.at[t])
        for j in 1:n; s = 0.0; @mine q ns m (s = muladd(Y.X[q, o+j], v[q], s)); s = lane_sum(s, buf, Val(m)); l == 1 && (e[j] = s); end; sync_threads()
        @mine q ns m begin; s = muladd(own[q, t], v[q], by_pair(N, Q, q, t, v)); for j in 1:n; s = muladd(Y.X[q, o+j], e[j], s); end; h[q, t] = s; end; sync_threads()
        @mine i nx m begin; s = 0.0; for p in N.col.p[i]:N.col.p[i+1]-1; k = N.col.i[p]; s = muladd(-N.col.v[p], Q[k, t] * u[k], s); end; v[i] = s; end; sync_threads()
        solve_step!(v, S, K, t, m); @mine n_ ng m (u[n_] = Q[n_, t] * (u[n_] + row(N.o, n_, v))); sync_threads(); @mine q ns m (h[q, t] += by_store(N, Q, q, t, u))
    end
    return
end
"z <- z - (the steps' answer to the levels y)"
function last_kernel!(z, y, Q, S, N, K, Y, W, ::Val{m}) where m
    t = Int(blockIdx().x); t2 = after(t, size(y, 2)); nx, ng, ns = S.nx, N.ng, size(y, 1); nv = max(Int(S.X.nv), ns); v = shared(nv, 0); u = place(W, ng, nv, t); e = shared(Y.most, nv + apart(W, ng))
    @inbounds begin
        @mine q ns m (v[q] = y[q, t] - y[q, t2]); sync_threads(); @mine n_ ng m (u[n_] = Q[n_, t] * by_group(N, Q, n_, t, v)); n = Int(Y.n[t]); o = Int(Y.at[t]); @mine j n m (e[j] = row(S.users, Y.a[o+j], v)); sync_threads()
        @mine i nx m (v[i] = row(N.col, i, u)); sync_threads(); solve_step!(v, S, K, t, m); @mine i nx m (z[i, t] -= v[i])
        if n > 0; @mine j n m (e[j] -= row(S.A, Y.a[o+j], v)); sync_threads(); add_caps!(z, v, e, S, K, Y, n, Int(Y.at[t]), Int(Y.lat[t]), t, m, -1.0); end
    end
    return
end
"row a of the products with the limits times the vector f of a step; coordinates after nx + ns: the levels at the end of the step"
@inline row_at(M, a, f, t, t2, n, ns) = (s = 0.0; @inbounds for p in M.p[a]:M.p[a+1]-1; i = Int(M.i[p]); s = muladd(M.v[p], i <= n ? f[i, t] : f[i-ns, t2], s); end; s)
"s + v y, every operation rounded by itself (the compiler fuses them otherwise): at rooms near the round-off of A x every bit counts, and these are the CPU's bits"
@inline dot_on(s, v, y) = CUDA.add_rn(s, CUDA.mul_rn(v, y))
"row a of the grid's limits times x at step t, from s on, in the CPU's order"
@inline plain(M, a, x, t, t2, n, ns, s) = (@inbounds for p in M.p[a]:M.p[a+1]-1; i = Int(M.i[p]); s = dot_on(s, M.v[p], i <= n ? x[i, t] : x[i-ns, t2]); end; s)
"U = A f + 2 a0 of one limit"
@inline function place_of(f::AbstractMatrix, a0, G, nx, ns, mx, a, t, t2)
    k = (a - mx - 1) ÷ ns; q = a - mx - k * ns; @inbounds u = a <= mx ? plain(G.rows, a, f, t, t2, nx + ns, ns, 0.0) : k == 0 ? f[nx+q, t] : k == 1 ? -f[nx+q, t] : f[nx+q, t2] - f[nx+q, t]
    return u + 2far_off(a0, a, t)
end
"""
The answer of a round as the sum of two numbers, hi + lo (option `two` of the problem, `answer`). One double cannot hold it where a limit is nearly met and the coordinates are large: with a distance of 1e-10 and angles of 4e4 the neighbouring doubles lie further apart than the tolerance allows (theory/NEXT_EXPERIMENTS.md X65, step 1304 of H112).
Everything that depends on the answer's digits goes through U = A f + 2 a0 with twice the digits: the forces, and the new distance, U - u.
"""
const Halves = NamedTuple{(:hi, :lo)}
@inline double_place(f::Halves, a0, G, nx, ns, mx, a, t, t2) = @inbounds begin
    k = (a - mx - 1) ÷ ns; q = a - mx - k * ns; at(i, t) = Twice(f.hi[i, t], f.lo[i, t]); s = Twice(2far_off(a0, a, t), 0.0)
    if a <= mx; for p in G.rows.p[a]:G.rows.p[a+1]-1; i = Int(G.rows.i[p]); s = plus(s, times(Twice(G.rows.v[p], 0.0), i <= nx + ns ? at(i, t) : at(i - ns, t2))); end
    else; y = at(nx + q, t); s = plus(s, k == 0 ? y : minus(y)); k == 2 && (s = plus(s, at(nx + q, t2))); end
    s
end
@inline place_of(f::Halves, a0, G, nx, ns, mx, a, t, t2) = double_place(f, a0, G, nx, ns, mx, a, t, t2).hi
"f - 2x of one coordinate"
@inline way_of(f::AbstractMatrix, x, i, t) = @inbounds f[i, t] - 2x[i, t]
@inline way_of(f::Halves, x, i, t) = @inbounds CUDA.add_rn(CUDA.add_rn(f.hi[i, t], -2x[i, t]), f.lo[i, t])
"""
The distance y of limit a <= mx + 2 ns at the new state f - x, and its change d: from the change of x, or, where the answer is two numbers, y = U - u (the distances u are numbers of their own: the round-off of x does not enter).
"""
@inline function moved(f::AbstractMatrix, x, u, a0, G, nx, ns, mx, a, t, t2)
    n = nx + ns; @inbounds if a <= mx; d = 0.0; for p in G.rows.p[a]:G.rows.p[a+1]-1; i = Int(G.rows.i[p]); d = dot_on(d, G.rows.v[p], i <= n ? way_of(f, x, i, t) : way_of(f, x, i - ns, t2)); end; else; d = a <= mx + ns ? way_of(f, x, nx + a - mx, t) : -way_of(f, x, nx + a - mx - ns, t); end
    return (@inbounds u[a, t] + d), d
end
@inline moved(f::Halves, x, u, a0, G, nx, ns, mx, a, t, t2) = (o = Twice(@inbounds(-u[a, t]), 0.0); y = plus(double_place(f, a0, G, nx, ns, mx, a, t, t2), o); (y.hi, plus(y, o).hi))
@inline steps_of(f::AbstractMatrix) = size(f, 2)
@inline steps_of(f::Halves) = size(f.hi, 2)
"""
U = A f + 2 a0 and the force e = g (b - c g U), g = sqrt(w), of one limit, from f itself. The only place where they are made: the residual (`fresh!`) and the test of the round (`test_kernel!`) take them from here.
"""
@inline function force_of(f, w, b, a0, G, c, nx, ns, mx, a, t, t2)
    U = place_of(f, a0, G, nx, ns, mx, a, t, t2); g = CUDA.sqrt(@inbounds w[a, t]); return U, g * (side(b, w, a, t) - c * g * U)
end
"""
The residual R = A'e - 2 beta c, e = g (b - c g U), U = A f + 2 a0, g = sqrt(w), from f itself, for the steps o + 1, ...: first the forces of their limits, e (limit, place), then R from them; e holds a piece of the year, nothing over the limits is kept.
up: what a step gives the levels at its end (`residual_ends!` adds it).
"""
function forces_kernel!(e, f, w, b, a0, G, c, nx, ns, mx, o)
    a = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); t = o + s_; t2 = after(t, steps_of(f)); a <= size(e, 1) || return
    @inbounds e[a, s_] = w[a, t] == 0 ? 0.0 : force_of(f, w, b, a0, G, c, nx, ns, mx, a, t, t2)[2]; return
end
@inline side(b::AbstractMatrix, w, a, t) = @inbounds b[a, t]          # b and a0 as arrays, or made where they are used (round.jl)
@inline far_off(a0::AbstractMatrix, a, t) = @inbounds a0[a, t]
"cost: how many times beta c"
function residual_kernel!(R, up, e, bc, cost, G, nx, ns, mx, o)
    i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); t = o + s_; i <= nx + ns || return; sum_(M, j) = (local r_ = 0.0; for p in M.p[j]:M.p[j+1]-1; r_ = muladd(M.v[p], e[M.i[p], s_], r_); end; r_)
    @inbounds begin; s = sum_(G.cols, i) - cost * bc[i, t]; if i > nx; q = i - nx; x = e[mx+2ns+q, s_]; s += e[mx+q, s_] - e[mx+ns+q, s_] - x; up[q, t] = sum_(G.next, q) + x; end; R[i, t] = s; end; return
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
