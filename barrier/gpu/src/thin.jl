# Which level limits get a variable in a round (`needed!` of barrier/src/thin.jl; the rule and why it is exact stand there): one block of TL lanes per store. The limits are decided one after the other, from coarse to fine; the lanes share the search for a witness.
# In place of the sorted list of steps with a variable: one bit per step, and per step how far back and on a witness can stand (the sums V only grow, so the CPU's search ends exactly there).
"the fixed part on the GPU, stores in the order of the levels. d.thin: rows of the boxes' limits in a step (up, lo of the first, of the second; 0: none), their factors, E per store"
thin_tables(d, T) = (H = d.thin; (; H.z, H.k, H.kw, H.i1, H.rel, H.y0, H.hy, ratio=CuArray(H.ratio), sd=CuArray(H.sd), rows=CuArray(Int32.(H.rows[:, d.stores])), g=CuArray(H.g[:, d.stores]), E=CuArray(H.E[d.stores]), order=CuArray(Int32.(coarse(T)))))
"0, then the odd multiples of T/2, T/4, ... (powers of two)"
coarse(T) = vcat(0, [i for e in floor(Int, log2(max(T - 1, 1))):-1:0 for i in 2^e:2^(e+1):T-1])
@inline raw(a, b) = (b + a * (2a - 1)) / (a^2 + b^2)
"estimate and variance of a term of a level's change: limits up and lo of step t"
@inline function estimate(H, w, a0, up, lo, gu, gl, t)
    @inbounds begin
        yu = a0[up, t] / gu; yl = -a0[lo, t] / gl; h = (yu - yl) / 2; r(a) = sqrt(w[a, t] * H.k); a, b = r(up) * gu * h / H.k, r(lo) * gl * h / H.k
        low = raw(a, b) <= 1; v = max(low ? raw(a, b) : raw(b, a), 1e-12); p = (log(v) - H.y0) / H.hy; d = h * v * between(H.ratio, p); return low ? yl + d : yu - d, (d * between(H.sd, p))^2
    end
end
const TL = 256                                             # lanes of a store: few stores share a multiprocessor, and the search waits for memory
"do the variables of a level limit at step q say, over a change `by` with variance v, that limit f holds? A[3, q], A[4, q]: distances by the own variables, 0: none"
@inline function says(A, H, E, s, f, q, by, v)
    yes = false; @inbounds for g in 1:2; d = A[2+g, q, s]; d > 0 || continue; lev = g == 1 ? d : E - d; e = f == 1 ? lev + by : E - lev - by; yes |= (e > 0) & (e^2 > H.z^2 * ((H.rel * d)^2 + v)); end; return yes
end
"w <- 0 at the level limits without a variable; count: how many of a store have one. A (4, step, store): sums of the changes and of their variances before the step, distances to the two limits; far (2, step, store): steps back and on that a witness can stand off"
function thin_kernel!(w, count_, A, far, a0, H, K, mx)
    s = Int(blockIdx().x); l = Int(threadIdx().x); T = size(w, 2); ns = length(count_); E = H.E[s]; top = E^2; z2 = H.z^2; bits = shared(UInt32, cld(T, 32), 0); buf = shared(TL, cld(T, 32)); bug = shared(TL, cld(T, 32) + TL); n = 0
    @inbounds begin
        @mine t T TL begin
            y = v = 0.0; for i in 1:2; up, lo = Int(H.rows[2i-1, s]), Int(H.rows[2i, s]); up == 0 && continue; y_, v_ = estimate(H, w, a0, up, lo, H.g[2i-1, s], H.g[2i, s], t); y += y_; v += v_; end; A[1, t+1, s] = y; A[2, t+1, s] = v; A[3, t, s] = 0.0; A[4, t, s] = 0.0
        end
        @mine i cld(T, 32) TL (bits[i] = 0x00000000); l == 1 && (A[1, 1, s] = 0.0; A[2, 1, s] = 0.0); sync_threads(); p = v = 0.0
        for o in 0:TL:T-1
            i = o + l + 1; i <= T + 1 && (buf[l] = A[1, i, s]; bug[l] = A[2, i, s]); sync_threads(); if l == 1; for j in 1:min(TL, T - o); p += buf[j]; v += bug[j]; buf[j] = p; bug[j] = v; end; end; sync_threads(); i <= T + 1 && (A[1, i, s] = buf[l]; A[2, i, s] = bug[l]); sync_threads()
        end
        yT, vT = A[1, T+1, s], A[2, T+1, s]
        back(t, j) = (q = t - j; q >= 1 ? (q, A[1, t, s] - A[1, q, s], A[2, t, s] - A[2, q, s]) : (q + T, A[1, t, s] - A[1, q+T, s] + yT, A[2, t, s] - A[2, q+T, s] + vT)); on(t, j) = (q = t + j; q <= T ? (q, A[1, t, s] - A[1, q, s], A[2, q, s] - A[2, t, s]) : (q - T, A[1, t, s] - A[1, q-T, s] - yT, A[2, q-T, s] - A[2, t, s] + vT))      # step, change of the level from there to t, variance
        reach(f, t) = (a = 0; b = T; while b - a > 1; c = (a + b) ÷ 2; z2 * f(t, c)[3] > top ? (b = c) : (a = c); end; a); @mine t T TL (far[1, t, s] = reach(back, t); far[2, t, s] = reach(on, t)); sync_threads(); start = thin_start(K, s, T)
        has(q) = (bits[(q-1)>>5+1] >> ((q - 1) & 31)) & 0x00000001 != 0
        for o in 1:T
            t = (Int(H.order[o]) + start) % T + 1; nb, no = Int(far[1, t, s]), Int(far[2, t, s])
            for f in 1:2                                   # j: steps off, the odd lanes back, the even ones on; the nearest first, most witnesses stand there
                yes = l == 1 && says(A, H, E, s, f, t, 0.0, 0.0); j = (l + 1) ÷ 2; there = isodd(l); last_ = there ? nb : no; m = 0
                while true
                    for _ in 1:(m == 0 ? 1 : 8); j <= last_ || break; if has(there ? (t > j ? t - j : t - j + T) : (t + j <= T ? t + j : t + j - T)); q, by, v = there ? back(t, j) : on(t, j); yes |= says(A, H, E, s, f, q, by, v); end; j += TL ÷ 2; end
                    m += m == 0 ? 1 : 8; yes = sync_threads_or(yes); (yes || m * (TL ÷ 2) >= max(nb, no)) && break
                end
                a = mx + (f - 1) * ns + s; if yes; l == 1 && (w[a, t] = 0.0); else; n += 1; l == 1 && (A[2+f, t, s] = H.kw / (sqrt(w[a, t] * H.kw) * H.i1); bits[(t-1)>>5+1] |= 0x00000001 << ((t - 1) & 31)); end; sync_threads()
            end
        end
        l == 1 && (count_[s] = n)
    end
    return
end
