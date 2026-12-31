# Cyclic chains over the year with full blocks and row sums (`Ring`, `factor_sums!`, `solve!` of barrier/src/cg.jl): diagonal blocks g_t + K_t + K_(t-1)', K_t the coupling of step t to t + 1. nb chains of b rows side by side, and n1 single rows.
# A step p that goes, l before and r after it: H = g_p + K_p + K_l', kept are its inverse, E = H^-1 K_p, F = H^-1 K_l'; g_l += F'g_p, g_r += E'g_p, K_l <- F'K_p. Nothing is subtracted.
using CUDA: cuBLAS, cuSOLVER
"""
The order of the elimination: rounds of steps that go side by side; gone (step, the one before it, the one after it in what is left of the ring), keep (step, gone before it, gone after it; 0: none), rest: the last one. parts: the year in so many
pieces whose insides go first, each by itself, then their first steps (what several cards would do); 1: every other step of the ring.
"""
function ring_rounds(T; parts=1)
    gone, keep = Matrix{Int}[], Matrix{Int}[]; ring = collect(1:T); start = parts == 1 ? Int[] : [(T * (i - 1)) ÷ parts + 1 for i in 1:parts]
    while length(ring) > 1
        n = length(ring); inside = !isempty(start) && n > parts; go = falses(n); for i in 2:n; go[i] = !go[i-1] && !(inside && ring[i] in start); end; any(go) || error("no step to eliminate"); c(i) = mod1(i, n)
        push!(gone, reduce(hcat, [[ring[i], ring[i-1], ring[c(i + 1)]] for i in 1:n if go[i]])); K = [[ring[i], go[c(i - 1)] ? ring[c(i-1)] : 0, go[c(i + 1)] ? ring[c(i+1)] : 0] for i in 1:n if !go[i]]; push!(keep, reduce(hcat, filter(k -> k[2] + k[3] > 0, K))); ring = ring[.!go]
    end
    return (; gone, keep, rest=ring[1])
end
const LIB = Dict(Float64 => (; gemv=cuBLAS.cublasDgemvBatched_64, gemm=cuBLAS.cublasDgemmBatched_64, trsm=cuBLAS.cublasDtrsmBatched_64, potrf=cuSOLVER.cusolverDnDpotrfBatched),
                 Float32 => (; gemv=cuBLAS.cublasSgemvBatched_64, gemm=cuBLAS.cublasSgemmBatched_64, trsm=cuBLAS.cublasStrsmBatched_64, potrf=cuSOLVER.cusolverDnSpotrfBatched))
addresses(A::CuArray{F}, places) where F = CuArray([reinterpret(Ptr{F}, pointer(A) + sizeof(F) * o) for o in places])      # places: numbers before the first
"Factors in precision F (before `factor!`: the couplings K in E, the row sums g in F), H1, E1, F1 of the single rows, V, X: work, in the precision of the vectors; what a solve by cuBLAS needs (lists of addresses), per round. The difference form (diff; below) has B in E, A_g in F, `left`, and the work P, Q"
struct Ring{F,G,L}
    b::Int; nb::Int; n1::Int; T::Int; H::CuArray{F,4}; E::CuArray{F,4}; F::CuArray{F,4}; H1::CuMatrix{G}; E1::CuMatrix{G}; F1::CuMatrix{G}; V::CuMatrix{G}; X::CuMatrix{G}; left::CuMatrix{Bool}; P::CuMatrix{G}; Q::CuMatrix{G}
    gone::Vector{CuMatrix{Int32}}; keep::Vector{CuMatrix{Int32}}; order::NamedTuple; lists::L; bad::Base.RefValue{Int}; knot::Union{Nothing,Knot}      # knot: of a split year the ring that is left; then T are the columns, one more than the steps, and `order` keeps the first and the last
end
"take: memory of V, X, P, Q, which hold nothing between the solves. E and F stand in one piece of memory, one after the other: `lent`"
function Ring{F,N}(b, nb, n1, T, order, take; library, diff=false) where {F,N}
    z(n...) = CUDA.zeros(F, n...); v_(n...) = CUDA.zeros(N, n...); H = z(b, b, nb, T); both = z(b, b, nb, 2T); E, G = view(both, :, :, :, 1:T), view(both, :, :, :, T+1:2T); CUDA.unsafe_free!(both); n = b * nb + n1; V = take(N, n, T); X = take(N, library ? n : 0, T); d_ = diff ? n : 0; m(k, p) = b * b * ((k - 1) + nb * (p - 1)); v(k, p) = b * (k - 1) + n * (p - 1)
    lists = !library ? nothing : (at(M, f, ps) = addresses(M, [f(k, p) for k in 1:nb for p in ps]); (;
        down=[(e = [(q[1], q[2]) for q in eachcol(K) if q[2] > 0]; f = [(q[1], q[3]) for q in eachcol(K) if q[3] > 0]; two(M, l) = (; n=nb * length(l), M=at(M, m, last.(l)), x=at(V, v, last.(l)), y=at(V, v, first.(l))); (; E=two(E, e), F=two(G, f))) for K in order.keep],
        up=[(; n=nb * size(g, 2), H=at(H, m, g[1, :]), F=at(G, m, g[1, :]), E=at(E, m, g[1, :]), v=at(V, v, g[1, :]), l=at(X, v, g[2, :]), r=at(X, v, g[3, :]), y=at(X, v, g[1, :])) for g in order.gone],
        rest=(; n=nb, H=at(H, m, [order.rest]), v=at(V, v, [order.rest]), y=at(X, v, [order.rest]))))
    return Ring{F,N,typeof(lists)}(b, nb, n1, T, H, E, G, v_(n1, T), v_(n1, T), v_(n1, T), V, X, CUDA.zeros(Bool, d_, T), take(N, d_, T), take(N, d_, T), [CuArray(Int32.(g)) for g in order.gone], [CuArray(Int32.(k)) for k in order.keep], order, lists, Ref(0), left_over(get(order, :link, nothing), F, N, b, nb, n1; library, diff))
end

left_over(::Nothing, a...; more...) = nothing
left_over(K::Link, ::Type{F}, ::Type{N}, b, nb, n1; more...) where {F,N} = Knot(K, Ring{F,N}(b, nb, n1, K.team.n, ring_rounds(K.team.n), (X, d...) -> CUDA.zeros(X, d...); more...), nothing, nothing, nothing)

# ---- factorisation, in place if the chain has the same precision: a step that goes leaves its K and g to its factors, one that stays has them until its turn
"GB of a chain with such numbers, without what it takes from others"
ring_gb(F, N, b, nb, n1, T) = (3sizeof(F) * b^2 * nb + 3sizeof(N) * n1 + b * nb + n1) * T / 1e9
"the memory of E and F of a single chain as matrices (r, r, step) in double, for use before `factor!`"
lent(R::Ring{Float32}) = (r = R.b; A = CUDA.unsafe_wrap(CuArray, reinterpret(CuPtr{Float64}, pointer(R.E)), (r, r, R.T)); A)
"Work of the factorisation, in its precision F: couplings K and row sums g (the arrays E and F of the chain, if that has the same precision), matrices S (b, b) and right-hand sides W (b, 3b; difference form: 4b) for as many eliminated blocks at a time as fit into `room` (and into one launch: 65535), the scales; lists of addresses per round and piece"
struct RingWork{F}; K::CuArray{F,4}; g::CuArray{F,4}; S::CuArray{F,3}; W::CuArray{F,3}; s::CuMatrix{F}; info::CuVector{Int32}; jobs::Vector{Any}; room::Any; end
function RingWork(R::Ring, room, K::CuArray{F,4}=R.E, g::CuArray{F,4}=R.F) where F
    b, nb = R.b, R.nb; y = isempty(R.left) ? 3 : 4; steps = clamp(8length(room) ÷ (sizeof(F) * (1 + y) * b * b * nb) - 1, 1, min(65535 ÷ nb, maximum(x -> size(x, 2), R.order.gone))); most = nb * steps; q = Taker(room, 0); S = q(F, b, b, most); W = q(F, b, y * b, most); m(k, p) = b * b * ((k - 1) + nb * (p - 1)); at(M, ps) = addresses(M, [m(k, p) for p in ps for k in 1:nb])
    jobs = [[(q = G[:, J]; c = nb * length(J); (; c, list=CuArray(Int32.(q)), S=addresses(S, b * b .* (0:c-1)), W=addresses(W, y * b * b .* (0:c-1)), F=addresses(W, y * b * b .* (0:c-1) .+ b * b), E=addresses(W, y * b * b .* (0:c-1) .+ 2b * b), gp=at(g, q[1, :]), gl=at(g, q[2, :]), gr=at(g, q[3, :]), Kp=at(K, q[1, :]), Kl=at(K, q[2, :])))
             for J in chunks(size(G, 2), steps)] for G in R.order.gone]
    return RingWork{F}(K, g, S, W, CUDA.zeros(F, b, most), CUDA.zeros(Int32, most), jobs, room)
end
"S = H scaled to unit diagonal, W = (1, K_l', K_p), difference form also g_p, times the scales s, for the blocks of the list"
function ring_start!(S::CuDeviceArray{T}, W, s, K, g, left, list, more) where T
    b = size(S, 1); nb = size(g, 3); x = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; m = Int(blockIdx().y); x <= b * b || return
    @inbounds begin
        q = (m - 1) ÷ nb + 1; k = m - (q - 1) * nb; p, l = Int(list[1, q]), Int(list[2, q]); j = (x - 1) ÷ b + 1; i = x - (j - 1) * b
        h(i, j) = (g[i, j, k, p] + g[j, i, k, p] + K[i, j, k, p] + K[j, i, k, p] + K[j, i, k, l] + K[i, j, k, l]) / 2; si = 1 / CUDA.sqrt(max(abs(h(i, i)), floatmin(T))); sj = 1 / CUDA.sqrt(max(abs(h(j, j)), floatmin(T)))
        S[i, j, m] = h(i, j) * si * sj + (i == j ? more : zero(T)); W[i, j, m] = i == j ? si : zero(T); W[i, b+j, m] = si * K[j, i, k, l]; W[i, 2b+j, m] = si * K[i, j, k, p]; i == j && (s[i, m] = si)
        size(W, 2) > 3b && (W[i, 3b+j, m] = si * g[i, j, k, p]; i == j && (left[(k-1)*b+i, p] = K[i, i, k, l] >= K[i, i, k, p]))
    end
    return
end
function ring_scale!(W, s); b = size(W, 1); x = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; m = Int(blockIdx().y); x <= length(W) ÷ size(W, 3) || return; j = (x - 1) ÷ b + 1; i = x - (j - 1) * b; @inbounds W[i, j, m] *= s[i, m]; return; end
function ring_store!(H, E, F, W, left, list)
    b = size(H, 1); nb = size(H, 3); x = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; m = Int(blockIdx().y); x <= b * b || return
    @inbounds begin; q = (m - 1) ÷ nb + 1; k = m - (q - 1) * nb; p = Int(list[1, q]); j = (x - 1) ÷ b + 1; i = x - (j - 1) * b; H[i, j, k, p] = W[min(i, j), max(i, j), m]; if size(W, 2) > 3b; E[i, j, k, p] = left[(k-1)*b+j, p] ? -W[i, 2b+j, m] : W[i, b+j, m]; F[i, j, k, p] = W[i, 3b+j, m]; else; F[i, j, k, p] = W[i, b+j, m]; E[i, j, k, p] = W[i, 2b+j, m]; end; end; return
end
gemm_(ta, b, A, B, beta, C, n, ::Type{F}) where F = (LIB[F].gemm(cuBLAS.handle(), ta, 'N', b, b, b, one(F), A, b, B, b, F(beta), C, b, n); nothing)
function cholesky_!(w::RingWork{F}, j, b) where F
    LIB[F].potrf(cuSOLVER.dense_handle(), 'L', b, j.S, b, w.info, j.c); return maximum(view(w.info, 1:j.c)) == 0
end
"the factors of R; returns the number of pieces in which a block needed more on its diagonal"
function factor!(R::Ring, w::RingWork{F}, K1, g1) where F
    (; K, g) = w; b = R.b; n = size(w.W, 2); R.knot === nothing || (view(g, :, :, :, R.T) .= 0; R.n1 > 0 && (view(g1, :, R.T) .= 0)); least = F === Float64 ? 1e-14 : 1e-6; R.bad[] = 0
    for (q, jobs) in enumerate(w.jobs)
        for j in jobs
            more = 0.0; while true
                @cuda threads=NL blocks=(cld(b * b, NL), j.c) ring_start!(w.S, w.W, w.s, K, g, R.left, j.list, F(more)); cholesky_!(w, j, b) && break; R.bad[] += more == 0; more = more == 0 ? least : 100more; more < 1e9 || error("a block of the ring is not positive definite")
            end
            for tr in ('N', 'T'); LIB[F].trsm(cuBLAS.handle(), 'L', 'L', tr, 'N', b, n, one(F), j.S, b, j.W, b, j.c); end
            @cuda threads=NL blocks=(cld(n * b, NL), j.c) ring_scale!(w.W, w.s); gemm_('T', b, j.F, j.gp, 1, j.gl, j.c, F); gemm_('T', b, j.E, j.gp, 1, j.gr, j.c, F); gemm_('T', b, j.F, j.Kp, 0, j.Kl, j.c, F); @cuda threads=NL blocks=(cld(b * b, NL), j.c) ring_store!(R.H, R.E, R.F, w.W, R.left, j.list)
        end
        R.n1 > 0 && (n_ = size(R.gone[q], 2); @cuda threads=NL blocks=(cld(R.n1, NL), n_) single_gone!(R.H1, R.E1, R.F1, K1, g1, R.gone[q]); @cuda threads=NL blocks=(cld(R.n1, NL), size(R.keep[q], 2)) single_keep!(g1, K1, R.keep[q]))
    end
    R.knot === nothing || return factor_knot!(R, w, K1, g1)
    rest = R.order.rest; G = Float64.(Array(g[:, :, :, rest])); V = zeros(eltype(R.H), size(G)); for k in 1:R.nb; Z = view(G, :, :, k); d = diag(Z); Z .= [d[max(i, j) == j ? i : j] < d[max(i, j)] ? Z[max(i, j), min(i, j)] : Z[min(i, j), max(i, j)] for i in 1:b, j in 1:b]; s = Diagonal(1 ./ sqrt.(d)); V[:, :, k] .= s * inv(cholesky(Symmetric(s * Z * s))) * s; end
    view(R.H, :, :, :, rest) .= CuArray(V); R.n1 > 0 && (view(R.H1, :, rest) .= 1 ./ view(g1, :, rest)); return R
end
"the ring that is left of a split year, from what all cards have found; `room` of w is free again"
function factor_knot!(R::Ring, w::RingWork{F}, K1, g1) where F
    N = R.knot; if N.work === nothing; n = N.link.team.n; N.work = RingWork(N.ring, w.room, CUDA.zeros(F, R.b, R.b, R.nb, n), CUDA.zeros(F, R.b, R.b, R.nb, n)); N.K1, N.g1 = CUDA.zeros(eltype(K1), R.n1, n), CUDA.zeros(eltype(g1), R.n1, n); end
    tie!(N, N.work.K, N.work.g, w.K, w.g); R.n1 > 0 && tie!(N, N.K1, N.g1, K1, g1); factor!(N.ring, N.work, N.K1, N.g1); R.bad[] += N.ring.bad[]; return R
end
function single_gone!(H, E, F, K, g, list)                 # K_p and g_p, not needed any more, then hold what p gives the row sums of r and of l
    i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; q = Int(blockIdx().y)
    @inbounds if i <= size(H, 1); p, l = Int(list[1, q]), Int(list[2, q]); kp, kl, gp = K[i, p], K[i, l], g[i, p]; h = 1 / (gp + kp + kl); H[i, p] = h; E[i, p] = h * kp; F[i, p] = h * kl; K[i, l] = h * kl * kp; K[i, p] = h * kp * gp; g[i, p] = h * kl * gp; end; return
end
function single_keep!(g, K, list); i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; q = Int(blockIdx().y); @inbounds if i <= size(g, 1); k, p, r = Int(list[1, q]), Int(list[2, q]), Int(list[3, q]); s = g[i, k]; p > 0 && (s += K[i, p]); r > 0 && (s += g[i, r]); g[i, k] = s; end; return; end

# ---- solve: V <- right-hand sides (row, step); the answer is where `solve!` says
"the steps that stay take in what their neighbours that go leave them"
function ring_down!(V::CuDeviceMatrix{T}, A, list) where T
    i = Int(threadIdx().x); b = A.b; m = b * A.nb; n = m + A.n1; x = shared(T, n, 0); y = shared(T, n, n)
    @inbounds begin
        B = blockIdx().x; k, p, q = Int(list[1, B]), Int(list[2, B]), Int(list[3, B]); p > 0 && (x[i] = V[i, p]); q > 0 && (y[i] = V[i, q]); sync_threads(); s = zero(T)
        if i <= m; r = (i - 1) ÷ b; j = i - r * b; p > 0 && for c in 1:b; s = muladd(A.E[c, j, r+1, p], x[r*b+c], s); end; q > 0 && for c in 1:b; s = muladd(A.F[c, j, r+1, q], y[r*b+c], s); end
        else; p > 0 && (s += A.E1[i-m, p] * x[i]); q > 0 && (s += A.F1[i-m, q] * y[i]); end; V[i, k] += s
    end
    return
end
"the steps that went, from their neighbours"
function ring_up!(V::CuDeviceMatrix{T}, A, list) where T
    i = Int(threadIdx().x); b = A.b; m = b * A.nb; n = m + A.n1; x = shared(T, n, 0); y = shared(T, n, n); z = shared(T, n, 2n)
    @inbounds begin
        B = blockIdx().x; k, p, q = Int(list[1, B]), Int(list[2, B]), Int(list[3, B]); x[i] = V[i, p]; y[i] = V[i, q]; z[i] = V[i, k]; sync_threads(); r = (i - 1) ÷ b; j = i - r * b; s = zero(T)
        if i <= m; for c in 1:b; s = muladd(A.F[j, c, r+1, k], x[r*b+c], s); end; for c in 1:b; s = muladd(A.E[j, c, r+1, k], y[r*b+c], s); end; for c in 1:b; s = muladd(A.H[c, j, r+1, k], z[r*b+c], s); end
        else; s = A.F1[i-m, k] * x[i] + A.E1[i-m, k] * y[i] + A.H1[i-m, k] * z[i]; end; V[i, k] = s
    end
    return
end
"the last step that is left"
function ring_rest!(V::CuDeviceMatrix{T}, A, k, n) where T
    l = Int(threadIdx().x); y = n * (Int(blockIdx().x) - 1); i = y + l; b = A.b; m = b * A.nb; z = shared(T, n, 0); on = i <= m + A.n1
    @inbounds begin; on && (z[l] = V[i, k]); sync_threads(); if i <= m; r = (i - 1) ÷ b; j = i - r * b; s = zero(T); for c in 1:b; s = muladd(A.H[c, j, r+1, k], z[r*b-y+c], s); end; V[i, k] = s; elseif on; V[i, k] = A.H1[i-m, k] * z[l]; end; end; return
end
"rows of a step that share a block of threads: all if they are few, else whole blocks of the chain with some 256 rows together"
group(n, b) = n <= 768 ? n : max(1, 256 ÷ b) * b
"row and team (from 0) of a lane in one of G teams: the teams share the columns of the matrices"
@inline team(n, ::Val{G}) where G = (l = Int(threadIdx().x); G == 1 ? (l, 0) : ((l - 1) % n + 1, (l - 1) ÷ n))
"teams in blocks of n rows: as many as the registers allow"
teams(n) = clamp(768 ÷ n, 1, 4)
"""
The difference form (theory/33 par. 33.4). With row sums a step p that goes has c_p = A_l c_l + A_r c_r + H^-1 f_p, A_l + A_r + A_g = 1, A_g = H^-1 g_p. Every row takes the level of the neighbour it is tied to more stiffly (`left`: S = 1) and a small change:
c_p = u + B (c_l - c_r) - A_g u + H^-1 f_p, u = S c_l + (1 - S) c_r, B = A_l (1 - S) - A_r S. Rounded matrices then cost digits of the differences only, so they may be single while the vectors are double. Down: the transpose of the same map.
P, Q <- what the steps that go leave to the one before and to the one after them
"""
function diff_down!(V::CuDeviceMatrix{T}, P, Q, left, A, list, n, ::Val{G}) where {T,G}
    b = A.b; m = b * A.nb; l, o = team(n, Val(G)); z = n * (Int(blockIdx().y) - 1); i = z + l; on = i <= m + A.n1; x = shared(T, n, 0); a = shared(T, n * G, n); d = shared(T, n * G, n + n * G)
    @inbounds begin
        p = Int(list[1, blockIdx().x]); e = on ? V[i, p] : zero(T); o == 0 ? (x[l] = e) : (e = zero(T)); sync_threads(); s = zero(T)
        if i <= m; r = (i - 1) ÷ b; j = i - r * b; k = r * b - z; c = 1 + o; while c <= b; s = muladd(T(A.E[c, j, r+1, p]), x[k+c], s); e = muladd(-T(A.F[c, j, r+1, p]), x[k+c], e); c += G; end; end
        if G > 1; a[l+o*n] = s; d[l+o*n] = e; sync_threads(); o == 0 && for q in 1:G-1; s += a[l+q*n]; e += d[l+q*n]; end; end
        if o != 0 || !on; elseif i <= m; l = left[i, p]; P[i, p] = l ? s + e : s; Q[i, p] = l ? -s : e - s
        else; P[i, p] = A.F1[i-m, p] * e; Q[i, p] = A.E1[i-m, p] * e; end
    end
    return
end
function diff_keep!(V, P, Q, list); i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; q = Int(blockIdx().y); @inbounds if i <= size(V, 1); k, p, r = Int(list[1, q]), Int(list[2, q]), Int(list[3, q]); s = V[i, k]; p > 0 && (s += Q[i, p]); r > 0 && (s += P[i, r]); V[i, k] = s; end; return; end
function diff_up!(V::CuDeviceMatrix{T}, left, A, list, n, ::Val{G}) where {T,G}
    b = A.b; m = b * A.nb; l, o = team(n, Val(G)); y_ = n * (Int(blockIdx().y) - 1); i = y_ + l; on = i <= m + A.n1; d = shared(T, n, 0); u = shared(T, n, n); z = shared(T, n, 2n); a = shared(T, n * G, 3n)
    @inbounds begin
        B = blockIdx().x; k = Int(list[1, B]); x = y = f = v = zero(T); if on; x, y, f = V[i, Int(list[2, B])], V[i, Int(list[3, B])], V[i, k]; v = left[i, k] ? x : y; end
        if i <= m && o == 0; d[l] = x - y; u[l] = v; z[l] = f; end; sync_threads(); s = zero(T)      # one barrier for all lanes: a barrier in each branch hangs where a warp is split between them
        if i <= m; r = (i - 1) ÷ b; j = i - r * b; h = r * b - y_
            c = 1 + o; while c <= b; s = muladd(T(A.E[j, c, r+1, k]), d[h+c], s); c += G; end; c = 1 + o; while c <= b; s = muladd(-T(A.F[j, c, r+1, k]), u[h+c], s); c += G; end; c = 1 + o; while c <= b; s = muladd(T(A.H[c, j, r+1, k]), z[h+c], s); c += G; end; end
        if G > 1; a[l+o*n] = s; sync_threads(); o == 0 && for q in 1:G-1; s += a[l+q*n]; end; end
        if o != 0 || !on; elseif i <= m; V[i, k] = v + s
        else; V[i, k] = A.F1[i-m, k] * x + A.E1[i-m, k] * y + A.H1[i-m, k] * f; end
    end
    return
end
function gemv_(tr, b, M, x, beta, y, n, ::Type{F}) where F; n > 0 && LIB[F].gemv(cuBLAS.handle(), tr, b, b, one(F), M, b, x, 1, F(beta), y, 1, n); nothing; end
"by own kernels (all rows of a step in one block of threads), or by cuBLAS (large blocks, no single rows)"
function solve!(R::Ring{F,N}) where {F,N}
    b, rest = R.b, R.order.rest
    if R.lists === nothing
        n = b * R.nb + R.n1; A = (; b, R.nb, R.n1, R.H, R.E, R.F, R.H1, R.E1, R.F1)
        if !isempty(R.left)
            R.knot === nothing || (view(R.V, :, R.T) .= 0); l = group(n, b); t = teams(l); G = cld(n, l); for (g, k) in zip(R.gone, R.keep); @cuda threads=l*t blocks=(size(g, 2), G) shmem=8l*(1+2t) diff_down!(R.V, R.P, R.Q, R.left, A, g, l, Val(t)); @cuda threads=NL blocks=(cld(n, NL), size(k, 2)) diff_keep!(R.V, R.P, R.Q, k); end; R.knot === nothing ? (@cuda threads=l blocks=G shmem=8l ring_rest!(R.V, A, rest, l)) : close!(R.knot, R.V)
            for g in Iterators.reverse(R.gone); @cuda threads=l*t blocks=(size(g, 2), G) shmem=8l*(3+t) diff_up!(R.V, R.left, A, g, l, Val(t)); end; return R.V
        end
        for k in R.keep; @cuda threads=n blocks=size(k, 2) shmem=16n ring_down!(R.V, A, k); end; @cuda threads=n shmem=8n ring_rest!(R.V, A, rest, n)
        for g in Iterators.reverse(R.gone); @cuda threads=n blocks=size(g, 2) shmem=24n ring_up!(R.V, A, g); end; return R.V
    end
    L = R.lists; for d in L.down; gemv_('T', b, d.E.M, d.E.x, 1, d.E.y, d.E.n, F); gemv_('T', b, d.F.M, d.F.x, 1, d.F.y, d.F.n, F); end; e = L.rest; gemv_('N', b, e.H, e.v, 0, e.y, e.n, F)
    for u in Iterators.reverse(L.up); gemv_('T', b, u.H, u.v, 0, u.y, u.n, F); gemv_('N', b, u.F, u.l, 1, u.y, u.n, F); gemv_('N', b, u.E, u.r, 1, u.y, u.n, F); end; return R.X
end
