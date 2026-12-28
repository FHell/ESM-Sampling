# The difference form of the coarse chain as measured in X46 (jobs 4180809_10, 11, 14, 19), a prototype for barrier/src, not run on its own. Hooks in that private copy of cg.jl:
#   factor!(A::DenseRing): before it overwrites them, KEPT[A] = (copy(A.D), copy(A.E))   (own energies g_t and ties K_t, row sums)
#   solve_levels!, where the single copy of the ring was made: HOLD[] = DiffRing{Float32,Float64}(B.ring, C.ntask); coarse_answer! gets HOLD[] as its ring (field v, solve!(ring, nt))
# KEPT and the copies are makeshift: a proper version builds its three matrices in factor_sums! and needs neither.
"""
The coarse chain in the difference form (theory/33 §33.4): matrices in M, vectors in V. c_p = S c_l + (1 - S) c_r + B (c_l - c_r) - G (S c_l + (1 - S) c_r) + H f_p, B = A_l (1 - S) - A_r S, G = H g_p, S: the neighbour with the stiffer tie.
"""
struct DiffRing{M,V}
    b::Int; T::Int; rounds::Vector{Vector{NTuple{3,Int}}}; keep::Vector{Vector{NTuple{3,Int}}}; last::Int; B::Array{M,3}; G::Array{M,3}; H::Array{M,3}; left::Matrix{Bool}; v::Matrix{V}; tl::Matrix{V}; tr::Matrix{V}
end
const HOLD = Ref{Any}(nothing); const KEPT = IdDict{Any,Any}()
function invert(U)
    b = size(U, 1); s = [1 / sqrt(max(abs(U[i, i]), 1e-300)) for i in 1:b]; Q = [s[i] * s[j] * (U[i, j] + U[j, i]) / 2 for i in 1:b, j in 1:b]; e = 0.0
    while true; X = copy(Q); for i in 1:b; X[i, i] += e; end; _, info = LAPACK.potrf!('U', X); if info == 0; LAPACK.potri!('U', X); return [s[i] * s[j] * X[min(i, j), max(i, j)] for i in 1:b, j in 1:b]; end; e = max(1e-14, 100e); end
end
function DiffRing{M,V}(A, nt) where {M,V}
    b, T = A.b, A.T; D, E = KEPT[A]; X = DiffRing{M,V}(b, T, A.rounds, A.keep, A.rest[1], zeros(M, b, b, T), zeros(M, b, b, T), zeros(M, b, b, T), zeros(Bool, b, T), zeros(V, b, T), zeros(V, b, T), zeros(V, b, T))
    each(f, L) = run_free((i, _) -> f(i, L[i]), min(nt, length(L)), length(L))
    for (gone, keep) in zip(A.rounds, A.keep)
        Ul, Ur = zeros(b, b, length(gone)), zeros(b, b, length(gone)); at = Dict(q[1] => i for (i, q) in enumerate(gone))
        each(gone) do i, (p, l, r)
            g, Kp, Kl = D[:, :, p], E[:, :, p], E[:, :, l]; Hi = invert(g .+ Kp .+ Kl'); Al, Ar, Ag = Hi * Kl', Hi * Kp, Hi * g; for j in 1:b; X.left[j, p] = Kl[j, j] >= Kp[j, j]; end
            for j in 1:b, q in 1:b; X.B[q, j, p] = X.left[j, p] ? -Ar[q, j] : Al[q, j]; end; view(X.G, :, :, p) .= Ag; view(X.H, :, :, p) .= Hi; Ul[:, :, i] .= Kl * Ag; Ur[:, :, i] .= Kp' * Ag; view(E, :, :, l) .= Kl * Ar
        end
        each(keep) do _, (k, before, after); before == 0 || (view(D, :, :, k) .+= view(Ur, :, :, at[before])); after == 0 || (view(D, :, :, k) .+= view(Ul, :, :, at[after])); end
    end
    z = X.last; Z = D[:, :, z]; view(X.H, :, :, z) .= invert([i == j ? Z[i, i] : (Z[i, i] < Z[j, j] ? Z[j, i] : Z[i, j]) for i in 1:b, j in 1:b]); delete!(KEPT, A); return X
end
@inline times!(y, A, p, x, s) = @inbounds for j in eachindex(x); e = s * x[j]; @simd ivdep for i in eachindex(y); y[i] += A[i, j, p] * e; end; end
@inline times_t!(y, A, p, x, s) = @inbounds for j in eachindex(y); e = zero(eltype(y)); @simd for i in eachindex(x); e += A[i, j, p] * x[i]; end; y[j] += s * e; end
function solve!(X::DiffRing{M,V}, nt) where {M,V}
    b = X.b; v, tl, tr, left = X.v, X.tl, X.tr, X.left; each(f, L) = run_free((i, _) -> f(L[i]), min(nt, length(L)), length(L))
    for (gone, keep) in zip(X.rounds, X.keep)
        each(gone) do (p, l, r)
            c = view(v, :, p); a, d = view(tl, :, p), view(tr, :, p); fill!(a, 0); fill!(d, 0); times_t!(a, X.B, p, c, 1); times_t!(d, X.G, p, c, -1)
            @inbounds for i in 1:b; local w1 = a[i]; local e1 = c[i] + d[i]; a[i] = left[i, p] ? w1 + e1 : w1; d[i] = left[i, p] ? -w1 : e1 - w1; end
        end
        each(keep) do (k, before, after); before == 0 || (@inbounds @simd for i in 1:b; v[i, k] += tr[i, before]; end); after == 0 || (@inbounds @simd for i in 1:b; v[i, k] += tl[i, after]; end); end
    end
    zl = X.last; wl = view(tl, :, zl); fill!(wl, 0); times!(wl, X.H, zl, view(v, :, zl), 1); view(v, :, zl) .= wl
    for gone in Iterators.reverse(X.rounds); each(gone) do (p, l, r)
        local w, d; w, d = view(tl, :, p), view(tr, :, p); fill!(w, 0); times!(w, X.H, p, view(v, :, p), 1); @inbounds for i in 1:b; d[i] = v[i, l] - v[i, r]; end; times!(w, X.B, p, d, 1)
        @inbounds for i in 1:b; d[i] = left[i, p] ? v[i, l] : v[i, r]; end; times!(w, X.G, p, d, -1); @inbounds for i in 1:b; v[i, p] = d[i] + w[i]; end
    end; end
    return v
end
