# The Gaussian round (gauss.jl) without the factor of the year: conjugate gradients on the exact matrix, and an accept test that contains the residual
# (theory/22, Prop. 19; experiment E64). Exact at any accuracy of the solve; the accuracy decides the acceptance only.
#
# Given rho: M = A'WA, W = k rho^2, kap = (1 + alpha) / (1 - alpha). Per limit draw s = sqrt(k) rho u(x) + sqrt(kap) n, n normal. Let f be ANY function of (rho, s),
# y = f - x, U = A f + 2 a0 = u(x) + u(y), and R the residual of (1 + 1/kap) M f = 2 (h + v / kap) in the form
#       R = A' e - 2 beta c,   e = sqrt(k) rho (2 sqrt(k) + 2 s / kap - (1 + 1/kap) sqrt(k) rho U);
# accept with min(1, exp((y - x).R / 2) w(y) / w(x)), (y - x).R = sum (u(y) - u(x)) e - 2 beta c.(y - x).
#
# Why it is exact. The factor of the joint density that holds x is that of Prop. 19: x enters the law of s only through v = A'(sqrt(k) rho s) (up to a0). Given (rho, s) the map
# x -> f - x is its own inverse, as long as f is the same from both sides. Solving for y - x from the start 0, as one would to save digits, is NOT allowed: it is
# the start f = 2x. Starting y - x from f0 - 2x is allowed on paper, but there round-off depends on x, and conjugate gradients amplify it up to the size of the error left.
# So `solve!` gets rho, s and fixed data, no x and no u: f is the same number, bit by bit, from both sides, whatever the solver does and wherever it stops.
# No digits are lost all the same, because the noise is kept per limit (s) and not per coordinate (v): every e is a sum of terms of order sqrt(k), while
# M x would be 1e20 at a limit with u = 1e-8. R comes from U in every iteration, not from a recursion. A limit without a variable has rho = 0: no term anywhere.
# The start f0 = 2 `ref`, ref any fixed state (`Gauss` takes the one it is made with). The iterations are counted by an error estimate from rho and s.
#
# Preconditioner P = the exact elimination of each step's own coordinates (factors of local.jl), then for the levels
# separate yearly chains with joint blocks for the stores of a region (theory/18, Prop. 17). P is symmetric positive definite whatever pivots a factor lost.
# But a lost pivot is a soft direction that P takes for stiff: conjugate gradients then do not see its error, and nothing is accepted. So a step in which cancellation has
# eaten digits (one limit at 1e-7 MW is enough) is factored again with twice the digits, and a pivot of a chain is computed again as a sum over the steps. In the worst of these
# steps G = A_x'W A_levels loses the digits too; there the answers Y = -H^-1 G are kept, refined once, and used in place of G: P^-1 = H^-1 + (Y, 1) S^-1 (Y, 1)'.
# tiny = true: no dense answers. In a step that lost digits the few limits that act as equations are capped in the factor and come back as an exact small correction (`Tiny`;
# theory/31 §31.17, Lemma 55).
# zones = r > 0 (theory/18 §18.7, X32): r parts of the grid as a coarse space on top of the blocks (`Coarse`): thousands of small stores at one price are coupled weakly in pairs and strongly together.
# On the levels S = D'FD + Lambda, Z one vector per zone and step, Q = Z (Z'SZ)^-1 Z': z = y + Q (b - S y) after the blocks' answer y (deflation; y + Q b would leave the large eigenvalues where they are),
# and the solve starts from f0 + (the steps' exact answer and Q) of its residual, so that Z'b = 0 all along and P is symmetric on what is left. Work: 2r answers per step and round, 4 r stores numbers per step and iteration.
# split = true (theory/18 §18.8, X38): one vector per pair (block with at least `few` stores, zone) and step, one per zone for all stores of smaller blocks. Exchanges between two stores of different blocks
# at one price are slow for the blocks and invisible to a vector that holds both. Then F Z is not kept: S y takes one more solve per step and iteration, and from `wide` vectors on the chain of E is a `DenseRing`.
# levels = true (theory/NEXT_EXPERIMENTS.md, X46): the conjugate gradients run on the levels alone, with two solves per step and iteration in place of three and no product with M (`solve_levels!`); where that does not finish, `solve!`.
# region >= the number of store nodes: one block, P = M: the exact factor of the year in another order (refinement only).

"A by rows (Plan) and by columns, for products on several threads; `Year` in core.jl does the same for a LocalPlan. Sums over fixed pieces: they do not depend on the threads."
struct Matrix2
    pl::Plan; cp::Vector{Int}; ci::Vector{Int}; cv::Vector{Float64}
end
function Matrix2(pl::Plan)
    Ap, Ai, Av = pl.Ap, pl.Ai, pl.Av
    m = length(pl.a0); I = zeros(Int, length(pl.Ai)); for a in 1:m; I[Ap[a]:Ap[a+1]-1] .= a; end
    B = sparse(I, pl.Ai, pl.Av, m, length(pl.bc)); return Matrix2(pl, B.colptr, B.rowval, B.nzval)
end
product(pl::Plan) = pl.year === nothing ? Matrix2(pl) : pl.year
absolute(B::Matrix2) = Matrix2(B.pl, B.cp, B.ci, abs.(B.cv))
const PIECES = 64
piece(n, i) = (n*(i-1))÷PIECES+1:(n*i)÷PIECES
pieces(f, nt) = run_chunks((i, _) -> f(i), nt, PIECES)
function psum(f, nt, n)
    s = zeros(PIECES); pieces(nt) do i; v = 0.0; @inbounds @simd for j in piece(n, i); v += f(j); end; s[i] = v; end
    return sum(s)
end
rows!(y, B::Matrix2, x, nt) = pieces(nt) do i
    Ap, Ai, Av = B.pl.Ap, B.pl.Ai, B.pl.Av; @inbounds for a in piece(length(y), i); s = 0.0; for q in Ap[a]:Ap[a+1]-1; s += Av[q] * x[Ai[q]]; end; y[a] = s; end
end
columns!(z, B::Matrix2, y, nt) = pieces(nt) do i
    @inbounds for j in piece(length(z), i); s = 0.0; for q in B.cp[j]:B.cp[j+1]-1; s += B.cv[q] * y[B.ci[q]]; end; z[j] = s; end
end

"""
The factor by rows as `factor_rows!`, but a pivot below 1e-9 of its diagonal, in which cancellation has eaten the digits, is computed anew: repair!(v, j) gets the direction
v = L^-T e_j sqrt(pivot) (v[j] = 1, on first[j]:j) and returns v'M v; column(j, i) then v'M e_i, for the rest of the column. A direction with v'M v = 0 is dropped as before.
"""
function factor_repaired!(S::Symbolic, Mx, Lx, dropped, which, x, v, repair!, column)
    bad = 0; again = 0
    @inbounds for k in which
        dg = d0 = Mx[S.Lp[k]]
        for q in S.Rp[k]:S.Rp[k+1]-1; x[S.Rj[q]] = Mx[S.Rpos[q]]; end
        for q in S.Rp[k]:S.Rp[k+1]-1
            j = S.Rj[q]; e = S.Rpos[q]; l = dropped[j] ? Lx[e] : x[j] / Lx[S.Lp[j]]; x[j] = 0.0      # dropped: this column was filled below
            @simd ivdep for p in S.Lp[j]+1:e-1; x[S.Li[p]] -= Lx[p] * l; end
            dg -= l * l; Lx[e] = l
        end
        dropped[k] = !(dg > 1e-9 * d0)
        if dropped[k]
            Lx[S.Lp[k]] = 1.0; column!(v, 0, S, Lx, k); dg = repair!(v, k); again += 1; ok = isfinite(dg) && dg > 0; ok || (bad += 1; dg = d0)
            for p in S.Lp[k]+1:S.Lp[k+1]-1; Lx[p] = ok ? column(k, S.Li[p]) / sqrt(dg) : 0.0; end
        end
        Lx[S.Lp[k]] = sqrt(dg)
    end
    return bad, again
end
"A number of twice the digits: hi + lo."
struct Twice; hi::Float64; lo::Float64; end
Twice(a::Float64) = Twice(a, 0.0)
@inline tidy(a, b) = (s = a + b; Twice(s, b - (s - a)))      # |a| >= |b|
@inline function Base.:+(x::Twice, y::Twice)
    s = x.hi + y.hi; z = s - x.hi; e = (x.hi - (s - z)) + (y.hi - z); t = x.lo + y.lo; z = t - x.lo; f = (x.lo - (t - z)) + (y.lo - z); w = tidy(s, e + t); return tidy(w.hi, w.lo + f)
end
Base.:-(x::Twice) = Twice(-x.hi, -x.lo); Base.:-(x::Twice, y::Twice) = x + (-y)
@inline Base.:*(x::Twice, y::Twice) = (p = x.hi * y.hi; tidy(p, fma(x.hi, y.hi, -p) + (x.hi * y.lo + x.lo * y.hi)))
@inline Base.:/(x::Twice, y::Twice) = (a = x.hi / y.hi; r = x - y * Twice(a); b = r.hi / y.hi; r = r - y * Twice(b); tidy(a, b) + Twice(r.hi / y.hi))
Base.sqrt(x::Twice) = (a = sqrt(x.hi); r = x - Twice(a) * Twice(a); tidy(a, r.hi / 2a))

"M and its factor of one plan with twice the digits, by rows; Lx: the factor rounded. Returns the pivots lost even so (dropped)."
function factor_twice!(pl::Plan, r, q, Lx, dropped, M::Vector{Twice}, L::Vector{Twice}, x::Vector{Twice})
    Ap, Ai, Av = pl.Ap, pl.Ai, pl.Av
    S = pl.S; fill!(M, Twice(0.0)); fill!(x, Twice(0.0)); bad = 0
    @inbounds for a in eachindex(r)
        z = pl.asm_ptr[a]; h = Twice(r[a]^2 / q[a])
        for i in Ap[a]:Ap[a+1]-1; hv = h * Twice(Av[i]); for p in i:Ap[a+1]-1; M[pl.asm[z]] += hv * Twice(Av[p]); z += 1; end; end
    end
    @inbounds for k in eachindex(pl.bc)
        dg = M[S.Lp[k]]; d0 = dg.hi
        for i in S.Rp[k]:S.Rp[k+1]-1; x[S.Rj[i]] = M[S.Rpos[i]]; end
        for i in S.Rp[k]:S.Rp[k+1]-1
            j = S.Rj[i]; e = S.Rpos[i]; l = dropped[j] ? Twice(0.0) : x[j] / L[S.Lp[j]]; x[j] = Twice(0.0)
            for p in S.Lp[j]+1:e-1; x[S.Li[p]] -= L[p] * l; end
            dg -= l * l; L[e] = l
        end
        dropped[k] = !(dg.hi > 1e-26 * d0); dropped[k] && (bad += 1; dg = Twice(d0)); L[S.Lp[k]] = sqrt(dg)
    end
    @inbounds for i in eachindex(Lx); Lx[i] = L[i].hi; end
    return bad
end

"average linkage by hops, cut at n / m clusters (as theory/scripts/check_reach.py)"
function clusters(D, m)
    cl = [[i] for i in axes(D, 1)]; k = max(1, round(Int, size(D, 1) / m))
    while length(cl) > k
        _, i, j = minimum((mean(D[a, b] for a in cl[i], b in cl[j]), i, j) for i in eachindex(cl) for j in i+1:length(cl)); append!(cl[i], cl[j]); deleteat!(cl, j)
    end
    return sort.(cl)
end

"""
Factor of a cyclic chain of T steps with full b x b blocks for large b: every other block of the ring is eliminated, side by side, until at most 4 are left, which are one dense matrix (cyclic reduction; about 6 b^3 T
operations, by LAPACK on one thread per block). Scaled to unit diagonal. rounds: per round (p, l, r): block p goes, its neighbours in what is left of the ring are l and r.
sums: for a chain whose diagonal blocks are g_t + K_t + K_(t-1)', K_t = -(block (t, t+1)) >= 0 and g_t small (levels: K_t the energy of a step, g_t the stores' own level limits; in the coarse chain g_t is a full matrix and K_t not symmetric). Added up, g_t is lost beside
a stiff step (5e13 against 1e-6), and with it what a level costs that stays for many days. So the block row sums g and the couplings K are carried, and nothing is ever subtracted: a block that goes has the matrix
H = g_p + K_p + K_l', made anew, and g_l += K_l H^-1 g_p, g_r += K_p' H^-1 g_p, K_l <- K_l H^-1 K_p, until one block is left, whose matrix is its g (theory/31 par. 31.22; after Grassmann, Taksar and Heyman). Not scaled.
"""
struct Ring{F<:AbstractFloat}
    b::Int; T::Int; rounds::Vector{Vector{NTuple{3,Int}}}; keep::Vector{Vector{NTuple{3,Int}}}      # keep: per round (k, the block gone before it, the one gone after it), 0: none
    rest::Vector{Int}
    D::Array{F,3}; E::Array{F,3}                          # D: diagonal blocks, then their factors U; E[:, :, p]: from p to the next block of the ring as it stands, for a block that is gone U'^-1 times it
    F::Array{F,3}                                         # for a block that is gone: U'^-1 (block to the one before)
    R::Matrix{F}; scale::Matrix{F}; v::Matrix{F}; low::Vector{Float64}      # R: factor of the rest; low: smallest pivot of every block
    sums::Bool; W::Array{F,3}                             # W: U'^-1 g_p of the blocks that go in a round (sums only); of all blocks if it has room for T, for `differences`
end
const DenseRing = Ring{Float64}
function DenseRing(b, T; sums=false, all=false)
    T >= 5 || error("a dense ring needs at least 5 steps"); ring = collect(1:T); rounds, keep = Vector{NTuple{3,Int}}[], Vector{NTuple{3,Int}}[]
    while length(ring) > (sums ? 1 : 4)
        n = length(ring); push!(rounds, [(ring[i], ring[i-1], ring[mod1(i + 1, n)]) for i in 2:2:n])
        push!(keep, [(ring[i], i == 1 ? (iseven(n) ? ring[n] : 0) : ring[i-1], i == n ? 0 : ring[i+1]) for i in 1:2:n]); ring = ring[1:2:n]
    end
    m = sums ? 0 : length(ring) * b; z() = zeros(b, b, T); return DenseRing(b, T, rounds, keep, ring, z(), z(), z(), zeros(m, m), zeros(b, T), zeros(b, T), zeros(T), sums, zeros(b, b, sums ? (all ? T : T ÷ 2) : 0))
end
"""
D: diagonal blocks, E[:, :, t]: block (t, t+1), both set by the caller; both triangles of D. nt: tasks. Returns the number of blocks whose pivots fell below 1e-10 of the unit diagonal: digits are lost there, and a
sums: D: the g_t, E: the K_t instead. A block that would not factor gets 1e-8 (sums: 1e-14) on its diagonal, or 100 times as much as often as it takes (P stays positive definite, the test of the round is exact whatever P is; many iterations would show it).
"""
function factor!(A::DenseRing, nt)
    A.sums && return factor_sums!(A, nt); b, T = A.b, A.T; each(f, L) = run_chunks((i, _) -> f(L[i]), min(nt, length(L)), length(L)); bad = zeros(Bool, T)
    each(1:T) do t; for i in 1:b; A.scale[i, t] = 1 / sqrt(A.D[i, i, t]); end; end
    each(1:T) do t; u = t == T ? 1 : t + 1; @inbounds for j in 1:b, i in 1:b; A.D[i, j, t] *= A.scale[i, t] * A.scale[j, t]; A.E[i, j, t] *= A.scale[i, t] * A.scale[j, u]; end; end
    function chol!(U, t)
        d = copy(U); _, info = LAPACK.potrf!('U', U); more = 1e-8
        while info != 0; more < 1e9 || error("a block of the ring is not positive definite"); U .= d; for i in axes(U, 1); U[i, i] += more; end; _, info = LAPACK.potrf!('U', U); bad[t] = true; more *= 100; end
        A.low[t] = minimum(i -> U[i, i]^2, axes(U, 1)); A.low[t] < 1e-10 && (bad[t] = true)
    end
    for (gone, keep) in zip(A.rounds, A.keep)
        each(gone) do (p, l, r)
            U, X, Y = view(A.D, :, :, p), view(A.F, :, :, p), view(A.E, :, :, p); chol!(U, p); X .= view(A.E, :, :, l)'; BLAS.trsm!('L', 'U', 'T', 'N', 1.0, U, X); BLAS.trsm!('L', 'U', 'T', 'N', 1.0, U, Y); mul!(view(A.E, :, :, l), X', Y, -1.0, 0.0)
        end
        each(keep) do (k, before, after); D = view(A.D, :, :, k); before == 0 || (Y = view(A.E, :, :, before); mul!(D, Y', Y, -1.0, 1.0)); after == 0 || (X = view(A.F, :, :, after); mul!(D, X', X, -1.0, 1.0)); end
    end
    R = A.R; fill!(R, 0.0); n = length(A.rest); at(i) = (i-1)*b+1:i*b
    for i in 1:n; j = mod1(i + 1, n); R[at(i), at(i)] .= view(A.D, :, :, A.rest[i]); i < j ? (R[at(i), at(j)] .+= view(A.E, :, :, A.rest[i])) : (R[at(j), at(i)] .+= view(A.E, :, :, A.rest[i])'); end
    chol!(R, A.rest[1]); return count(bad)
end
function factor_sums!(A::DenseRing, nt)
    b, T = A.b, A.T; each(f, L) = run_chunks((i, _) -> f(i, L[i]), min(nt, length(L)), length(L)); bad = zeros(Bool, T); slot(i, p) = size(A.W, 3) == T ? p : i
    function chol!(U, t)                                   # both triangles of U; then upper with U'U = U, from the matrix scaled to unit diagonal
        s = [sqrt(max(abs(U[i, i]), 1e-300)) for i in 1:b]; @inbounds for j in 1:b, i in 1:j; U[i, j] /= s[i] * s[j]; end; d = copy(U); _, info = LAPACK.potrf!('U', U); more = 1e-14
        while info != 0; more < 1e9 || error("a block of the ring is not positive definite"); U .= d; for i in 1:b; U[i, i] += more; end; _, info = LAPACK.potrf!('U', U); bad[t] = true; more *= 100; end
        A.low[t] = minimum(i -> U[i, i]^2, 1:b); @inbounds for j in 1:b, i in 1:j; U[i, j] *= s[j]; end
    end
    fill!(A.scale, 1.0)
    for (gone, keep) in zip(A.rounds, A.keep)
        each(gone) do i, (p, l, r)
            U, X, Y, W, Kl = view(A.D, :, :, p), view(A.F, :, :, p), view(A.E, :, :, p), view(A.W, :, :, slot(i, p)), view(A.E, :, :, l); W .= U; X .= Kl'      # W: g_p
            @inbounds for j in 1:b, q in 1:j; U[q, j] = (W[q, j] + W[j, q] + Y[q, j] + Y[j, q] + X[q, j] + X[j, q]) / 2; end; chol!(U, p)
            for Q in (X, Y, W); BLAS.trsm!('L', 'U', 'T', 'N', 1.0, U, Q); end; mul!(Kl, X', Y)
        end
        at = Dict(q[1] => i for (i, q) in enumerate(gone)); each(keep) do _, (k, before, after); g = view(A.D, :, :, k)
            before == 0 || mul!(g, view(A.E, :, :, before)', view(A.W, :, :, slot(at[before], before)), 1.0, 1.0); after == 0 || mul!(g, view(A.F, :, :, after)', view(A.W, :, :, slot(at[after], after)), 1.0, 1.0); end
    end
    z = A.rest[1]; Z = view(A.D, :, :, z); dz = diag(Z); for j in 1:b, i in 1:j-1; Z[i, j] = dz[i] < dz[j] ? Z[j, i] : Z[i, j]; end      # symmetric but for round-off, which is smaller in the column of the softer store. Names of their own: those of the closures would be shared by all tasks
    chol!(Z, z); return count(bad)
end
"""
A factored chain with row sums in the difference form (theory/33 par. 33.4): matrices in single precision, half the traffic of a solve, vectors in double. With everything in single a level c that all share is wrong by 6e-8 c from one step to the next, and at a
stiff tie that costs far more than the level itself: rounds at hourly steps then took several times the iterations (E80). Here a block that goes takes the level of the neighbour it is tied to more stiffly, store by store (S: `left`), and only small changes on top come from the matrices:
c_p = S c_l + (1 - S) c_r + B (c_l - c_r) - G (S c_l + (1 - S) c_r) + H f_p, with H = (g_p + K_p + K_l')^-1, G = H g_p, B = H K_l' (1 - S) - H K_p S. Solved without triangular solves.
"""
struct DiffRing
    b::Int; T::Int; rounds::Vector{Vector{NTuple{3,Int}}}; keep::Vector{Vector{NTuple{3,Int}}}; last::Int
    B::Array{Float32,3}; G::Array{Float32,3}; H::Array{Float32,3}; left::Matrix{Bool}; v::Matrix{Float64}; tl::Matrix{Float64}; tr::Matrix{Float64}      # tl, tr: what a block that goes hands to its neighbours
end
"the difference form of A, whose W has room for all steps, from its factors; in the memory of `old` if that has the size"
function differences(old::Union{Nothing,DiffRing}, A::DenseRing, nt)
    b, T = A.b, A.T; A.sums && size(A.W, 3) == T || error("differences: a ring with row sums that keeps all of W"); z() = zeros(Float32, b, b, T); y() = zeros(b, T)
    X = old !== nothing && (old.b, old.T) == (b, T) ? old : DiffRing(b, T, A.rounds, A.keep, A.rest[1], z(), z(), z(), zeros(Bool, b, T), y(), y(), y())
    function inverse!(p, Q)                                # H from the factor U of its inverse
        U = view(A.D, :, :, p); @inbounds for j in 1:b, i in 1:j; Q[i, j] = U[i, j]; end; LAPACK.potri!('U', Q); @inbounds for j in 1:b, i in 1:j; X.H[i, j, p] = X.H[j, i, p] = Q[i, j]; end
    end
    tie(U, Q, j) = (e = 0.0; @inbounds @simd for i in 1:j; e += U[i, j] * Q[i, j]; end; e)      # diagonal of U'Q, Q = U'^-1 K: of K itself
    for gone in A.rounds; n = min(nt, length(gone)); work = [zeros(b, b) for _ in 1:n]; run_free((i, w) -> begin
            p = gone[i][1]; U = view(A.D, :, :, p); Q = work[w]; inverse!(p, Q); Kl, Kp = view(A.F, :, :, p), view(A.E, :, :, p); for j in 1:b; X.left[j, p] = tie(U, Kl, j) >= tie(U, Kp, j); end
            Q .= view(A.W, :, :, p); BLAS.trsm!('L', 'U', 'N', 'N', 1.0, U, Q); @inbounds @simd for q in 1:b^2; X.G[q+b^2*(p-1)] = Q[q]; end
            @inbounds for j in 1:b; if X.left[j, p]; for i in 1:b; Q[i, j] = -Kp[i, j]; end; else; for i in 1:b; Q[i, j] = Kl[i, j]; end; end; end; BLAS.trsm!('L', 'U', 'N', 'N', 1.0, U, Q); @inbounds @simd for q in 1:b^2; X.B[q+b^2*(p-1)] = Q[q]; end
        end, n, length(gone)); end
    inverse!(X.last, zeros(b, b)); return X
end
@inline times!(y, A, p, x, s) = @inbounds for j in eachindex(x); e = s * x[j]; @simd ivdep for i in eachindex(y); y[i] += A[i, j, p] * e; end; end
@inline times_t!(y, A, p, x, s) = @inbounds for j in eachindex(y); e = 0.0; @simd for i in eachindex(x); e += A[i, j, p] * x[i]; end; y[j] += s * e; end
keeps_all(A) = A !== nothing && A.sums && size(A.W, 3) == A.T
function solve!(X::DiffRing, nt)
    (; b, v, tl, tr, left) = X; each(f, L) = run_free((i, _) -> f(L[i]), min(nt, length(L)), length(L))
    for (gone, keep) in zip(X.rounds, X.keep)
        each(gone) do (p, _, _)
            c, l, r = view(v, :, p), view(tl, :, p), view(tr, :, p); fill!(l, 0.0); fill!(r, 0.0); times_t!(l, X.B, p, c, 1.0); times_t!(r, X.G, p, c, -1.0)
            @inbounds for i in 1:b; w, e = l[i], c[i] + r[i]; l[i] = left[i, p] ? w + e : w; r[i] = left[i, p] ? -w : e - w; end
        end
        each(keep) do (k, before, after); before == 0 || (@inbounds @simd for i in 1:b; v[i, k] += tr[i, before]; end); after == 0 || (@inbounds @simd for i in 1:b; v[i, k] += tl[i, after]; end); end
    end
    y = zeros(b); times!(y, X.H, X.last, view(v, :, X.last), 1.0); v[:, X.last] .= y
    for gone in Iterators.reverse(X.rounds); each(gone) do (p, l, r)
        w, d = view(tl, :, p), view(tr, :, p); fill!(w, 0.0); times!(w, X.H, p, view(v, :, p), 1.0); @inbounds for i in 1:b; d[i] = v[i, l] - v[i, r]; end; times!(w, X.B, p, d, 1.0)
        @inbounds for i in 1:b; d[i] = left[i, p] ? v[i, l] : v[i, r]; end; times!(w, X.G, p, d, -1.0); @inbounds for i in 1:b; v[i, p] = d[i] + w[i]; end
    end; end
    return v
end
"A.v (store, step) <- the solution, for all rings As side by side (the blocks that go in one round do not depend on b)"
function solve!(As::Vector{Ring{F}}, nt) where F
    isempty(As) && return; all(A -> A.T == As[1].T && A.sums == As[1].sums, As) || error("rings of different length or kind"); sums = As[1].sums; one_ = one(F); e = sums ? one_ : -one_; c(A, t) = view(A.v, :, t)
    each(f, L) = (n = length(L) * length(As); run_free((i, _) -> ((q, k) = fldmod1(i, length(L)); f(As[q], L[k])), min(nt, n), n)); steps = 1:As[1].T
    each(steps) do A, t; @inbounds for i in 1:A.b; A.v[i, t] *= A.scale[i, t]; end; end
    for (gone, keep) in zip(As[1].rounds, As[1].keep)
        each(gone) do A, (p, _, _); BLAS.trsv!('U', 'T', 'N', view(A.D, :, :, p), c(A, p)); end
        each(keep) do A, (k, before, after); before == 0 || BLAS.gemv!('T', e, view(A.E, :, :, before), c(A, before), one_, c(A, k)); after == 0 || BLAS.gemv!('T', e, view(A.F, :, :, after), c(A, after), one_, c(A, k)); end
    end
    each(1:1) do A, _; sums && (U = view(A.D, :, :, A.rest[1]); x = c(A, A.rest[1]); BLAS.trsv!('U', 'T', 'N', U, x); BLAS.trsv!('U', 'N', 'N', U, x); return); b = A.b; x = reduce(vcat, [A.v[:, t] for t in A.rest]); BLAS.trsv!('U', 'T', 'N', A.R, x); BLAS.trsv!('U', 'N', 'N', A.R, x); for (i, t) in enumerate(A.rest); c(A, t) .= view(x, (i-1)*b+1:i*b); end; end
    for gone in Iterators.reverse(As[1].rounds); each(gone) do A, (p, l, r); BLAS.gemv!('N', e, view(A.F, :, :, p), c(A, l), one_, c(A, p)); BLAS.gemv!('N', e, view(A.E, :, :, p), c(A, r), one_, c(A, p)); BLAS.trsv!('U', 'N', 'N', view(A.D, :, :, p), c(A, p)); end; end
    each(steps) do A, t; @inbounds for i in 1:A.b; A.v[i, t] *= A.scale[i, t]; end; end
end
solve!(A::Ring, nt) = (solve!([A], nt); A.v)

"The levels of the stores of one region: stores o+1 ... o+b of the order of `Cheap`, a cyclic chain with full blocks."
struct RegionChain
    o::Int; tree::TimeTree; H::Array{Float64,3}           # (store, store, step): energy of a unit of e(t) - e(t+1) when the step answers; with a ring its E, which `ring_factor!` makes of it in place
    own::Matrix{Float64}                                  # (store, step): the diagonal of H, kept
    Lx::Vector{Float64}; dropped::Vector{Bool}; row::Vector{Float64}; v::Vector{Float64}; b::Matrix{Float64}      # b (store, step): work
    ring::Union{Nothing,DenseRing}                        # large blocks: this factor; the tree then has the right b and T and nothing else
end
"""
The coarse space of `zones` in the solver. Z: per store and step 1 / (F_ii(t) + F_ii(t-1) + Lambda_i(t)), F_ii with the walls, largest entry of a zone and step 1; new in every round, from rho alone.
Fixed weights would push stores that stand at a limit. E = Z'SZ is a cyclic chain with r x r blocks, scaled to unit diagonal.
"""
struct Coarse
    r::Int; zone::Vector{Int}; tree::TimeTree             # zone: per store (order of `Cheap`)
    Z::Matrix{Float64}; lam::Matrix{Float64}              # (store, step): weights; energy of the own level limits
    G0::Array{Float64,3}; G1::Array{Float64,3}            # (store, zone, step): F_t Z_t, F_t Z_(t+1)
    E::Array{Float64,3}                                   # (zone, 3 zones, step): Z_t'F_t Z_t, Z_(t+1)'F_t Z_(t+1), Z_t'F_t Z_(t+1)
    Lx::Vector{Float64}; dropped::Vector{Bool}; row::Vector{Float64}; v::Vector{Float64}; scale::Matrix{Float64}      # Lx: first the matrix, then its factor, in place; scale (zone, step)
    b::Matrix{Float64}; y::Matrix{Float64}; c::Matrix{Float64}      # work: right-hand side and answer (store, step), coefficients (zone, step)
    lost::Vector{Int}; time::Vector{Float64}              # lost: pivots that lost digits, stiff steps (row sums, `even!`), steps with full products (forces); time: seconds of this round, set-up and `correct!`
    ring::Union{Nothing,DenseRing}                        # many vectors: the factor of E, whose blocks are made in its arrays; E, Lx and scale are then empty
    h::Matrix{Float64}; on::Vector{Int}                   # split: (store, step) F_t (y_t - y_(t+1)), work, and the limits of a step that stores and coordinates share; G0 and G1 are then empty
    walls::Base.RefValue{Matrix{Float64}}                 # split: the walls that `setup!` was given
    users::Vector{Tuple{Int,Vector{Tuple{Int,Float64}}}}  # forces: per limit of a step that stores change, these stores and their changes; empty: off
end
Coarse(a::Vararg{Any,18}) = Coarse(a[1:17]..., zeros(2), nothing, zeros(0, 0), Int[], Ref(zeros(0, 0)), Tuple{Int,Vector{Tuple{Int,Float64}}}[])
"""
The labels of the stores in the coarse space from their blocks and zones: one per pair (block with at least `few` stores, zone) that occurs, one per zone for all other stores; the stores `alone` (positions) have one each. The numbers have no gaps.
"""
function split_labels(block, zone, few, alone=Int[])
    size_ = zeros(Int, maximum(block)); for b in block; size_[b] += 1; end; key = [(size_[b] >= few ? b : 0, z) for (b, z) in zip(block, zone)]; for (i, q) in enumerate(alone); key[q] = (length(size_) + 1, i); end
    u = sort(unique(key)); return [searchsortedfirst(u, q) for q in key]
end
"""
The tiny rooms of one step (theory/31, Lemma 55). A limit with several coordinates and a weight far above all others costs the later ones of its coordinates their digits. The factor of such a step has the weights of
these limits capped, W = Wc + D on the rows b of the step's matrix; U = Hc^-1 b', M = D^-1 + b U, J = g_b - U'Gc give the rest exactly, and nothing large is subtracted: energies F = Fc + J'M^-1 J,
H^-1 = E Hc^-1 E' + U M^-1 D^-1 M^-1 U' and H^-1 G = E Hc^-1 Gc + U M^-1 g_b with E = 1 - U M^-1 b. This form of the lemma's formulas is symmetric and positive whatever digits U and M have, and takes one solve.
Which limits: a pivot is lost at a coordinate whose diagonal is made of limits with several coordinates (one with this coordinate alone goes into the pivot in full), or by round-off that such a coordinate before it has
passed on. So for every pivot below AIM of its diagonal the coordinates in its part of the elimination tree with pivots below AIM, then 2 AIM, 4 AIM, ... get a ceiling on these limits, a tenth of the largest weight there, and the
step is factored again, until no pivot is below AIM. One ceiling for the whole step takes far more on a large grid, where weights of all sizes stand side by side (1 730 nodes: some 380 limits per such step, not 9).
The capped matrix is then factored with twice the digits: on a large grid pivots of 1e-9 still pass on errors, up to the size of a pivot near the root of the tree. Reads rho alone.
"""
struct Tiny
    a::Vector{Int}; g::Vector{Vector{Tuple{Int,Float64}}} # the capped limits (of the step), and the stores that change them (numbers beyond the stores: `Cheap.more`)
    r::Vector{Float64}                                    # r of all limits of the step, as the factor has them
    Di::Vector{Float64}; U::Matrix{Float64}               # D^-1; (coordinates, limits)
    L::Matrix{Float64}; X::Matrix{Float64}                # M = L L'; X = L^-1 J (limits, stores, then `Cheap.more`): F = Fc + X'X
    y::Vector{Float64}; s::Vector{Float64}; lost::Int     # work; pivots of M raised to what has digits (`small_factor!`)
end
const AIM = 1e-9
"Regions one after the other with at most NB stores together, or one larger one. rows: the coordinates that the half solves of them reach; most: numbers of `blocks!` for one step."
struct Pack; regions::UnitRange{Int}; stores::UnitRange{Int}; rows::Vector{Int}; most::Int; end
struct Cheap
    lp::LocalPlan; stores::Vector{Int}                    # order: region by region
    g::Vector{Vector{Tuple{Int,Float64}}}                 # per store: the change of the step's limits by one unit of e(t) - e(t+1)
    regions::Vector{RegionChain}
    shared::Vector{Vector{Tuple{Int,Int,Int,Float64}}}    # per region: stores i >= j, a limit that both change, the product of their changes
    rows::Vector{Vector{Int}}                             # per region: the coordinates its half solves reach (from the stores' nodes to the root of the elimination tree)
    packs::Vector{Pack}                                   # regions that are solved together
    c::Matrix{Float64}                                    # (store, step)
    V::Vector{Matrix{Float64}}; Z::Vector{Matrix{Float64}}      # per task: right-hand sides (NB, coordinates); answers (limits, stores), as many columns as were needed so far (`columns_of!`)
    twice::Vector{NTuple{3,Vector{Twice}}}                # per task: M, L and a row of a step (factor_twice!)
    Y::Vector{Matrix{Float64}}                            # per step: the answers (coordinates, stores) if it is one of the worst, else empty
    spare::Vector{Matrix{Float64}}                        # of earlier rounds, for the next ones
    again::Vector{Int}                                    # this round: steps factored again, pivots of chains computed again, steps with Y, blocks from full answers
    time::Vector{Float64}                                 # seconds: factors of the steps, answers, factors of the chains
    coarse::Union{Nothing,Coarse}
    tiny::Vector{Union{Nothing,Tiny}}                     # per step; empty: steps without digits get twice the digits and Y
    soft::Bool; need::Base.RefValue{Float64}              # the threshold of `tiny` by weight (`need`); eps g / sqrt(tau) of this round, 0: AIM alone
    more::Vector{Vector{Tuple{Int,Float64}}}              # further changes of a step's limits that a `Tiny` gives X for (capacity.jl: by capacities); empty for the rounds
end
"""
The share of its diagonal d below which pivot j has too few digits: AIM, or eps g sqrt(d / tau) if that is more. The answer to a unit of level is wrong by eps / pivot; what that costs at a limit of
weight d must stay below tau, 1 % of the energy of the softest store's own level limits (mean over the year), or the solver ends by its own measure at a wrong answer. g: the largest change of a limit per unit of level.
"""
need(K::Cheap, D, j) = @inbounds max(AIM, K.need[] * sqrt(D.Mx[K.lp.step.S.Lp[j]]))
short(K::Cheap, D) = K.need[] == 0 ? lowest_pivot(K.lp.step.S, D) < AIM : any(j -> low_pivot(K.lp.step.S, D, j) < need(K, D, j), eachindex(D.dropped))
function threshold(K::Cheap, C::Chain)
    e(q, t) = (a = limit_at(K.lp, q, t); C.r[a]^2 / C.q[a] + C.r[a+1]^2 / C.q[a+1]); T = K.lp.T; tau = minimum(filter(>(0), [sum(t -> e(q, t), 1:T) / T for q in K.stores])) / 100
    return eps() / 2 * maximum(abs(h) for G in K.g for (_, h) in G) / sqrt(tau)
end
"r of the limits of step t as its factor has them"
weights(K::Cheap, C::Chain, t) = (X = isempty(K.tiny) ? nothing : K.tiny[t]; X === nothing ? view(C.r, (t-1)*K.lp.mx+1:t*K.lp.mx) : view(X.r, 1:K.lp.mx))
"""
r parts of the nodes by hops: centres as far apart as possible, then five times the nearest centre for every node and the node with the smallest weighted sum of hops as the new centre. w: weight per node.
Returns the part of every node.
"""
function parts_by_hops(H, w, r)
    c = [argmin(vec(maximum(H; dims=2)))]; while length(c) < min(r, size(H, 1)); push!(c, argmax(vec(minimum(view(H, c, :); dims=1)))); end
    near() = [argmin(view(H, c, v)) for v in axes(H, 2)]
    for _ in 1:5; lab = near(); c = [(I = findall(==(j), lab); I[argmin(vec(sum(view(H, I, I) .* w[I]'; dims=2)))]) for j in eachindex(c) if j in lab]; end
    lab = near(); return indexin(lab, sort(unique(lab)))
end
"region: about so many store nodes per block (1: one chain per store node, 0: one per store); or the blocks themselves, lists of stores in the order of sys.lines (`choose_blocks`)"
# like: another `Cheap` of the same chain, whose work arrays are used. zones: parts of the grid in the coarse space, 0: none
# dense: blocks of at least so many stores are factored by `DenseRing`
# tiny: see `Tiny`; with `like` as there. soft: its threshold by weight (`need`). more: see the struct
# sums: the blocks' `DenseRing`s carry row sums, see there. zsums: the coarse chain is a `DenseRing` with row sums, however few its labels (split only). forces: its energies as changes of the limits that the labels ask for times the forces that are left on them, (gZ)'W U, in place of U'W U: gZ has a few numbers per label. The round-off is that
# of (gZ)'W (gZ) and the error of the steps' answers; a step where either is above what `allowed` says for some label has the full products
# alone: stores (numbers in sys.lines) with a label of their own in the coarse space (split only), chosen once before the rounds that count (`slow_stores`)
# split, few, wide: labels of the coarse space per block and zone (`split_labels`); the chain of so many labels or more is a `DenseRing`
function Cheap(C::Chain, sys, region; like=nothing, zones=0, dense=typemax(Int), tiny=false, soft=false, split=false, few=16, wide=WIDE, sums=false, zsums=false, forces=false, all=false, alone=Int[], more=Vector{Tuple{Int,Float64}}[])
    split && zones == 0 && error("split: zones > 0"); isempty(alone) || split && allunique(alone) || error("alone: split = true, every store once"); zsums && !split && error("zsums: split = true"); forces && !zsums && error("forces: zsums = true"); lp = C.loc.lp; st = lp.step; m0 = length(st.a0); ns = length(sys.lines); nodes = sort(unique(S.node for S in sys.lines)); parts = [[i] for i in eachindex(nodes)]
    if region isa Int && region > 1 || zones > 0
        o = sortperm(lp.pl.lperm[1:m0]); A = permutedims(SparseMatrixCSC(lp.nx, m0, copy(st.Ap), copy(st.Ai), copy(st.Av))); _, _, hop = step_graph(A[o, :], sys.kind[lp.pl.lperm[o]]); region isa Int && region > 1 && (parts = region >= length(nodes) ? [eachindex(nodes)] : clusters(float(hop[nodes, nodes]), region))
    end
    lists = region isa Vector ? region : region == 0 ? [[q] for q in 1:ns] : [[q for i in p for q in 1:ns if sys.lines[q].node == nodes[i]] for p in parts]; stores = reduce(vcat, lists); sort(stores) == 1:ns || error("blocks: every store once"); g = Vector{Vector{Tuple{Int,Float64}}}(undef, ns)
    for G in lp.groups, (i, q) in enumerate(G.stores); g[q] = G.g[i]; end
    full(b) = b >= dense && lp.T >= 5; small = TimeTree(1, lp.T); hollow(b) = TimeTree(b, lp.T, small.S, Int[], Int[], Int[], Int[], zeros(Int, 0, 0, 0), zeros(Int, 0, 0, 0)); trees = Dict(b => full(b) ? hollow(b) : TimeTree(b, lp.T) for b in unique(length.(lists))); at = cumsum([0; length.(lists)])
    regions = [(K = trees[length(l)]; nl = full(length(l)) ? 0 : length(K.S.Li); n = length(K.t); A = full(length(l)) ? DenseRing(length(l), lp.T; sums) : nothing; RegionChain(at[i], K, A === nothing ? zeros(length(l), length(l), lp.T) : A.E, zeros(length(l), lp.T), zeros(nl), zeros(Bool, n), zeros(n), zeros(n), zeros(length(l), lp.T), A)) for (i, l) in enumerate(lists)]
    shared = [(D = [Dict(g[stores[Q.o+i]]) for i in 1:Q.tree.b]; [(i, j, a, h * D[j][a]) for i in 1:Q.tree.b for (a, h) in g[stores[Q.o+i]] for j in 1:i if haskey(D[j], a)]) for Q in regions]
    rows = [reached(st, m0, g[stores[Q.o+1:Q.o+Q.tree.b]]) for Q in regions]
    packs = pack_regions(regions, rows); coarse = nothing
    if zones > 0
        lab = parts_by_hops(float(hop[nodes, nodes]), [count(S -> S.node == v, sys.lines) for v in nodes], zones); zone = [lab[searchsortedfirst(nodes, sys.lines[q].node)] for q in stores]
        split ? (zone = split_labels([i for (i, l) in enumerate(lists) for _ in l], zone, few, Int.(indexin(alone, stores)))) : 2maximum(zone) <= ns || error("zones: at least two stores per zone"); k = maximum(zone); wheel = split && (zsums || k >= wide) && lp.T >= 5
        J = wheel ? hollow(k) : haskey(trees, k) && !full(k) ? trees[k] : TimeTree(k, lp.T); nl = wheel ? 0 : length(J.S.Li); l = length(J.t); a(d...) = zeros(d..., lp.T); b(d...) = split ? zeros(0, 0, 0) : a(d...)
        coarse = Coarse(k, zone, J, a(ns), a(ns), b(ns, k), b(ns, k), wheel ? zeros(0, 0, 0) : a(k, 3k), zeros(nl), zeros(Bool, l), zeros(l), zeros(l), wheel ? NOTHING : a(k), a(ns), a(ns), a(k), [0, 0, 0], zeros(2),
                        wheel ? DenseRing(k, lp.T; sums=zsums, all) : nothing, split ? a(ns) : NOTHING, split ? sort!(unique(x for G in Iterators.flatten((g, more)) for (x, _) in G if x <= m0)) : Int[], Ref(NOTHING), forces ? sort!([(a, u) for (a, u) in limit_users(g[stores])]; by=first) : Tuple{Int,Vector{Tuple{Int,Float64}}}[])
    end
    like === nothing || return Cheap(lp, stores, g[stores], regions, shared, rows, packs, like.c, like.V, like.Z, like.twice, like.Y, like.spare, zeros(Int, 4), zeros(3), coarse, like.tiny, like.soft, Ref(0.0), more)
    return Cheap(lp, stores, g[stores], regions, shared, rows, packs, zeros(ns, lp.T), [zeros(NB, lp.nx) for _ in 1:C.ntask], [zeros(lp.mx, 0) for _ in 1:C.ntask], [(l = length(st.S.Li); Tuple(fill(Twice(0.0), k) for k in (l, l, lp.nx))) for _ in 1:C.ntask], [NOTHING for _ in 1:lp.T], Matrix{Float64}[], zeros(Int, 4), zeros(3), coarse, Union{Nothing,Tiny}[nothing for _ in 1:(tiny ? lp.T : 0)], soft, Ref(0.0), more)
end
const NOTHING = zeros(0, 0)
const WIDE = 24                                           # from here on the ring solves faster than the tree, on 4 threads at 2 920 steps (it factors faster from 16 on)
function pack_regions(regions, rows)
    packs = Pack[]; i = 1; b(j) = regions[j].tree.b
    while i <= length(regions)
        j = i; n = b(i); while j < length(regions) && n + b(j + 1) <= NB; j += 1; n += b(j); end
        push!(packs, Pack(i:j, regions[i].o+1:regions[i].o+n, i == j ? rows[i] : sort!(unique(reduce(vcat, rows[i:j]))), sum(length(rows[q]) * b(q) for q in i:j))); i = j + 1
    end
    return packs
end
"the task's answers with room for n columns; memory grows to what is used, not to all stores"
columns_of!(K::Cheap, z, n) = (size(K.Z[z], 2) < n && (K.Z[z] = zeros(K.lp.mx, n)); K.Z[z])

"coordinates of the step that L^-1 A'Wg can be nonzero at, for the stores with changes gs"
function reached(st, m0, gs)
    Ap, Ai, Av = st.Ap, st.Ai, st.Av
    on = zeros(Bool, length(st.bc)); for g in gs, (a, _) in g, z in (a <= m0 ? (Ap[a]:Ap[a+1]-1) : (1:0)); on[Ai[z]] = true; end
    for j in eachindex(on); on[j] && for p in st.S.Lp[j]+1:st.S.Lp[j+1]-1; on[st.S.Li[p]] = true; end; end; return findall(on)
end

"The forward half for NB right-hand sides, V <- V L^-T, that is zero but at the coordinates `rows` (with all that L^-1 reaches from there)"
function half_block!(V, S::Symbolic, Lx, rows)
    @inbounds for j in rows
        o = NB * (j - 1); d = 1 / Lx[S.Lp[j]]; Base.Cartesian.@nexprs 8 q -> (s_q = V[o+q] * d; V[o+q] = s_q)
        for p in S.Lp[j]+1:S.Lp[j+1]-1; l = -Lx[p]; i = NB * (S.Li[p] - 1); Base.Cartesian.@nexprs 8 q -> (V[i+q] = muladd(l, s_q, V[i+q])); end
    end
    return V
end
"NB right-hand sides at once, columns with zeros only left out: V <- V (L L')^-1; half: V <- V L^-T, the forward half"
function solve_block!(V, S::Symbolic, Lx; half=false)
    @inbounds begin
        for j in axes(V, 2)
            o = NB * (j - 1); any_ = false; Base.Cartesian.@nexprs 8 q -> (any_ |= V[o+q] != 0.0); any_ || continue
            d = 1 / Lx[S.Lp[j]]; Base.Cartesian.@nexprs 8 q -> (s_q = V[o+q] * d; V[o+q] = s_q)
            for p in S.Lp[j]+1:S.Lp[j+1]-1; l = -Lx[p]; i = NB * (S.Li[p] - 1); Base.Cartesian.@nexprs 8 q -> (V[i+q] = muladd(l, s_q, V[i+q])); end
        end
        half || for j in size(V, 2):-1:1
            o = NB * (j - 1); Base.Cartesian.@nexprs 8 q -> (s_q = V[o+q])
            for p in S.Lp[j]+1:S.Lp[j+1]-1; l = -Lx[p]; i = NB * (S.Li[p] - 1); Base.Cartesian.@nexprs 8 q -> (s_q = muladd(l, V[i+q], s_q)); end
            d = 1 / Lx[S.Lp[j]]; Base.Cartesian.@nexprs 8 q -> (V[o+q] = s_q * d)
        end
    end
    return V
end

"""
Answers of step t to the stores `who`, times sqrt(W): (limits, stores who), in the memory of Z if that is large enough. A step with Y: these stores' part of Y is made too. V: work, its content is lost.
A step with capped limits: the answers with the capped weights; `add_tiny!` brings what is missing in their squares.
"""
function answers!(Z, V, K::Cheap, C::Chain, t, who=1:length(K.stores))
    st = K.lp.step; S = st.S; Lx = (C.loc::Local).steps[t].Lx; nx, m0 = K.lp.nx, length(st.a0); ou = (t - 1) * K.lp.mx; ns = length(who); size(Z, 2) >= ns || (Z = zeros(K.lp.mx, ns)); Z = view(Z, :, 1:ns); fill!(Z, 0.0); Y = K.Y[t]; worst = !isempty(Y); w = length(V) >= K.lp.mx ? V : zeros(K.lp.mx)
    Ap, Ai, Av = st.Ap, st.Ai, st.Av; r, k = weights(K, C, t), C.q
    @inbounds for q0 in 0:NB:ns-1
        nq = min(NB, ns - q0); fill!(V, 0.0)
        for q in 1:nq, (a, g) in K.g[who[q0+q]]; a <= m0 || continue; h = r[a]^2 / k[ou+a] * g; for z in Ap[a]:Ap[a+1]-1; V[q, Ai[z]] -= h * Av[z]; end; end
        solve_block!(V, S, Lx)
        if worst                                          # once more with the forces that are left: small numbers, no digits lost
            for q in 1:nq, i in 1:nx; Y[i, who[q0+q]] = V[q, i]; end
            for a in 1:m0
                Base.Cartesian.@nexprs 8 q -> (s_q = 0.0)
                for z in Ap[a]:Ap[a+1]-1; l = Av[z]; i = NB * (Ai[z] - 1); Base.Cartesian.@nexprs 8 q -> (s_q += l * V[i+q]); end
                Base.Cartesian.@nexprs 8 q -> (q <= nq && (Z[a, q0+q] = s_q))
            end
            fill!(V, 0.0); for q in 1:nq, (a, g) in K.g[who[q0+q]]; Z[a, q0+q] += g; end
            for a in 1:m0
                e = r[a]^2 / k[ou+a]; Base.Cartesian.@nexprs 8 q -> (h_q = q <= nq ? e * Z[a, q0+q] : 0.0)
                for z in Ap[a]:Ap[a+1]-1; l = Av[z]; i = NB * (Ai[z] - 1); Base.Cartesian.@nexprs 8 q -> (V[i+q] -= h_q * l); end
            end
            for q in 1:nq, a in 1:size(Z, 1); Z[a, q0+q] = 0.0; end
            solve_block!(V, S, Lx); for q in 1:nq, i in 1:nx; V[q, i] = Y[i, who[q0+q]] += V[q, i]; end
        end
        for a in 1:m0
            Base.Cartesian.@nexprs 8 q -> (s_q = 0.0)
            for z in Ap[a]:Ap[a+1]-1; l = Av[z]; i = NB * (Ai[z] - 1); Base.Cartesian.@nexprs 8 q -> (s_q = muladd(l, V[i+q], s_q)); end
            Base.Cartesian.@nexprs 8 q -> (q <= nq && (Z[a, q0+q] = s_q))
        end
        @simd for a in axes(Z, 1); w[a] = r[a] / sqrt(k[ou+a]); end      # V is free here
        for q in 1:nq
            for (a, g) in K.g[who[q0+q]]; Z[a, q0+q] += g; end
            @simd ivdep for a in axes(Z, 1); Z[a, q0+q] *= w[a]; end
        end
    end
    return Z
end

"""
The blocks of step t by the forward half of the solve only: energy of a level change = g'Wg - |L^-1 A'Wg|^2 (g: change of the limits, coordinates held), without the answers
on all limits, which cost ten times as much. Digits are lost where the step answers with nearly all of g'Wg: a block with a Cholesky pivot below LOSS g'Wg comes from the
full answers instead, as a sum of squares (`full_blocks!`); a step with Y as a whole. Z, V: any memory (V: (NB, coordinates)). Marks such blocks (H[1, 1] = NaN).
"""
function half_blocks!(Z, V, K::Cheap, C::Chain, t)
    st = K.lp.step; Lx = (C.loc::Local).steps[t].Lx; m0 = length(st.a0); ou = (t - 1) * K.lp.mx
    Ap, Ai, Av = st.Ap, st.Ai, st.Av; r = weights(K, C, t)
    fill!(V, 0.0); most = maximum(P -> P.most, K.packs); length(Z) >= most || (Z = zeros(most, 1)); B = vec(Z)      # per region (coordinates reached, stores), one after the other
    for P in K.packs
        o1 = first(P.stores) - 1
        @inbounds for q0 in o1:NB:last(P.stores)-1
            nq = min(NB, last(P.stores) - q0)
            for q in 1:nq, (a, g) in K.g[q0+q]; a <= m0 || continue; h = r[a]^2 / C.q[ou+a] * g; for z in Ap[a]:Ap[a+1]-1; V[q, Ai[z]] += h * Av[z]; end; end
            half_block!(V, st.S, Lx, P.rows); at = 0
            for i in P.regions                            # the stores of the pack that are in this batch: column c of region i
                Q = K.regions[i]; rows = K.rows[i]; n = length(rows)
                for c in max(1, q0 + 1 - Q.o):min(Q.tree.b, q0 + nq - Q.o); q = Q.o + c - q0; e = at + (c - 1) * n; for z in 1:n; B[e+z] = V[q, rows[z]]; end; end; at += n * Q.tree.b
            end
            for j in P.rows; o = NB * (j - 1); Base.Cartesian.@nexprs 8 q -> (V[o+q] = 0.0); end
        end
        at = 0
        for i in P.regions
            Q = K.regions[i]; S = K.shared[i]; b = Q.tree.b; n = length(K.rows[i]); H = view(Q.H, :, :, t); Y = reshape(view(B, at+1:at+n*b), n, b); gram!(H, Y); at += n * b; H .*= -1
            if b == 1; gg = 0.0; @inbounds for (_, _, a, g) in S; e = r[a]^2 / C.q[ou+a] * g; H[1, 1] += e; gg += e; end; H[1, 1] > LOSS * gg || (H[1, 1] = NaN)
            else
                gg = zeros(b); @inbounds for (i, j, a, g) in S; e = r[a]^2 / C.q[ou+a] * g; H[i, j] += e; i == j ? (gg[i] += e) : (H[j, i] += e); end
                sound(H, gg) || (H[1, 1] = NaN)           # marked; its answers would overwrite B
            end
        end
    end
    return
end
"the blocks of the regions `which` in step t from full answers; room(n): memory for n of them. A step with Y: the stores' part of Y too"
function full_blocks!(V, K::Cheap, C::Chain, t, which; room=n -> zeros(K.lp.mx, n))
    who = [Q.o + c for Q in view(K.regions, which) for c in 1:Q.tree.b]; Y = answers!(room(length(who)), V, K, C, t, who); at = 0
    for i in which; Q = K.regions[i]; gram!(view(Q.H, :, :, t), view(Y, :, at+1:at+Q.tree.b)); at += Q.tree.b; end
end
"the regions that step t needs full answers for (all if it has a Y, else those marked), in groups of at most NB stores or one region, the largest first"
function full_groups(K::Cheap, t)
    G = Vector{Int}[]; n = NB
    for (i, Q) in enumerate(K.regions); isempty(K.Y[t]) && !isnan(Q.H[1, 1, t]) && continue; b = Q.tree.b; n + b <= NB ? (push!(G[end], i); n += b) : (push!(G, [i]); n = b); end
    return sort!(G; by=g -> -sum(i -> K.regions[i].tree.b, g))
end
"all blocks of step t; returns the number of those from full answers"
function blocks!(Z, V, K::Cheap, C::Chain, t)
    isempty(K.Y[t]) && half_blocks!(Z, V, K, C, t); G = full_groups(K, t); foreach(g -> full_blocks!(V, K, C, t, g), G); add_tiny!(K, t); return sum(length, G; init=0)
end
# 1e-9: about seven digits are left in the smallest pivot, plenty for a preconditioner. With 1e-6 most blocks of a cold system with free capacities came from the full answers (capacity.jl, 256 nodes at
# 100 beta: 20 563 of 23 360, now 3 419), for the same iterations and no lost pivot. The accept test does not depend on it; draws change by round-off.
const LOSS = 1e-9
"no pivot of the Cholesky factorisation of H is below LOSS gg"
function sound(H, gg)
    L = Matrix(H)
    @inbounds for k in eachindex(gg)
        L[k, k] > LOSS * gg[k] || return false; d = 1 / L[k, k]
        for j in k+1:length(gg); l = L[j, k] * d; @simd for i in j:length(gg); L[i, j] -= L[i, k] * l; end; end
    end
    return true
end

"""
L <- the factor of the symmetric M (lower triangle), by columns. Two capped limits with the same coordinates (two branches of a dump: what is left between them holds the stores) have a second pivot D^-1 beside N; where it is
below 1e-14 of its diagonal it gets that much, so what these limits hold stays stiff without being taken from round-off. Returns the number of such pivots.
"""
function small_factor!(L)
    n = size(L, 1); d = [L[i, i] for i in 1:n]; bad = 0
    @inbounds for k in 1:n
        L[k, k] > 1e-14 * d[k] || (bad += 1; L[k, k] = 1e-14 * d[k]); s = sqrt(L[k, k]); L[k, k] = s; for i in k+1:n; L[i, k] /= s; end
        for j in k+1:n; l = L[j, k]; @simd ivdep for i in j:n; L[i, j] -= L[i, k] * l; end; end
    end
    return bad
end
"y <- L^-1 y; both: then also L'^-1 y"
function small_solve!(y, L, both=true)
    n = size(L, 1)
    @inbounds for k in 1:n; v = y[k] /= L[k, k]; for i in k+1:n; y[i] -= L[i, k] * v; end; end
    both && @inbounds for k in n:-1:1; v = y[k]; for i in k+1:n; v -= L[i, k] * y[i]; end; y[k] = v / L[k, k]; end
    return y
end
"b v for the capped limit a of a step"
@inline row_dot(st::Plan, a, v) = (s = 0.0; @inbounds for z in st.Ap[a]:st.Ap[a+1]-1; s += st.Av[z] * v[st.Ai[z]]; end; s)
"v <- v + U y"
add_answers!(v, U, y) = @inbounds for l in eachindex(y); e = y[l]; e == 0 && continue; @simd ivdep for i in eachindex(v); v[i] += U[i, l] * e; end; end
low_pivot(S::Symbolic, D, j) = D.dropped[j] ? 0.0 : D.Lx[S.Lp[j]]^2 / D.Mx[S.Lp[j]]      # of its diagonal
lowest_pivot(S::Symbolic, D) = minimum(j -> low_pivot(S, D, j), eachindex(D.dropped))
"The factor of step t again, with capped weights, and what brings the capped limits back; D: the step, x: a row, twice: memory of `factor_twice!`. `Tiny` says how."
function cap_step!(K::Cheap, C::Chain, D::Chain, t, x, twice)
    lp = K.lp; st = lp.step; nx, m0 = lp.nx, length(st.a0); gs = isempty(K.more) ? K.g : [K.g; K.more]; ns = length(gs); ou = (t - 1) * lp.mx; true_ = D.r; r = C.r[ou+1:ou+lp.mx]; q = D.q; Ap = st.Ap; W(a) = @inbounds true_[a]^2 / q[a]; J = (lp.pl.year::Year).cols
    several(a) = Ap[a+1] - Ap[a] >= 2; part = r[1:m0]; D.r = part      # part: what `assemble!` reads
    S = st.S; low = zeros(nx); mark = zeros(Bool, nx); aim = AIM
    for _ in 1:80
        fill!(mark, false); for j in 1:nx; low[j] = low_pivot(S, D, j); end
        for j in 1:nx; low[j] < need(K, D, j) || continue; for i in S.first[j]:j; low[i] < aim / AIM * need(K, D, i) && (mark[i] = true); end; end
        for j in 1:nx
            mark[j] || continue; here = Iterators.filter(several, view(J.i, J.p[j]:J.p[j+1]-1)); top = maximum(a -> part[a]^2 / q[a], here; init=0.0) / 10
            for a in here; part[a]^2 / q[a] > top && (part[a] = sqrt(top * q[a])); end
        end
        assemble!(D); factor_rows!(S, D.Mx, D.Lx, D.dropped, 1:nx, x); short(K, D) || break; aim *= 2
    end
    D.lost = factor_twice!(st, part, q, D.Lx, D.dropped, twice...); D.r = true_; copyto!(r, part); on = [a for a in 1:m0 if several(a) && W(a) > r[a]^2 / q[a]]; n = length(on); at = Dict(a => l for (l, a) in enumerate(on)); g = [Tuple{Int,Float64}[] for _ in on]
    for s in 1:ns, (a, h) in gs[s]; l = get(at, a, 0); l > 0 && push!(g[l], (s, h)); end
    U = zeros(nx, n); L = zeros(n, n); X = zeros(n, ns); Di = [1 / (W(a) - r[a]^2 / q[a]) for a in on]
    for (l, a) in enumerate(on); u = view(U, :, l); for z in Ap[a]:Ap[a+1]-1; u[st.Ai[z]] += st.Av[z]; end; solve_columns!(u, st.S, D.Lx); end
    for l in 1:n, i in l:n; L[i, l] = (row_dot(st, on[i], view(U, :, l)) + row_dot(st, on[l], view(U, :, i))) / 2 + (i == l ? Di[l] : 0.0); end; lost = small_factor!(L)
    for l in 1:n
        u = view(U, :, l); @inbounds for s in 1:ns, (a, h) in gs[s]; a <= m0 && (X[l, s] -= r[a]^2 / q[a] * h * row_dot(st, a, u)); end; for (s, h) in g[l]; X[l, s] += h; end
    end
    for s in 1:ns; small_solve!(view(X, :, s), L, false); end; return Tiny(on, g, r, Di, U, L, X, zeros(n), zeros(n), lost)
end
"H <- H + X'X for the stores of `who`; the blocks of step t"
function add_tiny!(H, X::Tiny, who)
    @inbounds for (j, q) in enumerate(who), i in 1:j; s = 0.0; for l in axes(X.X, 1); s += X.X[l, who[i]] * X.X[l, q]; end; H[i, j] += s; i == j || (H[j, i] += s); end; return H
end
add_tiny!(K::Cheap, t) = (X = isempty(K.tiny) ? nothing : K.tiny[t]; X === nothing || for Q in K.regions; add_tiny!(view(Q.H, :, :, t), X, Q.o+1:Q.o+Q.tree.b); end)
"capped limits of this round"
capped(K::Cheap) = sum(X -> X === nothing ? 0 : length(X.a), K.tiny; init=0)

"The preconditioner of this round, from rho alone. walls: k rho^2 of the kinks' walls (store of the polytope, step). Returns the pivots lost."
function setup!(K::Cheap, C::Chain, walls)
    L = C.loc::Local; lp = K.lp; T = lp.T; st = lp.step; n1, n3 = zeros(Int, T), zeros(Int, T); nt = min(C.ntask, T); fill!(K.time, 0.0); n2 = [zeros(Int, 2) for _ in K.regions]; one_ = ReentrantLock()
    for t in 1:T; isempty(K.Y[t]) || (push!(K.spare, K.Y[t]); K.Y[t] = NOTHING); end; most = maximum(P -> P.most, K.packs); fill!(K.tiny, nothing); K.need[] = K.soft ? threshold(K, C) : 0.0
    K.time[1] += @elapsed run_free(nt, T) do t, z; D = L.steps[t]; B = L.pool[z]; D.Mx = B.Mx; assemble!(D)
        D.lost = factor_rows!(st.S, D.Mx, D.Lx, D.dropped, 1:lp.nx, B.rows[1])
        isempty(K.tiny) || (short(K, D) && (n1[t] = 1; K.tiny[t] = cap_step!(K, C, D, t, B.rows[1], K.twice[z])); return); small = lowest_pivot(st.S, D)
        small < 1e-9 && (n1[t] = 1; D.lost = factor_twice!(st, D.r, D.q, D.Lx, D.dropped, K.twice[z]...)); small < 1e-12 && (K.Y[t] = lock(() -> isempty(K.spare) ? zeros(lp.nx, length(K.stores)) : pop!(K.spare), one_))
    end
    K.time[2] += @elapsed begin
        fine = findall(isempty, K.Y); run_free(nt, length(fine)) do i, z; half_blocks!(columns_of!(K, z, cld(most, lp.mx)), K.V[z], K, C, fine[i]); end
        work = [(t, g) for t in 1:T for g in full_groups(K, t)]      # a step whose blocks all need full answers costs as much as a hundred others: group by group
        run_free(C.ntask, length(work)) do i, z; full_blocks!(K.V[z], K, C, work[i]...; room=n -> columns_of!(K, z, n)); end; for (t, g) in work; n3[t] += length(g); end
        run_chunks(nt, T) do t, _; add_tiny!(K, t); for R in K.regions, i in 1:R.tree.b; isempty(walls) || (R.H[i, i, t] += walls[K.stores[R.o+i], t]); R.own[i, t] = R.H[i, i, t]; end; end
    end
    K.time[3] += @elapsed begin
        few = findall(R -> R.ring === nothing, K.regions); run_free(min(C.ntask, length(few)), length(few)) do j, _; i = few[j]; n2[i] .= region_factor!(K, C, K.regions[i]); end
        for (i, R) in enumerate(K.regions); R.ring === nothing || (n2[i][2] = ring_factor!(K, C, R)); end      # one after the other, each on all threads
    end
    K.coarse === nothing || (K.coarse.time[2] = 0.0; K.coarse.time[1] = @elapsed setup!(K.coarse, K, C, walls))
    K.again .= (sum(n1), sum(last, n2), count(!isempty, K.Y), sum(n3)); return sum(D.lost for D in L.steps) + sum(first, n2)
end
function ring_factor!(K::Cheap, C::Chain, R::RegionChain)
    A = R.ring; H = R.H; T, b = A.T, A.b
    if A.sums                                              # H is E already: the couplings; D: the levels' own energies
        for t in 1:T; D = view(A.D, :, :, t); fill!(D, 0.0); for i in 1:b; a = limit_at(K.lp, K.stores[R.o+i], t); D[i, i] = C.r[a]^2 / C.q[a] + C.r[a+1]^2 / C.q[a+1]; end; end; return factor!(A, C.ntask)
    end
    run_chunks(min(C.ntask, T), T) do t, _
        s = t == 1 ? T : t - 1; @inbounds for j in 1:b, i in 1:b; A.D[i, j, t] = H[i, j, t] + H[i, j, s]; end
        @inbounds for i in 1:b; a = limit_at(K.lp, K.stores[R.o+i], t); A.D[i, i, t] += C.r[a]^2 / C.q[a] + C.r[a+1]^2 / C.q[a+1]; end
    end
    run_chunks(min(C.ntask, T), T) do t, _; @inbounds for j in 1:b, i in 1:b; A.E[i, j, t] = -H[i, j, t]; end; end      # H is E
    return factor!(A, C.ntask)
end
function region_factor!(K::Cheap, C::Chain, R::RegionChain)
    J = R.tree; T, b, H, M = J.T, J.b, R.H, R.Lx; fill!(M, 0.0)      # factored in place: a row reads its part of M before it writes, and entries of finished columns only where `dropped` says to
    @inbounds for t in 1:T
        s = t == 1 ? T : t - 1
        for i in 1:b
            for p in 1:i; M[J.own[i, p, t]] = H[i, p, t] + H[i, p, s]; end
            a = limit_at(K.lp, K.stores[R.o+i], t); M[J.own[i, i, t]] += C.r[a]^2 / C.q[a] + C.r[a+1]^2 / C.q[a+1]
        end
        for p in 1:b, i in 1:b; M[J.next[i, p, t]] = -H[i, p, t]; end
    end
    lam(i, t) = (a = limit_at(K.lp, K.stores[R.o+i], t); C.r[a]^2 / C.q[a] + C.r[a+1]^2 / C.q[a+1]); D = R.b
    function repair!(v, j)                                # the same energy as a sum over the steps; D: M times the direction
        s = 0.0; f = J.S.first[j]; E = zeros(b, T); for i in f:j; E[J.q[i], J.t[i]] = v[i]; end; fill!(D, 0.0)
        for t in 1:T
            u = t == T ? 1 : t + 1; d = E[:, t] .- E[:, u]; all(==(0.0), d) || (y = H[:, :, t] * d; s += dot(d, y); D[:, t] .+= y; D[:, u] .-= y)
            for i in 1:b; E[i, t] == 0 && continue; h = lam(i, t) * E[i, t]; s += h * E[i, t]; D[i, t] += h; end
        end
        return s
    end
    return factor_repaired!(J.S, M, R.Lx, R.dropped, eachindex(J.t), R.row, R.v, repair!, (_, i) -> D[J.q[i], J.t[i]])
end

"""
H = Y'Y. Up to NB columns by plain sums: every call of BLAS takes a lock that all threads share, and at a million small blocks per round they wait for it. Rows in parts of ROWS, as OpenBLAS cuts them
on processors with AVX-512: the same bits there (on others the last digits may differ).
"""
function gram!(H, Y)
    n, b = size(Y); b <= NB || return mul!(H, Y', Y)
    @inbounds for j in 1:b, i in 1:j
        c = 0.0; l = 0
        while l < n
            k = n - l; k = k >= 2ROWS ? ROWS : k > ROWS ? (k + 1) ÷ 2 : k; s = 0.0; for a in l+1:l+k; s = fma(Y[a, i], Y[a, j], s); end; c += s; l += k
        end
        H[i, j] = H[j, i] = c
    end
    return H
end
const ROWS = 384

"The coarse space of this round, after the blocks (their diagonals are the F_ii). The energies are sums of squares over the limits of a step, so no digits are lost where a step answers with nearly everything."
function setup!(B::Coarse, K::Cheap, C::Chain, walls)
    lp = K.lp; st = lp.step; T, r, J = lp.T, B.r, B.tree; ns = length(K.stores); m0 = length(st.a0); nt = min(C.ntask, T); before(t) = t == 1 ? T : t - 1; wall(q, t) = isempty(walls) ? 0.0 : walls[K.stores[q], t]
    Ap, Ai, Av = st.Ap, st.Ai, st.Av; B.walls[] = walls
    run_chunks(nt, T) do t, _; @inbounds for q in 1:ns; a = limit_at(lp, K.stores[q], t); B.lam[q, t] = C.r[a]^2 / C.q[a] + C.r[a+1]^2 / C.q[a+1]; end; end
    run_chunks(nt, T) do t, _
        for R in K.regions, i in 1:R.tree.b; q = R.o + i; B.Z[q, t] = 1 / (R.own[i, t] + R.own[i, before(t)] + B.lam[q, t]); end
        top = zeros(r); for q in 1:ns; top[B.zone[q]] = max(top[B.zone[q]], B.Z[q, t]); end; for q in 1:ns; B.Z[q, t] /= top[B.zone[q]]; end
    end
    ring = B.ring; apart = ring !== nothing && ring.sums; second(q, t, u) = apart ? B.Z[q, t] - B.Z[q, u] : B.Z[q, u]      # row sums: the second half of the columns are the differences of the weights, formed before any energy
    byf = !isempty(B.users); own = zeros(byf ? r : 0); full = zeros(Bool, byf ? T : 0); owns!() = byf && (e = zeros(T, r); for q in 1:ns, t in 1:T; e[t, B.zone[q]] += B.lam[q, t] * B.Z[q, t]^2; end; for j in 1:r; own[j] = usual(view(e, :, j)); end)
    of_steps(todo) = run_free(min(nt, length(todo)), length(todo)) do i_, z
        t = todo[i_]; u = t == T ? 1 : t + 1; ou = (t - 1) * lp.mx; V = K.V[z]; U = view(columns_of!(K, z, 2r), :, 1:2r); fill!(U, 0.0); Lx = (C.loc::Local).steps[t].Lx; Y = K.Y[t]; cr = weights(K, C, t); X = isempty(K.tiny) ? nothing : K.tiny[t]
        @inbounds for q in 1:ns, (a, g) in K.g[q]; U[a, B.zone[q]] += g * B.Z[q, t]; U[a, r+B.zone[q]] += g * second(q, t, u); end
        few_ = byf; if byf                                 # is the round-off of the forces small enough here
            few_ = small_roundoff(U, B, cr, view(C.q, ou+1:ou+lp.mx), own)
        end
        @inbounds for j0 in 0:NB:2r-1
            nj = min(NB, 2r - j0); fill!(V, 0.0)
            if isempty(Y)
                for a in 1:m0
                    w = cr[a]^2 / C.q[ou+a]; any_ = false; Base.Cartesian.@nexprs 8 j -> (h_j = j <= nj ? w * U[a, j0+j] : 0.0; any_ |= h_j != 0); any_ || continue
                    for y in Ap[a]:Ap[a+1]-1; l = Av[y]; i = NB * (Ai[y] - 1); Base.Cartesian.@nexprs 8 j -> (V[i+j] -= h_j * l); end
                end
                solve_block!(V, st.S, Lx)
            else
                for j in 1:nj, q in 1:ns; B.zone[q] == mod1(j0 + j, r) || continue; w = j0 + j <= r ? B.Z[q, t] : second(q, t, u); for i in axes(V, 2); V[j, i] += Y[i, q] * w; end; end
            end
            for a in 1:m0
                Base.Cartesian.@nexprs 8 j -> (s_j = j <= nj ? U[a, j0+j] : 0.0)
                for y in Ap[a]:Ap[a+1]-1; l = Av[y]; i = NB * (Ai[y] - 1); Base.Cartesian.@nexprs 8 j -> (s_j += l * V[i+j]); end
                Base.Cartesian.@nexprs 8 j -> (j <= nj && (U[a, j0+j] = s_j))
            end
        end
        if few_
            E00, E11, E01 = energies(B, t); by_forces!(E00, E11, E01, U, B, cr, view(C.q, ou+1:ou+lp.mx), t, u, zeros(2r)); few_ = same_energies(U, E00, E11, cr, view(C.q, ou+1:ou+lp.mx), own)
        end
        byf && (full[t] = !few_)
        if !few_
            sw = length(V) >= lp.mx ? V : zeros(lp.mx); rr, qq = cr, C.q; @inbounds @simd for a in 1:lp.mx; sw[a] = rr[a] / sqrt(qq[ou+a]); end      # V is free here
            @inbounds for j in 1:2r; @simd ivdep for a in 1:lp.mx; U[a, j] *= sw[a]; end; end
            U0, U1 = view(U, :, 1:r), view(U, :, r+1:2r); E00, E11, E01 = energies(B, t); mul!(E00, U0', U0); mul!(E11, U1', U1); mul!(E01, U0', U1)
        end
        if !isempty(B.h)
            X === nothing || add_tiny!(E00, E11, E01, NOTHING, NOTHING, X, B, t, u, second); @inbounds for q in 1:ns; j = B.zone[q]; h = wall(q, t); x, y = B.Z[q, t], second(q, t, u); E00[j, j] += h * x^2; E11[j, j] += h * y^2; E01[j, j] += h * x * y; end; return
        end
        G0, G1 = view(B.G0, :, :, t), view(B.G1, :, :, t); fill!(G0, 0.0); fill!(G1, 0.0); X === nothing || add_tiny!(E00, E11, E01, G0, G1, X, B, t, u, second)
        @inbounds for q in 1:ns
            for (a, g) in K.g[q]; h = g * cr[a] / sqrt(C.q[ou+a]); for j in 1:r; G0[q, j] += h * U0[a, j]; G1[q, j] += h * U1[a, j]; end; end
            j = B.zone[q]; h = wall(q, t); x, y = B.Z[q, t], B.Z[q, u]; G0[q, j] += h * x; G1[q, j] += h * y; E00[j, j] += h * x^2; E11[j, j] += h * y^2; E01[j, j] += h * x * y
        end
    end
    owns!(); of_steps(1:T); if apart; stiff = zeros(Bool, T); while true; todo = even!(B, stiff); isempty(todo) && break; owns!(); of_steps(todo); end; B.lost[2] = count(stiff); end; byf && (B.lost[3] = count(full))
    ring === nothing || return ring_factor!(B, nt, C.ntask)
    @inbounds for t in 1:T, j in 1:r; B.scale[j, t] = B.E[j, j, t] + B.E[j, r+j, before(t)]; end
    @inbounds for t in 1:T, q in 1:ns; B.scale[B.zone[q], t] += B.lam[q, t] * B.Z[q, t]^2; end; B.scale .= 1 ./ sqrt.(B.scale); M = B.Lx; fill!(M, 0.0)
    @inbounds for t in 1:T
        u = t == T ? 1 : t + 1
        for i in 1:r; for p in 1:i-1; M[J.own[i, p, t]] = (B.E[i, p, t] + B.E[i, r+p, before(t)]) * B.scale[i, t] * B.scale[p, t]; end; M[J.own[i, i, t]] = 1 + 1e-10; end
        for p in 1:r, i in 1:r; M[J.next[i, p, t]] = -B.E[i, 2r+p, t] * B.scale[i, t] * B.scale[p, u]; end
    end
    B.lost[1] = factor_rows!(J.S, M, M, B.dropped, eachindex(J.t), B.row); return B
end
"what a label's own energies add up to over the year, per step, without the few steps at a limit: the median over the steps that have any, times their share. With implied limits left out (thin.jl) most steps have none, and the plain median is 0"
usual(e) = (n = count(>(0), e); n == 0 ? 0.0 : median!(filter(>(0), e)) * (n / length(e)))
"the error allowed in an energy, in parts of the label's own (`usual`): over all r labels it adds up to half of the own energies at most"
allowed(own) = min(0.01, 1 / 2length(own))
"are the energies by the forces those of the changes themselves, U_j'W U_j, for every label? The difference shows the error of the answers, which the bound of `small_roundoff` does not hold (theory/NEXT_EXPERIMENTS.md, X44)"
function same_energies(U, E00, E11, r, q, own)
    n = length(own); @inbounds for j in 1:2n; e = 0.0; @simd for a in axes(U, 1); e += U[a, j]^2 * (r[a]^2 / q[a]); end; i = j > n ? j - n : j; abs(e - (j > n ? E11[i, i] : E00[i, i])) <= allowed(own) * own[i] || return false; end; return true
end
"is the round-off of (gZ)'W (gZ) `allowed` for every label (a step where it is not needs no try)? U: the changes gZ and gD that the labels ask for, before the step answers"
function small_roundoff(U, B::Coarse, r, q, own)
    n = B.r; @inbounds for j in 1:2n; e = 0.0; for (a, _) in B.users; e += U[a, j]^2 * r[a]^2 / q[a]; end; e * eps() / 2 <= allowed(own) * own[j > n ? j - n : j] || return false; end; return true
end
"the energies of step t by the forces, D = Z_t - Z_(t+1): E00 = U0'W gZ, E01 = U0'W gD, E11 = UD'W gD; U: the changes left after the step's answer, not weighted; limit after limit, row: work"
function by_forces!(E00, E11, E01, U, B::Coarse, r, q, t, u, row)
    n = B.r; Z = B.Z; fill!(E00, 0.0); fill!(E11, 0.0); fill!(E01, 0.0)
    @inbounds for (a, who) in B.users
        for i in 1:2n; row[i] = U[a, i]; end; w = r[a]^2 / q[a]
        for (l, g) in who; j = B.zone[l]; x, y = w * g * Z[l, t], w * g * (Z[l, t] - Z[l, u]); @simd ivdep for i in 1:n; E00[i, j] += x * row[i]; E01[i, j] += y * row[i]; E11[i, j] += y * row[n+i]; end; end
    end
end
"where the energies Z_t'F_t Z_t, Z_(t+1)'F_t Z_(t+1), Z_t'F_t Z_(t+1) of step t are made; with a ring in its own arrays, of which F is free until it factors"
energies(B::Coarse, t) = (A = B.ring; r = B.r; A === nothing ? (E = view(B.E, :, :, t); (view(E, :, 1:r), view(E, :, r+1:2r), view(E, :, 2r+1:3r))) : (view(A.D, :, :, t), view(A.F, :, :, t), view(A.E, :, :, t)))
"""
Row sums in the coarse chain (theory/31 par. 31.22): couplings K_t = Z_t'F_t Z_(t+1), row sums g_t = Z_t'Lambda_t Z_t + Z_t'F_t D_t - Z_t'F_(t-1) D_(t-1), D_t = Z_t - Z_(t+1): small beside a stiff step only if D = 0 there.
So the weights are made equal at both ends of a step in which some label's energy, times the round-off, is above 0.01 of the label's own energy in the mean of the year: over a run of such steps every store takes the smallest of
its weights, the largest of a label then 1 again. stiff: found so far, added to. Returns the steps whose energies have to be made again (none: done). Reads what `setup!` left for these weights, so rho and fixed data only.
"""
function even!(B::Coarse, stiff)
    A = B.ring::DenseRing; ns, T = size(B.Z); r = B.r; own = zeros(r); @inbounds for t in 1:T, q in 1:ns; own[B.zone[q]] += B.lam[q, t] * B.Z[q, t]^2 / T; end; more = false
    heavy(t, j) = (e = A.D[j, j, t]; max(e, e - 2A.E[j, j, t] + A.F[j, j, t]) * eps() / 2 > 0.01 * own[j])
    for t in 1:T; stiff[t] || !any(j -> heavy(t, j), 1:r) || (stiff[t] = more = true); end; more || return Int[]
    next(t) = t == T ? 1 : t + 1; first_ = something(findfirst(!, stiff), T); t = first_; todo = zeros(Bool, T); top = zeros(r)      # from a step that is not stiff once around; all stiff: one run
    for _ in 1:T
        u = next(t); t = u; (stiff[u] && (!stiff[u == 1 ? T : u - 1] || u == next(first_))) || continue; I = [u]; while stiff[I[end]] && length(I) < T; push!(I, next(I[end])); end
        fill!(top, 0.0); w = [minimum(@view B.Z[q, I]) for q in 1:ns]; for q in 1:ns; top[B.zone[q]] = max(top[B.zone[q]], w[q]); end; w ./= view(top, B.zone)
        for l in I; view(B.Z, :, l) == w && continue; B.Z[:, l] .= w; todo[l] = todo[l == 1 ? T : l - 1] = true; end
    end
    return findall(todo)
end
"the factor of E as a ring, from what `setup!` left there"
function ring_factor!(B::Coarse, nt, ntask)
    A = B.ring::DenseRing; T = A.T; ns = size(B.Z, 1)
    if A.sums                                              # there: D: Z'F Z, E: Z'F D, F: D'F D. Now E: K_t = Z'F (Z - D), D: g_t
        run_chunks(nt, T) do t, _; @inbounds for j in 1:A.b, i in 1:A.b; e = A.E[i, j, t]; A.F[i, j, t] -= e; A.E[i, j, t] = A.D[i, j, t] - e; A.D[i, j, t] = e; end; end
        run_chunks(nt, T) do t, _; D = view(A.D, :, :, t); D .+= view(A.F, :, :, t == 1 ? T : t - 1); @inbounds for q in 1:ns; j = B.zone[q]; D[j, j] += B.lam[q, t] * B.Z[q, t]^2; end; end
        B.lost[1] = factor!(A, ntask); return B
    end
    run_chunks(nt, T) do t, _
        D = view(A.D, :, :, t); D .+= view(A.F, :, :, t == 1 ? T : t - 1); @inbounds for q in 1:ns; j = B.zone[q]; D[j, j] += B.lam[q, t] * B.Z[q, t]^2; end; view(A.E, :, :, t) .*= -1
    end
    B.lost[1] = factor!(A, ntask); return B
end
"what the capped limits of step t add to the energies of the zones and to F Z (if kept): X'X for the columns Z_t and Z_(t+1) (second: weights of the latter, or the differences)"
function add_tiny!(E00, E11, E01, G0, G1, X::Tiny, B::Coarse, t, u, second)
    n = size(X.X, 1); ns = size(B.Z, 1); r = B.r; A = zeros(n, 2r)      # X.X may have columns of capacities after those of the stores
    @inbounds for q in 1:ns, l in 1:n; A[l, B.zone[q]] += X.X[l, q] * B.Z[q, t]; A[l, r+B.zone[q]] += X.X[l, q] * second(q, t, u); end
    @inbounds for j in 1:r, l in 1:n; a, b = A[l, j], A[l, r+j]; for i in 1:r; E00[i, j] += A[l, i] * a; E11[i, j] += A[l, r+i] * b; E01[i, j] += A[l, i] * b; end; isempty(G0) || for q in 1:ns; G0[q, j] += X.X[l, q] * a; G1[q, j] += X.X[l, q] * b; end; end
end
"B.c <- the answer of the coarse chain's tree to B.c, which has its scale already"
function by_tree!(B::Coarse)
    J = B.tree; v = B.v; @inbounds for i in eachindex(v); v[i] = B.c[J.q[i], J.t[i]]; end; solve_columns!(v, J.S, B.Lx); @inbounds for i in eachindex(v); B.c[J.q[i], J.t[i]] = v[i] * B.scale[J.q[i], J.t[i]]; end
end
"y <- y + Q (b - S y) on the levels, b and y in B.b and B.y"
function correct!(B::Coarse, nt)
    T, r = size(B.Z, 2), B.r; ns = size(B.Z, 1)
    run_chunks(nt, T) do t, _
        s, u = t == 1 ? T : t - 1, t == T ? 1 : t + 1; c = view(B.c, :, t); fill!(c, 0.0)
        @inbounds for q in 1:ns; c[B.zone[q]] += B.Z[q, t] * (B.b[q, t] - B.lam[q, t] * B.y[q, t]); end
        @inbounds for j in 1:r; e = 0.0; @simd for q in 1:ns; e += B.G1[q, j, s] * (B.y[q, s] - B.y[q, t]) - B.G0[q, j, t] * (B.y[q, t] - B.y[q, u]); end; c[j] = (c[j] + e) * B.scale[j, t]; end
    end
    by_tree!(B)
    run_chunks(nt, T) do t, _; @inbounds @simd for q in 1:ns; B.y[q, t] += B.Z[q, t] * B.c[B.zone[q], t]; end; end; return B
end
"The same with split labels: F_t (y_t - y_(t+1)) by a solve with the step's factor, on the limits that stores share with coordinates only. start: y = 0. cols: changes of the columns K.more per step, which move with y (capacities)"
function correct!(B::Coarse, K::Cheap, C::Chain; start=false, cols=nothing)
    T, r, A = K.lp.T, B.r, B.ring; ns = length(K.stores); nt = min(C.ntask, T); start && fill!(B.h, 0.0); c_ = A === nothing ? B.c : A.v
    start || stiffness!(B.h, B.on, B.y, B.walls[], K, C, cols)
    run_chunks(nt, T) do t, _
        s = t == 1 ? T : t - 1; c = view(c_, :, t); fill!(c, 0.0); @inbounds for q in 1:ns; c[B.zone[q]] += B.Z[q, t] * (B.b[q, t] - B.lam[q, t] * B.y[q, t] - B.h[q, t] + B.h[q, s]); end
        A === nothing && for j in 1:r; c[j] *= B.scale[j, t]; end
    end
    A === nothing ? by_tree!(B) : solve!(A, C.ntask)
    run_chunks(nt, T) do t, _; @inbounds @simd for q in 1:ns; B.y[q, t] += B.Z[q, t] * c_[B.zone[q], t]; end; end; return B
end
"h <- F_t (y_t - y_(t+1)) without the walls: the limits' changes, the step's answer to their forces, what is left of the changes, its forces on the stores. on: the limits of a step that stores and coordinates share. z: the task"
function stiffness!(h, on, y, K::Cheap, C::Chain, t::Int, z::Int, cols)
    lp = K.lp; st = lp.step; ou = (t - 1) * lp.mx; v = t == lp.T ? 1 : t + 1; Ap, Ai, Av = st.Ap, st.Ai, st.Av; r = weights(K, C, t); u = view(columns_of!(K, z, 1), :, 1); fill!(u, 0.0); b = view(K.V[z], 1:lp.nx); Y = K.Y[t]
    @inbounds for q in eachindex(h); d = y[q, t] - y[q, v]; for (a, g) in K.g[q]; u[a] += g * d; end; end; fill!(b, 0.0)
    cols === nothing || (isempty(Y) || error("full answers with columns"); @inbounds for (j, G) in enumerate(K.more); d = cols[j, t]; for (a, g) in G; u[a] += g * d; end; end)
    if isempty(Y); @inbounds for a in on; w = r[a]^2 / C.q[ou+a] * u[a]; for i in Ap[a]:Ap[a+1]-1; b[Ai[i]] -= w * Av[i]; end; end; solve_columns!(b, st.S, (C.loc::Local).steps[t].Lx)
    else; for q in eachindex(h); @views axpy!(y[q, t] - y[q, v], Y[:, q], b); end; end
    @inbounds for a in on; u[a] += row_dot(st, a, b); end; @inbounds for a in eachindex(u); u[a] *= r[a]^2 / C.q[ou+a]; end
    @inbounds for q in eachindex(h); e = 0.0; for (a, g) in K.g[q]; e += g * u[a]; end; h[q] = e; end; X = isempty(K.tiny) ? nothing : K.tiny[t]; X === nothing && return h
    @inbounds for l in eachindex(X.s); X.s[l] = 0.0; end; @inbounds for q in eachindex(h); d = y[q, t] - y[q, v]; @simd for l in eachindex(X.s); X.s[l] += X.X[l, q] * d; end; end      # the capped limits: F = Fc + X'X
    cols === nothing || @inbounds for j in eachindex(K.more), l in eachindex(X.s); X.s[l] += X.X[l, length(h)+j] * cols[j, t]; end
    @inbounds for q in eachindex(h); e = 0.0; @simd for l in eachindex(X.s); e += X.X[l, q] * X.s[l]; end; h[q] += e; end; return h
end
"the same for all steps, with the walls (store of the polytope, step; empty: none)"
function stiffness!(h, on, y, walls::Matrix{Float64}, K::Cheap, C::Chain, cols=nothing)
    T = K.lp.T; run_free(min(C.ntask, T), T) do t, z; stiffness!(view(h, :, t), on, y, K, C, t, z, cols); isempty(walls) || @inbounds for q in axes(h, 1); h[q, t] += walls[K.stores[q], t] * (y[q, t] - y[q, t == T ? 1 : t + 1]); end; end
end

"v <- (L L')^-1 v, by columns"
function solve_columns!(v, S::Symbolic, Lx)
    @inbounds for j in eachindex(v); s = v[j] /= Lx[S.Lp[j]]; s == 0 && continue; @simd ivdep for p in S.Lp[j]+1:S.Lp[j+1]-1; v[S.Li[p]] -= Lx[p] * s; end; end
    @inbounds for j in reverse(eachindex(v)); s = v[j]; @simd for p in S.Lp[j]+1:S.Lp[j+1]-1; s -= Lx[p] * v[S.Li[p]]; end; v[j] = s / Lx[S.Lp[j]]; end
    return v
end
const PART = 256                                          # stores; a multiple of what the kernels of BLAS take at once, so that the parts give the bits of the whole
"z[I] += Y[I, :] d, column after column (`axpy!` to the last bit), four of them at a time: the matrix is far larger than the caches"
function add_columns!(z, o, Y, I, d)
    n = length(d); q = 1
    @inbounds while q + 3 <= n
        a, b, c, e = d[q], d[q+1], d[q+2], d[q+3]; @simd ivdep for i in I; z[o+i] = fma(e, Y[i, q+3], fma(c, Y[i, q+2], fma(b, Y[i, q+1], fma(a, Y[i, q], z[o+i])))); end; q += 4
    end
    @inbounds while q <= n; a = d[q]; @simd ivdep for i in I; z[o+i] = fma(a, Y[i, q], z[o+i]); end; q += 1; end
    return z
end
"First part of `precondition!`: z <- H^-1 R in the steps' own coordinates; K.c <- what that takes from the levels, whose right-hand side is then R[q, t] - c[q, t] + c[q, t-1]"
function steps_first!(z, K::Cheap, C::Chain, R)
    L = C.loc::Local; lp = K.lp; st = lp.step; T, nx, m0 = lp.T, lp.nx, length(st.a0); ns = length(K.stores); c = K.c
    Ap, Ai, Av = st.Ap, st.Ai, st.Av
    worst = findall(!isempty, K.Y); n1 = cld(ns, PART); nw = length(worst)      # a step with Y: products with a large dense matrix, in parts, first
    run_free(C.ntask, nw * n1 + T) do i, _
        if i <= nw * n1; w, k = fldmod1(i, n1); t = worst[w]; o = (t - 1) * nx; J = PART*(k-1)+1:min(PART * k, ns); mul!(view(c, J, t), view(K.Y[t], :, J)', view(R, o+1:o+nx), -1.0, 0.0); return; end
        t = i - nw * n1; o, ou = (t - 1) * nx, (t - 1) * lp.mx; v = view(z, o+1:o+nx); @inbounds for i in 1:nx; v[i] = R[o+i]; end; r = weights(K, C, t); X = isempty(K.tiny) ? nothing : K.tiny[t]
        X === nothing || @inbounds for l in eachindex(X.a); s = 0.0; @simd for i in 1:nx; s += X.U[i, l] * v[i]; end; X.y[l] = s; end      # y: the forces of the capped limits
        X === nothing || (small_solve!(X.y, X.L); for (l, a) in enumerate(X.a), y in Ap[a]:Ap[a+1]-1; v[Ai[y]] -= Av[y] * X.y[l]; end); solve_columns!(v, st.S, L.steps[t].Lx)
        isempty(K.Y[t]) || return
        @inbounds for q in 1:ns
            s = 0.0; for (a, g) in K.g[q]; a <= m0 || continue; e = 0.0; for y in Ap[a]:Ap[a+1]-1; e += Av[y] * v[Ai[y]]; end; s += r[a]^2 / C.q[ou+a] * g * e; end
            c[q, t] = s
        end
        X === nothing && return; for (l, G) in enumerate(X.g), (q, g) in G; c[q, t] += g * X.y[l]; end
        for (l, a) in enumerate(X.a); X.s[l] = X.Di[l] * X.y[l] - row_dot(st, a, v); end; add_answers!(v, X.U, small_solve!(X.s, X.L))
    end
    return
end
"the blocks' answers, put(q, t, y), to the right-hand sides get(q, t) of the levels; q: place in K.stores"
function block_answers!(put, get, K::Cheap, C::Chain)
    T = K.lp.T; nt = min(C.ntask, T); rings = [G for G in K.regions if G.ring !== nothing]
    isempty(rings) || run_chunks(nt, T) do t, _; @inbounds for G in rings; A = G.ring::DenseRing; for i in 1:A.b; A.v[i, t] = get(G.o + i, t); end; end; end
    solve!(DenseRing[G.ring for G in rings], C.ntask)
    isempty(rings) || run_chunks(nt, T) do t, _; @inbounds for G in rings; A = G.ring::DenseRing; for i in 1:A.b; put(G.o + i, t, A.v[i, t]); end; end; end
    run_free(min(C.ntask, length(K.regions)), length(K.regions)) do i, _
        G = K.regions[i]; G.ring === nothing || return; J = G.tree; v = G.v
        @inbounds for j in eachindex(v); v[j] = get(G.o + J.q[j], J.t[j]); end; solve_columns!(v, J.S, G.Lx); @inbounds for j in eachindex(v); put(G.o + J.q[j], J.t[j], v[j]); end
    end
end
"Last part: the steps' answer to the levels that stand in z"
function steps_last!(z, K::Cheap, C::Chain)
    L = C.loc::Local; lp = K.lp; st = lp.step; T, nx, m0 = lp.T, lp.nx, length(st.a0); ns = length(K.stores); c = K.c; Ap, Ai, Av = st.Ap, st.Ai, st.Av; worst = findall(!isempty, K.Y); n2 = cld(nx, 4PART); nw = length(worst)
    for t in worst, q in 1:ns; c[q, t] = z[level_at(lp, K.stores[q], t)] - z[level_at(lp, K.stores[q], t == T ? 1 : t + 1)]; end
    run_free(C.ntask, nw * n2 + T) do i, task
        if i <= nw * n2; w, k = fldmod1(i, n2); t = worst[w]; o = (t - 1) * nx; add_columns!(z, o, K.Y[t], 4PART*(k-1)+1:min(4PART * k, nx), view(c, :, t)); return; end
        t = i - nw * n2; isempty(K.Y[t]) || return; o, ou = (t - 1) * nx, (t - 1) * lp.mx; b = view(K.V[task], 1:nx); fill!(b, 0.0); r = weights(K, C, t); X = isempty(K.tiny) ? nothing : K.tiny[t]
        @inbounds for q in 1:ns
            d = z[level_at(lp, K.stores[q], t)] - z[level_at(lp, K.stores[q], t == T ? 1 : t + 1)]
            for (a, g) in K.g[q]; a <= m0 || continue; h = r[a]^2 / C.q[ou+a] * g * d; for y in Ap[a]:Ap[a+1]-1; b[Ai[y]] += h * Av[y]; end; end
        end
        solve_columns!(b, st.S, L.steps[t].Lx)
        if X !== nothing
            for (l, a) in enumerate(X.a); s = -row_dot(st, a, b); for (q, g) in X.g[l]; s += g * (z[level_at(lp, K.stores[q], t)] - z[level_at(lp, K.stores[q], t == T ? 1 : t + 1)]); end; X.s[l] = s; end; add_answers!(b, X.U, small_solve!(X.s, X.L))
        end
        @inbounds for i in 1:nx; z[o+i] -= b[i]; end
    end
    return z
end
"z = P^-1 R: the steps, the levels, the steps' answer to them. start: the coarse space in place of the blocks (what a solve with zones starts from)"
function precondition!(z, K::Cheap, C::Chain, R; start=false)
    lp = K.lp; T = lp.T; nt = min(C.ntask, T); ns = length(K.stores); c = K.c; B = K.coarse; lv(q, t) = @inbounds level_at(lp, K.stores[q], t); steps_first!(z, K, C, R); start && fill!(B.y, 0.0)
    start || block_answers!((q, t, y) -> (@inbounds z[lv(q, t)] = y), (q, t) -> (@inbounds R[lv(q, t)] - c[q, t] + c[q, t == 1 ? T : t - 1]), K, C)
    if B !== nothing
        run_chunks(nt, T) do t, _; @inbounds for q in 1:ns; l = lv(q, t); start || (B.y[q, t] = z[l]); B.b[q, t] = R[l] - c[q, t] + c[q, t == 1 ? T : t - 1]; end; end
        B.time[2] += @elapsed (isempty(B.h) ? correct!(B, nt) : correct!(B, K, C; start)); run_chunks(nt, T) do t, _; @inbounds for q in 1:ns; z[lv(q, t)] = B.y[q, t]; end; end
    end
    return steps_last!(z, K, C)
end
"""
How strongly the stores hang together in the steps `which`, with the present factors (after `setup!`): the largest over the steps of -log(1 - c^2) / 2, c = F_ij / sqrt((F_ii + l_i) (F_jj + l_j)),
F the energy of all stores' level changes in the step (walls on the diagonal), l_i the energy of store i's own two level limits at the start of the step. The worst step decides, not the mean: the slow
directions are exchanges of water in one to three steps of the year (X26). Order: sys.lines. Kept: one matrix (store, store), and two for each of the tasks at work. Work: (limits of a step) x stores^2 per step, N^3 T in all.
half: off the diagonal F = g'Wg - |L^-1 A'Wg|^2 by half solves (`half_energies!`), the diagonal from the blocks of this round, which are safe: a fraction of the work; the digits it loses do not matter for a choice.
"""
function coupling(K::Cheap, C::Chain, walls, which=1:K.lp.T; half=false)
    ns = length(K.stores); nt = clamp(fld(SPARE, 8ns * (ns + (half ? K.lp.nx : K.lp.mx + ns))), 1, min(C.ntask, length(which))); M = zeros(ns, ns); one_ = ReentrantLock()
    touch = half ? limit_users(K) : nothing; own = half ? own_energies(K) : zeros(0, 0); Fs = [zeros(ns, ns) for _ in 1:nt]; Bs = [zeros(half ? K.lp.nx : K.lp.mx, ns) for _ in 1:nt]
    run_chunks(nt, length(which)) do j, z
        t = which[j]; F = half ? half_energies!(Fs[z], Bs[z], K, C, t, z, touch) : (Z = answers!(Bs[z], K.V[z], K, C, t); mul!(Fs[z], Z', Z); squares!(Fs[z], K, t)); half && for i in 1:ns; F[i, i] = own[i, t] - (isempty(walls) ? 0.0 : walls[K.stores[i], t]); end; d = [(a = limit_at(K.lp, q, t); w = isempty(walls) ? 0.0 : walls[q, t]; F[i, i] + w + C.r[a]^2 / C.q[a] + C.r[a+1]^2 / C.q[a+1]) for (i, q) in enumerate(K.stores)]
        @inbounds for q in 1:ns, i in 1:q-1; F[i, q] = -log(max(1 - F[i, q]^2 / (d[i] * d[q]), 1e-8)) / 2; end; lock(() -> largest!(M, F), one_)
    end
    D = zeros(ns, ns); for q in 1:ns, i in 1:q-1; D[K.stores[i], K.stores[q]] = D[K.stores[q], K.stores[i]] = M[i, q]; end; return D
end
"F <- F + X'X, upper triangle, for a step with capped limits"
squares!(F, K::Cheap, t) = (X = isempty(K.tiny) ? nothing : K.tiny[t]; X === nothing || BLAS.syrk!('U', 'T', 1.0, X.X, 1.0, F); F)
largest!(M, F) = @inbounds for q in axes(M, 2), i in 1:q-1; M[i, q] = max(M[i, q], F[i, q]); end
const SPARE = 8 * 10^9                                    # bytes that the tasks of `coupling` may take together: at thousands of stores fewer tasks, the same result
"per limit of a step that stores change: these stores and their changes"
limit_users(K::Cheap) = limit_users(K.g)
limit_users(gs::Vector) = (D = Dict{Int,Vector{Tuple{Int,Float64}}}(); for (q, g) in enumerate(gs), (a, h) in g; push!(get!(D, a, Tuple{Int,Float64}[]), (q, h)); end; D)
"energy of the level change of every store alone, walls included (store, step), from the blocks; order: K.stores"
own_energies(K::Cheap) = (E = zeros(length(K.stores), K.lp.T); for R in K.regions, t in axes(E, 2), i in 1:R.tree.b; E[R.o+i, t] = R.own[i, t]; end; E)
"energies of all stores' level changes in step t, upper triangle only, by the forward half of the solves (as in `blocks!`); z: the task"
function half_energies!(F, B, K::Cheap, C::Chain, t, z, touch)
    st = K.lp.step; Lx = (C.loc::Local).steps[t].Lx; nx, m0 = K.lp.nx, length(st.a0); ou = (t - 1) * K.lp.mx; ns = length(K.stores); V = K.V[z]; r = weights(K, C, t)
    Ap, Ai, Av = st.Ap, st.Ai, st.Av
    @inbounds for q0 in 0:NB:ns-1
        nq = min(NB, ns - q0); fill!(V, 0.0)
        for q in 1:nq, (a, g) in K.g[q0+q]; a <= m0 || continue; h = r[a]^2 / C.q[ou+a] * g; for y in Ap[a]:Ap[a+1]-1; V[q, Ai[y]] += h * Av[y]; end; end
        solve_block!(V, st.S, Lx; half=true); for i in 1:nx, q in 1:nq; B[i, q0+q] = V[q, i]; end
    end
    fill!(F, 0.0); BLAS.syrk!('U', 'T', -1.0, B, 0.0, F)
    @inbounds for (a, users) in touch, (i, g) in users, (j, h) in users; i <= j && (F[i, j] += r[a]^2 / C.q[ou+a] * g * h); end
    return squares!(F, K, t)
end

"""
The m steps of the year in which the slow directions of the solve sit (theory/18 §18.5), after `setup!` and `right_side!`: a solve of `most` iterations; the approximate eigenvectors (Lanczos: the preconditioned residuals z,
scaled by (z.R)^-1/2) with eigenvalues below 0.5 (none: the smallest one); of each the energy per step, sum over the stores of F_ii(t) (e_i(t) - e_i(t+1))^2, as a share of its sum, weighted by 1 / eigenvalue.
Kept: the levels of z in every iteration, Float32.
"""
function soft_steps(G, m; most=90)
    C = G.C; S = G.cg; K = S.P; lp = K.lp; T = lp.T; ns = length(K.stores); kap = (1 + G.alpha) / (1 - G.alpha); c = 1 + 1 / kap; Z = Matrix{Float32}[]; al, be = Float64[], Float64[]; first_ = Ref(0.0); open_ = Ref(true)
    function watch(z, new, b, a)
        isempty(al) ? (first_[] = new) : (b == 0 || new < 1e-16 * first_[]) && (open_[] = false); open_[] || return      # begun anew or solved: no more of one Lanczos run
        push!(al, a); push!(be, b); s = (isodd(length(al)) ? 1 : -1) / sqrt(c * new); push!(Z, [Float32(s * z[level_at(lp, q, t)]) for q in K.stores, t in 1:T])
    end
    keep = (S.fixed, S.fails, S.its); S.fixed = most; solve!(S, C, G.W, G.S.k, kap; watch); S.fixed, S.fails, S.its = keep; n = length(al); n > 0 || return Int[]
    E = eigen(SymTridiagonal([1 / al[i] + (i > 1 ? be[i] / al[i-1] : 0.0) for i in 1:n], [sqrt(be[i+1]) / al[i] for i in 1:n-1])); w = E.values ./ c; J = findall(<(0.5), w); isempty(J) && (J = [1]); own = own_energies(K); e = zeros(T); X = zeros(Float32, ns, T)
    for j in J
        fill!(X, 0); for i in 1:n; axpy!(Float32(E.vectors[i, j]), Z[i], X); end
        b = [sum(own[q, t] * Float64(X[q, t] - X[q, mod1(t + 1, T)])^2 for q in 1:ns) for t in 1:T]; e .+= b ./ sum(b) ./ max(w[j], 1e-3)
    end
    return sort(partialsortperm(e, 1:min(m, T); rev=true))
end
"Blocks of at most `most` stores from the couplings A: again and again the two blocks with the largest sum of A between them / sqrt(size size) become one, down to `least`. Sorted lists."
function merge_blocks(A, most; least=0.02)
    n = size(A, 1); W = copy(A); lists = [[i] for i in 1:n]; best = zeros(Int, n); val = zeros(n)
    score(a, b) = a == b || isempty(lists[b]) || length(lists[a]) + length(lists[b]) > most ? 0.0 : W[a, b] / sqrt(length(lists[a]) * length(lists[b]))
    look!(a) = (val[a] = 0.0; best[a] = 0; for b in 1:n; s = score(a, b); s > val[a] && ((val[a], best[a]) = (s, b)); end); foreach(look!, 1:n)      # every block's best partner is kept
    while true
        v, a = findmax(val); v > least || break; b = best[a]; a, b = minmax(a, b)
        append!(lists[a], lists[b]); empty!(lists[b]); val[b] = 0.0; best[b] = 0; @views W[:, a] .+= W[:, b]; @views W[a, :] .= W[:, a]
        for c in 1:n; isempty(lists[c]) && continue; c == a || best[c] in (a, b) ? look!(c) : (s = score(c, a); s > val[c] && ((val[c], best[c]) = (s, a))); end
    end
    return sort!(sort!.(filter(!isempty, lists)); by=first)
end
"the stores `large` as one block, the others as `merge_blocks` has them (large empty: all of them)"
function merge_blocks(A, most, large; least=0.02)
    isempty(large) && return merge_blocks(A, most; least); rest = setdiff(axes(A, 1), large); return sort!(push!([rest[l] for l in merge_blocks(A[rest, rest], most; least)], sort(large)); by=first)
end

"""
K_t and p_t of Prop. 17 for the steps `which`: the largest of F^ / F and of F / F^, F the energy of all stores' level changes in the step, F^ its diagonal blocks per
region (only with the present factors). In the metric of the blocks.
"""
function step_numbers(K::Cheap, C::Chain, walls, which)
    out = zeros(2, length(which))
    run_chunks(min(C.ntask, length(which)), length(which)) do j, z
        t = which[j]; Z = answers!(columns_of!(K, z, length(K.stores)), K.V[z], K, C, t); F = Symmetric(squares!(Z'Z, K, t) + Diagonal(isempty(walls) ? zeros(length(K.stores)) : walls[K.stores, t])); B = zeros(size(F))
        for R in K.regions; i = R.o+1:R.o+R.tree.b; B[i, i] .= F[i, i]; end
        s = Diagonal(1 ./ sqrt.(diag(F))); e = eigvals(Symmetric(s * F * s), Symmetric(s * B * s)); out[:, j] .= (1 / max(e[1], 1e-300), e[end])
    end
    return out
end

"number of blocks, their sizes, and what the chains cost per round: numbers ~ sum b^2, factors ~ sum b^3 (times the steps and their logarithm)"
block_line(lists) = (b = length.(lists); "$(length(b)) blocks, sizes $(join(sort(b; rev=true), " ")); sum b^2 $(sum(abs2, b)), sum b^3 $(sum(q -> q^3, b))")
"""
Blocks of stores by coupling, from the state and the variables t of a Gaussian round about to be made (G with any blocks; its state does not move, its round number does): for a new `Gauss` with cg = (; region = blocks).
Exactness: P may depend on rho and fixed data only, so the blocks are chosen ONCE, before the rounds that count, never again from the running state. every: only every so many steps are looked at.
every = :pick (needs sys): the steps that the solver points to, whatever the length of the year: 12 by `soft_steps` with the blocks of G, blocks from the couplings there, 12 more with these, the choice from all of them; put into `steps`.
large: stores that are one block whatever their couplings.
"""
function choose_blocks(G, most; every=1, least=0.02, sys=nothing, steps=Int[], m=12, large=Int[])
    C = G.C; S = G.cg; C.round += 1; C.round > 1 && refresh!(C); auxiliaries!(G); wall_energies!(S, C, G.W, G.S.k); setup!(S.P, C, S.walls)
    every === :pick || return merge_blocks(coupling(S.P, C, S.walls, 1:every:S.P.lp.T), most, large; least)
    sys === nothing && error("choose_blocks: every = :pick needs sys"); first_ = S.P; right_side!(G); lists = Vector{Int}[]
    for pass in 1:2
        pass == 1 || (S.P = Cheap(C, sys, lists; like=first_, dense=48); setup!(S.P, C, S.walls)); union!(steps, soft_steps(G, m)); lists = merge_blocks(coupling(S.P, C, S.walls, sort!(steps); half=true), most, large; least)
    end
    S.P = first_; return lists
end

"Work of the conjugate gradients on the levels alone (`solve_levels!`): (store, step), stores in the order of `Cheap`."
mutable struct Levels
    b::Matrix{Float64}; y::Matrix{Float64}; Sy::Matrix{Float64}; w::Matrix{Float64}; Sw::Matrix{Float64}      # residual; its preconditioned form and S times it; the coarse chain's part of both
    p::Matrix{Float64}; Sp::Matrix{Float64}; l::Matrix{Float64}; h::Matrix{Float64}; lam::Matrix{Float64}      # direction and S times it; the answer; F_t (y_t - y_(t+1)); energy of the own level limits
    part::Vector{Float64}; on::Vector{Int}                # sums per step; the limits of a step that stores and coordinates share
    ring::Union{Nothing,DiffRing}                         # the coarse chain in the difference form, made at the first solve; nothing: no such chain, or one without row sums (then its factors in double)
    again::Int; more::Int; falls::Dict{Symbol,Int}; why::Symbol      # further starts from f and repair steps after the first in all; rounds left to `solve!` by the reason (:most iterations, :lost digits, :off the true residual, :number not finite); the last round's, :none: finished
    kept::Union{Nothing,Vector{Tuple{Float64,Float64,Matrix{Float64}}}}      # for `slow_stores`: per iteration the two numbers of the recursion (0: a start) and y; nothing: not kept
    error::Float64; time::Vector{Float64}                 # squared error z.R / c that the last repair step saw; seconds of this round: blocks, coarse chain, products with S, vectors, start and end
end
function Levels(K::Cheap)
    ns, T = length(K.stores), K.lp.T; m0 = length(K.lp.step.a0); z() = zeros(ns, T)
    return Levels(z(), z(), z(), z(), z(), z(), z(), z(), z(), z(), zeros(T), sort!(unique(a for G in K.g for (a, _) in G if a <= m0)), nothing, 0, 0, Dict(:most => 0, :lost => 0, :off => 0, :number => 0), :none, nothing, 0.0, zeros(5))
end
mutable struct CG
    P::Cheap; pl::Plan; B::Year; tol::Float64; most::Int; lag::Int; fixed::Int      # tol: error of f in the norm of M; lag: iterations the estimate looks back; fixed > 0: so many iterations
    ref::Vector{Float64}                                  # positions
    s::Vector{Float64}; U::Vector{Float64}; e::Vector{Float64}; d::Vector{Float64}      # per limit, then per wall
    f::Vector{Float64}; R::Vector{Float64}; p::Vector{Float64}; z::Vector{Float64}
    a0w::Vector{Float64}; hw::Vector{Float64}             # walls: u = sign (x[j] - x[i]) + a0; signed sqrt(k) rho, 0 without a wall
    walls::Matrix{Float64}                                # k rho^2 (store, step) for the preconditioner
    gains::Vector{Float64}; its::Int; fails::Int
    time::Vector{Float64}                                 # seconds: set-up, products, preconditioner, rest (noise, test)
    anew::Int; turns::Int                                 # at the stop at most so often on from U made of f, see `solve!`; how often in all
    levels::Union{Nothing,Levels}                         # the solve on the levels alone (`solve_levels!`); nothing: off
end
function CG(C::Chain, W, sys; tol=1.0, region=1, most=400, lag=3, fixed=0, zones=0, dense=48, tiny=false, soft=false, split=false, few=16, wide=WIDE, anew=0, sums=false, zsums=false, forces=false, levels=false, alone=Int[])
    n, m = length(C.x), length(C.u); nw = length(W.a); z(k) = zeros(k)
    C.loc isa Local || error("CG: a chain on a LocalPlan with followers anywhere"); K = Cheap(C, sys, region; zones, dense, tiny, soft, split, few, wide, sums, zsums, forces, all=levels, alone)
    return CG(K, C.pl, C.pl.year, tol, most, lag, fixed, copy(C.x), z(m + nw), z(m + nw), z(m + nw), z(m + nw), z(n), z(n), z(n), z(n), z(nw), z(nw),
              zeros(nw == 0 ? 0 : length(sys.lines), nw == 0 ? 0 : C.loc.lp.T), Float64[], 0, 0, zeros(4), anew, 0, levels ? Levels(K) : nothing)
end

"k rho^2 of the walls by store and step"
function wall_energies!(S::CG, C::Chain, W, k)
    lp = S.P.lp; @inbounds for w in eachindex(W.h); i = W.i[w] - lp.nx * lp.T; S.walls[fld1(i, lp.T), mod1(i, lp.T)] = W.h[w]^2 / k; end
end

"The residual R from U (per limit e, then A'e - 2 beta c). r = k rho, q = k."
function residual!(S::CG, r, q, kap, nt)
    m = length(r); s, U, e, R, bc = S.s, S.U, S.e, S.R, S.pl.bc; c = 1 + 1 / kap
    pieces(nt) do i; @inbounds for a in piece(m, i); g = r[a] / sqrt(q[a]); e[a] = g * (2sqrt(q[a]) + 2s[a] / kap - c * g * U[a]); end; end
    columns!(R, S.B, e, nt); pieces(nt) do i; @inbounds for j in piece(length(R), i); R[j] -= 2bc[j]; end; end
    return R
end
function wall_residual!(S::CG, W, k, kap)
    m = length(S.U) - length(S.hw); c = 1 + 1 / kap
    @inbounds for w in eachindex(S.hw); h = S.hw[w]; h == 0 && (S.e[m+w] = 0.0; continue)
        g = abs(h); S.e[m+w] = g * (2sqrt(k) + 2S.s[m+w] / kap - c * g * S.U[m+w]); y = sign(h) * S.e[m+w]; S.R[W.j[w]] += y; S.R[W.i[w]] -= y
    end
end
"d = A p for limits and walls"
function rowsw!(d, S::CG, W, x, nt)
    m = length(d) - length(S.hw); rows!(view(d, 1:m), S.B, x, nt)
    @inbounds for w in eachindex(S.hw); d[m+w] = S.hw[w] == 0 ? 0.0 : sign(S.hw[w]) * (x[W.j[w]] - x[W.i[w]]); end
end

"U = A f + 2 a0 and the residual R, from f itself"
function fresh!(S::CG, C::Chain, W, k, kap)
    m = length(C.r); nt = C.ntask; U, a0 = S.U, C.pl.a0; rowsw!(U, S, W, S.f, nt); pieces(nt) do i; @inbounds for a in piece(m, i); U[a] += 2a0[a]; end; end; for w in eachindex(S.hw); S.hw[w] == 0 || (U[m+w] += 2S.a0w[w]); end
    residual!(S, C.r, C.q, kap, nt); wall_residual!(S, W, k, kap)
end
"p'M p from d = A p"
energy(S::CG, r, q, d, nt) = (m = length(r); psum(a -> r[a]^2 / q[a] * d[a]^2, nt, m) + sum(w -> S.hw[w]^2 * d[m+w]^2, eachindex(S.hw); init=0.0))

"""
f from (rho, s): conjugate gradients from 2 ref. It reads r = k rho, q = k, s, the walls (a0w, hw) and fixed data; NOT C.x, C.u. Ends when the last `lag` iterations
together moved f by less than tol in the norm of M, which estimates the error before them (lag = 0: when R.P^-1 R, the squared error if P = M, is below tol^2), or after `most`
(counted in fails; the test is exact there too). anew > 0: U and R, carried along, part from f by round-off: at a room of 1.5e-8 MW and flows of 3e5 MW by more than the error allowed, while the log factor
of the accept test is made from f. So at the stop U is made of f, and if the difference D may cost more than 10 tol^2 (at most c D'WD in the norm of M) the iterations start again from f, at most `anew` times. watch: called in every iteration with z, z.R / c, and the two numbers of the recursion. Then U and R are computed from f itself. false: no number came out (refuse).
"""
function solve!(S::CG, C::Chain, W, k, kap; watch=nothing)
    nt = C.ntask; r, q = C.r, C.q; m, n = length(r), length(S.f); c = 1 + 1 / kap; f, R, p, z, U, d = S.f, S.R, S.p, S.z, S.U, S.d; gains = empty!(S.gains); rz = 0.0; t = S.time; base = turns = 0; made = false      # base: iterations before the last start; made: U and R are those of f
    fresh() = fresh!(S, C, W, k, kap)
    function near()                                        # U and R of f, and whether the carried ones were near enough
        copyto!(d, U); fresh(); made = true; return c * (psum(a -> r[a]^2 / q[a] * (d[a] - U[a])^2, nt, m) + sum(w -> S.hw[w]^2 * (d[m+w] - U[m+w])^2, eachindex(S.hw); init=0.0)) <= 10 * S.tol^2
    end
    f .= 2 .* S.ref; t[2] += @elapsed fresh(); done = false; tries = 0
    S.P.coarse === nothing || (t[3] += @elapsed (precondition!(z, S.P, C, R; start=true); f .+= z ./ c); t[2] += @elapsed fresh())
    while true
        t[3] += @elapsed precondition!(z, S.P, C, R); new = psum(j -> z[j] * R[j], nt, n) / c; new == 0 && (done = true; break)
        if !(new > 0); (tries += 1) > 3 && break; rz = 0.0; t[2] += @elapsed fresh(); t[3] += @elapsed precondition!(z, S.P, C, R); new = psum(j -> z[j] * R[j], nt, n) / c; new > 0 || break; end      # digits lost: from here anew
        S.lag == 0 && S.fixed == 0 && new < S.tol^2 && (done = true; break)
        t[2] += @elapsed begin
            b = rz == 0 ? 0.0 : new / rz; rz = new; pieces(nt) do i; @inbounds @simd for j in piece(n, i); p[j] = z[j] + b * p[j]; end; end
            rowsw!(d, S, W, p, nt); pq = energy(S, r, q, d, nt)
            al = rz / pq; push!(gains, al * rz); made = false; watch === nothing || watch(z, rz, b, al)
            pieces(nt) do i; @inbounds @simd for j in piece(n, i); f[j] += al * p[j]; end; @inbounds @simd for a in piece(m + length(S.hw), i); U[a] += al * d[a]; end; end
            residual!(S, r, q, kap, nt); wall_residual!(S, W, k, kap)
        end
        l = length(gains) - base; isfinite(al) || break
        S.fixed > 0 ? (l >= S.fixed && (done = true; break)) : S.lag > 0 && l > S.lag && sum(@view gains[end-S.lag+1:end]) < S.tol^2 && begin
            ok = true; turns < S.anew && (t[2] += @elapsed (ok = near())); ok && (done = true; break); turns += 1; S.turns += 1; rz = 0.0; base = length(gains)
        end
        length(gains) >= S.most && break
    end
    made || (t[2] += @elapsed fresh()); S.its = length(gains); S.fails += !done
    return isfinite(sum(R)) && isfinite(sum(f))
end

"f of the round: on the levels alone if that is on, by `solve!` where it did not finish (from the start again, so f is a function of rho and s as before); its: the iterations of both"
function answer!(S::CG, C::Chain, W, k, kap)
    L = S.levels; (L === nothing || S.fixed > 0) && return solve!(S, C, W, k, kap); L.why = solve_levels!(S, L, C, W, k, kap); L.why === :none && return true
    L.falls[L.why] += 1; n = S.its; fill!(S.p, 0.0); fine = solve!(S, C, W, k, kap); S.its += n; return fine
end
"what did not go through at once, in all rounds so far"
levels_line(L::Levels) = "$(L.more) repair steps more than one; started again from f $(L.again) times; left to the solver on all coordinates in $(sum(values(L.falls))) rounds ($(join(("$q $(L.falls[q])" for q in (:most, :lost, :off, :number)), ", ")))"
const AGAIN = 3; const REPAIRS = 3                        # further starts of `solve_levels!` in one round, repair steps per start
"""
The solve on the levels alone (theory/NEXT_EXPERIMENTS.md, X46, Lemma 112). With H exact in the steps a residual of 0 in the steps' own coordinates stays 0, and the conjugate gradients on M are those on S = E - G'H^-1 G,
z = y + Q (b - S y), y the blocks' answer, Q the coarse chain's. S z = S y + S (z - y) is made on the way: two solves per step and iteration in place of three (without a coarse chain one), no product with M.
What a start leaves in the steps' coordinates goes into the answer first (x = H^-1 R). The coarse chain with row sums is solved in the difference form (`DiffRing`), which changes Q by round-off alone. The dispatch follows once at the end.
Nothing in the iterations sees M itself: where rooms are tiny their residual parts from the true one. So at the stop U and R are made of f, and a step with the whole preconditioner and the best length repairs f; its z.R / c is
the squared error (norm of M, if P = M) before it. Above tol^2: another such step, at most REPAIRS in all. If none saw less, or z.R was not positive in the iterations: again from this f, at most AGAIN times. At the end U, e and R are those of f, as `solve!` leaves them. Reads what `solve!` reads:
no x, no u. Returns :none, or the reason why it did not finish.
"""
function solve_levels!(S::CG, L::Levels, C::Chain, W, k, kap)
    K = S.P; B = K.coarse; lp = K.lp; T = lp.T; ns = length(K.stores); nt = min(C.ntask, T); c = 1 + 1 / kap; f, R, z, x = S.f, S.R, S.z, S.p; gains = empty!(S.gains); n = length(f); nx = lp.nx * T; b, y, lam = L.b, L.y, L.lam; tol2 = S.tol^2
    lv(q, t) = @inbounds level_at(lp, K.stores[q], t); fill!(L.time, 0.0); t0 = time_ns(); took(j, i) = (now = time_ns(); dt = 1e-9 * (now - t0); L.time[j] += dt; S.time[i] += dt; t0 = now; nothing)      # j: place in L.time, i: in S.time
    f .= 2 .* S.ref; fresh!(S, C, W, k, kap); run_chunks(nt, T) do t, _; @inbounds for q in 1:ns; a = limit_at(lp, K.stores[q], t); lam[q, t] = C.r[a]^2 / C.q[a] + C.r[a+1]^2 / C.q[a+1]; end; end; took(5, 2)
    if B !== nothing; precondition!(z, K, C, R; start=true); add!(f, 1 / c, z, C.ntask); keeps_all(B.ring) && (L.ring = differences(L.ring, B.ring, C.ntask)); took(5, 3); fresh!(S, C, W, k, kap); took(5, 2); end
    for go in 0:AGAIN
        go > 0 && (L.again += 1); steps_first!(x, K, C, R); run_chunks(nt, T) do t, _; @inbounds for q in 1:ns; b[q, t] = R[lv(q, t)] - K.c[q, t] + K.c[q, t == 1 ? T : t - 1]; L.l[q, t] = 0.0; end; end; took(5, 3)
        rz = 0.0; base = length(gains); why = :none
        while true
            block_answers!((q, t, v) -> (@inbounds y[q, t] = v), (q, t) -> (@inbounds b[q, t]), K, C); took(1, 3); times_S!(L.Sy, y, L, S, C); took(3, 2)
            B === nothing || (coarse_answer!(L.w, B, L.ring === nothing ? B.ring : L.ring, C, b, L.Sy); took(2, 3); times_S!(L.Sw, L.w, L, S, C); took(3, 2))
            new = join!(L, B !== nothing, nt) / c; new == 0 && break; isfinite(new) || (why = :number; break); new > 0 || (why = :lost; break)
            be = rz == 0 ? 0.0 : new / rz; pS = turn!(L, be, nt); al = new / pS; rz = new; L.kept === nothing || push!(L.kept, (be, pS, copy(y))); isfinite(al) || (why = :number; break); al > 0 || (why = :lost; break)
            push!(gains, al * rz); advance!(L, al, c * al, nt); took(4, 2); l = length(gains) - base
            S.lag == 0 ? new < tol2 && break : l > S.lag && sum(@view gains[end-S.lag+1:end]) < tol2 && break; length(gains) >= S.most && (why = :most; break)
        end
        S.its = length(gains); (why === :number || why === :most) && return why
        pieces(C.ntask) do i; @inbounds @simd for j in piece(nx, i); x[j] /= c; end; end; run_chunks(nt, T) do t, _; @inbounds for q in 1:ns; x[lv(q, t)] = L.l[q, t]; end; end
        steps_last!(x, K, C); add!(f, 1.0, x, C.ntask); took(5, 3); fresh!(S, C, W, k, kap); took(5, 2); near = false
        for step in 1:REPAIRS
            precondition!(z, K, C, R); took(5, 3); e = L.error = psum(j -> z[j] * R[j], C.ntask, n) / c; isfinite(e) || return :number; e < 0 && break; step > 1 && (L.more += 1); near = e <= tol2; e == 0 && break
            rowsw!(S.d, S, W, z, C.ntask); add!(f, e / energy(S, C.r, C.q, S.d, C.ntask), z, C.ntask); fresh!(S, C, W, k, kap); took(5, 2); near && break
        end
        isfinite(sum(R)) && isfinite(sum(f)) || return :number; why === :none && near && return :none; go == AGAIN && return why === :none ? :off : why
    end
end
add!(f, a, z, nt) = pieces(nt) do i; @inbounds @simd for j in piece(length(f), i); f[j] += a * z[j]; end; end
"Sv <- S v"
function times_S!(Sv, v, L::Levels, S::CG, C::Chain)
    h, lam = L.h, L.lam; T = size(v, 2); stiffness!(h, L.on, v, S.walls, S.P, C); run_chunks(min(C.ntask, T), T) do t, _; s = t == 1 ? T : t - 1; @inbounds @simd for q in axes(v, 1); Sv[q, t] = lam[q, t] * v[q, t] + h[q, t] - h[q, s]; end; end
end
"w <- Q (b - Sy), Q = Z E^-1 Z'; the sums in double precision. ring: a `DiffRing` or a ring's factors, nothing: by the tree"
function coarse_answer!(w, B::Coarse, ring, C::Chain, b, Sy)
    T = size(w, 2); nt = min(C.ntask, T); t0 = time_ns()
    run_chunks(nt, T) do t, _
        c = view(B.c, :, t); fill!(c, 0.0); @inbounds for q in axes(w, 1); c[B.zone[q]] += B.Z[q, t] * (b[q, t] - Sy[q, t]); end
        @inbounds if ring === nothing; for j in eachindex(c); c[j] *= B.scale[j, t]; end; else; for j in eachindex(c); ring.v[j, t] = c[j]; end; end
    end
    ring === nothing ? (by_tree!(B); spread!(w, B.c, B, nt)) : spread!(w, solve!(ring, C.ntask), B, nt); B.time[2] += 1e-9 * (time_ns() - t0)
end
spread!(w, v, B::Coarse, nt) = run_chunks(nt, size(w, 2)) do t, _; @inbounds @simd for q in axes(w, 1); w[q, t] = B.Z[q, t] * v[B.zone[q], t]; end; end
# the vectors of an iteration, sums step by step: the same on any number of threads
"y <- y + w, Sy <- Sy + Sw (coarse); returns y.b"
function join!(L::Levels, coarse, nt)
    (; b, y, Sy, w, Sw, part) = L
    run_chunks(nt, length(part)) do t, _; coarse && @inbounds @simd for q in axes(y, 1); y[q, t] += w[q, t]; Sy[q, t] += Sw[q, t]; end; s = 0.0; @inbounds @simd for q in axes(y, 1); s += y[q, t] * b[q, t]; end; part[t] = s; end; return sum(part)
end
"p <- y + be p, the same for Sp; returns p.Sp. be = 0: a copy, since what an earlier solve left there may not be finite"
function turn!(L::Levels, be, nt)
    (; y, Sy, p, Sp, part) = L; run_chunks(nt, length(part)) do t, _
        @inbounds if be == 0; for q in axes(y, 1); p[q, t] = y[q, t]; Sp[q, t] = Sy[q, t]; end; else; @simd for q in axes(y, 1); p[q, t] = y[q, t] + be * p[q, t]; Sp[q, t] = Sy[q, t] + be * Sp[q, t]; end; end
        s = 0.0; @inbounds @simd for q in axes(y, 1); s += p[q, t] * Sp[q, t]; end; part[t] = s
    end; return sum(part)
end
"l <- l + al p, b <- b - ac Sp"
function advance!(L::Levels, al, ac, nt)
    (; b, l, p, Sp) = L; run_chunks(nt, size(b, 2)) do t, _; @inbounds @simd for q in axes(b, 1); l[q, t] += al * p[q, t]; b[q, t] -= ac * Sp[q, t]; end; end
end

"""
The stores that the slow directions of the solve need (theory/33 §33.7): `rounds` rounds of G (solver with `levels`); for every Ritz vector w of their longest starts with a value below `below`, at most `most` a round, a store's share is
sum_t F_qq(t) (w_qt - w_q,t+1)^2 over the same sum of all stores, F_qq the energy of its own step: who would pay for the jumps if each store jumped alone. Returns the stores (numbers in sys.lines) by falling mean share, the shares, the number of vectors and the smallest value (of the preconditioned M = (1 + 1/kap) S).
As with `choose_blocks`: for a new `Gauss`, before the rounds that count, then fixed.
"""
function slow_stores(G; rounds=4, below=0.1, most=40)
    S = G.cg; L = S.levels; L === nothing && error("slow_stores: levels = true"); K = S.P; T = K.lp.T; ns = length(K.stores); J = zeros(ns); seen = 0; least = Inf; own = Matrix{Float64}(undef, ns, T); nt = min(G.C.ntask, T)
    for _ in 1:rounds
        L.kept = []; step!(G); kept = L.kept; L.kept = nothing; n = min(length(S.gains), length(kept)); (n < 2 || L.why !== :none) && continue
        starts = [findall(j -> kept[j][1] == 0, 1:n); n + 1]; m = argmax(diff(starts)); at = starts[m]:starts[m+1]-1; rz = [sqrt(S.gains[j] * kept[j][2]) for j in at]; al = [rz[l] / kept[j][2] for (l, j) in enumerate(at)]; be = [kept[j][1] for j in at]
        e = eigen(SymTridiagonal([1 / al[l] + (l == 1 ? 0.0 : be[l] / al[l-1]) for l in eachindex(al)], [sqrt(be[l]) / al[l-1] for l in 2:length(al)])); least = min(least, e.values[1])
        for Q in K.regions; own[Q.o+1:Q.o+Q.tree.b, :] .= Q.own; end
        for v in 1:min(most, count(<(below), e.values))
            c = [(-1)^l * e.vectors[l, v] / rz[l] for l in eachindex(rz)]; part = zeros(ns, nt)      # the vector is made a store at a time
            run_chunks(nt, ns) do q, t; w = zeros(T); for (l, j) in enumerate(at); y = kept[j][3]; @inbounds @simd for u in 1:T; w[u] += c[l] * y[q, u]; end; end; part[q, t] = sum(own[q, u] * (w[u] - w[u == T ? 1 : u + 1])^2 for u in 1:T); end
            p = vec(sum(part; dims=2)); sum(p) > 0 && (J .+= p ./ sum(p); seen += 1)
        end
    end
    seen > 0 && (J ./= seen); o = sortperm(J; rev=true); return (; stores=K.stores[o], shares=J[o], seen, least)
end

"what a round's solve gets beside rho: the noise s per limit and wall, the constants of the walls"
function right_side!(G)
    C = G.C; S = G.cg; W = G.W; k, al = G.S.k, G.alpha; kap = (1 + al) / (1 - al); m = length(C.u)
    normals!(S.s, C, C.round, (1 << 28) + 1); pieces(C.ntask) do i; @inbounds for a in piece(m, i); S.s[a] = sqrt(C.q[a]) * G.t[a] + sqrt(kap) * S.s[a]; end; end
    for q in eachindex(W.h)                                # u of a wall is t / rho; its a0 = u - A x is fixed by the wall
        S.hw[q] = W.h[q] / sqrt(k); W.h[q] == 0 && continue; g = sign(W.h[q]); S.s[m+q] = sqrt(k) * W.t[q] + sqrt(kap) * S.s[m+q]; S.a0w[q] = -g * W.inflow[q] - W.s[q]
    end
end
"Steps 2 and 3 of the round with `solve!`: s, f, the test, the move y = f - x. Returns whether y was accepted."
function draw_cg!(G, lost)
    C = G.C; S = G.cg; pl = C.pl; W = G.W; k, al = G.S.k, G.alpha; kap = (1 + al) / (1 - al); nt = C.ntask; m = length(C.u); un, tn, w = G.un, G.tn, G.w; t = S.time
    t[4] += @elapsed right_side!(G)
    fine = answer!(S, C, W, k, kap); t0 = time_ns()
    pieces(nt) do i; @inbounds for j in piece(length(w), i); w[j] = S.f[j] - 2C.x[j]; end; end
    rows!(view(S.d, 1:m), S.B, w, nt); lo = fill(Inf, PIECES); lws = zeros(PIECES); fx = zeros(PIECES); no = zeros(Int, PIECES)      # w: y - x
    pieces(nt) do i
        l = Inf; v = 0.0; s = 0.0; o = 0            # v, not lw: a name of the function's own would be one variable for all tasks
        @inbounds for a in piece(m, i)
            un[a] = C.u[a] + S.d[a]; l = min(l, un[a]); o += un[a] <= 0; drawn(G, a) || (tn[a] = G.t[a]; continue)
            tn[a] = C.r[a] / C.q[a] * un[a]; s += S.d[a] * S.e[a]; un[a] > 0 && (v += logw(C.q[a], tn[a]) - logw(C.q[a], G.t[a]))
        end
        lo[i] = l; lws[i] = v; fx[i] = s; no[i] = o
    end
    low = minimum(lo); lw = sum(lws); fix = sum(fx) - 2psum(j -> pl.bc[j] * w[j], nt, length(w)); nw = 0; hit = 0
    @inbounds for q in eachindex(W.h)
        W.h[q] == 0 && continue
        nw += 1; d = sign(W.h[q]) * (w[W.j[q]] - w[W.i[q]]); W.tn[q] = W.t[q] + abs(W.h[q]) / k * d; fix += d * S.e[m+q]
        W.tn[q] > 0 ? (lw += logw(k, W.tn[q]) - logw(k, W.t[q])) : (hit += 1; low = min(low, W.tn[q]))
    end
    kink = isempty(W.h) ? kink_change(G, C.x, w) : 0.0; fix /= 2; ok = fine && low > 0 && -randexp(keyed(C.seed, C.round, (1 << 28) + 2, 1)) < lw + kink + fix
    G.last = (; ok, lost, outside=sum(no) + hit, walls=nw, hit, logw=lw, kink, fix); G.done += 1; G.accepted += ok; G.outside += !(low > 0); G.lostrounds += lost > 0
    ok && take!(G); t[4] += 1e-9 * (time_ns() - t0); return ok
end
"y becomes the state"
function take!(G)
    C = G.C; C.x .+= G.w; C.u .= G.un; G.t .= G.tn
    G.alpha > 0 && run_chunks(C.ntask, C.ntask) do i, _; m = length(G.t); for a in (m*(i-1))÷C.ntask+1:(m*i)÷C.ntask; drawn(G, a) && (G.z[a] = to_score(scores(G, a), G.t[a])); end; end
    return
end
