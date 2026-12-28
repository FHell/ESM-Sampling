# X46 (theory/NEXT_EXPERIMENTS.md), Lemma 112: the solve of a round by conjugate gradients on the levels alone, against the present one, on a recorded state.
# BARRIER_CODE: the folder of a fixed version (git archive 3b4e180 barrier/src), since `stiffness!` changes with the option `levels`.
#   ESM_REACTANT_VARIANT=cpu; julia --project=. -t 32 theory/scripts/check_level_solver.jl PROBLEM.jls RECORD.jls [zones=64] [solves=3]
# Everything up to the solve as in gpu_trial/export.jl. Nothing is written but the output.
include(joinpath(get(ENV, "BARRIER_CODE", joinpath(@__DIR__, "..", "..")), "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
function gauss(lp, sys, PM, s, zones)
    g = s.gauss; g.thin == 0 || error("the record has thin = $(g.thin)"); x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x; C = BR.Chain(lp, x0; k=s.k, seed=2, ntask=Threads.nthreads(), shifts=BR.level_shifts(sys))
    cg(region) = (; g.cg.tol, region, zones, tiny=true, anew=5, soft=true, sums=true, zsums=true, forces=true, split=true, few=get(g.cg, :few, 16))
    q = g.cg.chosen; make(b) = (G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin=g.thin, kw=g.kw, cg=cg(b)); G.z .= g.z; G.cg.ref .= g.cg.ref; G); G = make(q.blocks)
    b = (copy(C.x), copy(C.u), copy(G.z), C.round, copy(C.r), copy(G.t), G.done); bl = BR.choose_blocks(G, q.most; every=:pick, least=get(q, :least, 0.02), sys)
    C.x .= b[1]; C.u .= b[2]; G.z .= b[3]; C.round = b[4]; C.r .= b[5]; G.t .= b[6]; G.done = b[7]; G.cg = BR.CG(C, G.W, sys; cg(bl)...); G.cg.ref .= g.cg.ref; return G
end
# the matrices of the chains before they are factored are kept (KEEP), for a factorisation in single precision
Core.eval(BR, :(const KEEP = IdDict{Any,Any}(); factor!(A::DenseRing, nt) = (A.sums || error("a ring with row sums"); KEEP[A] = (copy(A.D), copy(A.E)); factor_sums!(A, nt))))
"`factor_sums!` in the number type N, from the row sums D and the couplings E of a ring; returns factors D, E, F and how many blocks needed a push on the diagonal"
function factor_in(N, A, D, E, nt)
    b, T = A.b, A.T; D, E = N.(D), N.(E); F = zeros(N, b, b, T); W = zeros(N, b, b, T ÷ 2); each(f, L) = BR.run_chunks((i, _) -> f(i, L[i]), min(nt, length(L)), length(L)); bad = zeros(Bool, T)
    function chol!(U, t)
        s = [sqrt(max(abs(U[i, i]), floatmin(N) * 1000)) for i in 1:b]; for j in 1:b, i in 1:j; U[i, j] /= s[i] * s[j]; end; d = copy(U); _, info = LAPACK.potrf!('U', U); more = N(45) * eps(N)
        while info != 0; U .= d; for i in 1:b; U[i, i] += more; end; _, info = LAPACK.potrf!('U', U); bad[t] = true; more *= 10; end; for j in 1:b, i in 1:j; U[i, j] *= s[j]; end
    end
    for (gone, keep) in zip(A.rounds, A.keep)
        each(gone) do i, (p, l, r)
            U, X, Y, w, Kl = view(D, :, :, p), view(F, :, :, p), view(E, :, :, p), view(W, :, :, i), view(E, :, :, l); w .= U; X .= Kl'
            for j in 1:b, q in 1:j; U[q, j] = (w[q, j] + w[j, q] + Y[q, j] + Y[j, q] + X[q, j] + X[j, q]) / 2; end; chol!(U, p); for Q in (X, Y, w); BLAS.trsm!('L', 'U', 'T', 'N', one(N), U, Q); end; mul!(Kl, X', Y)
        end
        at = Dict(q[1] => i for (i, q) in enumerate(gone)); each(keep) do _, (k, before, after); g = view(D, :, :, k)
            before == 0 || mul!(g, view(E, :, :, before)', view(W, :, :, at[before]), one(N), one(N)); after == 0 || mul!(g, view(F, :, :, after)', view(W, :, :, at[after]), one(N), one(N)); end
    end
    z = A.rest[1]; Z = view(D, :, :, z); dz = [Z[i, i] for i in 1:b]; for j in 1:b, i in 1:j-1; Z[i, j] = dz[i] < dz[j] ? Z[j, i] : Z[i, j]; end; chol!(Z, z); return D, E, F, count(bad)
end
"a block's chain as a ring with row sums, whatever its size (as gpu_trial/export.jl)"
function ring_of(K, C, R)
    b = R.tree.b; A = BR.DenseRing(b, R.tree.T; sums=true); A.E .= R.H; for t in 1:A.T, i in 1:b; a = BR.limit_at(K.lp, K.stores[R.o+i], t); A.D[i, i, t] = C.r[a]^2 / C.q[a] + C.r[a+1]^2 / C.q[a+1]; end; BR.factor!(A, C.ntask); return A
end
# ---- small chains by plain loops: matrices in the number type M, vectors in V
"y <- y + s A x, or with A'"
@inline function plus!(y, A, x, trans, s=1)
    b = length(x); @inbounds if trans; for j in 1:b; e = zero(eltype(y)); @simd for i in 1:b; e += A[i, j] * x[i]; end; y[j] += s * e; end
    else; for j in 1:b; e = s * x[j]; @simd for i in 1:b; y[i] += A[i, j] * e; end; end; end
end
"the present form: the factors D, E, F of a ring with row sums"
struct Old{M,V}; A::BR.DenseRing; D::Array{M,3}; E::Array{M,3}; F::Array{M,3}; v::Matrix{V}; end
Old{M,V}(A) where {M,V} = Old{M,V}(A, M.(A.D), M.(A.E), M.(A.F), zeros(V, A.b, A.T))
function solve1!(X::Old, _)
    A = X.A; b = A.b; c(t) = view(X.v, :, t)
    down(U, y) = @inbounds for i in 1:b; e = y[i]; for q in 1:i-1; e -= U[q, i] * y[q]; end; y[i] = e / U[i, i]; end
    up(U, y) = @inbounds for i in b:-1:1; e = y[i] / U[i, i]; y[i] = e; for q in 1:i-1; y[q] -= U[q, i] * e; end; end
    for (gone, keep) in zip(A.rounds, A.keep); for (p, _, _) in gone; down(view(X.D, :, :, p), c(p)); end
        for (k, before, after) in keep; before == 0 || plus!(c(k), view(X.E, :, :, before), c(before), true); after == 0 || plus!(c(k), view(X.F, :, :, after), c(after), true); end; end
    U = view(X.D, :, :, A.rest[1]); down(U, c(A.rest[1])); up(U, c(A.rest[1]))
    for gone in Iterators.reverse(A.rounds), (p, l, r) in gone; plus!(c(p), view(X.F, :, :, p), c(l), false); plus!(c(p), view(X.E, :, :, p), c(r), false); up(view(X.D, :, :, p), c(p)); end
end
"""
The difference form (theory/33 §33.4). A block p that goes has c_p = A_l c_l + A_r c_r + H^-1 f_p with A_l + A_r + A_g = 1. Every store takes the level of the neighbour it is tied to more stiffly (left: S = 1) and a small
change: c_p = S c_l + (1 - S) c_r + B (c_l - c_r) - A_g (S c_l + (1 - S) c_r) + H^-1 f_p, B = A_l (1 - S) - A_r S. Forward the transpose of the same. Kept: B, G = A_g, H = H^-1.
"""
struct Diff{M,V,P}; A::BR.DenseRing; B::Array{M,3}; G::Array{M,3}; H::Array{P,3}; left::BitMatrix; v::Matrix{V}; end
Diff{M,V}(A, D0, E0) where {M,V} = Diff{M,V,M}(A, D0, E0)
function Diff{M,V,P}(A, D0, E0) where {M,V,P}      # P: number type of H, single where M is a half
    b, T = A.b, A.T; D, E = copy(D0), copy(E0); B, G, H = zeros(M, b, b, T), zeros(M, b, b, T), zeros(P, b, b, T); left = falses(b, T)
    inv_!(U) = (s = [1 / sqrt(max(abs(U[i, i]), 1e-300)) for i in 1:b]; Q = Symmetric(s .* U .* s'); e = 0.0; local F; while true; F = cholesky(Q + e * I; check=false); issuccess(F) && break; e = max(1e-14, 100e); end; Q = s .* inv(F) .* s'; (Q .+ Q') ./ 2)
    for gone in A.rounds, (p, l, r) in gone
        g, Kp, Kl = D[:, :, p], E[:, :, p], E[:, :, l]; U = g .+ Kp .+ Kl'; Hi = inv_!((U .+ U') ./ 2); Al, Ar, Ag = Hi * Kl', Hi * Kp, Hi * g; @views left[:, p] .= diag(Kl) .>= diag(Kp)
        for j in 1:b; B[:, j, p] .= left[j, p] ? .-view(Ar, :, j) : view(Al, :, j); end; G[:, :, p] .= Ag; H[:, :, p] .= Hi
        D[:, :, l] .+= Kl * Ag; D[:, :, r] .+= Kp' * Ag; E[:, :, l] .= Kl * Ar
    end
    z = A.rest[1]; Z = D[:, :, z]; d = diag(Z); H[:, :, z] .= inv_!([i == j ? Z[i, i] : (d[i] < d[j] ? Z[j, i] : Z[i, j]) for i in 1:b, j in 1:b]); return Diff{M,V,P}(A, B, G, H, left, zeros(V, b, T))
end
function solve1!(X::Diff{M,V}, _) where {M,V}      # one thread
    A = X.A; b = A.b; c(t) = view(X.v, :, t); w = zeros(V, b); f = [zeros(V, b) for _ in 1:1]
    for gone in A.rounds, (p, l, r) in gone
        cp, cl, cr = c(p), c(l), c(r); fill!(w, 0); plus!(w, view(X.B, :, :, p), cp, true); @inbounds for i in 1:b; cl[i] += w[i]; cr[i] -= w[i]; end
        fill!(w, 0); plus!(w, view(X.G, :, :, p), cp, true); @inbounds for i in 1:b; e = cp[i] - w[i]; X.left[i, p] ? (cl[i] += e) : (cr[i] += e); end
    end
    z = A.rest[1]; fill!(w, 0); plus!(w, view(X.H, :, :, z), c(z), false); c(z) .= w; d = f[1]
    for gone in Iterators.reverse(A.rounds), (p, l, r) in gone
        cp, cl, cr = c(p), c(l), c(r); fill!(w, 0); plus!(w, view(X.H, :, :, p), cp, false); @inbounds for i in 1:b; d[i] = cl[i] - cr[i]; end; plus!(w, view(X.B, :, :, p), d, false)
        @inbounds for i in 1:b; d[i] = X.left[i, p] ? cl[i] : cr[i]; end; plus!(w, view(X.G, :, :, p), d, false, -1); @inbounds for i in 1:b; cp[i] = d[i] + w[i]; end
    end
end
level(K, q, t) = BR.level_at(K.lp, K.stores[q], t)
"y <- the blocks' answer to b (levels: store, step); rings: the blocks as `Single`"
function blocks!(y, K, C, b, rings::Vector)
    T = K.lp.T; o = [G.o for G in K.regions]; BR.run_chunks(min(C.ntask, T), T) do t, _; for (j, X) in enumerate(rings), i in 1:X.A.b; X.v[i, t] = b[o[j]+i, t]; end; end
    BR.run_free((j, _) -> solve1!(rings[j], 1), min(C.ntask, length(rings)), length(rings))
    BR.run_chunks(min(C.ntask, T), T) do t, _; for (j, X) in enumerate(rings), i in 1:X.A.b; y[o[j]+i, t] = X.v[i, t]; end; end; return y
end
function blocks!(y, K, C, b, ::Nothing)
    T = K.lp.T; rings = [G for G in K.regions if G.ring !== nothing]
    BR.run_chunks(min(C.ntask, T), T) do t, _; for G in rings; A = G.ring; for i in 1:A.b; A.v[i, t] = b[G.o+i, t]; end; end; end
    BR.solve!(BR.DenseRing[G.ring for G in rings], C.ntask)
    BR.run_chunks(min(C.ntask, T), T) do t, _; for G in rings; A = G.ring; for i in 1:A.b; y[G.o+i, t] = A.v[i, t]; end; end; end
    BR.run_free(min(C.ntask, length(K.regions)), length(K.regions)) do i, _
        G = K.regions[i]; G.ring === nothing || return; J = G.tree; v = G.v; for j in eachindex(v); v[j] = b[G.o+J.q[j], J.t[j]]; end
        BR.solve_columns!(v, J.S, G.Lx); for j in eachindex(v); y[G.o+J.q[j], J.t[j]] = v[j]; end
    end
    return y
end
"Sy <- S y: one solve with the factor of every step"
function apply!(Sy, B, K, C, y)
    T = K.lp.T; ns = length(K.stores); walls = B.walls[]; B.y === y || copyto!(B.y, y)
    BR.run_free(min(C.ntask, T), T) do t, z; BR.stiffness!(view(B.h, :, t), B, K, C, t, z, nothing); isempty(walls) || @inbounds for q in 1:ns; B.h[q, t] += walls[K.stores[q], t] * (B.y[q, t] - B.y[q, t == T ? 1 : t + 1]); end; end
    BR.run_chunks(min(C.ntask, T), T) do t, _; s = t == 1 ? T : t - 1; @inbounds @simd for q in 1:ns; Sy[q, t] = B.lam[q, t] * B.y[q, t] + B.h[q, t] - B.h[q, s]; end; end
    return Sy
end
"the coarse chain in single precision: the factors of a ring with row sums, the solve as `solve!(::DenseRing)`"
struct Single; A::BR.DenseRing; D::Array{Float32,3}; E::Array{Float32,3}; F::Array{Float32,3}; v::Matrix{Float32}; end
Single(A) = (A.sums || error("a ring with row sums"); Single(A, Float32.(A.D), Float32.(A.E), Float32.(A.F), zeros(Float32, A.b, A.T)))
function solve1!(X::Single, nt)
    A = X.A; c(t) = view(X.v, :, t); each(f, L) = BR.run_free((i, _) -> f(L[i]), min(nt, length(L)), length(L))
    for (gone, keep) in zip(A.rounds, A.keep)
        each(gone) do (p, _, _); BLAS.trsv!('U', 'T', 'N', view(X.D, :, :, p), c(p)); end
        each(keep) do (k, before, after); before == 0 || BLAS.gemv!('T', 1f0, view(X.E, :, :, before), c(before), 1f0, c(k)); after == 0 || BLAS.gemv!('T', 1f0, view(X.F, :, :, after), c(after), 1f0, c(k)); end
    end
    U = view(X.D, :, :, A.rest[1]); BLAS.trsv!('U', 'T', 'N', U, c(A.rest[1])); BLAS.trsv!('U', 'N', 'N', U, c(A.rest[1]))
    for gone in Iterators.reverse(A.rounds); each(gone) do (p, l, r); BLAS.gemv!('N', 1f0, view(X.F, :, :, p), c(l), 1f0, c(p)); BLAS.gemv!('N', 1f0, view(X.E, :, :, p), c(r), 1f0, c(p)); BLAS.trsv!('U', 'N', 'N', view(X.D, :, :, p), c(p)); end; end
end
"y <- Z E^-1 Z' b"
function coarse!(y, B, C, b, single)
    A = B.ring; T = A.T; ns = size(b, 1); nt = min(C.ntask, T); v = single === nothing ? A.v : single.v
    BR.run_chunks(nt, T) do t, _; c = zeros(A.b); @inbounds for q in 1:ns; c[B.zone[q]] += B.Z[q, t] * b[q, t]; end; v[:, t] .= c; end
    single === nothing ? BR.solve!(A, C.ntask) : solve1!(single, C.ntask)
    BR.run_chunks(nt, T) do t, _; @inbounds for q in 1:ns; y[q, t] = B.Z[q, t] * v[B.zone[q], t]; end; end; return y
end
par(f, C, T) = BR.run_chunks((t, _) -> f(t), min(C.ntask, T), T)
pdot(a, b, C) = (T = size(a, 2); s = zeros(T); par(t -> (s[t] = dot(view(a, :, t), view(b, :, t))), C, T); sum(s))
"first part of `precondition!`: x <- H^-1 R_x, b <- R_l - G'x; no steps with full answers"
function start!(x, b, K, C, R)
    lp = K.lp; st = lp.step; T, nx, m0 = lp.T, lp.nx, length(st.a0); ns = length(K.stores); c = K.c; Ap, Ai, Av = st.Ap, st.Ai, st.Av
    BR.run_free(min(C.ntask, T), T) do t, _
        o, ou = (t - 1) * nx, (t - 1) * lp.mx; v = view(x, o+1:o+nx); v .= view(R, o+1:o+nx); r = BR.weights(K, C, t); X = K.tiny[t]
        X === nothing || for l in eachindex(X.a); X.y[l] = dot(view(X.U, :, l), v); end
        X === nothing || (BR.small_solve!(X.y, X.L); for (l, a) in enumerate(X.a), y in Ap[a]:Ap[a+1]-1; v[Ai[y]] -= Av[y] * X.y[l]; end); BR.solve_columns!(v, st.S, C.loc.steps[t].Lx)
        for q in 1:ns; s = 0.0; for (a, g) in K.g[q]; a <= m0 || continue; s += r[a]^2 / C.q[ou+a] * g * BR.row_dot(st, a, v); end; c[q, t] = s; end
        X === nothing && return; for (l, G) in enumerate(X.g), (q, g) in G; c[q, t] += g * X.y[l]; end
        for (l, a) in enumerate(X.a); X.s[l] = X.Di[l] * X.y[l] - BR.row_dot(st, a, v); end; BR.add_answers!(v, X.U, BR.small_solve!(X.s, X.L))
    end
    for t in 1:T, q in 1:ns; b[q, t] = R[level(K, q, t)] - c[q, t] + c[q, t == 1 ? T : t - 1]; end
end
"last part of `precondition!`: x <- x - H^-1 G l"
function follow!(x, K, C, l)
    lp = K.lp; st = lp.step; T, nx, m0 = lp.T, lp.nx, length(st.a0); ns = length(K.stores); Ap, Ai, Av = st.Ap, st.Ai, st.Av
    BR.run_free(min(C.ntask, T), T) do t, task
        o, ou = (t - 1) * nx, (t - 1) * lp.mx; b = view(K.V[task], 1:nx); fill!(b, 0.0); r = BR.weights(K, C, t); X = K.tiny[t]; u = t == T ? 1 : t + 1
        for q in 1:ns, (a, g) in K.g[q]; a <= m0 || continue; h = r[a]^2 / C.q[ou+a] * g * (l[q, t] - l[q, u]); for y in Ap[a]:Ap[a+1]-1; b[Ai[y]] += h * Av[y]; end; end
        BR.solve_columns!(b, st.S, C.loc.steps[t].Lx)
        if X !== nothing; for (j, a) in enumerate(X.a); s = -BR.row_dot(st, a, b); for (q, g) in X.g[j]; s += g * (l[q, t] - l[q, u]); end; X.s[j] = s; end; BR.add_answers!(b, X.U, BR.small_solve!(X.s, X.L)); end
        for i in 1:nx; x[o+i] -= b[i]; end
    end
end
"U and R of f, as `fresh` in solve!"
function fresh!(S, C, W, k, kap)
    m = length(C.r); BR.rowsw!(S.U, S, W, S.f, C.ntask); view(S.U, 1:m) .+= 2 .* S.pl.a0; for w in eachindex(S.hw); S.hw[w] == 0 || (S.U[m+w] += 2S.a0w[w]); end
    BR.residual!(S, C.r, C.q, kap, C.ntask); BR.wall_residual!(S, W, k, kap)
end
"one step of today's kind on the true residual, with the best length; returns the squared error it has seen (z.R / c)"
function repair!(S, C, W, k, kap)
    m = length(C.r); cc = 1 + 1 / kap; BR.precondition!(S.z, S.P, C, S.R); rz = dot(S.z, S.R) / cc; BR.rowsw!(S.d, S, W, S.z, C.ntask)
    pq = sum(a -> C.r[a]^2 / C.q[a] * S.d[a]^2, 1:m) + sum(w -> S.hw[w]^2 * S.d[m+w]^2, eachindex(S.hw); init=0.0); S.f .+= (rz / pq) .* S.z; fresh!(S, C, W, k, kap); return rz
end
"The solve on the levels. additive: one solve per iteration. repair: `repair!` once at the end. Returns iterations and seconds (whole, iterations only); S.f the answer"
function levels!(S, C, W, k, kap; additive=false, single=nothing, repair=false, rings=nothing)
    K = S.P; B = K.coarse; T = K.lp.T; ns = length(K.stores); cc = 1 + 1 / kap; z() = zeros(ns, T); b, y, Sy, w, Sw, p, Sp, l, x = z(), z(), z(), z(), z(), z(), z(), z(), zeros(length(S.f)); gains = Float64[]; done = false; t1 = 0.0
    parts = zeros(4)
    all_ = @elapsed begin
        S.f .= 2 .* S.ref; fresh!(S, C, W, k, kap); BR.precondition!(S.z, K, C, S.R; start=true); S.f .+= S.z ./ cc; fresh!(S, C, W, k, kap); start!(x, b, K, C, S.R); rz = 0.0
        t1 = @elapsed while true
            parts[1] += @elapsed blocks!(y, K, C, b, rings)
            if additive
                parts[2] += @elapsed coarse!(w, B, C, b, single); par(t -> (view(y, :, t) .+= view(w, :, t)), C, T); parts[3] += @elapsed apply!(Sy, B, K, C, y)
            else
                parts[3] += @elapsed apply!(Sy, B, K, C, y); par(t -> (view(Sw, :, t) .= view(b, :, t) .- view(Sy, :, t)), C, T); parts[2] += @elapsed coarse!(w, B, C, Sw, single); parts[4] += @elapsed apply!(Sw, B, K, C, w)
                par(t -> (view(y, :, t) .+= view(w, :, t); view(Sy, :, t) .+= view(Sw, :, t)), C, T)
            end
            new = pdot(y, b, C) / cc; new > 0 || break; be = rz == 0 ? 0.0 : new / rz; rz = new
            par(t -> (@views p[:, t] .= y[:, t] .+ be .* p[:, t]; @views Sp[:, t] .= Sy[:, t] .+ be .* Sp[:, t]), C, T); al = rz / pdot(p, Sp, C); push!(gains, al * rz); isfinite(al) || break
            par(t -> (@views l[:, t] .+= al .* p[:, t]; @views b[:, t] .-= cc * al .* Sp[:, t]), C, T)
            length(gains) > S.lag && sum(@view gains[end-S.lag+1:end]) < S.tol^2 && (done = true; break); length(gains) >= S.most && break
        end
        x ./= cc; follow!(x, K, C, l); S.f[1:K.lp.nx*T] .+= view(x, 1:K.lp.nx*T); for t in 1:T, q in 1:ns; S.f[level(K, q, t)] += l[q, t]; end; fresh!(S, C, W, k, kap); repair && repair!(S, C, W, k, kap)
    end
    return (; its=length(gains), done, seconds=all_, ms=1e3t1 / length(gains), parts=1e3 .* parts ./ length(gains), gains)
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[3:end]); d = deserialize(a[1]); R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); s = deserialize(a[2])
    G = gauss(lp, sys, PM, s, parse(Int, get(o, "zones", "64"))); C = G.C; S = G.cg; K = S.P; W = G.W; k = G.S.k; kap = (1 + G.alpha) / (1 - G.alpha); cc = 1 + 1 / kap; m = length(C.r)
    BR.step!(G); @printf("one round first: %d iterations\n", S.its); flush(stdout)
    C.round += 1; C.pass = 1; BR.refresh!(C); foreach(i -> BR.shift!(C, i), eachindex(C.shifts)); BR.auxiliaries!(G); BR.wall_energies!(S, C, W, k); BR.setup!(K, C, S.walls); BR.right_side!(G)
    all(isempty, K.Y) || error("steps with full answers"); tol = S.tol
    dist(f, g) = (e = f .- g; dd = zeros(length(S.d)); BR.rowsw!(dd, S, W, e, C.ntask); sqrt(cc * (sum(a -> C.r[a]^2 / C.q[a] * dd[a]^2, 1:m) + sum(w -> S.hw[w]^2 * dd[m+w]^2, eachindex(S.hw); init=0.0))))
    factor() = dot(S.f .- 2 .* C.x, S.R) / 2                 # log factor of the test of the round from the residual
    S.tol = tol / 100; BR.solve!(S, C, W, k, kap); exact = copy(S.f); @printf("tolerance %.3g; reference at a hundredth: %d iterations\n", tol, S.its); S.tol = tol
    single = Single(K.coarse.ring); A = K.coarse.ring; D, E, F, bad = factor_in(Float32, A, BR.KEEP[A]..., C.ntask); println("coarse chain factored in single: $bad of $(A.T) blocks pushed"); factored = Single(A, D, E, F, zeros(Float32, A.b, A.T))
    full = map(R -> ring_of(K, C, R), K.regions); each(f) = (Q = Vector{Any}(undef, length(full)); BR.run_free((i, _) -> (Q[i] = f(full[i])), C.ntask, length(full)); identity.(Q))
    F64, F32 = Float64, Float32; diff(M, V) = each(A -> Diff{M,V}(A, BR.KEEP[A]...)); old(M, V) = each(A -> Old{M,V}(A)); want(n) = !haskey(o, "arms") || n in split(o["arms"], ",")
    more = Any["coarse1f" => (; single=factored, repair=true)]; for (n, f) in ("blocks64" => () -> old(F64, F64), "blocks32v64" => () -> old(F32, F64), "blocks32" => () -> old(F32, F32), "diff64" => () -> diff(F64, F64), "diff32v64" => () -> diff(F32, F64), "diff32" => () -> diff(F32, F32)); want(n) && push!(more, n => (; single, rings=f(), repair=true)); end
    want("diff16") && push!(more, "diff16" => (; single, rings=each(A -> Diff{Float16,F64,F32}(A, BR.KEEP[A]...)), repair=true)); want("coarse16") && push!(more, "coarse16" => (; single=Diff{Float16,F64,F32}(A, BR.KEEP[A]...), repair=true))
    arms = ["now" => nothing, "levels" => (;), "additive" => (; additive=true), "single" => (; single), "levels+repair" => (; repair=true), "single+repair" => (; single, repair=true), more...]; haskey(o, "arms") && filter!(x -> x[1] in split(o["arms"], ","), arms); T_, W_ = (Dict(n => Float64[] for (n, _) in arms) for _ in 1:2)
    for pass in 0:parse(Int, get(o, "solves", "3")), (n, w) in arms
        fill!(S.time, 0.0); if w === nothing
            sec = @elapsed BR.solve!(S, C, W, k, kap); out = (; its=S.its, done=true, seconds=sec, ms=1e3sum(S.time[2:3]) / S.its, parts=1e3 .* S.time[2:3] ./ S.its, gains=copy(S.gains)); else; out = levels!(S, C, W, k, kap; w...); end
        pass == 0 || (push!(T_[n], out.ms); push!(W_[n], out.seconds)); pass <= 1 || continue; f = copy(S.f); r = copy(S.R)
        @printf("%-13s pass %d: %d iterations, finished %s; %.2f s, %.1f ms per iteration, parts %s; distance to the reference %.3g, log factor of the residual %.3g", n, pass, out.its, out.done, out.seconds, out.ms, string(round.(out.parts; digits=1)), dist(f, exact), factor())
        BR.precondition!(S.z, K, C, r); z = S.z; nl = lp.nx * lp.T; @printf(", z.R %.3g (steps' coordinates %.3g)\n", dot(z, r) / cc, dot(view(z, 1:nl), view(r, 1:nl)) / cc); flush(stdout)
    end
    for (n, _) in arms; @printf("%-13s median %.1f ms per iteration (%s), factor %.2f; whole solve %.2f s, factor %.2f\n", n, isempty(T_[n]) ? NaN : median(T_[n]), join(round.(T_[n]; digits=1), " "), isempty(T_[n]) ? NaN : median(T_["now"]) / median(T_[n]), isempty(W_[n]) ? NaN : median(W_[n]), isempty(W_[n]) ? NaN : median(W_["now"]) / median(W_[n])); end
end
main(ARGS)
