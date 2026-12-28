# The solve of one round on the GPU: `load` brings a file of export.jl into the layout of the kernels, `solve!` is `solve!` of barrier/src/cg.jl with the preconditioner `precondition!` there.
# Everything is a matrix with the time step as its second index: vectors x (the step's nx coordinates, then the levels of the ns stores at its start), limits (mx, then per store lower, upper limit and wall).
using CUDA, CUDSS, LinearAlgebra, SparseArrays, Serialization, Printf, Statistics
include("passes.jl"); include("kernels.jl"); include("cudss_steps.jl")
transposed(M, n) = (l = [Tuple{Int,Float64}[] for _ in 1:n]; for a in 1:length(M.p)-1, p in M.p[a]:M.p[a+1]-1; push!(l[M.i[p]], (a, M.v[p])); end; rows_of(l))
rows_of(l) = (; p=cumsum([1; length.(l)]), i=Int[x[1] for r in l for x in r], v=Float64[x[2] for r in l for x in r])
pick(M, which) = rows_of([[(M.i[p], M.v[p]) for p in M.p[a]:M.p[a+1]-1] for a in which])
gpu(M::NamedTuple) = map(gpu, M); gpu(x::AbstractArray{<:Integer}) = CuArray(Int32.(x)); gpu(x::Array{Int16}) = CuArray(x); gpu(x::Array{Bool}) = CuArray(x); gpu(x::Array{Float64}) = CuArray(x); gpu(x) = x
"the rounds of cyclic reduction down to one step, as in `DenseRing`: gone (p, before, after), keep (k, gone before, gone after)"
function ring_rounds(T)
    ring = collect(1:T); gone, keep = Matrix{Int}[], Matrix{Int}[]
    while length(ring) > 1; n = length(ring); push!(gone, reduce(hcat, [[ring[i], ring[i-1], ring[mod1(i + 1, n)]] for i in 2:2:n])); push!(keep, reduce(hcat, [[ring[i], i == 1 ? (iseven(n) ? ring[n] : 0) : ring[i-1], i == n ? 0 : ring[i+1]] for i in 1:2:n])); ring = ring[1:2:n]; end
    return gone, keep, ring[1]
end
"Chains (o, b, D: U, E, F) as one: full blocks of the largest size, smaller ones side by side in one block, single stores apart. slot: store -> row. inverse: H^-1 = U^-1 U'^-1, U^-1 E, U^-1 F in place of U, E, F"
function join_rings(R, T; inverse)
    b = maximum(r -> r.b, R); at = Dict{Int,Tuple{Int,Int}}(); room = Int[]; single = 0; slot = zeros(Int, sum(r -> r.b, R))
    for i in sortperm(R; by=r -> -r.b)
        r = R[i]; if r.b == 1 && b > 1; single += 1; at[i] = (0, single); continue; end; k = something(findfirst(>=(r.b), room), 0); k == 0 && (push!(room, b); k = length(room)); at[i] = (k, b - room[k]); room[k] -= r.b
    end
    nb = length(room); H, E, F = (zeros(b, b, nb, T) for _ in 1:3); H1, E1, F1 = (zeros(single, T) for _ in 1:3); for k in 1:nb, j in 1:b; H[j, j, k, :] .= 1; end
    last_ = ring_rounds(T)[3]; bad = zeros(T); jobs = [(i, t) for i in eachindex(R) for t in 1:T]
    Threads.@threads for (i, t) in jobs
        r = R[i]; k, o = at[i]; U = UpperTriangular(r.D[:, :, t]); X, Y = r.E[:, :, t], r.F[:, :, t]; t == last_ && (fill!(X, 0.0); fill!(Y, 0.0))
        if inverse; V = inv(U); X = V * X; Y = V * Y; V = V * V'; else; V = Matrix(U); end
        if k == 0; H1[o, t], E1[o, t], F1[o, t] = V[1], X[1], Y[1]; else; J = o+1:o+r.b; H[J, J, k, t] .= V; E[J, J, k, t] .= X; F[J, J, k, t] .= Y; end
    end
    for (i, r) in enumerate(R); k, o = at[i]; for j in 1:r.b; slot[r.o+j] = k == 0 ? b * nb + o : (k - 1) * b + o + j; end; end
    return (; b, nb, n1=single, H, E, F, H1, E1, F1), slot
end
"d: what export.jl wrote. What does what: inverse: the chains by inverses (`join_rings`) or triangular solves; blocks, coarse: :own kernels or :cublas; steps: :own passes with the CPU's factors or :cudss with factors of its own, in batches of `chunk` steps;
products: :own kernels or :cusparse, the matrix of the limits as one sparse matrix, and its transpose. Returns the problem on the GPU, functions between the CPU's order of a vector and this one, and the seconds of the set-up here and of the copies"
function load(d; inverse=true, blocks=:own, coarse=:own, steps=:own, products=:own, chunk=d.dims.T)
    (; T, nx, mx, ns, m0, r) = d.dims; L = nx * T; back = invperm(d.stores); t0 = time()
    vec_(x) = [reshape(x[1:L], nx, T); permutedims(reshape(x[L+1:end], T, ns))[d.stores, :]]; cpu(X) = (Y = Array(X); [vec(Y[1:nx, :]); vec(permutedims(Y[nx+1:end, :][back, :]))])
    # a wall with sign s: s U and s b in place of U and b, so that its row of A is x[t+1] - x[t] for every store
    lim(x, w) = (y = reshape(x[mx*T+1:end], 2, T, ns); [reshape(x[1:mx*T], mx, T); permutedims(y[1, :, d.stores]); permutedims(y[2, :, d.stores]); w[d.stores, :]])
    hw, sw, aw = (d.walls[:, :, i] for i in 1:3); sg = sign.(hw); g = lim(d.r ./ sqrt.(d.q), abs.(hw)); b = lim(2 .* sqrt.(d.q) .+ 2 .* d.s ./ d.kap, sg .* (2sqrt(d.k) .+ 2 .* sw ./ d.kap)); a0 = lim(d.a0, sg .* aw)
    here(i) = i <= nx ? i : i <= nx + ns ? nx + back[i-nx] : nx + ns + back[i-nx-ns]; A = (; d.rows.p, i=here.(d.rows.i), d.rows.v); At = transposed(A, nx + 2ns); G = (; d.g.p, d.g.i, d.g.v); users = transposed(G, mx); w = d.rw .^ 2 ./ reshape(d.q[1:mx*T], mx, T)
    on = d.on; pos = zeros(Int, mx); pos[on] .= eachindex(on); Ast = (; p=d.step.Ap, i=d.step.Ai, v=d.step.Av); Aon = pick(Ast, on); Gq = rows_of([[(pos[G.i[p]], G.v[p]) for p in G.p[q]:G.p[q+1]-1 if pos[G.i[p]] > 0] for q in 1:ns])
    own = d.wallk[d.stores, :]; for q in 1:ns, p in G.p[q]:G.p[q+1]-1; a = G.i[p]; pos[a] > 0 && continue; users.p[a+1] - users.p[a] == 1 || error("limit $a: several stores and no coordinate"); own[q, :] .+= w[a, :] .* G.v[p]^2; end
    F, B = tables.(passes(d.step)); isdiag = falses(length(d.step.Li)); isdiag[d.step.Lp[1:nx]] .= true; strip(X) = (; X.n, X.w, X.at, X.sums, X.start, X.count, X.idx)
    n = zeros(Int, T); at = zeros(Int, T); lat = zeros(Int, T); o = ol = 0; for x in d.tiny; n[x.t] = length(x.a); at[x.t] = o; lat[x.t] = ol; o += n[x.t]; ol += n[x.t]^2; end; maximum(n) <= NL || error("more than $NL capped limits in a step"); cat_(f, z) = isempty(d.tiny) ? z : reduce(hcat, [f(x) for x in d.tiny])
    Y = (; n, at, lat, a=vec(cat_(x -> x.a', zeros(Int, 1, 0))), Di=vec(cat_(x -> x.Di', zeros(1, 0))), L=vec(cat_(x -> vec(x.L)', zeros(1, 0))), U=cat_(x -> x.U, zeros(nx, 0)), X=cat_(x -> permutedims(x.X[:, 1:ns]), zeros(ns, 0)))
    R, slot = join_rings(d.rings, T; inverse); Rc, sc = join_rings([(; o=0, d.coarse.b, d.coarse.D, d.coarse.E, d.coarse.F)], T; inverse); sc == 1:r || error("order of the coarse chain"); gone, keep, rest = ring_rounds(T)
    byzone = [Tuple{Int,Float64}[] for _ in 1:r]; for q in 1:ns; push!(byzone[d.coarse.zone[q]], (q, 1.0)); end; Fv, Bv = steps == :own ? (gather(F.from, d.Lx, isdiag), gather(B.from, d.Lx, isdiag)) : (zeros(0, 0), zeros(0, 0)); setup = time() - t0
    S = (; T, nx, mx, ns, no=length(on), rows=A, cols=pick(At, 1:nx+ns), next=pick(At, nx+ns+1:nx+2ns), A=Ast, Aon, Acol=transposed(Aon, nx), Gq, Ga=pick(users, on), users, F=strip(F), B=strip(B), Fv, Bv)
    host = (; S, Y, R, Rc, C=(; list=rows_of(byzone), d.coarse.Z, d.coarse.lam, d.coarse.zone), gone, keep, slot, w=w[on, :], own, g, b, a0, bc=vec_(d.bc), ref=vec_(d.ref)); ids(M) = map(gpu, M)
    copy_ = CUDA.@elapsed (P = map(x -> x isa Vector{Matrix{Int}} ? ids(x) : gpu(x), host)); z(n) = CUDA.zeros(Float64, n, T); nl = mx + 3ns
    work = (; x=nx + ns, V=z(R.b * R.nb + R.n1), Vc=z(r), X=z(blocks == :cublas ? R.b * R.nb + R.n1 : 0), Xc=z(coarse == :cublas ? r : 0), v=z(steps == :cudss ? nx : 0), yt=z(steps == :cudss ? NL : 0), u=z(steps == :cudss ? length(on) : 0), c=z(ns), rb=z(ns), y=z(ns), h=z(ns), red=CUDA.zeros(Float64, T), hr=zeros(T), f=z(nx + ns), R=z(nx + ns), p=z(nx + ns), z=z(nx + ns), U=z(nl), e=z(nl), d=z(nl)); size_(x) = x isa NamedTuple ? sum(size_, x; init=0) : x isa AbstractArray{<:AbstractArray} ? sum(sizeof, x; init=0) : x isa AbstractArray ? sizeof(x) : 0
    list(A, V, X) = pointers(A, V, inverse ? X : V, gone, keep, rest); q = (; R=blocks == :cublas ? list(P.R, work.V, work.X) : nothing, Rc=coarse == :cublas ? list(P.Rc, work.Vc, work.Xc) : nothing)
    K = steps == :cudss ? StepSolver(d; chunk) : nothing; M = products == :cusparse ? limits_matrix(A, nx, ns, mx, T) : nothing
    return merge(P, (; work, rest, inverse, blas=q, K, M, d.tol, d.lag, d.anew, d.most, c=1 + 1 / d.kap)), vec_, cpu, lim, (; setup, copy=copy_, bytes=map(size_, (; steps=(; Fv, Bv), capped=Y, blocks=R, coarse=Rc, limits=(; g, b, a0), rest=(; host.w, own, host.bc, host.ref, d.coarse.Z, d.coarse.lam), work)))
end

"the matrix of the limits (rows and columns as in the kernels) and its transpose for cuSPARSE, whose products with a transposed matrix are slow"
function limits_matrix(A, nx, ns, mx, T)
    ml, n = mx + 3ns, nx + ns; I, J, V = Int32[], Int32[], Float64[]; put(a, i, v) = (push!(I, a); push!(J, i); push!(V, v))
    for t in 1:T; o, c = ml * (t - 1), n * (t - 1); c2 = t == T ? 0 : n * t
        for a in 1:mx, p in A.p[a]:A.p[a+1]-1; i = A.i[p]; put(o + a, i <= n ? c + i : c2 + i - ns, A.v[p]); end; for q in 1:ns; put(o + mx + q, c + nx + q, 1.0); put(o + mx + ns + q, c + nx + q, -1.0); put(o + mx + 2ns + q, c2 + nx + q, 1.0); put(o + mx + 2ns + q, c + nx + q, -1.0); end; end
    csr_(I, J, m, n) = (C = sparse(J, I, V, n, m); CUDA.cuSPARSE.CuSparseMatrixCSR{Float64,Int32}(CuVector{Int32}(C.colptr), CuVector{Int32}(C.rowval), CuVector{Float64}(C.nzval), (m, n))); return (; A=csr_(I, J, ml * T, n * T), At=csr_(J, I, n * T, ml * T))
end

# ---- the clock: with a Dict every part is timed by itself, the GPU synchronised before and after; without (nothing) no synchronisation
part(f, ::Nothing, name) = f()
part(f, D::Dict, name) = (CUDA.synchronize(); t = time_ns(); f(); CUDA.synchronize(); D[name] = get(D, name, 0.0) + 1e-6 * (time_ns() - t); nothing)      # ms
flat(f, n, a...) = (@cuda threads=256 blocks=cld(n, 256) f(a...); nothing)
total(W) = (copyto!(W.hr, W.red); sum(W.hr))               # sum over the steps, on the CPU: always the same order
function chain!(V, A, P)
    n = A.b * A.nb + A.n1; s = 24n; v = Val(P.inverse)
    for q in eachindex(P.gone); P.inverse || @cuda threads=n blocks=size(P.gone[q], 2) shmem=s ring_gone!(V, A, P.gone[q]); @cuda threads=n blocks=size(P.keep[q], 2) shmem=s ring_down!(V, A, P.keep[q]); end
    @cuda threads=n shmem=s ring_rest!(V, A, P.rest, v); for q in reverse(eachindex(P.gone)); @cuda threads=n blocks=size(P.gone[q], 2) shmem=s ring_up!(V, A, P.gone[q], v); end; return
end
"""
The same chain by cuBLAS, for comparison: lists of pointers per round, made once (the wrappers of CUDA.jl make them in every call, one view per matrix). Single stores stay with the kernels above.
P.inverse: only products, H V + F V_l + E V_r, the answers in X beside V so that nothing is overwritten that is still read; else `trsm` with one column for U'^-1 and U^-1, all in V.
"""
function pointers(A, V, X, gone, keep, rest)
    b, nb = A.b, A.nb; T = size(V, 2); at(M, k, p) = pointer(M) + 8 * b * b * ((k - 1) + nb * (p - 1)); v(M, k, p) = pointer(M) + 8 * (b * (k - 1) + size(M, 1) * (p - 1))
    list(f, ps) = CuArray([reinterpret(Ptr{Float64}, f(k, p)) for k in 1:nb for p in ps])
    down = map(gone, keep) do g, q; e = [(q[1, i], q[2, i]) for i in axes(q, 2) if q[2, i] > 0]; f = [(q[1, i], q[3, i]) for i in axes(q, 2) if q[3, i] > 0]
        two(M, z) = (; n=nb * length(z), M=list((k, x) -> at(M, k, x[2]), z), x=list((k, x) -> v(V, k, x[2]), z), y=list((k, x) -> v(V, k, x[1]), z)); (; E=two(A.E, e), F=two(A.F, f)); end
    up = map(gone) do g; c = [Tuple(g[:, i]) for i in axes(g, 2)]
        (; n=nb * length(c), H=list((k, x) -> at(A.H, k, x[1]), c), F=list((k, x) -> at(A.F, k, x[1]), c), E=list((k, x) -> at(A.E, k, x[1]), c), v=list((k, x) -> v(V, k, x[1]), c), l=list((k, x) -> v(X, k, x[2]), c), r=list((k, x) -> v(X, k, x[3]), c), y=list((k, x) -> v(X, k, x[1]), c)); end
    return (; b, down, up, last=(; n=nb, H=list((k, p) -> at(A.H, k, p), [rest]), v=list((k, p) -> v(V, k, p), [rest]), y=list((k, p) -> v(X, k, p), [rest])))
end
gemv_(tr, b, M, x, beta, y, n) = (cuBLAS.cublasDgemvBatched_64(cuBLAS.handle(), tr, b, b, 1.0, M, b, x, 1, beta, y, 1, n); nothing)
trsm_(tr, b, U, x, n, ld) = (cuBLAS.cublasDtrsmBatched_64(cuBLAS.handle(), 'L', 'U', tr, 'N', b, 1, 1.0, U, b, x, ld, n); nothing)
"returns where the answer is"
function chain_blas!(V, X, A, P, Q)
    b = A.b; ld = size(V, 1); s = 24 * A.n1; alone = A.n1 > 0; vl = Val(P.inverse); one_ = (; b=1, nb=0, A.n1, A.H, A.E, A.F, A.H1, A.E1, A.F1); V1 = alone ? view(V, b*A.nb+1:ld, :) : V
    for q in eachindex(P.gone)
        P.inverse || trsm_('T', b, Q.up[q].H, Q.up[q].v, Q.up[q].n, ld); d = Q.down[q]; d.E.n > 0 && gemv_('T', b, d.E.M, d.E.x, 1.0, d.E.y, d.E.n); d.F.n > 0 && gemv_('T', b, d.F.M, d.F.x, 1.0, d.F.y, d.F.n)
        alone && (P.inverse || @cuda threads=A.n1 blocks=size(P.gone[q], 2) shmem=s ring_gone!(V1, one_, P.gone[q]); @cuda threads=A.n1 blocks=size(P.keep[q], 2) shmem=s ring_down!(V1, one_, P.keep[q]))
    end
    e = Q.last; P.inverse ? gemv_('N', b, e.H, e.v, 0.0, e.y, e.n) : (trsm_('T', b, e.H, e.v, e.n, ld); trsm_('N', b, e.H, e.v, e.n, ld)); alone && @cuda threads=A.n1 shmem=s ring_rest!(V1, one_, P.rest, vl)
    for q in reverse(eachindex(P.gone))
        u = Q.up[q]; P.inverse && gemv_('T', b, u.H, u.v, 0.0, u.y, u.n); gemv_('N', b, u.F, u.l, 1.0, u.y, u.n); gemv_('N', b, u.E, u.r, 1.0, u.y, u.n); P.inverse || trsm_('N', b, u.H, u.v, u.n, ld)
        alone && @cuda threads=A.n1 blocks=size(P.gone[q], 2) shmem=s ring_up!(V1, one_, P.gone[q], vl)
    end
    alone && P.inverse && (view(X, b*A.nb+1:ld, :) .= V1); return P.inverse ? X : V
end
"the chain by the kernels or by cuBLAS; returns where the answer is"
solve_chain!(V, A, P, Q, X) = Q === nothing ? (chain!(V, A, P); V) : chain_blas!(V, X, A, P, Q)
"z = P^-1 R; leaves z.R per step in work.red. start: the coarse space in place of the blocks"
function precondition!(z, P, R; start=false, clock=nothing)
    (; S, Y, C, work) = P; (; V, Vc, c, rb, y, h, red) = work; T, ns = S.T, S.ns; m = 8 * (S.nx + NL + 1 + S.no + ns + 3NL)
    lib = P.K !== nothing; (; v, yt, u) = work; around(f) = part(f, clock, "steps, around the solves"); by_library() = part(() -> steps_solve!(v, P.K, v), clock, "steps, solves")      # in place
    if lib; around(() -> @cuda threads=NL blocks=T shmem=m before_first!(v, yt, R, S, Y)); by_library(); around(() -> @cuda threads=NL blocks=T shmem=m after_first!(z, c, v, yt, P.w, S, Y))
    else; part(clock, "steps 1") do; @cuda threads=NL blocks=T shmem=m first!(z, c, R, P.w, S, Y); end; end
    part(clock, "blocks") do; @cuda threads=ns blocks=T ring_side!(V, rb, R, c, P.slot, S.nx, T); start || (A = solve_chain!(V, P.R, P, P.blas.R, work.X); @cuda threads=ns blocks=T ring_take!(y, A, P.slot)); end
    if lib && !start; around(() -> @cuda threads=NL blocks=T shmem=m before_levels!(v, u, y, P.w, S)); by_library(); around(() -> @cuda threads=NL blocks=T shmem=m after_stiffness!(h, v, u, y, P.w, P.own, S, Y)); end
    start || lib || part(clock, "steps 2") do; @cuda threads=NL blocks=T shmem=m stiffness!(h, y, P.w, P.own, S, Y); end
    part(clock, "coarse chain") do; @cuda threads=size(Vc, 1) blocks=T coarse_side!(Vc, rb, y, h, C, start, T); A = solve_chain!(Vc, P.Rc, P, P.blas.Rc, work.Xc); @cuda threads=ns blocks=T coarse_add!(y, A, C, start); end
    if lib; around(() -> @cuda threads=NL blocks=T shmem=m before_levels!(v, u, y, P.w, S)); by_library(); around(() -> @cuda threads=NL blocks=T shmem=m after_last!(z, v, y, R, S, Y, red))
    else; part(clock, "steps 3") do; @cuda threads=NL blocks=T shmem=m last!(z, y, R, P.w, S, Y, red); end; end; return z
end
"d = A p, and the sum of (g d)^2"
function multiply!(d, P, p); S = P.S; P.M === nothing || (mul!(vec(d), P.M.A, vec(p)); return d); @cuda threads=NL blocks=S.T shmem=8*(S.nx+2S.ns+NL) product!(d, p, P.g, S, P.work.red); return d; end
square(P, d) = P.M === nothing ? total(P.work) : mapreduce((g, x) -> (g * x)^2, +, P.g, d)
function residual!(R, P, e); S = P.S; P.M === nothing || (mul!(vec(R), P.M.At, vec(e)); axpy!(-2.0, P.bc, R); return R); @cuda threads=NL blocks=S.T shmem=8S.mx forces!(R, e, P.bc, S); return R; end
"U and R from f itself"
function fresh!(P); W = P.work; multiply!(W.U, P, W.f); W.U .+= 2 .* P.a0; W.d .= 0; flat(move!, length(W.U), W.U, W.e, W.d, P.g, P.b, 0.0, P.c); residual!(W.R, P, W.e); return; end
"one iteration after the preconditioner: p, A p, the step, the residual. Returns the gain"
function advance!(P, new, rz; clock=nothing)
    W = P.work; b = rz == 0 ? 0.0 : new / rz; al = Ref(0.0); n, m = length(W.p), length(W.U)
    part(clock, "vectors") do; flat(step_up!, n, W.p, W.z, b, 1.0); end; part(clock, "product") do; multiply!(W.d, P, W.p); end; part(clock, "vectors") do; al[] = new / square(P, W.d); end
    part(clock, "vectors") do; flat(step_up!, n, W.f, W.p, 1.0, al[]); flat(move!, m, W.U, W.e, W.d, P.g, P.b, al[], P.c); end; part(clock, "product") do; residual!(W.R, P, W.e); end; return al[] * new
end
function solve!(P; clock=nothing)
    W = P.work; W.f .= 2 .* P.ref; fresh!(P); precondition!(W.z, P, W.R; start=true); W.f .+= W.z ./ P.c; fresh!(P); W.p .= 0; gains = Float64[]; rz = 0.0; base = turns = 0; done = made = false
    while length(gains) < P.most
        precondition!(W.z, P, W.R; clock); new = Ref(0.0); part(clock, "vectors") do; new[] = total(W) / P.c; end; new[] > 0 || break
        push!(gains, advance!(P, new[], rz; clock)); made = false; rz = new[]; l = length(gains) - base; isfinite(gains[end]) || break
        if l > P.lag && sum(@view gains[end-P.lag+1:end]) < P.tol^2
            ok = true; if turns < P.anew; copyto!(W.d, W.U); D = copy(W.d); fresh!(P); made = true; ok = P.c * sum((P.g .* (D .- W.U)) .^ 2) <= 10 * P.tol^2; end      # `near` of cg.jl
            ok && (done = true; break); turns += 1; rz = 0.0; base = length(gains)
        end
    end
    made || fresh!(P); return (; its=length(gains), turns, done, gains)
end
"options of `load` from the command line"
parse_how(a) = (o = Dict(split(z, "="; limit=2) for z in a); (; inverse=get(o, "inverse", "true") == "true", (k => Symbol(get(o, string(k), "own")) for k in (:blocks, :coarse, :steps, :products))..., (haskey(o, "chunk") ? (; chunk=parse(Int, o["chunk"])) : (;))...))
