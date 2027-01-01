# The set-up of the preconditioner for a round, and conjugate gradients on the levels alone.
"""
What the solver keeps on the GPU between rounds, and `pool`, memory that one part after the other uses:
  the variables of a round (`thin!`);
  the set-up: the factors by position L, then `mk`: the weights with caps wc and what else the factorisation needs, in the same place the energies in double of the blocks, then those of the coarse chain, and after them `room` for what is made in pieces;
  the solve: its vectors `v`, those of the chains, the forces `u` of the groups where they do not fit into shared memory, then the products of the layers K, made from L at the very end of the set-up. So L is gone once a solve has begun.
"""
mutable struct Solver{P,W}
    P::P; L::CuMatrix{Float64}; wc::CuMatrix{Float64}; wm::CuMatrix{Float64}; Q::CuMatrix{Float64}; info::CuMatrix{Int32}      # factors by position, weights with caps by limit and by merged row; Q: the numbers of the groups
    K::NamedTuple; Y::NamedTuple; own::CuMatrix{Float64}; own2::CuMatrix{Float64}; lam::CuMatrix{Float64}; Z::CuMatrix{Float64}      # K: the products along the lanes; Y: capped limits; own2: energy of every store alone, walls included
    blocks::Ring; coarse::Ring; pool::CuVector{Float64}; mk::NamedTuple
    v::NamedTuple; u::W; part::CuVector{Float64}; host::Vector{Float64}      # vectors of the levels and of all coordinates; sums per step
    time::Dict{String,Float64}; notes::Dict{Symbol,Any}
end
"arrays one after the other in the memory A from number `at` on: take(F, dims...). A nothing: only counts. Nobody clears it"
mutable struct Taker{A}; a::A; at::Int; end
function (q::Taker)(F, d...); o = q.at; q.at += cld(prod(d) * sizeof(F), 8); q.a === nothing && return nothing; q.at <= length(q.a) || error("memory of the work arrays"); return unsafe_wrap(CuArray, reinterpret(CuPtr{F}, pointer(q.a) + 8o), d); end
const TABLES = 128                                         # steps at a time whose products of the layers are made
"What stands where in the pool, by functions of a `Taker`, and its size: after the factors (l numbers) one after the other what `factor_steps!`, `block_energies!`, `coarse_matrix!` need, up to first_, then `room`; the solve's vectors up to after_, then the products of the layers. With the coarse chain in single its matrices, idle until its own factorisation, hold a third of the energies (C)"
function layout(P::Problem)
    (; T, Th, nx, mx, ns, m0, r, ml, b, nb, n1) = P.dims; o = P.opts; S = P.S; X = S.X; D = Float64; m = P.M.n + NL + nx; w = length(S.G.code) + P.M.n + 2length(P.C.rows.row) + 8
    count_(f...) = (q = Taker(nothing, 0); foreach(g -> g(q), f); q.at); most = 256                      # most: capped limits of a step for which the shared memory below is counted
    forfactor(q) = (; wc=q(D, m0, T), D=q(D, nx, T), low=8 * (NL + nx) + 4nx > 48 * 1024 ? q(D, nx, T) : nothing); forblocks(q) = (; K=o.diff ? q(D, b, b, nb, T) : nothing, g=o.diff ? q(D, b, b, nb, Th) : nothing, K1=q(D, n1, T), g1=q(D, n1, Th)); forcoarse(q) = (; K=q(D, r, r, T), g=q(D, r, r, Th), C=o.mixed ? nothing : q(D, r, r, T))
    far = 8 * (max(X.nv, ns) + P.N.ng + 256 + 2most) > o.shared * 1024; forsolve(q) = (; v=(; (k => q(D, ns, Th) for k in (:b, :y, :Sy, :w, :h, :p, :Sp, :l, :c, :up))..., (k => q(D, nx + ns, Th) for k in (:f, :R, :z, (o.two ? (:lo,) : ())...))..., e=q(D, ml, min(T, 2048))), u=far ? q(D, P.N.ng, T) : nothing); fortables(q) = (; F=q(D, length(X.F.from), T), B=q(D, length(X.B.from), T), x=q(D, nx, T))
    l = S.nnz * T; first_ = l + maximum(count_, (forfactor, forblocks, forcoarse)); room = max(ceil(Int, o.room * 1e9 / 8), max(b, 2r) * m + w); after_ = max(count_(forsolve) + 3Th * (b * nb + n1 + r) + 64, l + X.n * min(T, TABLES)); solve = after_ + count_(fortables)
    return (; forfactor, forblocks, forcoarse, forsolve, fortables, l, first_, after_, setup=first_ + room, solve, n=max(first_ + room, solve))
end
function Solver(P::Problem)
    (; T, Th, Ta, nx, mx, ns, m0, r, b, nb, n1) = P.dims; o = P.opts; z(n...) = CUDA.zeros(Float64, n...); S = P.S; order = (; P.host.gone, P.host.keep, P.host.rest, P.host.link); D = Float64; ownC = o.Tf === o.Tc && !o.mixed; Q = layout(P); (; l, first_, after_) = Q
    chains(q) = (Ring{o.diff ? Float32 : D,D}(b, nb, n1, Th, order, q; library=false, o.diff), o.mixed ? Ring{Float32,D}(r, 1, 0, Th, order, q; library=false, diff=true) : Ring{o.Tc,o.Tc}(r, 1, 0, Th, order, q; library=true))
    pool = CuVector{D}(undef, Q.n); q = Taker(pool, 0); (; v, u) = Q.forsolve(q); blocks, coarse = chains(q); q.at <= after_ || error("vectors of the solve")
    room_ = unsafe_wrap(CuArray, pointer(pool, first_ + 1), length(pool) - first_); A = Q.forfactor(Taker(pool, l)); B = Q.forblocks(Taker(pool, l)); C = Q.forcoarse(Taker(pool, l)); o.mixed && (C = merge(C, (; C=lent(coarse)))); ng = cld(n1, b)
    mk = (; A.D, A.low, C..., B.K1, B.g1, coarse=ownC ? RingWork(coarse, room_) : RingWork(coarse, room_, reshape(C.K, r, r, 1, T), reshape(C.g, r, r, 1, Th)), blocks=o.diff ? RingWork(blocks, room_, B.K, B.g) : RingWork(blocks, room_), room=room_, bad=CUDA.zeros(Bool, nb + ng, T), diag=z(r, 3, T), glam=z(r, Th), stiff=CUDA.zeros(Int32, T))
    return Solver(P, Taker(pool, 0)(D, S.nnz, T), A.wc, z(P.M.n, T), z(P.N.n, T), CUDA.zeros(Int32, 3, T), Q.fortables(Taker(pool, after_)), (;), z(ns, T), z(ns, Th), z(ns, T), z(ns, Th), blocks, coarse, pool, mk, v, u, z(T), zeros(Ta), Dict{String,Float64}(), Dict{Symbol,Any}())
end
"""
GB on the card, by array, that a solver of the problem will take, before it is made. capped: capped limits per step, known only when the weights are; the default, by the square of the stores, was measured with `digits` = 10 (129 stores 0.1, 631 0.8, 3 664 at one, three and 24 hours 12 to 25), and their arrays keep a fifth to spare. The pool counts once: the larger of what set-up and solve need.
"""
function needs(P::Problem; capped=2e-6 * P.dims.ns^2)
    (; T, ns, r, b, nb, n1) = P.dims; o = P.opts; Q = layout(P); g(n) = 8n * T / 1e9; D = Float64
    return (; tables=bytes((P.S, P.M, P.N, P.E, P.C, P.G, P.V)) / 1e9, weights=g(P.M.n + P.N.n), levels=g(4ns + 4r + 5), capped=1.2g((ns + capped) * capped), blocks=ring_gb(o.diff ? Float32 : D, D, b, nb, n1, T), coarse=o.mixed ? ring_gb(Float32, D, r, 1, 0, T) : ring_gb(o.Tc, o.Tc, r, 1, 0, T), pool=8Q.n / 1e9),
           (; setup=8Q.setup / 1e9, factors=8Q.l / 1e9, energies=8(Q.first_ - Q.l) / 1e9, room=8(Q.setup - Q.first_) / 1e9, solve=8Q.solve / 1e9, vectors=8Q.after_ / 1e9, products=8(Q.solve - Q.after_) / 1e9)
end
"""
Prints what a problem with `more` GB beside its solver (a chain or a search: `needs_chain`, `needs_centre`) will take, and the largest number of labels that would still fit; an error if it does not fit into `free` GB. The problem's own tables are on the card already.
"""
function fits(P::Problem, more; free=(CUDA.reclaim(); CUDA.free_memory() / 1e9), stop=true)
    a, q = needs(P); s = sum(a) + sum(more); left = free + a.tables; line(x) = join((@sprintf("%s %.2f", replace(String(k), "_" => " "), v) for (k, v) in pairs(x)), ", "); total_(r) = (Z = relabelled(P, r); sum(needs(Z)[1]) + sum(more)); most = P.dims.r; if s < left; while total_(most + 1) < left && most < P.dims.ns; most += 1; end; end
    first_card(P) && @printf("GB needed on the card: %.1f of %.1f; solver: %s; beside it: %s\n   the pool: set-up %.2f (factors %.2f, energies %.2f, room %.2f), solve %.2f (vectors %.2f, products of the layers %.2f); %d labels, %s\n", s, left, line(a), line(more), q..., P.dims.r, s < left ? "up to $most fit" : "too many"); flush(stdout)
    s < left || !stop || error(@sprintf("does not fit: %.1f GB needed, %.1f there. Fewer labels (zones), or a smaller room", s, left)); return s
end
"P with another number of labels, for counting alone"
relabelled(P::Problem, r) = Problem(merge(P.dims, (; r)), P.S, P.M, P.N, P.E, P.C, P.G, P.V, P.host, P.opts)
"GB of the parts; the pool holds in turn what the set-up and what the solve needs"
function sizes(S::Solver)
    gb(x) = round(bytes(x) / 1e9; digits=2); R(X) = (X.H, X.E, X.F, X.H1, X.E1, X.F1); P = S.P; f = CUDA.free_memory() / 1e9; e = (length(S.pool) - length(S.mk.room) - length(S.L)) * 8e-9
    return "tables $(gb((P.S, P.M, P.N, P.E, P.C, P.G, P.V))), merged weights and groups $(gb((S.wm, S.Q))), capped limits $(gb(S.Y)), levels (own energies, weights) $(gb((S.own, S.own2, S.lam, S.Z))), blocks $(gb(R(S.blocks))), coarse chain $(gb(R(S.coarse))), pool $(gb(S.pool)) (set-up: factors $(gb(S.L)), energies $(round(e; digits=2)), room $(gb(S.mk.room)); solve: products of the layers $(gb(S.K)), vectors $(gb((S.v, S.u)))); free on the card $(round(f; digits=2))"
end
"seconds of a part, the GPU synchronised before and after"
function part(f, S::Solver, name); CUDA.synchronize(); t = time_ns(); x = f(); CUDA.synchronize(); S.time[name] = get(S.time, name, 0.0) + 1e-9 * (time_ns() - t); return x; end
total(S::Solver) = (steps_on_host!(S.P, S.host, S.part); sum(S.host))   # on the CPU: always the same order
grid(n) = cld(n, NL)

"""
Below which share of its diagonal, over the root of that, a pivot is short of digits: `digits` eps/2 max|G| / sqrt(least / 100), least: the smallest energy that a change of one store's level costs in its own limits (largest charge and release, wall; `own_kernel!`), over stores and steps (theory/33 §33.17, Lemma 121: 1 allows an
error of a hundredth of it, 10, the default, keeps a distance). It knows neither the size of a reservoir nor the length of the year. A store without such a limit in a step (energy 0) says nothing and is left out. The larger the safer; it costs memory. The option `need` of `Problem` gives the number itself, or one for each step of the year.
"""
threshold(S::Solver) = (P = S.P; P.opts.need isa AbstractVector ? CuArray(P.opts.need[P.dims.from+1:P.dims.from+P.dims.T]) : P.opts.need !== nothing ? P.opts.need : P.opts.digits * eps() / 2 * maximum(abs, P.host.G.v) / sqrt(agreed(min, P, mapreduce(x -> x > 0 ? x : Inf, min, S.own)) / 100))
"thrown where the capped limits do not fit on the card any more; the solver is of no use then"
struct Outgrown <: Exception; what::String; end
Base.showerror(io::IO, e::Outgrown) = print(io, e.what)
"whether the arrays of the capped limits could not be made on this card for `more` times as many as there are: a chain ends then, while its state is whole"
function outgrown(S::Solver; more=1.1)
    n = more .* S.notes[:caps]; x, l = S.P.dims.ns * sum(n), sum(abs2, n); length(S.Y.X) >= x && length(S.Y.L) >= l && return false
    return 8 * (x + l) > CUDA.free_memory() + CUDA.cached_memory() - CUDA.used_memory() + bytes((S.Y.X, S.Y.L))
end
"the factors of the steps with their capped limits (`Y`), from the energies w of the limits, and the energies of the stores' own (`own`)"
function factor_steps!(S::Solver, w)
    P = S.P; (; T, nx, mx, ns, m0) = P.dims; G = P.S; mk = S.mk; @cuda threads=NL blocks=grid(ns) own_limits!(S.lam, w, mx, ns); @cuda threads=NL blocks=(grid(ns), T) own_kernel!(S.own, w, P.M.alone, mx + 2ns)
    need_ = S.notes[:need] = threshold(S); large(factor_kernel!, S.L, mk.D, S.wc, S.info, w, G, need_, mk.low; threads=NL, blocks=T, shmem=8 * (NL + 1 + apart(mk.low, nx)) + 4nx)
    info = Array(S.info); n = info[2, :]; short = findall(>(0), n); for J in pieces(S, T, G.nnz); @cuda threads=NL blocks=length(J) shmem=8NL twice_kernel!(S.L, Taker(mk.room, 0)(Float64, G.nnz, length(J)), S.info, S.wc, G, CuArray(Int32.(collect(J)))); end
    @cuda threads=NL blocks=(grid(P.M.n), T) merge_kernel!(S.wm, S.wc, P.M.member); info[3, :] .= Array(S.info)[3, :]
    k = sum(n); at = cumsum([0; n])[1:T]; lat = cumsum([0; n .^ 2]); S.notes[:capped] = agreed((a, b) -> map((f, x, y) -> f(x, y), (; steps=+, limits=+, most=max, factorisations=+, most_factorisations=max, dropped=+), a, b), P, (steps=count(>(0), n), limits=k, most=maximum(n), factorisations=sum(info[1, :]), most_factorisations=maximum(info[1, :]), dropped=sum(info[3, :]))); most = max(1, maximum(n))
    lat[end] <= typemax(Int32) || throw(Outgrown(@sprintf("%d capped limits, %.1f a step, at most %d: their matrices have %.3g numbers, more than the addresses in them can tell apart", k, k / T, most, lat[end])))      # a way that runs away; `lat` is Int32 on the card
    grown(F, M, d...) = (old = get(S.Y, M, nothing); old !== nothing && length(old) >= prod(d) ? old : (old === nothing || CUDA.unsafe_free!(old); fresh(M, F, d)))      # grows only, the old one given back first
    function fresh(M, F, d)                                # with a fifth to spare; without where that does not fit
        for more in (1.2, 1.0); try; return CuArray{F}(undef, d[1:end-1]..., max(1, ceil(Int, more * d[end]))); catch e; e isa CUDA.OutOfGPUMemoryError || rethrow(); end; end
        throw(Outgrown(@sprintf("%d capped limits, %.1f a step, at most %d, do not fit on the card: %s takes %.1f GB, %.1f are free", k, k / T, maximum(n), M, prod(d) * sizeof(F) / 1e9, CUDA.free_memory() / 1e9)))
    end
    Y = S.Y = (; most, n=CuArray(n), at=CuArray(Int32.(at)), lat=CuArray(Int32.(lat[1:T])), a=grown(Int32, :a, k), Di=grown(Float64, :Di, k), L=grown(Float64, :L, lat[end]), X=grown(Float64, :X, ns, k)); S.notes[:caps] = n; k == 0 && return S
    @cuda threads=1 blocks=T cap_list!(Y.a, Y.Di, w, S.wc, Y.at, m0); sort!(short; by=t -> n[t], alg=MergeSort); for J in pieces(S, length(short), most * nx + length(G.G.code))
        s = short[J]; m = Int(maximum(n[s])); q = Taker(mk.room, 0); U = q(Float64, m, nx, length(s)); st = CuArray(Int32.(s)); F = groups!(S, q, st); @cuda threads=NL blocks=(grid(m), length(s)) cap_answers!(U, st, F, G, Y); large(cap_matrix!, Y.L, Y.X, mk.stiff, S.wm, U, st, G, P.M, Y; threads=NL, blocks=length(s), shmem=8 * (P.M.on + most))
    end; return S
end
"the products of the layers (K) from the factors, the last part of the set-up"
function tables!(S::Solver)
    P = S.P; X = P.S.X; for J in chunks(P.dims.T, TABLES); n = length(J); o = J[1] - 1; V = Taker(S.pool, length(S.L))(Float64, X.n, n); @cuda threads=NL blocks=(grid(P.dims.nx), n) products!(V, S.L, P.S, o); for (K, X_) in ((S.K.F, X.F), (S.K.B, X.B)); @cuda threads=NL blocks=(grid(length(X_.from)), n) along!(K, V, X_.from, o); end; end; return S
end
"at most so many steps (or bins of a step) at a time as fit into the room, n numbers each"
pieces(S::Solver, m, n) = chunks(m, clamp(length(S.mk.room) ÷ n, 1, S.P.opts.piece))
"the factor by groups of columns for the steps of a list on the card; n: numbers"
groups!(S::Solver, q, st) = (code = S.P.S.G.code; J = q(Float64, length(code), length(st)); @cuda threads=NL blocks=(grid(length(code)), length(st)) groups_kernel!(J, S.L, code, st); J)
"U <- what the steps (a list) leave of the changes, for k right-hand sides each; `changes_kernel!`. solves: 1, or more, each for what the ones before have left. caps: with the rows of the capped limits. cols nothing: all stores change, by the weights Z. q: where the memory is taken. asked: is given U before any answer"
function answers!(S::Solver, steps, k, cols, Z; solves=1, caps=true, q=Taker(S.mk.room, 0), asked=nothing)
    P = S.P; (; nx, r) = P.dims; n = length(steps); extra = caps ? maximum(S.notes[:caps][steps]) : 0; U = q(Float64, k, P.M.n + extra, n); V = q(Float64, k, nx, n); st = CuArray(Int32.(steps)); J = groups!(S, q, st); lanes = min(k, NL); all_ = cols === nothing; R = all_ || solves > 1 ? q(Float64, P.M.n, n) : nothing; R === nothing || @cuda threads=NL blocks=(grid(P.M.n), n) roots_kernel!(R, S.wm, st)
    all_ && @cuda threads=lanes blocks=(grid(k), cld(P.M.n, ROWS), n) all_change_kernel!(U, st, Z, S.wm, P.M, r); asked === nothing || asked(U)
    for l in 1:solves
        given = all_ || l > 1; given && @cuda threads=lanes blocks=(grid(k), cld(nx, ROWS), n) left_kernel!(V, U, R, P.M); c = something(cols, P.C.coarse)
        @cuda threads=lanes blocks=(grid(k), n) answers_kernel!(V, given, st, c, Z, J, S.wm, P.S, P.M, r); @cuda threads=lanes blocks=(grid(k), cld(P.M.n, ROWS), n) changes_kernel!(U, V, st, c, Z, S.wm, P.M, S.Y, r, given)
    end; return U
end
answer_size(S::Solver, k) = k * (S.P.M.n + S.Y.most + S.P.dims.nx) + length(S.P.S.G.code) + S.P.M.n
"H (b, b, place) <- alpha X X' (+ beta H) for the places of X (rows, m, place): lists of addresses"
square!(b, m, X, Y, lda, H, n; alpha=1.0, beta=0.0) = (cuBLAS.cublasDgemmBatched_64(cuBLAS.handle(), 'N', 'T', b, b, m, alpha, X, lda, Y, lda, beta, H, b, n); nothing)
"""
The energies of the blocks (in the place of the couplings of their chains), of the single stores (K1), and of every store alone (own2). First from the half solves of the groups; a bin of blocks (or a group of b single stores) with a pivot that has lost its digits again
from full answers: `bad`.
"""
function block_energies!(S::Solver, w; loss=S.P.opts.loss)
    P = S.P; (; T, mx, ns, b, nb, n1, nr) = P.dims; mk = S.mk; C = (; P.C.who, P.C.part); H = mk.blocks.K; g = (b, nb, n1); fill!(mk.bad, false); at(t, k) = b * b * ((k - 1) + nb * (t - 1))
    N = P.N; E = P.E; (; K, w, nq) = E; @cuda threads=NL blocks=(grid(N.n), T) group_numbers!(S.Q, S.wm, N)
    for J in pieces(S, T, nq * E.m + K^2 + (b * b + w * w + 1) * nb)
        n = length(J); o = J[1] - 1; q = Taker(mk.room, 0); V = q(Float64, nq, E.m, n); D = q(Float64, K^2, n); A = q(Float64, b, b, nb, n); B = q(Float64, w, w, nb, n); info = q(Int32, nb * n)
        @cuda threads=NL blocks=(grid(nq), n) low_kernel!(V, S.L, E, o); K > 0 && (@cuda threads=NL blocks=(grid(K^2), n) top_kernel!(D, S.L, E.at, o); cuBLAS.cublasDtrsmBatched_64(cuBLAS.handle(), 'R', 'L', 'T', 'N', nq, K, 1.0, addresses(D, K^2 .* (0:n-1)), K, addresses(V, nq * E.m .* (0:n-1)), nq, n))
        X = addresses(V, [w * (k - 1) + nq * E.m * (s - 1) for s in 1:n for k in 1:nb]); square!(w, E.m, X, X, nq, addresses(B, w * w .* (0:nb*n-1)), nb * n); @cuda threads=NL blocks=(grid(b * b), nb, n) bins_groups!(H, A, S.Q, B, N, E, C, o)
        LIB[Float64].potrf(cuSOLVER.dense_handle(), 'L', b, addresses(A, b * b .* (0:nb*n-1)), b, info, nb * n); @cuda threads=1 blocks=(nb, n) bins_test!(mk.bad, A, info, o, loss); n1 > 0 && @cuda threads=NL blocks=(grid(n1), n) singles_groups!(mk.K1, mk.bad, S.Q, V, N, E, C, g, o, loss)
    end
    again = Tuple.(findall(Array(mk.bad))); S.notes[:full] = length(again); sort!(again; by=x -> x[1] > nb)
    for I in (1:count(x -> x[1] <= nb, again), count(x -> x[1] <= nb, again)+1:length(again)), J in pieces(S, length(I), answer_size(S, b))
        L = again[I[J]]; n = length(L); t = last.(L); f = CuArray(Int32[b * (k - 1) for (k, _) in L]); U = answers!(S, t, b, (; C.who, first=f), nothing); m_ = size(U, 2)
        if L[1][1] <= nb; X = addresses(U, b * m_ .* (0:n-1)); square!(b, m_, X, X, b, addresses(H, [at(t, k) for (k, t) in L]), n); else; @cuda threads=NL blocks=(grid(b), n) singles_kernel!(mk.K1, U, f, CuArray(Int32.(t)), b * nb); end
    end
    @cuda threads=NL blocks=(grid(b * b), nb, T) bins_kernel!(H, S.own2, S.own, mk.bad, C, S.Y, 0); n1 > 0 && @cuda threads=NL blocks=(grid(n1), T) singles_own!(mk.K1, S.own2, S.own, mk.bad, C, S.Y, g, 0); last_step!(P, S.own2); return S
end
function lams!(gb, g1, lam, who)                           # row sums of the blocks: the stores' own level limits; rows without a store: 1
    t = Int(blockIdx().x); b = size(gb, 1); nb = size(gb, 3); @inbounds begin; @mine z b * b * nb NL begin; k = (z - 1) ÷ (b * b) + 1; x = z - (k - 1) * b * b; j = (x - 1) ÷ b + 1; i = x - (j - 1) * b; q = who[(k-1)*b+i]; gb[i, j, k, t] = i != j ? 0.0 : q == 0 ? 1.0 : lam[q, t]; end; @mine i size(g1, 1) NL (g1[i, t] = lam[who[b*nb+i], t]); end; return
end
"addresses of the rows o + 1:o + r of X (2r, m, place), and of a step's matrix"
halves(X, r, n) = (u(o) = addresses(X, [o + size(X, 1) * size(X, 2) * (i - 1) for i in 1:n]); (u(0), u(r))); steps_of(A, r, s) = addresses(A, [r * r * (t - 1) for t in s])
"A, B, C <- alpha U U' (+ beta ...) for the steps s, U0 the rows of U with Z_t, U1 those with the differences. Whole products: the upper halves of A and C alone, in smaller ones, took longer"
three!(mk, U, r, m, s; k...) = ((U0, U1) = halves(U, r, length(s)); for (X, Y, A) in ((U0, U0, mk.K), (U0, U1, mk.g), (U1, U1, mk.C)); square!(r, m, X, Y, 2r, steps_of(A, r, s), length(s); k...); end)
"""
The energies of the coarse vectors in the steps `todo`, Z'F Z in K, Z'F D in g, D'F D in C. From the forward half of the solves where `wrong_steps!` finds them right, else as squares from full answers; where these are not right either, or the round-off of the half energies was too large, after three solves (each takes the error of
the squares down by a factor of 30 or more). Counted in notes: steps, those with too much round-off, squares, squares after three solves. between: for tests, called with the half energies made.
"""
function coarse_energies!(S::Solver, todo; half, between=nothing)
    P = S.P; r = P.dims.r; mk = S.mk; rough = Int[]; bad = todo; worse = Int[]; if isempty(todo); S.notes[:coarse] = get(S.notes, :coarse, zeros(Int, 4)); return S; end
    if half; coarse_half!(S, todo); between === nothing || between(S); (; bad, rough) = wrong_steps!(S, todo, 2); end; coarse_squares!(S, bad, 1); half && (worse = sort([rough; wrong_steps!(S, bad, 3).bad]); coarse_squares!(S, worse, 3)); coarse_caps!(S, todo)
    st = CuArray(Int32.(todo)); @cuda threads=NL blocks=(grid(r), length(todo)) coarse_own!(mk.K, mk.g, mk.C, mk.diag, st, S.Z, S.own, P.C.coarse); S.notes[:coarse] = get(S.notes, :coarse, zeros(Int, 4)) .+ (length(todo), length(rough), length(rough) + length(bad), length(worse)); return S
end
coarse_squares!(S::Solver, steps, solves) = (r = S.P.dims.r; for J in pieces(S, length(steps), answer_size(S, 2r)); s = steps[J]; U = answers!(S, s, 2r, S.P.C.coarse, S.Z; solves, caps=false); three!(S.mk, U, r, S.P.M.n, s); end)
"what the capped limits add"
function coarse_caps!(S::Solver, steps)
    P = S.P; r = P.dims.r; n = S.notes[:caps]; steps = sort(filter(t -> n[t] > 0, steps); by=t -> n[t], alg=MergeSort); for J in pieces(S, length(steps), 2r * S.Y.most); s = steps[J]; m = Int(maximum(n[s])); W = Taker(S.mk.room, 0)(Float64, 2r, m, length(s)); st = CuArray(Int32.(s)); @cuda threads=NL blocks=(grid(2r), length(s)) caps_kernel!(W, st, P.C.coarse, S.Z, S.Y, r); three!(S.mk, W, r, m, s; beta=1.0); end; return
end
"from the forward half, without the capped limits"
function coarse_half!(S::Solver, todo)
    P = S.P; (; r, nx) = P.dims; mk = S.mk; F = P.C.rows; nz = length(F.row)
    for J in pieces(S, length(todo), 2nz + 2r * nx + length(P.S.G.code))
        s = todo[J]; n = length(s); q = Taker(mk.room, 0); st = CuArray(Int32.(s)); X = q(Float64, 2, nz, n); @cuda threads=NL blocks=(grid(nz), n) rows_kernel!(X, st, F, S.Z, S.wm); V = q(Float64, 2r, nx, n); G = groups!(S, q, st); @cuda threads=NL blocks=(grid(2r), n) forward_kernel!(V, st, P.C.coarse, S.Z, G, S.wm, P.S, P.M, r)
        three!(mk, V, r, nx, s; alpha=-1.0); @cuda threads=NL blocks=(grid(length(F.at)), n) held_kernel!(mk.K, mk.g, mk.C, X, st, F)
    end; return
end
"""
The steps of the list whose energies are not right (before the capped limits are added; energies.jl, `LOOSE`), and `rough`: those of the half energies (solves=2) with too much round-off. rho, trace: what was found, by place in the list; NaN: F + own has no factor. solves: for the answers of the trial vectors.
The forces of two solves are off by the same as the squares of one, both of second order, so squares need three.
"""
function wrong_steps!(S::Solver, steps, solves)
    P = S.P; r = P.dims.r; mk = S.mk; F = P.C.rows; nz = length(F.row); p = TRIALS; several = diff(Array(P.C.coarse.p))[1:r] .> 1; rows = [1:r; r .+ findall(several)]; m = length(rows); at = zeros(Int32, 2r); at[rows] .= 1:m; at = CuArray(at); cols = CuArray(Int32.(rows)); rho, trace = Float64[], Float64[]; place = zeros(Int32, P.dims.T)
    for J in pieces(S, length(steps), answer_size(S, p) + 2nz + 5r * p + m * p + m^2 + 2)
        s = steps[J]; n = length(s); q = Taker(mk.room, 0); st = CuArray(Int32.(s)); place[s] .= 1:n; X = q(Float64, 2, nz, n); @cuda threads=NL blocks=(grid(nz), n) rows_kernel!(X, st, F, S.Z, S.wm)
        L = q(Float64, m, m, n); @cuda threads=NL blocks=(grid(m * m), n) metric_kernel!(L, mk.K, mk.g, mk.C, mk.glam, cols, st); l = addresses(L, m * m .* (0:n-1)); info = q(Int32, n); LIB[Float64].potrf(cuSOLVER.dense_handle(), 'L', m, l, m, info, n)
        W = q(Float64, m, p, n); w = addresses(W, m * p .* (0:n-1)); left!(trans) = cuBLAS.cublasDtrsmBatched_64(cuBLAS.handle(), 'L', 'L', trans, 'N', m, p, 1.0, l, m, w, m, n); @cuda threads=NL blocks=(grid(m * p), n) trial_kernel!(W, st, P.dims.from); left!('T'); E = q(Float64, 2r, p, n); @cuda threads=NL blocks=(grid(2r * p), n) all_rows!(E, W, at)
        held = q(Float64, n); U = answers!(S, s, p, nothing, (; S.Z, zone=P.C.zone, E, place=CuArray(place)); solves, caps=false, q, asked=U -> @cuda threads=NL blocks=n shmem=8NL held_sums!(held, U)); Y = q(Float64, 2r, p, n); part_(A, o) = addresses(A, [o + 2r * p * (i - 1) for i in 1:n])
        for (tr, A, x, y, beta) in (('N', mk.K, 0, 0, 0.0), ('N', mk.g, r, 0, 1.0), ('T', mk.g, 0, r, 0.0), ('N', mk.C, r, r, 1.0)); cuBLAS.cublasDgemmBatched_64(cuBLAS.handle(), tr, 'N', r, p, r, 1.0, steps_of(A, r, s), r, part_(E, x), 2r, beta, part_(Y, y), 2r, n); end
        @cuda threads=p blocks=(r, n) apart_kernel!(W, Y, U, X, F, at); left!('N'); no = ifelse.(Array(info) .== 0, 0.0, NaN); append!(rho, vec(Array(sum(abs2, W; dims=(1, 2)))) ./ p .+ no); append!(trace, Array(held) ./ p .+ no)
    end; rough = solves == 2 ? steps[eps()/2 .* trace.>LOOSE/9] : Int[]; return (; bad=setdiff(steps[.!(rho .<= (LOOSE / 3)^2)], rough), rough, rho, trace)
end
"the coarse space of this round: weights Z, energies, equal weights at both ends of stiff steps; then K (couplings) and g (row sums) of its chain"
function coarse_matrix!(S::Solver; half=S.P.opts.half)
    P = S.P; (; T, Ta, r) = P.dims; mk = S.mk; lab = P.C.coarse; @cuda threads=NL blocks=(grid(r), T) weights_kernel!(S.Z, S.own2, S.lam, lab); next_level!(P, S.Z); stiff = zeros(Bool, Ta); todo = collect(1:T); delete!(S.notes, :coarse)      # stiff: the steps of the year
    while true
        @cuda threads=NL blocks=(grid(r), T) label_own!(mk.glam, S.Z, S.lam, lab); next_level!(P, mk.glam); h = something(half, worth_half(agreed(+, P, length(todo)), r)); part(() -> coarse_energies!(S, todo; half=h), S, "energies of the coarse vectors"); @cuda threads=1 blocks=T heavy_kernel!(mk.stiff, mk.diag, year_sum(P, mk.glam) ./ Ta)
        new = steps_on_host!(P, zeros(Int32, Ta), mk.stiff) .> 0; any(new .& .!stiff) || break; stiff .|= new; if P.host.link === nothing; Z = Array(S.Z); todo = even!(Z, stiff, P.host.zone, r); copyto!(S.Z, Z); isempty(todo) && break; else; todo, done = even_split!(P, S.Z, stiff); done && break; end
    end
    S.notes[:stiff] = count(stiff); w = mk.coarse; @cuda threads=NL blocks=(grid(r * r), T) coarse_couple!(w.K, mk.K, mk.g, mk.C); last_step!(P, mk.C); @cuda threads=NL blocks=(grid(r * r), T) coarse_rows!(w.g, mk.g, mk.C, mk.glam); return S
end
"the sums of the rows of A over the steps of the year, on the card"
year_sum(P, A) = P.host.link === nothing ? vec(sum(A; dims=2)) : CuArray(agreed(+, P, vec(Array(sum(view(A, :, 1:P.dims.T); dims=2)))))
"`even!` for a split year, by the first card for all, from the weights of the whole year. Returns the steps of this stretch whose energies have to be made again, and whether there are none in the year"
function even_split!(P, Z, stiff)
    A = whole(P, Z); at = A === nothing ? nothing : even!(A, stiff, P.host.zone, P.dims.r); A, at = told(P, (A, at)); isempty(at) && return Int[], true; J = columns(P.host.link, true); copyto!(Z, A[:, J]); CUDA.synchronize(); meet!(P.host.link); return [t - P.dims.from for t in at if P.dims.from < t <= P.dims.from + P.dims.T], false
end
"The preconditioner of a round, from the energies w of its limits alone"
function setup!(S::Solver, w; half=S.P.opts.half)
    P = S.P; mk = S.mk; T = P.dims.T; part(() -> factor_steps!(S, w), S, "steps' factors"); part(() -> block_energies!(S, w), S, "energies of the blocks")
    part(S, "chains of the blocks") do; @cuda threads=NL blocks=T lams!(mk.blocks.g, mk.g1, S.lam, P.C.who); factor!(S.blocks, mk.blocks, mk.K1, mk.g1); end
    coarse_matrix!(S; half); part(() -> factor!(S.coarse, mk.coarse, mk.K1, mk.g1), S, "coarse chain"); part(() -> window!(S), S, "window"); part(() -> tables!(S), S, "steps' products"); return S
end

# ---- the solve
"a kernel with a solve per step"
in_steps!(S::Solver, f, m::Val{M}, a...) where M = (P = S.P; large(f, a..., P.S, P.N, S.K, S.Y, S.u, m; threads=M, blocks=P.dims.T, shmem=8 * (max(P.S.X.nv, P.dims.ns) + apart(S.u, P.N.ng) + M + 2S.Y.most)); nothing)
steps_first!(S::Solver, z, R) = (in_steps!(S, first_kernel!, S.P.opts.lanes, z, S.v.c, R, S.Q); last_step!(S.P, S.v.c); nothing)
steps_last!(S::Solver, z, y) = (next_level!(S.P, y); in_steps!(S, last_kernel!, S.P.opts.lanes, z, y, S.Q))
stiffness!(S::Solver, h, y) = (next_level!(S.P, y); in_steps!(S, stiffness_kernel!, S.P.opts.lanes, h, y, S.Q, S.own); last_step!(S.P, h); nothing)
"a kernel on the levels, by (store, step)"
levels_(f, S::Solver, a...) = (d = S.P.dims; @cuda threads=NL blocks=(grid(d.ns), d.T) f(a...); nothing)
macro at_level(ns); esc(quote; q = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); q <= $ns || return; end); end
function to_rows!(V, b, slot); @at_level(size(b, 1)); @inbounds V[slot[q], t] = b[q, t]; return; end
function from_rows!(y, V, slot); @at_level(size(y, 1)); @inbounds y[q, t] = V[slot[q], t]; return; end
function pad_rows!(V, who); i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); @inbounds i <= length(who) && who[i] == 0 && (V[i, t] = 0); return; end
"y <- the blocks' answer to b"
function block_answers!(S::Solver, y, b); P = S.P; R = S.blocks; levels_(to_rows!, S, R.V, b, P.C.slot); @cuda threads=NL blocks=(grid(P.dims.nr), P.dims.T) pad_rows!(R.V, P.C.who); levels_(from_rows!, S, y, solve!(R), P.C.slot); window_answer!(S, y, b); end
"Sv <- S v with h = F_t (v_t - v_(t+1)) made"
function apply_S!(Sv, v, h, lam); @at_level(size(v, 1)); @inbounds Sv[q, t] = muladd(lam[q, t], v[q, t], h[q, t] - h[q, before(t, size(v, 2))]); return; end
"right-hand side of the coarse chain: Z'(b - Sy), Sy = nothing: Z'b. The sums in double precision"
function coarse_side!(V, b, Sy, Z, labels)
    j = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); @inbounds if j <= size(V, 1); s = 0.0; for p in labels.p[j]:labels.p[j+1]-1; q = labels.i[p]; s = muladd(Z[q, t], Sy === nothing ? b[q, t] : b[q, t] - Sy[q, t], s); end; V[j, t] = s; end; return
end
function coarse_spread!(w, V, Z, zone); @at_level(size(w, 1)); @inbounds w[q, t] = Z[q, t] * V[zone[q], t]; return; end
"w <- Q (b - Sy), Q = Z E^-1 Z'"
function coarse_answer!(S::Solver, w, b, Sy); P = S.P; R = S.coarse; @cuda threads=NL blocks=(grid(P.dims.r), P.dims.T) coarse_side!(R.V, b, Sy, S.Z, P.C.coarse); levels_(coarse_spread!, S, w, solve!(R), S.Z, P.C.zone); end
"what is left of R for the levels after the steps' answer: b = R - c_t + c_(t-1)"
function side!(b, R, c, nx); @at_level(size(b, 1)); @inbounds b[q, t] = R[nx+q, t] - c[q, t] + c[q, before(t, size(b, 2))]; return; end
"the vectors of an iteration; sums step by step"
function join!(part, y, Sy, w, h, lam, b)                  # y <- y + w, S y <- S y + S w (h made of w); part: y.b
    l = Int(threadIdx().x); t = Int(blockIdx().x); t0 = before(t, size(y, 2)); buf = shared(NL, 0); s = 0.0; @inbounds @mine q size(y, 1) NL begin; x = w[q, t]; Sy[q, t] += muladd(lam[q, t], x, h[q, t] - h[q, t0]); x += y[q, t]; y[q, t] = x; s = muladd(x, b[q, t], s); end; s = lane_sum(s, buf); @inbounds l == 1 && (part[t] = s); return
end
function turn!(part, p, Sp, y, Sy, be)                     # p <- y + be p, the same for Sp; part: p.Sp
    l = Int(threadIdx().x); t = Int(blockIdx().x); buf = shared(NL, 0); s = 0.0; @inbounds @mine q size(y, 1) NL begin; x, z = y[q, t], Sy[q, t]; be == 0 || (x += be * p[q, t]; z += be * Sp[q, t]); p[q, t] = x; Sp[q, t] = z; s = muladd(x, z, s); end; s = lane_sum(s, buf); @inbounds l == 1 && (part[t] = s); return
end
function advance!(l, b, p, Sp, al, ac); @at_level(size(b, 1)); @inbounds begin; l[q, t] += al * p[q, t]; b[q, t] -= ac * Sp[q, t]; end; return; end
function dot_kernel!(part, x, y); l = Int(threadIdx().x); t = Int(blockIdx().x); buf = shared(NL, 0); s = 0.0; @inbounds @mine i size(x, 1) NL (s = muladd(x[i, t], y[i, t], s)); s = lane_sum(s, buf); @inbounds l == 1 && (part[t] = s); return; end
function add_kernel!(f, z, a); i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * Int(blockDim().x); @inbounds i <= length(f) && (f[i] += a * z[i]); return; end
function put_levels!(z, y, nx, a); t = Int(blockIdx().x); @inbounds begin; a == 1 || @mine i nx NL (z[i, t] *= a); @mine q size(y, 1) NL (z[nx+q, t] = y[q, t]); end; return; end
"f <- f + a z for the answer of a round: one number or two (`Halves`)"
function add_halves!(f, lo, z, a); i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * Int(blockDim().x); @inbounds i <= length(f) && (s = plus(Twice(f[i], lo[i]), Twice(CUDA.mul_rn(a, z[i]), 0.0)); f[i] = s.hi; lo[i] = s.lo); return; end
answer(S::Solver) = S.P.opts.two ? (; hi=S.v.f, S.v.lo) : S.v.f
"the answer's levels at the next stretch's first step (split.jl)"
next_answer!(S::Solver) = (nx = S.P.dims.nx; next_level!(S.P, S.v.f, nx); S.P.opts.two && next_level!(S.P, S.v.lo, nx); nothing)
add_answer!(S::Solver, a, z) = S.P.opts.two ? (@cuda(threads=256, blocks=cld(length(z), 256), add_halves!(S.v.f, S.v.lo, z, Float64(a))); nothing) : add!(S.v.f, a, z)
add!(f, a, z) = (@cuda threads=256 blocks=cld(length(f), 256) add_kernel!(f, z, a); nothing)
put!(S::Solver, z, y, a=1.0) = (@cuda threads=NL blocks=S.P.dims.T put_levels!(z, y, S.P.dims.nx, a); nothing)
dot_(S::Solver, x, y) = (@cuda threads=NL blocks=S.P.dims.T shmem=8NL dot_kernel!(S.part, x, y); total(S))
"R from f itself"
function fresh!(S::Solver, st)
    P = S.P; (; T, nx, ns, mx) = P.dims; v = S.v; (; R, up) = v; e = v.e; next_answer!(S); for J in chunks(T, size(e, 2)); n = length(J); o = J[1] - 1; @cuda threads=NL blocks=(grid(size(e, 1)), n) forces_kernel!(e, answer(S), st.w, st.b, st.a0, P.G, P.opts.c, nx, ns, mx, o); @cuda threads=NL blocks=(grid(nx + ns), n) residual_kernel!(R, up, e, P.V.bc, 2.0, P.G, nx, ns, mx, o); end; last_step!(P, up); @cuda threads=NL blocks=T residual_ends!(R, up, nx); return
end
"z'M z"
energy(S::Solver, z, w) = ((; T, nx, ns, mx) = S.P.dims; next_level!(S.P, z, nx); @cuda threads=NL blocks=T shmem=8NL energy_kernel!(S.part, z, w, S.P.G, nx, ns, mx); total(S))
"z = P^-1 R, all coordinates: the steps, the levels, the steps' answer to them. start: the coarse space in place of the blocks"
function precondition!(S::Solver, z, R; start=false)
    v = S.v; steps_first!(S, z, R); levels_(side!, S, v.b, R, v.c, S.P.dims.nx)      # v.b: free between the solves of the levels
    if start; coarse_answer!(S, v.y, v.b, nothing); else; block_answers!(S, v.y, v.b); stiffness!(S, v.h, v.y); levels_(apply_S!, S, v.Sy, v.y, v.h, S.lam); coarse_answer!(S, v.w, v.b, v.Sy); add!(v.y, 1.0, v.w); end
    put!(S, z, v.y); steps_last!(S, z, v.y); return z
end
"""
What the solver knows of its slow directions from the numbers of a solve alone: the smallest Ritz value of the preconditioned matrix (1: the preconditioner is right) and how many are below `below`, of the recursion with the most iterations (a further start begins another). NaN and 0 without an iteration.
They are values of the iterations made: a direction the right side hardly holds is missing, one found long ago may be counted twice.
"""
function ritz(numbers; below=0.1)
    isempty(numbers) && return (; least=NaN, slow=0); from = findall(q -> q[1] == 0, numbers); to = [from[2:end] .- 1; length(numbers)]; i = argmax(to .- from); q = @view numbers[from[i]:to[i]]; m = length(q)
    e = eigvals(SymTridiagonal([1 / q[j][2] + (j > 1 ? q[j][1] / q[j-1][2] : 0.0) for j in 1:m], [sqrt(q[j+1][1]) / q[j][2] for j in 1:m-1])); return (; least=e[1], slow=count(<(below), e))
end
const AGAIN = 3; const REPAIRS = 3                         # as in barrier/src/cg.jl
"""
Conjugate gradients on the levels: S l = what `steps_first!` (just done) left of the residual R for them, the matrix c times that of the set-up; the answer in S.v.l. Adds the gain of every iteration to `gains`, until done(iterations here, z'R of the last) or `most` of them. Returns why it ended (:none: done).
watch(y, new, be, al): called in every iteration with the preconditioned residual y, its z'R and the two numbers of the recursion. numbers: gets (be, al) of every iteration; be = 0 where a recursion starts.
"""
function descend!(done, S::Solver, gains, c; most, clock=false, watch=nothing, numbers=nothing)
    P = S.P; v = S.v; (; R, b, y, Sy, w, h, p, Sp, l) = v; T = P.dims.T; pt(g, name) = clock ? part(g, S, name) : g(); levels_(side!, S, b, R, v.c, P.dims.nx); l .= 0; rz = 0.0; base = length(gains)
    while true
        pt(() -> block_answers!(S, y, b), "blocks"); pt(() -> (stiffness!(S, h, y); levels_(apply_S!, S, Sy, y, h, S.lam)), "S"); pt(() -> coarse_answer!(S, w, b, Sy), "coarse"); pt(() -> stiffness!(S, h, w), "S")
        new = pt(() -> (@cuda threads=NL blocks=T shmem=8NL join!(S.part, y, Sy, w, h, S.lam, b); total(S) / c), "vectors"); new == 0 && return :none; isfinite(new) || return :number; new > 0 || return :lost
        be = rz == 0 ? 0.0 : new / rz; al = pt(() -> (@cuda threads=NL blocks=T shmem=8NL turn!(S.part, p, Sp, y, Sy, be); new / total(S)), "vectors"); rz = new; isfinite(al) || return :number; al > 0 || return :lost
        watch === nothing || watch(y, new, be, al); push!(gains, al * rz); numbers === nothing || push!(numbers, (be, al)); pt(() -> levels_(advance!, S, l, b, p, Sp, al, c * al), "vectors"); done(length(gains) - base, new) && return :none; length(gains) >= most && return :most
    end
end
"""
In: st = (; w, b, a0), the weights, noise and constants of the round (`inputs`; b and a0 may be made where they are used), and the start 2 ref; the preconditioner of `setup!`. Out: f in S.v.f, its residual, made from f, in S.v.R, and the returned numbers. The round reads nothing else of the solve, so
another solver may stand here.
`solve_levels!` of barrier/src/cg.jl: the answer in S.v.f, its residual in S.v.R. Returns why (:none: finished; else the reason), iterations, gains, repair steps after the first, further starts, the squared error z.R / c that the last repair step saw, the numbers of the recursions (for `ritz`).
clock: the parts of an iteration by themselves, the GPU synchronised around them (slower). again: further starts at most; a solve that ends short of its tolerance is tested as it is, exactly.
"""
function solve!(S::Solver, st; clock=false, watch=nothing, again=S.P.opts.again)
    P = S.P; (; c, tol, lag, most) = P.opts; v = S.v; (; f, R, z, l) = v; tol2 = tol^2; gains = Float64[]; more = 0; err = 0.0; numbers = NTuple{2,Float64}[]; out(why, again) = (; why, its=length(gains), gains, more, again, error=err, numbers)
    f .= 2 .* P.V.ref; P.opts.two && (v.lo .= 0); fresh!(S, st); precondition!(S, z, R; start=true); add_answer!(S, 1 / c, z); fresh!(S, st)
    for go in 0:again
        steps_first!(S, z, R); base = length(gains); why = descend!((n, new) -> lag == 0 ? new < tol2 : n > lag && sum(@view gains[end-lag+1:end]) < tol2, S, gains, c; most, clock, watch, numbers)
        (why === :number || why === :most) && return out(why, go); put!(S, z, l, 1 / c); steps_last!(S, z, l); add_answer!(S, 1.0, z); fresh!(S, st); near = false
        for step in 1:REPAIRS
            precondition!(S, z, R); err = dot_(S, z, R) / c; isfinite(err) || return out(:number, go); err < 0 && break; step > 1 && (more += 1); near = err <= tol2; err == 0 && break; add_answer!(S, err / energy(S, z, st.w), z); fresh!(S, st); near && break
        end
        why === :none && near && return out(:none, go); go == again && return out(why === :none ? :off : why, go)
    end
end
