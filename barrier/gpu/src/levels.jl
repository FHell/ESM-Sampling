# The set-up of the preconditioner for a round, and conjugate gradients on the levels alone.
"""
What the solver keeps on the GPU between rounds: the factors of the round, and `pool`, memory that one part after the other uses: the variables of a round (`thin!`), the set-up (`mk`: the energies in double of the blocks, then of the coarse chain, in the same place,
and after them `room` for what is made in pieces), the solve (its vectors `v`, those of the chains, the forces `u` at the merged rows where they do not fit into shared memory).
"""
mutable struct Solver{P,W}
    P::P; L::CuMatrix{Float64}; D::CuMatrix{Float64}; wc::CuMatrix{Float64}; wm::CuMatrix{Float64}; info::CuMatrix{Int32}      # factors by position, diagonals of the matrices, weights with caps by limit and by merged row
    K::NamedTuple; Y::NamedTuple; own::CuMatrix{Float64}; own2::CuMatrix{Float64}; lam::CuMatrix{Float64}; Z::CuMatrix{Float64}      # K: the factors along the lanes; Y: capped limits; own2: energy of every store alone, walls included
    blocks::Ring; coarse::Ring; pool::CuVector{Float64}; mk::NamedTuple
    v::NamedTuple; u::W; part::CuVector{Float64}; host::Vector{Float64}      # vectors of the levels and of all coordinates; sums per step
    time::Dict{String,Float64}; notes::Dict{Symbol,Any}
end
"arrays one after the other in the memory A from number `at` on: take(F, dims...). A nothing: only counts. Nobody clears it"
mutable struct Taker{A}; a::A; at::Int; end
function (q::Taker)(F, d...); o = q.at; q.at += cld(prod(d) * sizeof(F), 8); q.a === nothing && return nothing; q.at <= length(q.a) || error("memory of the work arrays"); return unsafe_wrap(CuArray, reinterpret(CuPtr{F}, pointer(q.a) + 8o), d); end
function Solver(P::Problem)
    (; T, nx, mx, ns, m0, r, ml, b, nb, n1, nr) = P.dims; o = P.opts; z(n...) = CUDA.zeros(Float64, n...); S = P.S; order = (; P.host.gone, P.host.keep, P.host.rest); D = Float64; ownC = o.Tf === o.Tc && !o.mixed; m = P.M.n + NL + nx
    forblocks(q) = (; K=o.diff ? q(D, b, b, nb, T) : nothing, g=o.diff ? q(D, b, b, nb, T) : nothing, K1=q(D, n1, T), g1=q(D, n1, T)); forcoarse(q) = (; K=q(D, r, r, T), g=q(D, r, r, T), C=q(D, r, r, T)); first_ = maximum(f -> (q = Taker(nothing, 0); f(q); q.at), (forblocks, forcoarse))
    far = 8 * (max(nx + NL + 1, ns) + P.M.on + 5NL) > 48 * 1024; forsolve(q) = (; v=(; (k => q(D, ns, T) for k in (:b, :y, :Sy, :w, :h, :p, :Sp, :l, :c, :up))..., (k => q(D, nx + ns, T) for k in (:f, :R, :z))..., e=q(D, ml, min(T, 2048))), u=far ? q(D, max(P.M.on, nx), T) : nothing)
    chains(q) = (Ring{o.diff ? Float32 : D,D}(b, nb, n1, T, order, q; library=false, o.diff), o.mixed ? Ring{Float32,D}(r, 1, 0, T, order, q; library=false, diff=true) : Ring{o.Tc,o.Tc}(r, 1, 0, T, order, q; library=true)); q = Taker(nothing, 0); forsolve(q)
    room = max(ceil(Int, o.room * 1e9 / 8), max(b, 2r) * m); q.at += 3T * (b * nb + n1 + r) + 64; pool = CuVector{D}(undef, max(first_ + room, q.at)); q = Taker(pool, 0); (; v, u) = forsolve(q); blocks, coarse = chains(q)
    room_ = view(pool, first_+1:length(pool)); B = forblocks(Taker(pool, 0)); C = forcoarse(Taker(pool, 0)); ng = cld(n1, b)
    mk = (; C..., B.K1, B.g1, coarse=ownC ? RingWork(coarse, room_) : RingWork(coarse, room_, reshape(C.K, r, r, 1, T), reshape(C.g, r, r, 1, T)), blocks=o.diff ? RingWork(blocks, room_, B.K, B.g) : RingWork(blocks, room_), room=room_, bad=CUDA.zeros(Bool, nb + ng, T), diag=z(r, 3, T), glam=z(r, T), stiff=CUDA.zeros(Int32, T), sums=z(ns))
    return Solver(P, z(S.nnz, T), z(nx, T), z(m0, T), z(P.M.n, T), CUDA.zeros(Int32, 3, T), (; Fv=z(length(S.Fc), T), Bv=z(length(S.Bc), T), W=z(Int(S.nw), T)), (;), z(ns, T), z(ns, T), z(ns, T), z(ns, T), blocks, coarse, pool, mk, v, u, z(T), zeros(T), Dict{String,Float64}(), Dict{Symbol,Any}())
end
"GB of the parts; the pool holds the vectors of the solve and all that the set-up alone needs"
function sizes(S::Solver)
    gb(x) = round(bytes(x) / 1e9; digits=2); R(X) = (X.H, X.E, X.F, X.H1, X.E1, X.F1); P = S.P; f = CUDA.free_memory() / 1e9
    return "tables $(gb((P.S, P.M, P.C, P.G, P.V))), factors by position $(gb((S.L, S.D, S.wc))), along the lanes $(gb(S.K)), merged weights $(gb(S.wm)), capped limits $(gb(S.Y)), levels (own energies, weights) $(gb((S.own, S.own2, S.lam, S.Z))), blocks $(gb(R(S.blocks))), coarse chain $(gb(R(S.coarse))), pool $(gb(S.pool)) (energies $(gb(S.pool) - gb(S.mk.room)), room $(gb(S.mk.room))); free on the card $(round(f; digits=2))"
end
"seconds of a part, the GPU synchronised before and after"
function part(f, S::Solver, name); CUDA.synchronize(); t = time_ns(); x = f(); CUDA.synchronize(); S.time[name] = get(S.time, name, 0.0) + 1e-9 * (time_ns() - t); return x; end
total(S::Solver) = (copyto!(S.host, S.part); sum(S.host))   # on the CPU: always the same order
grid(n) = cld(n, NL)

"the factors of the steps with their capped limits (`Y`), from the energies w of the limits"
function factor_steps!(S::Solver, w)
    P = S.P; (; T, nx, mx, ns, m0) = P.dims; G = P.S; mk = S.mk; @cuda threads=NL blocks=grid(ns) own_limits!(S.lam, mk.sums, w, mx, ns); s = Array(mk.sums) ./ T
    need_ = S.notes[:need] = eps() / 2 * maximum(abs, P.host.G.v) / sqrt(minimum(filter(>(0), s)) / 100); large(factor_kernel!, S.L, S.D, S.wc, S.info, w, G, need_, S.u; threads=NL, blocks=T, shmem=8 * (apart(S.u, nx) + NL + nx))
    short = findall(>(0), Array(S.info)[2, :]); for J in chunks(length(short), length(S.pool) ÷ G.nnz); @cuda threads=NL blocks=length(J) shmem=8NL twice_kernel!(S.L, Taker(S.pool, 0)(Float64, G.nnz, length(J)), S.info, S.wc, G, CuArray(Int32.(short[J]))); end
    @cuda threads=NL blocks=(grid(P.M.n), T) merge_kernel!(S.wm, S.wc, P.M.member); lists = P.host.lists; isempty(lists) || @cuda threads=NL blocks=(T, length(lists)) shmem=8NL * NL invert_kernel!(S.K.W, S.L, G.blocks)
    for (V, code) in ((S.K.Fv, G.Fc), (S.K.Bv, G.Bc)); @cuda threads=NL blocks=(grid(length(code)), T) gather_kernel!(V, S.L, code); end
    info = Array(S.info); n = info[2, :]; k = sum(n); at = cumsum([0; n])[1:T]; lat = cumsum([0; n .^ 2]); S.notes[:capped] = (steps=count(>(0), n), limits=k, most=maximum(n), factorisations=sum(info[1, :]), most_factorisations=maximum(info[1, :]), dropped=sum(info[3, :])); most = max(1, maximum(n))
    grown(F, M, d...) = (old = get(S.Y, M, nothing); old !== nothing && length(old) >= prod(d) ? old : (old === nothing || CUDA.unsafe_free!(old); CuArray{F}(undef, d[1:end-1]..., max(1, ceil(Int, 1.2 * d[end])))))      # grows only, the old one given back first
    Y = S.Y = (; most, n=CuArray(n), at=CuArray(Int32.(at)), lat=CuArray(Int32.(lat[1:T])), a=grown(Int32, :a, k), step=grown(Int32, :step, k), Di=grown(Float64, :Di, k), L=grown(Float64, :L, lat[end]), U=grown(Float64, :U, nx, k), X=grown(Float64, :X, ns, k)); S.notes[:caps] = n; k == 0 && return S
    @cuda threads=1 blocks=T cap_list!(Y.a, Y.step, Y.Di, w, S.wc, Y.at, m0); @cuda threads=NL blocks=k shmem=8 * (nx + NL + 1) cap_answers!(Y.U, G, S.K, Y); large(cap_matrix!, Y.L, Y.X, mk.stiff, S.wm, G, P.M, Y; threads=NL, blocks=T, shmem=8 * (P.M.on + most)); return S
end
"at most so many steps (or bins of a step) at a time as fit into the room, n numbers each"
pieces(S::Solver, m, n) = chunks(m, clamp(length(S.mk.room) ÷ n, 1, S.P.opts.piece))
"U <- what the steps (a list) leave of the changes, for k right-hand sides each; `changes_kernel!`"
function answers!(S::Solver, steps, k, cols, Z)
    P = S.P; (; nx, r) = P.dims; n = length(steps); extra = maximum(S.notes[:caps][steps]); q = Taker(S.mk.room, 0); U = q(Float64, k, P.M.n + extra, n); V = q(Float64, k, nx, n)
    st = CuArray(Int32.(steps)); @cuda threads=NL blocks=(grid(k), n) answers_kernel!(V, st, cols, Z, S.L, S.wm, P.S, P.M, r); @cuda threads=NL blocks=(grid(k), cld(P.M.n, ROWS), n) changes_kernel!(U, V, st, cols, Z, S.wm, P.M, S.Y, r); return U
end
answer_size(S::Solver, k) = k * (S.P.M.n + S.Y.most + S.P.dims.nx)
"H (b, b, place) <- X X' for the places of X (rows, m, place): lists of addresses"
square!(b, m, X, Y, lda, H, n) = (cuBLAS.cublasDgemmBatched_64(cuBLAS.handle(), 'N', 'T', b, b, m, 1.0, X, lda, Y, lda, 0.0, H, b, n); nothing)
"""
The energies of the blocks (in the place of the couplings of their chains), of the single stores (K1), and of every store alone (own2). First from the forward half of the solves; a bin of blocks (or a group of b single stores) with a pivot that has lost its digits again
from full answers: `bad`.
"""
function block_energies!(S::Solver, w)
    P = S.P; (; T, mx, ns, b, nb, n1, nr) = P.dims; mk = S.mk; C = (; P.C.who, P.C.part); H = mk.blocks.K; m = P.C.reach.most; g = (b, nb, n1); @cuda threads=NL blocks=(grid(ns), T) own_kernel!(S.own, w, P.M.alone, mx + 2ns); fill!(mk.bad, false); at(t, k) = b * b * ((k - 1) + nb * (t - 1))
    for J in pieces(S, T, nr * m + b * b * nb + nb)
        n = length(J); o = J[1] - 1; q = Taker(mk.room, 0); V = q(Float64, nr, m, n); A = q(Float64, b, b, nb, n); info = q(Int32, nb * n); @cuda threads=NL blocks=(grid(nr), n) half_kernel!(V, S.L, S.wm, P.M, P.C.reach, C, o)
        X = addresses(V, [b * (k - 1) + nr * m * (s - 1) for s in 1:n for k in 1:nb]); square!(b, m, X, X, nr, addresses(H, [at(t, k) for t in J for k in 1:nb]), nb * n); @cuda threads=NL blocks=(grid(b * b), nb, n) bins_half!(H, A, S.wm, P.M, C, o)
        LIB[Float64].potrf(cuSOLVER.dense_handle(), 'L', b, addresses(A, b * b .* (0:nb*n-1)), b, info, nb * n); @cuda threads=1 blocks=(nb, n) bins_test!(mk.bad, A, info, o, P.opts.loss); n1 > 0 && @cuda threads=NL blocks=(grid(n1), n) singles_half!(mk.K1, mk.bad, V, S.wm, P.M, C, g, o, P.opts.loss)
    end
    again = Tuple.(findall(Array(mk.bad))); S.notes[:full] = length(again); sort!(again; by=x -> x[1] > nb)
    for I in (1:count(x -> x[1] <= nb, again), count(x -> x[1] <= nb, again)+1:length(again)), J in pieces(S, length(I), answer_size(S, b))
        L = again[I[J]]; n = length(L); t = last.(L); f = CuArray(Int32[b * (k - 1) for (k, _) in L]); U = answers!(S, t, b, (; C.who, first=f), nothing); m_ = size(U, 2)
        if L[1][1] <= nb; X = addresses(U, b * m_ .* (0:n-1)); square!(b, m_, X, X, b, addresses(H, [at(t, k) for (k, t) in L]), n); else; @cuda threads=NL blocks=(grid(b), n) singles_kernel!(mk.K1, U, f, CuArray(Int32.(t)), b * nb); end
    end
    @cuda threads=NL blocks=(grid(b * b), nb, T) bins_kernel!(H, S.own2, S.own, mk.bad, C, S.Y, 0); n1 > 0 && @cuda threads=NL blocks=(grid(n1), T) singles_own!(mk.K1, S.own2, S.own, mk.bad, C, S.Y, g, 0); return S
end
function lams!(gb, g1, lam, who)                           # row sums of the blocks: the stores' own level limits; rows without a store: 1
    t = Int(blockIdx().x); b = size(gb, 1); nb = size(gb, 3); @inbounds begin; @mine z b * b * nb NL begin; k = (z - 1) ÷ (b * b) + 1; x = z - (k - 1) * b * b; j = (x - 1) ÷ b + 1; i = x - (j - 1) * b; q = who[(k-1)*b+i]; gb[i, j, k, t] = i != j ? 0.0 : q == 0 ? 1.0 : lam[q, t]; end; @mine i size(g1, 1) NL (g1[i, t] = lam[who[b*nb+i], t]); end; return
end
"the energies of the coarse vectors in the steps `todo` (Z'F Z in K, Z'F D in g, D'F D in C) from answers of their own, all products in full"
function coarse_energies!(S::Solver, todo)
    P = S.P; r = P.dims.r; mk = S.mk
    for J in pieces(S, length(todo), answer_size(S, 2r))
        s = todo[J]; n = length(s); U = answers!(S, s, 2r, P.C.coarse, S.Z); m = size(U, 2); u(o) = addresses(U, [o + 2r * m * (i - 1) for i in 1:n]); to(A) = addresses(A, [r * r * (t - 1) for t in s]); U0, U1 = u(0), u(r)
        for (X, Y, A) in ((U0, U0, mk.K), (U0, U1, mk.g), (U1, U1, mk.C)); square!(r, m, X, Y, 2r, to(A), n); end; @cuda threads=NL blocks=(grid(r), n) coarse_own!(mk.K, mk.g, mk.C, mk.diag, CuArray(Int32.(s)), S.Z, S.own, P.C.coarse)
    end
end
"the coarse space of this round: weights Z, energies, equal weights at both ends of stiff steps; then K (couplings) and g (row sums) of its chain"
function coarse_matrix!(S::Solver)
    P = S.P; (; T, r) = P.dims; mk = S.mk; lab = P.C.coarse; @cuda threads=NL blocks=(grid(r), T) weights_kernel!(S.Z, S.own2, S.lam, lab); stiff = zeros(Bool, T); todo = collect(1:T)
    while true
        part(() -> coarse_energies!(S, todo), S, "energies of the coarse vectors"); @cuda threads=NL blocks=(grid(r), T) label_own!(mk.glam, S.Z, S.lam, lab); @cuda threads=1 blocks=T heavy_kernel!(mk.stiff, mk.diag, vec(sum(mk.glam; dims=2)) ./ T)
        new = Array(mk.stiff) .> 0; any(new .& .!stiff) || break; stiff .|= new; Z = Array(S.Z); todo = even!(Z, stiff, P.host.zone, r); copyto!(S.Z, Z); isempty(todo) && break
    end
    S.notes[:stiff] = count(stiff); w = mk.coarse; @cuda threads=NL blocks=(grid(r * r), T) coarse_couple!(w.K, mk.K, mk.g, mk.C); @cuda threads=NL blocks=(grid(r * r), T) coarse_rows!(w.g, mk.g, mk.C, mk.glam); return S
end
"The preconditioner of a round, from the energies w of its limits alone"
function setup!(S::Solver, w)
    P = S.P; mk = S.mk; T = P.dims.T; part(() -> factor_steps!(S, w), S, "steps' factors"); part(() -> block_energies!(S, w), S, "energies of the blocks")
    part(S, "chains of the blocks") do; @cuda threads=NL blocks=T lams!(mk.blocks.g, mk.g1, S.lam, P.C.who); factor!(S.blocks, mk.blocks, mk.K1, mk.g1); end
    coarse_matrix!(S); part(() -> factor!(S.coarse, mk.coarse, mk.K1, mk.g1), S, "coarse chain"); return S
end

# ---- the solve
memory(S::Solver) = 8 * (max(S.P.dims.nx + NL + 1, S.P.dims.ns) + apart(S.u, S.P.M.on) + NL + 2S.Y.most)
steps_first!(S::Solver, z, R) = (P = S.P; large(first_kernel!, z, S.v.c, R, S.wm, P.S, P.M, S.K, S.Y, S.u; threads=NL, blocks=P.dims.T, shmem=memory(S)); nothing)
steps_last!(S::Solver, z, y) = (P = S.P; large(last_kernel!, z, y, S.wm, P.S, P.M, S.K, S.Y, S.u; threads=NL, blocks=P.dims.T, shmem=memory(S)); nothing)
stiffness!(S::Solver, h, y) = (P = S.P; large(stiffness_kernel!, h, y, S.wm, S.own, P.S, P.M, S.K, S.Y, S.u; threads=NL, blocks=P.dims.T, shmem=memory(S)); nothing)
"a kernel on the levels, by (store, step)"
levels_(f, S::Solver, a...) = (d = S.P.dims; @cuda threads=NL blocks=(grid(d.ns), d.T) f(a...); nothing)
macro at_level(ns); esc(quote; q = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); q <= $ns || return; end); end
function to_rows!(V, b, slot); @at_level(size(b, 1)); @inbounds V[slot[q], t] = b[q, t]; return; end
function from_rows!(y, V, slot); @at_level(size(y, 1)); @inbounds y[q, t] = V[slot[q], t]; return; end
function pad_rows!(V, who); i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); @inbounds i <= length(who) && who[i] == 0 && (V[i, t] = 0); return; end
"y <- the blocks' answer to b"
function block_answers!(S::Solver, y, b); P = S.P; R = S.blocks; levels_(to_rows!, S, R.V, b, P.C.slot); @cuda threads=NL blocks=(grid(P.dims.nr), P.dims.T) pad_rows!(R.V, P.C.who); levels_(from_rows!, S, y, solve!(R), P.C.slot); end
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
add!(f, a, z) = (@cuda threads=256 blocks=cld(length(f), 256) add_kernel!(f, z, a); nothing)
put!(S::Solver, z, y, a=1.0) = (@cuda threads=NL blocks=S.P.dims.T put_levels!(z, y, S.P.dims.nx, a); nothing)
dot_(S::Solver, x, y) = (@cuda threads=NL blocks=S.P.dims.T shmem=8NL dot_kernel!(S.part, x, y); total(S))
"R from f itself"
function fresh!(S::Solver, st)
    P = S.P; (; T, nx, ns, mx) = P.dims; v = S.v; (; R, up, f) = v; e = v.e; for J in chunks(T, size(e, 2)); n = length(J); o = J[1] - 1; @cuda threads=NL blocks=(grid(size(e, 1)), n) forces_kernel!(e, f, st.w, st.b, st.a0, P.G, P.opts.c, nx, ns, mx, o); @cuda threads=NL blocks=(grid(nx + ns), n) residual_kernel!(R, up, e, P.V.bc, P.G, nx, ns, mx, o); end; @cuda threads=NL blocks=T residual_ends!(R, up, nx); return
end
"z'M z"
energy(S::Solver, z, w) = ((; T, nx, ns, mx) = S.P.dims; @cuda threads=NL blocks=T shmem=8NL energy_kernel!(S.part, z, w, S.P.G, nx, ns, mx); total(S))
"z = P^-1 R, all coordinates: the steps, the levels, the steps' answer to them. start: the coarse space in place of the blocks"
function precondition!(S::Solver, z, R; start=false)
    v = S.v; steps_first!(S, z, R); levels_(side!, S, v.b, R, v.c, S.P.dims.nx)      # v.b: free between the solves of the levels
    if start; coarse_answer!(S, v.y, v.b, nothing); else; block_answers!(S, v.y, v.b); stiffness!(S, v.h, v.y); levels_(apply_S!, S, v.Sy, v.y, v.h, S.lam); coarse_answer!(S, v.w, v.b, v.Sy); add!(v.y, 1.0, v.w); end
    put!(S, z, v.y); steps_last!(S, z, v.y); return z
end
const AGAIN = 3; const REPAIRS = 3                         # as in barrier/src/cg.jl
"""
In: st = (; w, b, a0), the weights, noise and constants of the round (`inputs`; b and a0 may be made where they are used), and the start 2 ref; the preconditioner of `setup!`. Out: f in S.v.f, its residual, made from f, in S.v.R, and the returned numbers. The round reads nothing else of the solve, so
another solver may stand here.
`solve_levels!` of barrier/src/cg.jl: the answer in S.v.f, its residual in S.v.R. Returns why (:none: finished; else the reason), iterations, gains, repair steps after the first, further starts, the squared error z.R / c that the last repair step saw.
clock: the parts of an iteration by themselves, the GPU synchronised around them (slower).
"""
function solve!(S::Solver, st; clock=false)
    P = S.P; (; c, tol, lag, most) = P.opts; v = S.v; (; f, R, z, b, y, Sy, w, h, p, Sp, l) = v; T = P.dims.T; tol2 = tol^2; gains = Float64[]; more = 0; err = 0.0; pt(g, name) = clock ? part(g, S, name) : g(); out(why, again) = (; why, its=length(gains), gains, more, again, error=err)
    f .= 2 .* P.V.ref; fresh!(S, st); precondition!(S, z, R; start=true); add!(f, 1 / c, z); fresh!(S, st)
    for go in 0:AGAIN
        steps_first!(S, z, R); levels_(side!, S, b, R, v.c, P.dims.nx); l .= 0; rz = 0.0; base = length(gains); why = :none
        while true
            pt(() -> block_answers!(S, y, b), "blocks"); pt(() -> (stiffness!(S, h, y); levels_(apply_S!, S, Sy, y, h, S.lam)), "S"); pt(() -> coarse_answer!(S, w, b, Sy), "coarse"); pt(() -> stiffness!(S, h, w), "S")
            new = pt(() -> (@cuda threads=NL blocks=T shmem=8NL join!(S.part, y, Sy, w, h, S.lam, b); total(S) / c), "vectors"); new == 0 && break; isfinite(new) || (why = :number; break); new > 0 || (why = :lost; break)
            be = rz == 0 ? 0.0 : new / rz; al = pt(() -> (@cuda threads=NL blocks=T shmem=8NL turn!(S.part, p, Sp, y, Sy, be); new / total(S)), "vectors"); rz = new; isfinite(al) || (why = :number; break); al > 0 || (why = :lost; break)
            push!(gains, al * rz); pt(() -> levels_(advance!, S, l, b, p, Sp, al, c * al), "vectors"); n = length(gains) - base; lag == 0 ? new < tol2 && break : n > lag && sum(@view gains[end-lag+1:end]) < tol2 && break; length(gains) >= most && (why = :most; break)
        end
        (why === :number || why === :most) && return out(why, go); put!(S, z, l, 1 / c); steps_last!(S, z, l); add!(f, 1.0, z); fresh!(S, st); near = false
        for step in 1:REPAIRS
            precondition!(S, z, R); err = dot_(S, z, R) / c; isfinite(err) || return out(:number, go); err < 0 && break; step > 1 && (more += 1); near = err <= tol2; err == 0 && break; add!(f, err / energy(S, z, st.w), z); fresh!(S, st); near && break
        end
        why === :none && near && return out(:none, go); go == AGAIN && return out(why === :none ? :off : why, go)
    end
end
