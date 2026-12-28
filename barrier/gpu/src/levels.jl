# The set-up of the preconditioner for a round, and conjugate gradients on the levels alone.
"What the solver keeps on the GPU between rounds: the factors of the round, and work. Arrays for the set-up alone are in `mk` (they take most of the memory)"
mutable struct Solver{P}
    P::P; L::CuMatrix{Float64}; D::CuMatrix{Float64}; wc::CuMatrix{Float64}; wm::CuMatrix{Float64}; info::CuMatrix{Int32}      # factors by position, diagonals of the matrices, weights with caps by limit and by merged row
    K::NamedTuple; Y::NamedTuple; own::CuMatrix{Float64}; own2::CuMatrix{Float64}; lam::CuMatrix{Float64}; Z::CuMatrix{Float64}      # K: the factors along the lanes; Y: capped limits; own2: energy of every store alone, walls included
    blocks::Ring; coarse::Ring; mk::NamedTuple
    v::NamedTuple; part::CuVector{Float64}; host::Vector{Float64}      # vectors of the levels and of all coordinates; sums per step
    time::Dict{String,Float64}; notes::Dict{Symbol,Any}
end
function Solver(P::Problem)
    (; T, nx, mx, ns, m0, r, ml, b, nb, n1, nr) = P.dims; o = P.opts; z(n...) = CUDA.zeros(Float64, n...); S = P.S; n = o.piece; order = (; P.host.gone, P.host.keep, P.host.rest)
    blocks = Ring{o.diff ? Float32 : Float64,Float64}(b, nb, n1, T, order; library=false, o.diff); coarse = o.mixed ? Ring{Float32,Float64}(r, 1, 0, T, order; library=false, diff=true) : Ring{o.Tc,o.Tc}(r, 1, 0, T, order; library=true); K, g, C = z(r, r, T), z(r, r, T), z(r, r, T); K1, g1 = z(n1, T), z(n1, T); rows = max(nr, 2r)
    mk = (; K, g, C, K1, g1, coarse=o.Tf === o.Tc && !o.mixed ? RingWork(coarse, o.ring_piece) : RingWork(coarse, o.ring_piece, reshape(K, r, r, 1, T), reshape(g, r, r, 1, T)), blocks=o.diff ? RingWork(blocks, 4096, z(b, b, nb, T), z(b, b, nb, T)) : RingWork(blocks, 4096), V=z(rows * nx * n), U=z(rows * (P.M.n + NL) * n), diag=z(r, 3, T), glam=z(r, T), stiff=CUDA.zeros(Int32, T), sums=z(ns))
    v = (; (k => z(ns, T) for k in (:b, :y, :Sy, :w, :h, :h2, :p, :Sp, :l, :c, :up))..., (k => z(nx + ns, T) for k in (:f, :R, :z))..., e=z(ml, min(T, 4n)))
    return Solver(P, z(S.nnz, T), z(nx, T), z(m0, T), z(P.M.n, T), CUDA.zeros(Int32, 3, T), (; Fv=z(length(S.Fc), T), Bv=z(length(S.Bc), T), W=z(Int(S.nw), T)), (;), z(ns, T), z(ns, T), z(ns, T), z(ns, T), blocks, coarse, mk, v, z(T), zeros(T), Dict{String,Float64}(), Dict{Symbol,Any}())
end
"seconds of a part, the GPU synchronised before and after"
function part(f, S::Solver, name); CUDA.synchronize(); t = time_ns(); x = f(); CUDA.synchronize(); S.time[name] = get(S.time, name, 0.0) + 1e-9 * (time_ns() - t); return x; end
total(S::Solver) = (copyto!(S.host, S.part); sum(S.host))   # on the CPU: always the same order
grid(n) = cld(n, NL)

"the factors of the steps with their capped limits (`Y`), from the energies w of the limits"
function factor_steps!(S::Solver, w)
    P = S.P; (; T, nx, mx, ns, m0) = P.dims; G = P.S; mk = S.mk; @cuda threads=NL blocks=grid(ns) own_limits!(S.lam, mk.sums, w, mx, ns); s = Array(mk.sums) ./ T
    need_ = S.notes[:need] = eps() / 2 * maximum(abs, P.host.G.v) / sqrt(minimum(filter(>(0), s)) / 100); @cuda threads=NL blocks=T shmem=8 * (nx + NL + nx) factor_kernel!(S.L, S.D, S.wc, S.info, w, G, need_)
    @cuda threads=NL blocks=(grid(P.M.n), T) merge_kernel!(S.wm, S.wc, P.M.member); lists = P.host.lists; isempty(lists) || @cuda threads=NL blocks=(T, length(lists)) shmem=8NL * NL invert_kernel!(S.K.W, S.L, G.blocks)
    for (V, code) in ((S.K.Fv, G.Fc), (S.K.Bv, G.Bc)); @cuda threads=NL blocks=(grid(length(code)), T) gather_kernel!(V, S.L, code); end
    info = Array(S.info); n = info[2, :]; k = sum(n); at = cumsum([0; n])[1:T]; lat = cumsum([0; n .^ 2]); S.notes[:capped] = (steps=count(>(0), n), limits=k, most=maximum(n), factorisations=sum(info[1, :]), most_factorisations=maximum(info[1, :]), dropped=sum(info[3, :])); most = max(1, maximum(n))
    room(M, d...) = (old = get(S.Y, M, nothing); old === nothing || length(old) < prod(d) ? CuArray{Float64}(undef, d[1:end-1]..., max(1, ceil(Int, 1.2 * d[end]))) : old)      # grows only
    ints(M, d) = (old = get(S.Y, M, nothing); old === nothing || length(old) < d ? CUDA.zeros(Int32, max(1, ceil(Int, 1.2d))) : old)
    Y = S.Y = (; most, n=CuArray(n), at=CuArray(Int32.(at)), lat=CuArray(Int32.(lat[1:T])), a=ints(:a, k), step=ints(:step, k), Di=room(:Di, k), L=room(:L, lat[end]), U=room(:U, nx, k), X=room(:X, ns, k)); S.notes[:caps] = n; k == 0 && return S
    @cuda threads=1 blocks=T cap_list!(Y.a, Y.step, Y.Di, w, S.wc, Y.at, m0); @cuda threads=NL blocks=k shmem=8 * (nx + NL + 1) cap_answers!(Y.U, G, S.K, Y); @cuda threads=NL blocks=T shmem=8 * (P.M.on + most) cap_matrix!(Y.L, Y.X, mk.stiff, S.wm, G, P.M, Y); return S
end
"room for a piece of the answers: (right-hand sides, second index, steps)"
shape(A, n, k, s) = unsafe_wrap(CuArray, pointer(A), (n, k, s))
"numbers of a list of n steps, in pieces that fit the room for the answers to k right-hand sides"
pieces(S::Solver, n, k) = chunks(n, min(S.P.opts.piece, length(S.mk.U) ÷ (k * (S.P.M.n + S.Y.most))))
"U <- what the steps (a list) leave of the changes; returns U in the shape of this piece"
function answers!(S::Solver, steps, cols, Z)
    P = S.P; (; nx, r) = P.dims; n = length(cols.p) - 1; host = Array(steps); extra = maximum(S.notes[:caps][host]); U = shape(S.mk.U, n, P.M.n + extra, length(steps)); V = shape(S.mk.V, n, nx, length(steps))
    @cuda threads=NL blocks=(grid(n), length(steps)) answers_kernel!(U, V, steps, cols, Z, S.L, S.wm, P.S, P.M, S.Y, r, extra); return U
end
"the energies of the blocks (in the place of the couplings of their chains), of the single stores (K1), and of every store alone (own2); sums: from the same answers those of the coarse vectors (`coarse_sums!`). made: the steps that have these"
function block_energies!(S::Solver, w)
    P = S.P; (; T, mx, ns, b, nb, n1, nr) = P.dims; mk = S.mk; C = P.C; @cuda threads=NL blocks=(grid(ns), T) own_kernel!(S.own, w, P.M.alone, mx + 2ns); made = S.notes[:made] = zeros(Bool, T)
    for J in pieces(S, T, nr)
        steps = CuArray(Int32.(J)); U = answers!(S, steps, C.stores, nothing); m = size(U, 2); A = addresses(U, [b * (k - 1) + nr * m * (s - 1) for s in eachindex(J) for k in 1:nb]); H = addresses(mk.blocks.K, [b * b * ((k - 1) + nb * (t - 1)) for t in J for k in 1:nb]); o = J[1] - 1
        cuBLAS.cublasDgemmBatched_64(cuBLAS.handle(), 'N', 'T', b, b, m, 1.0, A, nr, A, nr, 0.0, H, b, nb * length(J)); @cuda threads=b * b blocks=(nb, length(J)) bins_kernel!(mk.blocks.K, S.own2, S.own, C.who, C.part, o)
        n1 > 0 && (@cuda threads=NL blocks=(grid(n1), length(J)) singles_kernel!(mk.K1, U, steps, b * nb); @cuda threads=NL blocks=(grid(n1), length(J)) singles_own!(mk.K1, S.own2, S.own, C.who, b * nb, o)); P.opts.sums && part(() -> coarse_sums!(S, U, J, made), S, "coarse vectors from the stores")
    end
    return S
end
"the energies of the coarse vectors from the answers U of the stores in the steps J, where both ends of a step have their weights by now: not step 1, nor the last of J; in the memory of the answers' work"
function coarse_sums!(S::Solver, U, J, made)
    P = S.P; r = P.dims.r; m = size(U, 2); lab = P.C.coarse; a = max(J[1], 2); @cuda threads=NL blocks=(grid(r), J[end] - a + 1) weights_kernel!(S.Z, S.own2, S.lam, lab, a - 1)
    for I in chunks(J[end] - a, length(S.mk.V) ÷ (2r * m)); s = a - 1 .+ I; C = shape(S.mk.V, 2r, m, length(s)); H = 8size(U, 1) <= 40000; @cuda threads=256 blocks=(8, length(s)) shmem=(H ? 8size(U, 1) : 8) label_sums!(C, U, S.Z, lab, P.C.slot, s[1] - 1, s[1] - J[1], Val(H)); coarse_products!(S, C, s); made[s] .= true; end
end
function lams!(gb, g1, lam, who)                           # row sums of the blocks: the stores' own level limits; rows without a store: 1
    t = Int(blockIdx().x); b = size(gb, 1); nb = size(gb, 3); @inbounds begin; @mine z b * b * nb NL begin; k = (z - 1) ÷ (b * b) + 1; x = z - (k - 1) * b * b; j = (x - 1) ÷ b + 1; i = x - (j - 1) * b; q = who[(k-1)*b+i]; gb[i, j, k, t] = i != j ? 0.0 : q == 0 ? 1.0 : lam[q, t]; end; @mine i size(g1, 1) NL (g1[i, t] = lam[who[b*nb+i], t]); end; return
end
"energies of the coarse vectors in the steps s (Z'F Z in K, Z'F D in g, D'F D in C) from what the steps leave of their changes, all products in full"
function coarse_products!(S::Solver, U, s)
    P = S.P; r = P.dims.r; mk = S.mk; m = size(U, 2); u(o) = addresses(U, [o + 2r * m * (i - 1) for i in eachindex(s)]); to(A) = addresses(A, [r * r * (t - 1) for t in s]); U0, U1 = u(0), u(r)
    for (X, Y, A) in ((U0, U0, mk.K), (U0, U1, mk.g), (U1, U1, mk.C)); cuBLAS.cublasDgemmBatched_64(cuBLAS.handle(), 'N', 'T', r, r, m, 1.0, X, 2r, Y, 2r, 0.0, to(A), r, length(s)); end
    @cuda threads=NL blocks=(grid(r), length(s)) coarse_own!(mk.K, mk.g, mk.C, mk.diag, CuArray(Int32.(s)), S.Z, S.own, P.C.coarse); return S
end
"the same for the steps `todo` from answers of their own"
coarse_energies!(S::Solver, todo) = for J in pieces(S, length(todo), 2S.P.dims.r); s = todo[J]; coarse_products!(S, answers!(S, CuArray(Int32.(s)), S.P.C.coarse, S.Z), s); end
"the coarse space of this round: weights Z, energies, equal weights at both ends of stiff steps; then K (couplings) and g (row sums) of its chain"
function coarse_matrix!(S::Solver)
    P = S.P; (; T, r) = P.dims; mk = S.mk; lab = P.C.coarse; @cuda threads=NL blocks=(grid(r), T) weights_kernel!(S.Z, S.own2, S.lam, lab, 0); stiff = zeros(Bool, T); todo = findall(!, S.notes[:made])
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
memory(S::Solver) = 8 * (max(S.P.dims.nx + NL + 1, S.P.dims.ns) + S.P.M.on + NL + 2S.Y.most)
steps_first!(S::Solver, z, R) = (P = S.P; @cuda threads=NL blocks=P.dims.T shmem=memory(S) first_kernel!(z, S.v.c, R, S.wm, P.S, P.M, S.K, S.Y); nothing)
steps_last!(S::Solver, z, y) = (P = S.P; @cuda threads=NL blocks=P.dims.T shmem=memory(S) last_kernel!(z, y, S.wm, P.S, P.M, S.K, S.Y); nothing)
stiffness!(S::Solver, h, y) = (P = S.P; @cuda threads=NL blocks=P.dims.T shmem=memory(S) stiffness_kernel!(h, y, S.wm, S.own, P.S, P.M, S.K, S.Y); nothing)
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
