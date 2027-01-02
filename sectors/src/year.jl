# The linear system of a Newton step of the centre, [H A'; A 0] (x, y) = (r1, r2) with H = G' D G, solved step by step in time with everything free (theory/43 §43.5). Every matrix is built by adding positive ones.
#   Flow with curvatures d_i around phi_i K (a limit that moves with its capacity K; an equality with a large d): together h (v - phi K)^2 / 2, and own curvature sum_{i<j} d_i d_j (phi_i - phi_j)^2 / h of K. With v = u + phi K the flow u knows no K.
#   Step: the loosest flows L carry the balances (a basis by size of 1/h), N the rest. S = A_L^-1 A_N, D = H_L^1/2 S H_N^-1/2, T = I + D D'. Answer of the inflows to the levels' prices g and to K: -Q g + B K.
#   Levels: W = k X k + Q, E = H^-1 + W, X = (H + W^-1)^-1 = L (I + L' H L)^-1 L' with W = L L' (two inverses instead smear the round-off of loose levels into the sums of the limits); forecast P = k M + B of the levels per unit of K, M = P + X H (F - P), F the levels' phi; K collects (F - P)' E^-1 (F - P).
#   The last level z joins K as a state that never changes (it is also the first); at the last step "level = z" has H^-1 = 0.
#   A limit over the whole time: on last levels and capacities alone it adds to their matrix. One that sums flows stays out and comes back by one solve and a small matrix (`Limited`); as one more level it spoils cold centres, since the round-off of its sum meets a stiff limit.
# Dense work goes through `dev` (Array, or CuArray with the methods of src/year_card.jl); the sparse part of the steps (basis, paths) is made by the threads of the CPU.
# Right side of (K, z): on the way forth, with J = (F - P)' E^-1 kept per step (for long times it has to be formed anew).
module Years
using SparseArrays, LinearAlgebra
import Base: \
export Year, Limited

const UM = SparseArrays.UMFPACK
"Cholesky factor of a positive matrix scaled by its diagonal; nothing is added to it"
struct Scaled{V,C}; d::V; c::C; least::Float64; end
function Scaled(M); d = sqrt.(diag(M)); c = cholesky!(Symmetric(M ./ d ./ d', :L)); return Scaled(d, c, Float64(minimum(abs2, diag(c.factors)))); end
\(F::Scaled, B::AbstractVecOrMat) = (F.c \ (B ./ F.d)) ./ F.d
inverse(F::Scaled) = (M = inv(F.c) ./ F.d ./ F.d'; (M .+ M') ./ 2)
half(F::Scaled, B) = lower(F.c) \ (B ./ F.d)      # its square is B' M^-1 B

lower(c) = c.L; upper(c) = c.L'
"K += Z' Z (lower half); M += x on its diagonal"
gram!(K::StridedMatrix, Z) = BLAS.syrk!('L', 'T', 1.0, Z, 1.0, K)
full(dev, A::SparseMatrixCSC) = dev(Matrix(A))      # a sparse block as a dense one on dev
plus!(M, x) = (view(M, diagind(M)) .+= x; M)
"the step's flows freed of its balances"
struct Basis; L::Vector{Int}; N::Vector{Int}; F::Any; I::SparseMatrixCSC{Float64,Int}; hl::Vector{Float64}; rn::Vector{Float64}; S::SparseMatrixCSC{Float64,Int}; D::SparseMatrixCSC{Float64,Int}; end      # I = A_L^-1 (sparse: below 1 % full at 90 regions), hl = H_L^1/2, rn = H_N^-1/2
function Basis(h, A)
    m = size(A, 1); c = UM.get_umfpack_control(Float64, Int); c[UM.JL_UMFPACK_SCALE] = 0; c[UM.JL_UMFPACK_PIVOT_TOLERANCE] = 1; c[UM.JL_UMFPACK_SINGLETONS] = 0; c[6] = 1      # pivots by size only
    L = lu(sparse((A * Diagonal(1 ./ sqrt.(h)))'); control=c).p[1:m]; rest = trues(length(h)); rest[L] .= false; N = findall(rest); F = lu(A[:, L]); V = over(F, sparse(1.0I, m, m)); S = product(V, A[:, N]); rn = 1 ./ sqrt.(h[N]); hl = sqrt.(h[L]); return Basis(L, N, F, V, hl, rn, S, Diagonal(hl) * S * Diagonal(rn))
end
"F \\ B for a sparse B, kept sparse: some columns at a time"
over(F, B; some=500) = reduce(hcat, [(X = F \ Matrix(B[:, j:min(end, j + some - 1)]); X[abs.(X).<1e-13] .= 0; sparse(X)) for j in 1:some:size(B, 2)])
like(c, x) = copyto!(similar(c.factors, eltype(x), size(x)), x)      # x where the factor c lives
"A B without the round-off of sums that cancel to nothing: a loose flow beside a tight one would make it large"
function product(A, B); size_(M) = SparseMatrixCSC(size(M)..., M.colptr, M.rowval, abs.(M.nzval)); P = A * B; Q = size_(A) * size_(B); x, y = nonzeros(P), nonzeros(Q); P.rowval == Q.rowval || error("patterns differ"); for i in eachindex(x); abs(x[i]) < 1e-11y[i] && (x[i] = 0); end; return dropzeros!(P); end
"flows u and prices l of the balances: h u + A' l = f, A u = a"
function flows(b::Basis, T, f, a); u = zeros(length(f)); p = b.F \ a; y = b.rn .* (f[b.N] .- b.S' * (f[b.L] .- b.hl .^ 2 .* p)); n = b.rn .* (y .- b.D' * Array(T \ like(T, b.D * y))); u[b.N] = n; u[b.L] = p .- b.S * n; return u, b.F' \ (f[b.L] .- b.hl .^ 2 .* u[b.L]); end

"what does not change from one Newton step to the next: p of `assemble`, n the network"
struct Shape; T::Int; nu::Int; ns::Int; nk::Int; nl::Int; A::Vector{SparseMatrixCSC{Float64,Int}}; C::Vector{SparseMatrixCSC{Float64,Int}}; scale::Vector{Vector{Float64}}; rows::Vector{Vector{Int}}; k::Matrix{Float64}; eqs::Int; ties::Vector{NTuple{2,Int}}; tie::Vector{Float64}; var::Vector{Int}; phi::Vector{Float64}; of::Vector{Int}; whole::SparseMatrixCSC{Float64,Int}; end
function Shape(n, p)
    T, nu, ns, nk, nl, nb, nc = n.T, length(n.unit), length(n.level), length(n.caps), length(n.limits), length(n.bus), size(n.X, 1); nv = nu * T; ne = nv + ns * T; At = sparse(p.A'); Gt = sparse(p.G'); eqs = (nb + ns + nc) * T
    rows = [vcat(nb*(t-1)+1:nb*t, (nb+ns)*T .+ (nc*(t-1)+1:nc*t)) for t in 1:T]; raw = [sparse(At[nu*(t-1)+1:nu*t, rows[t]]') for t in 1:T]; scale = [1 ./ vec(maximum(abs, a; dims=2)) for a in raw]; whole = sparse(Gt[:, end-nl+1:end]')
    C = [-sparse(At[nu*(t-1)+1:nu*t, nb*T.+(ns*(t-1)+1:ns*t)]') for t in 1:T]; k = [t > 1 || n.cyclic[s] ? n.keep[s, t] : 0.0 for s in 1:ns, t in 1:T]
    ties = NTuple{2,Int}[]; tie = Float64[]; for i in eqs+1:size(p.A, 1); r = nzrange(At, i); v = rowvals(At)[r]; x = nonzeros(At)[r]; push!(ties, (v[1], length(r) > 1 ? v[2] - ne : 0)); push!(tie, length(r) > 1 ? -x[2] / x[1] : 0.0); end
    m = size(p.G, 1) - nl; var = zeros(Int, m); phi = zeros(m); of = zeros(Int, m); for i in 1:m; r = nzrange(Gt, i); v = rowvals(Gt)[r]; x = nonzeros(Gt)[r]; var[i] = v[1]; length(r) > 1 && (phi[i] = -x[2] / x[1]; of[i] = v[2] - ne); abs(x[1]) == 1 || error("limit $i is not in the form x - phi K"); end
    return Shape(T, nu, ns, nk, nl, [Diagonal(scale[t]) * raw[t] for t in 1:T], C, scale, rows, k, eqs, ties, tie, var, phi, of, whole)
end

"""
The levels of one step, from what comes before (mean p, variance W) and their own limits (curvature h, drawn to phi K): e minimises (e-p)'W^-1(e-p)/2 + (e-phiK)'h(e-phiK)/2 - f'e, and g = h (e - phi K) - f is the price handed back.
a: the tight levels (h W > 1) where the step is solved in two stages (theory/43 §43.5 (i)): first with the others' curvature alone (P), then the tight ones by S = 1/h_a + P_aa. Their price comes out of S, not as a difference of large numbers. Without a: P is the variance with all curvatures.
"""
struct Stage; P::Any; a::Vector{Int}; S::Any; end
function levels(s::Stage, dev, h, p, f, phi)
    up(x) = Array(s.P * dev(x)); rho = f .- h .* (p .- phi); isempty(s.a) && (d = up(rho); return p .+ d, h .* d .- rho); a = s.a
    only = copy(rho); only[a] .= 0; q = up(only); u = f[a] ./ h[a] .+ phi[a] .- p[a]; n = Array(s.S \ dev(u .- q[a])); fill!(only, 0); only[a] .= n; d = q .+ up(only)
    e = p .+ d; g = h .* d .- rho; e[a] .= phi[a] .+ (f[a] .- n) ./ h[a]; g[a] .= .-n; return e, g
end
const TWO = Ref(Inf)      # two stages in the steps whose smallest pivot is below this: in all

struct Year; s::Shape; h::Vector{Float64}; phi::Vector{Float64}; of::Vector{Int}; step::Vector{Basis}; T::Vector{Any}; X::Vector{Any}; J::Vector{Any}; last::Any; R::Any; C::Any; dev::Any; home::Any; big::Float64; least::Vector{Float64}; end
"factors for the curvatures d of the limits; soft: the small curvature of every flow and level, which keeps those without limits finite; home: where the matrices of the steps are kept and the solves with them are done, Array for main memory: a year does not fit on a card"
function Year(s::Shape, d, soft; big=1e12, dev=Array, home=dev)
    (; T, nu, ns, nk) = s; nx = (nu + ns) * T; h = copy(soft); phi = zeros(nx); of = zeros(Int, nx); own = zeros(nk); a = zeros(nx)      # a: curvature that moves with the capacity so far
    add(j, w, f, k) = (k > 0 && (of[j] = k); w == 0 || (q = h[j] + w; (kk = of[j]) > 0 && (own[kk] += h[j] * w / q * (phi[j] - f)^2); phi[j] = (h[j] * phi[j] + w * f) / q; h[j] = q))
    for i in eachindex(s.var); j = s.var[i]; j > nx ? (own[j-nx] += d[i]) : add(j, d[i], s.phi[i], s.of[i]); end; for ((j, k), f) in zip(s.ties, s.tie); j > nx ? (own[j-nx] += big) : add(j, big, f, k); end
    held = falses(nx); for (j, _) in s.ties; j <= nx && (held[j] = true); end
    nz = nk + ns; step = Vector{Basis}(undef, T); parts = Vector{Any}(undef, T); b_ = BLAS.get_num_threads(); BLAS.set_num_threads(1)
    CLOCK[1] += @elapsed Threads.@threads :dynamic for t in 1:T; r = nu*(t-1)+1:nu*t; A, C = s.A[t], s.C[t]; f = Basis(h[r], A); step[t] = f; u = findall(>(0), of[r]); Phi = sparse(u, of[r][u], phi[r][u], nu, nk); G = product(f.I, A * Phi); CN = (C[:, f.N] - C[:, f.L] * f.S) * Diagonal(f.rn); Ct = sparse(CN'); parts[t] = (; TT=f.D * sparse(f.D'), DC=f.D * Ct, hG=Diagonal(f.hl) * G, CC=CN * Ct, B=C * Phi - C[:, f.L] * G); end
    BLAS.set_num_threads(b_); CLOCK[2] += @elapsed begin; K = fill!(similar(dev(zeros(1, 1)), nz, nz), 0); view(K, [CartesianIndex(i, i) for i in 1:nk]) .= dev(own); TF = Vector{Any}(undef, T); X = Vector{Any}(undef, T - 1); J = Vector{Any}(undef, T); least = Float64[]; M = fill!(similar(K, ns, nz), 0); view(M, [CartesianIndex(i, nk + i) for i in 1:ns]) .= 1; local W, last, R, before
    for t in 1:T; q = parts[t]; TF[t] = cholesky!(Symmetric(plus!(full(dev, q.TT), 1), :L)); lo = lower(TF[t]); Zc = lo \ full(dev, q.DC); Z = lo \ full(dev, q.hG); Q = full(dev, q.CC); Q .-= Zc' * Zc; Q .= (Q .+ Q') ./ 2; gram!(view(K, 1:nk, 1:nk), Z); k = dev(s.k[:, t]); P = k .* M; view(P, :, 1:nk) .+= full(dev, q.B) .- Zc' * Z; Z = Zc = nothing; W = t == 1 ? Q : k .* before .* k' .+ Q; parts[t] = nothing; jt = nu * T + ns * (t - 1)
        if t < T; wd = Array(diag(W)); for i in 1:ns; held[jt+i] && wd[i] > 0 && (h[jt+i] = min(h[jt+i], 1e8 / wd[i])); end; H = dev(h[jt+1:jt+ns]);      # a level that is a number (never one at a limit: the passes would overshoot): more weight says no more and costs digits
            D = .-P; i = findall(>(0), of[jt+1:jt+ns]); view(D, [CartesianIndex(x, of[jt+x]) for x in i]) .+= dev(phi[jt.+i])
            still = findall(iszero, wd); V = copy(W); isempty(still) || (view(V, [CartesianIndex(x, x) for x in still]) .= 1); V = Scaled(V); push!(least, V.least); L = V.d .* tril(V.c.factors); post(h_) = (V = L' * (h_ .* L); V .= (V .+ V') ./ 2; V = half(Scaled(plus!(V, 1)), copy(L')); V = V' * V; isempty(still) || (V[still, :] .= 0; V[:, still] .= 0); V); Xn = post(H)      # still: no flow has reached this level yet
            hc = h[jt+1:jt+ns]; tight = least[end] < TWO[] ? findall(hc .* wd .> 1) : Int[]; Hb = isempty(tight) ? H : (hc[tight] .= 0; dev(hc))
            hs = sqrt.(Hb); E = cholesky!(Symmetric(plus!(hs .* W .* hs', 1), :L)); Y = lower(E) \ (hs .* D); gram!(K, Y)
            if isempty(tight); J[t] = stay(home, copy(((upper(E) \ Y) .* hs)')); X[t] = stay(home, Stage(Xn, tight, nothing)); M = P .+ Xn * (H .* D)
            else; Pb = post(Hb); ha = dev(h[jt.+tight]); S = Scaled(plus!(Pb[tight, tight], 1 ./ ha)); HD = Hb .* D; qq = Pb * HD; U = D[tight, :] .- qq[tight, :]; gram!(K, half(S, U)); ja = S \ U; move = qq .+ Pb[:, tight] * ja; jj = Hb .* (D .- move); jj[tight, :] .= ja; J[t] = stay(home, copy(jj')); M = P .+ move; M[tight, :] .= P[tight, :] .+ D[tight, :] .- ja ./ ha; X[t] = stay(home, Stage(Pb, tight, S)); end; before = Xn; TF[t] = stay(home, TF[t])
        else; Kl = spzeros(nz, nz); Rc = zeros(ns, nz); for i in 1:ns; Rc[i, nk+i] = 1; w, c = h[jt+i], of[jt+i]; Kl[nk+i, nk+i] += w; c > 0 && (Kl[nk+i, c] -= w * phi[jt+i]; Kl[c, c] += w * phi[jt+i]^2); end
            for l in 1:s.nl; sums(s, l) && continue; i, v = findnz(s.whole[l, nv_(s)+ns*(T-1)+1:end]); i = [x > ns ? x - ns : x + nk for x in i]; for (i1, v1) in zip(i, v), (i2, v2) in zip(i, v); i1 >= i2 && (Kl[i1, i2] += d[end-s.nl+l] * v1 * v2); end; end      # a limit on last levels and capacities alone
            i, c, v = findnz(Kl); view(K, CartesianIndex.(i, c)) .+= dev(v); R = dev(Rc); last = Scaled(W); push!(least, last.least); gram!(K, half(last, R .- P)); J[t] = stay(home, copy((last \ (R .- P))')); TF[t] = stay(home, TF[t]); end; end; settle(home)
    F = Scaled(tril(K) .+ tril(K, -1)'); push!(least, F.least); end; return Year(s, h, phi, of, step, TF, X, J, last, R, F, dev, home, big, least)
end
"gives the matrices of the steps back at once: they fill the memory, and a reference forgotten somewhere would keep them beside the next ones"
function clear!(y::Year); for v in (y.T, y.X, y.J); for i in eachindex(v); give!(v[i]); v[i] = nothing; end; end; GC.gc(); trim!(); end
"freed pieces of up to a megabyte (the sparse parts of the steps) go back to the system too: kept, they add up by 2 GB a Newton step at 2 920 steps"
trim!() = Sys.islinux() && ccall(:malloc_trim, Cint, (Csize_t,), 0)
give!(x) = nothing      # its memory may be used again
settle(home) = nothing      # waits until what `stay` sends has arrived
"a matrix or factor of a step where it is kept"
stay(home, x) = x
taken(dev) = 0.0      # GB held on the card
const CLOCK = zeros(4)      # seconds: sparse part of the steps, dense part, passes; number of passes

sums(s::Shape, l) = nnz(s.whole[l, 1:nv_(s)]) > 0; nv_(s::Shape) = s.nu * s.T
"f(t) for every step, on all threads (a step's flows need nothing from the others once K and the levels are known)"
function every(f, T); b = BLAS.get_num_threads(); BLAS.set_num_threads(1); out = Vector{Any}(undef, T); Threads.@threads :dynamic for t in 1:T; out[t] = f(t); end; BLAS.set_num_threads(b); return out; end
\(y::Year, r::AbstractVector) = (local x; CLOCK[3] += @elapsed x = solve(y, r); CLOCK[4] += 1; x)
function solve(y::Year, r::AbstractVector)
    up(A, x) = Array(A * y.home(x)); s = y.s; (; T, nu, ns, nk) = s; nv = nu * T; nx = nv + ns * T; n_ = ns; f = r[1:nx]; r2 = @view r[nx+nk+1:end]; rk = r[nx+1:nx+nk]; oe = s.eqs; for (i, (j, k)) in enumerate(s.ties); j > nx ? (rk[j-nx] += y.big * r2[oe+i]) : (f[j] += (j > nv ? y.h[j] : y.big) * r2[oe+i]; k > 0 && (rk[k] -= s.tie[i] * y.big * r2[oe+i])); end
    fv(t) = @view f[nu*(t-1)+1:nu*t]; fe(t) = f[nv+ns*(t-1)+1:nv+ns*t]; H(t) = y.h[nv+ns*(t-1)+1:nv+ns*t]; a(t) = s.scale[t] .* r2[s.rows[t]]; ob = (s.rows[2][1] - 1) * T; c(t) = r2[ob.+(ns*(t-1)+1:ns*t)]
    moved(K, r_) = [y.of[j] > 0 ? y.phi[j] * K[y.of[j]] : 0.0 for j in r_]; units(t) = nu*(t-1)+1:nu*t; lv(t) = nv+ns*(t-1)+1:nv+ns*t
    b = vcat(rk, zeros(ns)); back!(b, w, r_) = (for (i, j) in enumerate(r_); y.of[j] > 0 && (b[y.of[j]] += y.phi[j] * w[i]); end)
    # forth with K = z = 0: the right side of (K, z)
    m = zeros(n_); first_ = every(t -> flows(y.step[t], y.T[t], fv(t), a(t)), T); for t in 1:T; u, l = first_[t]; back!(b, fv(t) .- s.A[t]' * l, units(t)); p = s.k[:, t] .* m .+ s.C[t] * u .+ c(t)
        if t < T; h = H(t); g = fe(t); back!(b, g, lv(t)); hi = [x > 0 ? 1 / x : 0.0 for x in h]; b .+= up(y.J[t], p .- hi .* g); m, _ = levels(y.X[t], y.home, h, p, g, zeros(ns)); else; b .+= up(y.J[t], p); b[nk+1:end] .+= fe(t); end; end
    K = Array(y.C \ y.dev(b)); z = K[nk+1:end]
    # forth and back with them
    ms = Vector{Vector{Float64}}(undef, T); m = z; ws = [moved(K, units(t)) for t in 1:T]; second = every(t -> flows(y.step[t], y.T[t], fv(t), a(t) .- s.A[t] * ws[t])[1], T); for t in 1:T; w = ws[t]; u = second[t]; p = s.k[:, t] .* m .+ s.C[t] * (u .+ w) .+ c(t); ms[t] = p; t == T && break; m, _ = levels(y.X[t], y.home, H(t), p, fe(t), moved(K, lv(t))); end
    x = zeros(nx + nk); w2 = zeros(length(r2)); g = Array(y.last \ (y.dev(ms[T]) .- y.R * y.dev(K))); x[nx+1:end] = K[1:nk]; gs = Vector{Vector{Float64}}(undef, T)
    for t in T:-1:1; if t == T; e = z; else; e, g = levels(y.X[t], y.home, H(t), ms[t], fe(t) .- s.k[:, t+1] .* g, moved(K, lv(t))); end
        x[lv(t)] = e; gs[t] = g; w2[ob.+(ns*(t-1)+1:ns*t)] = .-g; end
    third = every(t -> flows(y.step[t], y.T[t], fv(t) .- s.C[t]' * gs[t], a(t) .- s.A[t] * ws[t]), T); for t in 1:T; u, l = third[t]; x[units(t)] = u .+ ws[t]; w2[s.rows[t]] = s.scale[t] .* l; end
    for (i, (j, k)) in enumerate(s.ties); q = k > 0 ? s.tie[i] * x[nx+k] : 0.0; w2[oe+i] = (nv < j <= nx ? y.h[j] : y.big) * (x[j] - q - r2[oe+i]); end
    return vcat(x, w2)
end

"with the limits that sum flows over the whole time (d: their curvatures, last in the list): one solve each and a small matrix. times: the whole system, to sharpen these solves and the small matrix"
struct Limited; y::Year; G::SparseMatrixCSC{Float64,Int}; U::Matrix{Float64}; small::Any; end
function Limited(s::Shape, d, soft, times; passes=2, dev=Array, home=dev)
    y = Year(s, d, soft; dev, home); l = filter(i -> sums(s, i), 1:s.nl); w = d[end-s.nl.+l]; G = s.whole[l, :]; n = size(G, 2); m = s.eqs + length(s.ties); U = zeros(n + m, length(l)); isempty(l) && return Limited(y, G, U, nothing)
    for j in eachindex(l); g = vcat(Vector(G[j, :]), zeros(m)); u = y \ g; for _ in 2:passes; r = g .- times(u); r[1:n] .+= G' * (w .* (G * u[1:n])); u .+= y \ r; end; U[:, j] = u; end
    return Limited(y, G, U, lu(Diagonal(1 ./ w) + G * U[1:n, :]))
end
\(F::Limited, r::AbstractVector) = (x = F.y \ r; F.small === nothing || (x .-= F.U * (F.small \ (F.G * x[1:size(F.G, 2)]))); x)
end
