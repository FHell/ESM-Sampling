# S1, towards long times: one Newton step at a centre (capacities held) with all levels of a step together, block by block in time, against a direct solve of the whole. How many digits are left in single and in double?
# usage: julia sectors/scripts/block_form.jl FILE CENTRES.jls steps=1:64 every=8 tied=ties.txt [which=3,5] [out=30000] [passes=4] [nudge=0: roundings added to a scaled diagonal before its Cholesky factor] [gmres=0: that many steps of GMRES instead of plain passes, error after every one] [forms=sums,differences] [digits=32,64]
# Two forms of the elimination in time, with H the curvature of the levels' own limits, Q_t the answer of a step's inflows to the levels' prices (sparse solve of the step), k what a level keeps:
#   sums:        W_t = k X_(t-1) k + Q_t, X_t = (H_t + W_t^-1)^-1. Only sums of positive matrices. Kept: X_t (one triangle a step). Forth: p = k m + q, m = p + X (f - H p); back: e = m - X k g, g = H e - f + k g.
#   differences: P_t = H_t + Q_t^-1 + k Q_(t+1)^-1 k - (Q_t^-1 k) P_(t-1)^-1 (k Q_t^-1) (theory/43 §43.5). Kept: the Cholesky factor of P_t.
# The step's own solve: sparse=1 (default) LU of [H A'; A 0]; sparse=0 dense Cholesky of A H^-1 A' over the balances (flows without limits get a small curvature, floor = that share of 1 / (beta v^2)).
#   sparse=2: the loosest flows carry the balances. A' H^-1/2 is factored with the pivots chosen by size (UMFPACK, no scaling of rows): its pivot rows are a basis L of flows, the others are N. With S = A_L^-1 A_N the flows N are free of balances, curvature H_N + S' H_L S; its inverse is taken through the basis, T = I + H_L^1/2 S H_N^-1 S' H_L^1/2 (dense, one row per balance). In a basis of largest weights the difference left loses a bounded share only.
# The return of the year: the last level z is set apart, with its matrix from the paths of all unit z (a sum of positive terms as well in the form of sums).
using SparseArrays, LinearAlgebra, Printf, Serialization
include(joinpath(@__DIR__, "..", "src", "network.jl")); using .SectorNetwork; include(joinpath(@__DIR__, "..", "src", "centre.jl")); using .Centres
option(k, d) = (i = findfirst(startswith(k * "="), ARGS); i === nothing ? d : String(split(ARGS[i], "="; limit=2)[2]))
steps = (r = parse.(Int, split(option("steps", "1:24"), ":")); collect(r[1]:parse(Int, option("every", "1")):r[end])); tied = [(String(a), String(b), parse(Float64, x)) for (a, b, x) in split.(readlines(option("tied", "")), '\t')]; BLAS.set_num_threads(Threads.nthreads())
n, _ = ways_out(part_of(read_network(ARGS[1]; tied), steps), parse(Float64, option("out", "30000"))); p = Centres.assemble(n); const T, nu, ns, nb, nc = n.T, length(n.unit), length(n.level), length(n.bus), size(n.X, 1)

"the linear system of a Newton step towards ten times the beta: curvatures hv, he, right sides, the steps' sparse matrices"
function newton(r)
    x = vcat(vec(r.v), vec(r.e), r.K); s = max.(p.G * x .- p.h, 1e-12); w = 1e-3 / r.beta; h = vec(sum(Diagonal(w ./ s .^ 2) * (p.G .^ 2); dims=1)); f = -0.9w .* (p.G' * (1 ./ s)); ne = size(p.A, 1)
    for i in ne-p.fixed+1:ne; j = findnz(p.A[i, :])[1][1]; h[j] = 1e12; f[j] = 0; end; hv, he, fv, fe = reshape(h[1:nu*T], nu, T), reshape(h[nu*T+1:(nu+ns)*T], ns, T), reshape(f[1:nu*T], nu, T), reshape(f[nu*T+1:(nu+ns)*T], ns, T)
    for t in 1:T, u in 1:nu; n.lo[u, t] == n.hi[u, t] && (hv[u, t] = 1e12; fv[u, t] = 0); end
    A = map(1:T) do t; B = copy(n.B); for (b, u, y) in n.varying; B[b, u] += y[t]; end; M = vcat(B, n.X); q = vec(maximum(abs, M; dims=2)); Diagonal(1 ./ max.(q, 1e-12)) * M; end
    soft = parse(Float64, option("floor", "1e-4")) * w ./ max.(abs.(r.v), 1.0) .^ 2; return (; soft, hv, he, fv, fe, A, C=[n.wl[t] .* n.C for t in 1:T], k=[t > 1 || n.cyclic[s] ? n.keep[s, t] : 0.0 for s in 1:ns, t in 1:T])
end
before(t) = t > 1 ? t - 1 : T; after(t) = t < T ? t + 1 : 1
"what is left of the right sides: flows, levels, balances, level equations; x = (v, e, l, g), g the price of a level"
residual(q, x) = (v = q.fv .- q.hv .* x.v; e = q.fe .- q.he .* x.e; a = similar(x.l); c = similar(x.e); for t in 1:T; v[:, t] .-= q.A[t]' * x.l[:, t] .+ q.C[t]' * x.g[:, t]; e[:, t] .+= x.g[:, t] .- q.k[:, after(t)] .* x.g[:, after(t)]; a[:, t] = -(q.A[t] * x.v[:, t]); c[:, t] = -(x.e[:, t] .- q.k[:, t] .* x.e[:, before(t)] .- q.C[t] * x.v[:, t]); end; (v, e, a, c))
nothing_(q) = (; v=zero(q.fv), e=zero(q.fe), l=zeros(size(q.A[1], 1), T), g=zero(q.fe)); plus(a, b) = (; v=a.v .+ b.v, e=a.e .+ b.e, l=a.l .+ b.l, g=a.g .+ b.g)

const NUDGE = parse(Float64, option("nudge", "0"))
"Cholesky factor of a positive matrix scaled by its diagonal, a few roundings added to it; its inverse"
function scaled(M::Matrix{R}) where {R}; d = sqrt.(max.(diag(M), floatmin(R) * R(1e6))); Z = Symmetric(M ./ d ./ d', :L); add = R(NUDGE) * eps(R); while true; c = cholesky(Z + add * I; check=false); issuccess(c) && return (; c, d, add, least=Float64(minimum(abs2, diag(c.factors)))); add = max(10add, eps(R) / 4); end; end
solve(F, B) = (F.c \ (B ./ F.d)) ./ F.d; inverse(F) = (M = inv(F.c) ./ F.d ./ F.d'; (M .+ M') ./ 2)

const SPARSE = parse(Int, option("sparse", "1"))
struct Dense; hi::Vector{Float64}; A::SparseMatrixCSC{Float64,Int}; N::Any; end
function Dense(h, A); hi = 1 ./ h; return Dense(hi, A, scaled(Matrix(A * Diagonal(hi) * A'))); end
function Base.:\(f::Dense, r); nv = length(f.hi); rv, ra = r[1:nv, :], r[nv+1:end, :]; l = solve(f.N, f.A * (f.hi .* rv) .- ra); y = vcat(f.hi .* (rv .- f.A' * l), l); ndims(r) == 1 ? vec(y) : y; end
struct Basis; L::Vector{Int}; N::Vector{Int}; F::Any; hl::Vector{Float64}; hi::Vector{Float64}; S::SparseMatrixCSC{Float64,Int}; D::Matrix{Float64}; T::Any; C::Matrix{Float64}; end      # D = H_L^1/2 S H_N^-1/2
function Basis(h, A, C)
    m = size(A, 1); c = SparseArrays.UMFPACK.get_umfpack_control(Float64, Int); c[SparseArrays.UMFPACK.JL_UMFPACK_SCALE] = 0; c[SparseArrays.UMFPACK.JL_UMFPACK_PIVOT_TOLERANCE] = 1.0; c[SparseArrays.UMFPACK.JL_UMFPACK_SINGLETONS] = 0; c[6] = 1;      # singletons would be taken whatever their size; 6: no symmetric strategy
     w = 1 ./ sqrt.(max.(h, 1e-8minimum(x -> x > 0 ? x : Inf, h))); L = lu(sparse((A * Diagonal(w))'); control=c).p[1:m]; N = setdiff(1:length(h), L)
    F = lu(A[:, L]); S = F \ Matrix(A[:, N]); S[abs.(S).<1e-13] .= 0; hi = 1 ./ h[N]; any(isinf, hi) && error("$(count(isinf, hi)) of $(count(iszero, h)) flows without limits outside the basis"); hl = sqrt.(h[L]); D = hl .* S .* sqrt.(hi)'; M = D * D'; for i in 1:m; M[i, i] += 1; end; BIG[] = max(BIG[], maximum(abs, D))
    return Basis(L, N, F, hl, hi, sparse(S), D, cholesky(Symmetric(M)), Matrix(C[:, N]) .- C[:, L] * S)
end
const BIG = Ref(0.0)
freed(f::Basis, x) = (r = sqrt.(f.hi); y = r .* x; r .* (y .- f.D' * (f.T \ (f.D * y))))      # (H_N + S' H_L S)^-1 x
inflow(f::Basis, C) = (Y = f.C .* sqrt.(f.hi)'; Z = f.T.L \ (f.D * Y'); Y * Y' .- Z' * Z)
function Base.:\(f::Basis, r::AbstractVector); nv = length(f.L) + length(f.N); rv, ra = r[1:nv], r[nv+1:end]; v = zeros(nv); b = f.F \ ra; n_ = freed(f, rv[f.N] .- f.S' * (rv[f.L] .- f.hl .^ 2 .* b)); v[f.N] = n_; v[f.L] = b .- f.S * n_; return vcat(v, f.F' \ (rv[f.L] .- f.hl .^ 2 .* v[f.L])); end
stepped(q, t) = SPARSE == 2 ? Basis(max.(q.hv[:, t], q.soft[:, t]), q.A[t], q.C[t]) : SPARSE == 1 ? (m = size(q.A[t], 1); lu(sparse(vcat(hcat(spdiagm(q.hv[:, t]), q.A[t]'), hcat(q.A[t], spzeros(m, m)))))) : Dense(max.(q.hv[:, t], q.soft[:, t]), q.A[t])
struct Form{R}; way::Symbol; step::Vector{Any}; Q::Vector{Matrix{R}}; X::Vector{Any}; W::Any; z::Any; added::Float64; least::Vector{Float64}; seconds::Float64; end
function Form(R, way, q)
    step = Vector{Any}(undef, T); Q = Vector{Matrix{R}}(undef, T); Threads.@threads for t in 1:T; local F, Y, M, m; m = size(q.A[t], 1); F = stepped(q, t); M = F isa Basis ? inflow(F, q.C[t]) : (Y = F \ Matrix(vcat(q.C[t]', spzeros(m, ns))); q.C[t] * Y[1:nu, :]); step[t] = F; Q[t] = R.((M .+ M') ./ 2); end
    took = @elapsed begin; H = [R.(q.he[:, t]) for t in 1:T]; k = [R.(q.k[:, t]) for t in 1:T]; X = Vector{Any}(undef, T); added = 0.0; local WT; least = Float64[]
    if way == :sums
        W = copy(Q[1]); for t in 1:T; F = scaled(W); push!(least, F.least); added = max(added, F.add); t == T && (WT = F; break); V = inverse(F); for s in 1:ns; V[s, s] += H[t][s]; end; G = scaled(V); added = max(added, G.add); X[t] = inverse(G); W = k[t+1] .* X[t] .* k[t+1]' .+ Q[t+1]; end
    else
        S = [(F = scaled(M); added = max(added, F.add); inverse(F)) for M in Q]; WT = nothing; P = nothing
        for t in 1:T-1; M = S[t] .+ k[t+1] .* S[t+1] .* k[t+1]'; for s in 1:ns; M[s, s] += H[t][s]; end; t > 1 && (M .-= (U = S[t] .* k[t]'; U * solve(P, U'))); P = scaled((M .+ M') ./ 2); push!(least, P.least); added = max(added, P.add); X[t] = P; end; Q = S; end; end
    f = Form{R}(way, step, Q, X, WT, nothing, added, least, took); E, G = path(f, q, zeros(R, ns, ns, T), nothing, Matrix{R}(I, ns, ns)); M = Matrix(Diagonal(R.(q.he[:, T])))
    for t in 1:T; t < T && (M .+= E[t]' * (R.(q.he[:, t]) .* E[t])); M .+= way == :sums ? G[t]' * (Q[t] * G[t]) : (D = E[t] .- R.(q.k[:, t]) .* E[before(t)]; D' * (Q[t] * D)); end; F = scaled((M .+ M') ./ 2); return Form{R}(way, step, Q, X, WT, F, max(added, F.add), least, took)
end
"levels and prices for given inflows q0 (levels x T), right sides f and last level z"
function path(f::Form{R}, q, q0, fe, z) where {R}
    H(t) = R.(q.he[:, t]); k(t) = R.(q.k[:, t]); w = size(z, 2); in_(t) = w > 1 ? R(0) : q0[:, t:t]; f_(t) = fe === nothing ? R(0) : fe[:, t:t]; E = Vector{Matrix{R}}(undef, T); G = similar(E); E[T] = z
    if f.way == :sums
        M = similar(E); m = z; local pT; for t in 1:T; pt = k(t) .* m .+ in_(t); t == T && (pT = pt; break); m = pt .+ f.X[t] * (f_(t) .- H(t) .* pt); M[t] = m; end
        G[T] = solve(f.W, pT .- z); for t in T-1:-1:1; E[t] = M[t] .- f.X[t] * (k(t + 1) .* G[t+1]); G[t] = H(t) .* E[t] .- f_(t) .+ k(t + 1) .* G[t+1]; end
    else
        S = f.Q; Y = similar(E); b = nothing; for t in 1:T-1; c = f_(t) .+ S[t] * (in_(t) .* ones(R, ns, w)) .- k(t + 1) .* (S[t+1] * (in_(t + 1) .* ones(R, ns, w))); t == 1 && (c = c .+ S[1] * (k(1) .* z)); t == T - 1 && (c = c .+ k(T) .* (S[T] * z)); t > 1 && (c = c .+ S[t] * (k(t) .* Y[t-1])); Y[t] = solve(f.X[t], c); end
        for t in T-1:-1:1; E[t] = t == T - 1 ? Y[t] : Y[t] .+ solve(f.X[t], k(t + 1) .* (S[t+1] * E[t+1])); end; for t in 1:T; G[t] = -(S[t] * (E[t] .- k(t) .* E[before(t)] .- in_(t))); end; end
    return E, G
end
"one pass: an approximate answer to the residual (v, e, a, c)"
function answer(f::Form{R}, q, (rv, re, ra, rc)) where {R}
    m = size(ra, 1); q0 = similar(re); for t in 1:T; q0[:, t] = q.C[t] * (f.step[t] \ vcat(rv[:, t], ra[:, t]))[1:nu] .+ rc[:, t]; end; big = max(maximum(abs, q0), 1e-300); q0 ./= big; fe = R.(re ./ big); q1 = R.(q0)
    E, G = path(f, q, q1, fe, zeros(R, ns, 1)); k1 = R.(q.k[:, 1]); z = solve(f.z, fe[:, T] .+ vec(G[T]) .- k1 .* vec(G[1])); E, G = path(f, q, q1, fe, reshape(z, ns, 1)); e = big .* Float64.(reduce(hcat, vec.(E))); g = big .* Float64.(reduce(hcat, vec.(G))); v = similar(rv); l = similar(ra)
    for t in 1:T; y = f.step[t] \ vcat(rv[:, t] .- q.C[t]' * g[:, t], ra[:, t]); v[:, t] = y[1:nu]; l[:, t] = y[nu+1:end]; end; return (; v, e, l, g)
end
"the whole at once in double, repeated on what is left in 128 bits"
function whole(q)
    m = size(q.A[1], 1); nv, nl = nu * T, ns * T; A = blockdiag(q.A...); K = spdiagm(0 => ones(nl)); for t in 1:T, s in 1:ns; K[s+ns*(t-1), s+ns*(before(t)-1)] -= q.k[s, t]; end; C = blockdiag(q.C...)
    J = vcat(hcat(A, spzeros(m * T, nl)), hcat(-C, K)); M = vcat(hcat(spdiagm(vcat(vec(q.hv), vec(q.he))), J'), hcat(J, spzeros(m * T + nl, m * T + nl))); b = vcat(vec(q.fv), vec(q.fe), zeros(m * T + nl)); F = lu(M); B = BigFloat.(M); setprecision(BigFloat, 128); x = BigFloat.(F \ b); d = Float64[]; for _ in 1:12; y = F \ Float64.(b .- B * x); x .+= y; push!(d, norm(y[1:nv+nl] .* sqrt.(vcat(vec(q.hv), vec(q.he))))); end
    size_ = norm(Float64.(x[1:nv+nl]) .* sqrt.(vcat(vec(q.hv), vec(q.he)))); return (; v=reshape(Float64.(x[1:nv]), nu, T), e=reshape(Float64.(x[nv+1:nv+nl]), ns, T), last=d[end] / size_, size=size_)
end
"m steps of GMRES on the whole system, the block form before it from the right; the answer after every step"
function krylov(f, q, m)
    w = max.(sqrt.(vcat(vec(q.hv), vec(q.he))), 1e-5); nv, ne = length(q.fv), length(q.fe); nl = length(nothing_(q).l); pack(r) = vcat(vec(r[1]) ./ w[1:nv], vec(r[2]) ./ w[nv+1:end], vec(r[3]), vec(r[4])); open_(y) = (reshape(y[1:nv] .* w[1:nv], size(q.fv)), reshape(y[nv+1:nv+ne] .* w[nv+1:end], size(q.fe)), reshape(y[nv+ne+1:nv+ne+nl], :, T), reshape(y[nv+ne+nl+1:end], size(q.fe)))
    b = pack(residual(q, nothing_(q))); V = [b ./ norm(b)]; Z = Any[]; H = zeros(m + 1, m); out = Any[]; for j in 1:m; z = answer(f, q, open_(V[j])); push!(Z, z); y = b .- pack(residual(q, z)); for _ in 1:2, i in 1:j; c = dot(V[i], y); H[i, j] += c; y .-= c .* V[i]; end; H[j+1, j] = norm(y); push!(V, y ./ H[j+1, j]); c = H[1:j+1, 1:j] \ vcat(norm(b), zeros(j)); x = nothing_(q); for i in 1:j; x = plus(x, map(a -> c[i] .* a, Z[i])); end; push!(out, x); end; return out
end
c = deserialize(ARGS[2]).centres
for i in parse.(Int, split(option("which", "3,5"), ",")); q = newton(c[i]); w = whole(q); @printf("beta %.3g: reference, last correction %.1e of the step\n", c[i].beta, w.last); flush(stdout)
    for way in Symbol.(split(option("forms", "sums,differences"), ",")), R in [d == "32" ? Float32 : Float64 for d in split(option("digits", "32,64"), ",")]; f = try; Form(R, way, q); catch err; println("  $way $R: ", first(sprint(showerror, err), 300)); continue; end; err(x) = @sprintf("%.1e", sqrt(sum(q.hv .* (x.v .- w.v) .^ 2) + sum(q.he .* (x.e .- w.e) .^ 2)) / w.size); g = parse(Int, option("gmres", "0")); x = nothing_(q)
        out = g > 0 ? err.(krylov(f, q, g)) : [(x = plus(x, answer(f, q, residual(q, x))); err(x)) for _ in 1:parse(Int, option("passes", "4"))]; SPARSE == 2 && @printf("  largest of H_L^1/2 S H_N^-1/2: %.1e\n", BIG[]); @printf("  %-12s %s: error after 1, 2, .. passes %s; added to the diagonals %.0e, smallest pivot of a step %s; %.1f s\n", way, R, join(out, " "), f.added, join((@sprintf("%.0e", y) for y in f.least), " "), f.seconds); flush(stdout); end; end
