# theory/43 §43.5 (i), Lemma 181, on the real cut. A copy of sectors/scripts/block_form.jl (1 January 2027) with further forms: one (X by one sum), two (tight limits by their prices), basis (levels in units of the step's loosest flows: `Own`), basistwo (both: the one that works); swap and names ending in 32 (kept matrix in single) are the attempts that failed.
# usage: as block_form.jl, with sparse=2 floor=1e-14 digits=64 forms=one,basistwo [keep=PATH: reference solutions kept there] [reference=0: none; the length of each pass's correction instead of its error]
# Two forms of the elimination in time, with H the curvature of the levels' own limits, Q_t the answer of a step's inflows to the levels' prices (sparse solve of the step), k what a level keeps:
#   sums:        W_t = k X_(t-1) k + Q_t, X_t = (H_t + W_t^-1)^-1. Only sums of positive matrices. Kept: X_t (one triangle a step). Forth: p = k m + q, m = p + X (f - H p); back: e = m - X k g, g = H e - f + k g.
#   differences: P_t = H_t + Q_t^-1 + k Q_(t+1)^-1 k - (Q_t^-1 k) P_(t-1)^-1 (k Q_t^-1) (theory/43 §43.5). Kept: the Cholesky factor of P_t.
# The step's own solve: sparse=1 (default) LU of [H A'; A 0]; sparse=0 dense Cholesky of A H^-1 A' over the balances (flows without limits get a small curvature, floor = that share of 1 / (beta v^2)).
#   sparse=2: the loosest flows carry the balances. A' H^-1/2 is factored with the pivots chosen by size (UMFPACK, no scaling of rows): its pivot rows are a basis L of flows, the others are N. With S = A_L^-1 A_N the flows N are free of balances, curvature H_N + S' H_L S; its inverse is taken through the basis, T = I + H_L^1/2 S H_N^-1 S' H_L^1/2 (dense, one row per balance). In a basis of largest weights the difference left loses a bounded share only.
# The return of the year: the last level z is set apart, with its matrix from the paths of all unit z (a sum of positive terms as well in the form of sums).
using SparseArrays, LinearAlgebra, Printf, Serialization
include(joinpath(@__DIR__, "..", "..", "sectors", "src", "network.jl")); using .SectorNetwork; include(joinpath(@__DIR__, "..", "..", "sectors", "src", "centre.jl")); using .Centres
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
"levels of a step in units of its own loosest flows: C the freed columns of a basis of them, Q what the step can move in these units (near the identity by construction)"
function Own(f::Basis)
    C = copy(f.C); C[abs.(C).<1e-12] .= 0; r = sqrt.(f.hi); B = lu(Matrix((C .* r')')).p[1:ns]; R_ = setdiff(1:length(r), B); K = lu(C[:, B]); E = K \ C[:, R_]; E[abs.(E).<1e-12] .= 0; E = E .* r[R_]' ./ r[B]
    Z = f.T.L \ (f.D[:, B]' .+ 0)' ; Z = f.T.L \ (f.D[:, B] .+ f.D[:, R_] * E'); Q = I + E * E' .- Z' * Z; push!(OWN, maximum(abs, E), minimum(eigvals(Symmetric(Q ./ sqrt.(diag(Q)) ./ sqrt.(diag(Q))')))); return (; C=C[:, B], r=r[B], K, Q)
end
const OWN = Float64[]
struct Form{R}; way::Symbol; step::Vector{Any}; Q::Vector{Matrix{R}}; X::Vector{Any}; W::Any; z::Any; added::Float64; least::Vector{Float64}; seconds::Float64; end
function Form(R, way, q)
    step = Vector{Any}(undef, T); Q = Vector{Matrix{R}}(undef, T); Threads.@threads for t in 1:T; local F, Y, M, m; m = size(q.A[t], 1); F = once(q, t); M = F isa Basis ? inflow(F, q.C[t]) : (Y = F \ Matrix(vcat(q.C[t]', spzeros(m, ns))); q.C[t] * Y[1:nu, :]); step[t] = F; Q[t] = R.((M .+ M') ./ 2); end
    took = @elapsed begin; H = [R.(q.he[:, t]) for t in 1:T]; k = [R.(q.k[:, t]) for t in 1:T]; X = Vector{Any}(undef, T); added = 0.0; local WT; least = Float64[]
    if way == :basis || way == :basistwo
        own = Vector{Any}(undef, T); for t in 1:T; own[t] = Own(step[t]); end; V(t, x) = (own[t].K \ x) ./ own[t].r; Yf = zeros(ns, ns)
        for t in 1:T; P = V(t, k[t] .* Yf); W = own[t].Q .+ (t > 1 ? P * P' : 0 .* P); W = (W .+ W') ./ 2; F = scaled(W); push!(least, F.least); if t == T; WT = (; F, o=own[T]); break; end
            L = own[t].C * (own[t].r .* (F.d .* Matrix(F.c.L))); C = cholesky(Symmetric(I + L' * (H[t] .* L))); Yf = Matrix((C.L \ L')'); way == :basis && (X[t] = (; Z=Matrix(KEEP[].(Yf * Yf')), c=zeros(0), tight=falses(0)); continue)
            x = vec(sum(abs2, Yf; dims=2)); h = H[t]; tight = h .* x .> 0.5; b, a_ = findall(.!tight), findall(tight); nb = length(b); C = cholesky(Symmetric(I + L[b, :]' * (h[b] .* L[b, :]))); Y = Matrix((C.L \ L')'); Yb, Ya = Y[b, :], Y[a_, :]; S = Ya * Ya' .+ Diagonal(1 ./ h[a_]); d = sqrt.(diag(S)); fac = cholesky(Symmetric((S ./ d) ./ d')); K_ = KEEP[]; cb = sqrt.(vec(sum(abs2, Yb; dims=2)))
            push!(SHARE, length(a_) / ns); X[t] = (; c=[1.0], two=true, b, a=a_, cb, d, Z=Matrix(K_.((Yb * Yb') ./ cb ./ cb')), U=Matrix(K_.((Yb * Ya') ./ cb ./ d')), F=LowerTriangular(Matrix(K_.(Matrix(fac.L))))); end
    elseif way == :swap || way == :one || way == :two
        W = copy(Q[1]); for t in 1:T; F = scaled(W); push!(least, F.least); t == T && (WT = F; break); L = F.d .* Matrix(F.c.L); h = H[t]; a = sqrt.(h); A = L' .* a'; Y = cholesky(Symmetric(I + A * A')).L \ L'; x = Y' * Y
            if way == :two; tight = h .* diag(x) .> 0.5; b, a_ = findall(.!tight), findall(tight); o = vcat(b, a_); nb = length(b); ns_ = length(o); d = F.d[o]; L = d .* Matrix(cholesky(Symmetric((W[o, o] ./ d) ./ d')).L); Lb = L[1:nb, 1:nb]; Lab = L[nb+1:ns_, 1:nb]; La = L[nb+1:ns_, nb+1:ns_]
                C = cholesky(Symmetric(I + Lb' * (h[b] .* Lb))); Yb = (C.L \ Lb')'; Ya = (C.L \ Lab')'; S = Ya * Ya' .+ La * La' .+ Diagonal(1 ./ h[a_]); d = sqrt.(diag(S)); fac = cholesky(Symmetric((S ./ d) ./ d')); K_ = KEEP[]; cb = sqrt.(diag(Yb * Yb'))
                X[t] = (; c=[1.0], two=true, b, a=a_, cb, d, Z=Matrix(K_.((Yb * Yb') ./ cb ./ cb')), U=Matrix(K_.((Yb * Ya') ./ cb ./ d')), F=LowerTriangular(Matrix(K_.(Matrix(fac.L))))); push!(SHARE, length(a_) / ns)
            elseif way == :swap; N = inv(cholesky(Symmetric(I + A' * A))); N = (N .+ N') ./ 2; tight = diag(N) .< 0.5; c_ = [tight[i] ? a[i] : 1 / sqrt(x[i, i]) for i in 1:ns]; Z = c_ .* x .* c_'; dz = h .* diag(x); dn = diag(N)
                for j in 1:ns, i in 1:ns; tight[i] && tight[j] && (Z[i, j] = N[i, j]); tight[i] != tight[j] && dn[i] * dn[j] < dz[i] * dz[j] && (l = tight[i] ? j : i; Z[i, j] = -N[i, j] / a[l] * c_[l]); end
                X[t] = (; Z=Matrix(KEEP[].(Z)), c=c_, tight); else; X[t] = (; Z=Matrix(KEEP[].(x)), c=zeros(0), tight=falses(0)); end
            W = k[t+1] .* x .* k[t+1]' .+ Q[t+1]; W = (W .+ W') ./ 2; end
    elseif way == :sums
        W = copy(Q[1]); for t in 1:T; F = scaled(W); push!(least, F.least); added = max(added, F.add); t == T && (WT = F; break); V = inverse(F); for s in 1:ns; V[s, s] += H[t][s]; end; G = scaled(V); added = max(added, G.add); X[t] = inverse(G); W = k[t+1] .* X[t] .* k[t+1]' .+ Q[t+1]; end
    else
        S = [(F = scaled(M); added = max(added, F.add); inverse(F)) for M in Q]; WT = nothing; P = nothing
        for t in 1:T-1; M = S[t] .+ k[t+1] .* S[t+1] .* k[t+1]'; for s in 1:ns; M[s, s] += H[t][s]; end; t > 1 && (M .-= (U = S[t] .* k[t]'; U * solve(P, U'))); P = scaled((M .+ M') ./ 2); push!(least, P.least); added = max(added, P.add); X[t] = P; end; Q = S; end; end
    f = Form{R}(way, step, Q, X, WT, nothing, added, least, took); E, G = path(f, q, zeros(R, ns, ns, T), nothing, Matrix{R}(I, ns, ns)); M = Matrix(Diagonal(R.(q.he[:, T])))
    for t in 1:T; t < T && (M .+= E[t]' * (R.(q.he[:, t]) .* E[t])); M .+= way != :differences ? G[t]' * (Q[t] * G[t]) : (D = E[t] .- R.(q.k[:, t]) .* E[before(t)]; D' * (Q[t] * D)); end; F = scaled((M .+ M') ./ 2); return Form{R}(way, step, Q, X, WT, F, max(added, F.add), least, took)
end
const KEEP = Ref{Any}(Float64); const SHARE = Float64[]
"from r = n - H p: what the levels add to p, and the prices n - H e"
function give(X, h, r)
    isempty(X.c) && (d = X.Z * r; return d, r .- h .* d)
    if haskey(X, :two); b, a = X.b, X.a; F = LowerTriangular(Float64.(X.F)); U = X.cb .* Float64.(X.U) .* X.d'; ga = (F' \ (F \ ((r[a, :] ./ h[a] .- U' * r[b, :]) ./ X.d))) ./ X.d; d = similar(r); g = similar(r)
        g[a, :] = ga; d[a, :] = (r[a, :] .- ga) ./ h[a]; d[b, :] = X.cb .* (X.Z * (X.cb .* r[b, :])) .+ U * ga; g[b, :] = r[b, :] .- h[b] .* d[b, :]; return d, g; end
    a, b = findall(X.tight), findall(.!X.tight); va = r[a, :] ./ X.c[a]; vb = r[b, :] ./ X.c[b]; d = similar(r); p = similar(r); w = X.Z[a, a] * va .- X.Z[a, b] * vb; p[a, :] = X.c[a] .* w; d[a, :] = (r[a, :] .- p[a, :]) ./ h[a]
    d[b, :] = (X.Z[b, a] * va .+ X.Z[b, b] * vb) ./ X.c[b]; p[b, :] = r[b, :] .- h[b] .* d[b, :]; return d, p
end
"levels and prices for given inflows q0 (levels x T), right sides f and last level z"
function path(f::Form{R}, q, q0, fe, z) where {R}
    H(t) = R.(q.he[:, t]); k(t) = R.(q.k[:, t]); w = size(z, 2); in_(t) = w > 1 ? R(0) : q0[:, t:t]; f_(t) = fe === nothing ? R(0) : fe[:, t:t]; E = Vector{Matrix{R}}(undef, T); G = similar(E); E[T] = z
    if f.way in (:swap, :one, :two, :basis, :basistwo)
        P = similar(E); m = z; local pT; for t in 1:T; pt = k(t) .* m .+ in_(t); t == T && (pT = pt; break); P[t] = pt; m = pt .+ give(f.X[t], H(t), f_(t) .- H(t) .* pt)[1]; M = m; end
        G[T] = f.way in (:basis, :basistwo) ? (o = f.W.o; o.K' \ (solve(f.W.F, (o.K \ (pT .- z)) ./ o.r) ./ o.r)) : solve(f.W, pT .- z); for t in T-1:-1:1; r = f_(t) .- k(t + 1) .* G[t+1] .- H(t) .* P[t]; dl, pr = give(f.X[t], H(t), r); E[t] = P[t] .+ dl; G[t] = -pr; end
    elseif f.way == :sums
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
const STEPS = Dict{Int,Any}(); const LOCK = ReentrantLock()
once(q, t) = (f = lock(() -> get(STEPS, t, nothing), LOCK); f === nothing || return f; f = stepped(q, t); lock(() -> (STEPS[t] = f), LOCK); f)      # a step's own solve, the same for all forms of one centre
"a level that is a number (weight 1e12 in `newton`): 1e8 over the largest variance a step gives it says as much and costs no digits (as in sectors/src/year.jl)"
function capped(q)
    empty!(STEPS); Threads.@threads for t in 1:T; once(q, t); end; top = zeros(ns); for t in 1:T; top .= max.(top, diag(inflow(once(q, t), q.C[t]))); end; he = copy(q.he); for t in 1:T, s in 1:ns; he[s, t] == 1e12 && top[s] > 0 && (he[s, t] = min(1e12, 1e8 / top[s])); end
    println("levels that are numbers: ", count(==(1e12), q.he), " of ", length(q.he), ", weight times variance before the cap at most ", @sprintf("%.0e", maximum(1e12 .* top[[any(==(1e12), q.he[s, :]) for s in 1:ns]]; init=0.0))); return merge(q, (; he))
end
c = deserialize(ARGS[2]).centres
for i in parse.(Int, split(option("which", "3,5"), ",")); q = capped(newton(c[i])); kept_ = option("keep", ""); alone = option("reference", "1") == "0"; w = alone ? (; last=NaN, size=NaN) : isfile(kept_ * "_$i.jls") ? deserialize(kept_ * "_$i.jls") : whole(q); kept_ == "" || isfile(kept_ * "_$i.jls") || serialize(kept_ * "_$i.jls", w); @printf("beta %.3g: reference, last correction %.1e of the step\n", c[i].beta, w.last); flush(stdout)
    for way in Symbol.(split(option("forms", "sums,differences"), ",")), R in [d == "32" ? Float32 : Float64 for d in split(option("digits", "32,64"), ",")]; keep = KEEP[] = endswith(string(way), "32") ? Float32 : Float64; way_ = way; way = Symbol(replace(string(way), "32" => "")); f = try; Form(R, way, q); catch err; println("  $way $R: ", first(sprint(showerror, err), 300)); continue; end; len(a, b) = sqrt(sum(q.hv .* (a.v .- b.v) .^ 2) + sum(q.he .* (a.e .- b.e) .^ 2)); err(x) = @sprintf("%.1e", sqrt(sum(q.hv .* (x.v .- w.v) .^ 2) + sum(q.he .* (x.e .- w.e) .^ 2)) / w.size); g = parse(Int, option("gmres", "0")); x = nothing_(q)
        out = g > 0 ? err.(krylov(f, q, g)) : [(x0 = x; x = plus(x, answer(f, q, residual(q, x))); alone ? @sprintf("%.1e", len(x, x0) / len(x, nothing_(q))) : err(x)) for _ in 1:parse(Int, option("passes", "4"))]; SPARSE == 2 && @printf("  largest of H_L^1/2 S H_N^-1/2: %.1e\n", BIG[]); @printf("  %-12s %s: %s passes %s; added to the diagonals %.0e, smallest pivot of a step %s; %.1f s\n", way, R, alone ? "length of the correction (share of the answer) in" : "error after 1, 2, ..", join(out, " "), f.added, join((@sprintf("%.0e", y) for y in f.least), " "), f.seconds); flush(stdout); end; end
println("share of tight levels: ", round.(SHARE; digits=2))

println("basis of a step: largest entry, smallest eigenvalue of Q scaled: ", join((@sprintf("%.1e", x) for x in OWN), " "))
