# theory/43 §43.5 (l): how many capacities have to stay in the joint matrix of the capacities? C = own curvature (diagonal: the capacity's own limits and the rooms of its flows) + what ties it to others through balances and levels.
# A capacity whose tie is a small share of its diagonal is left out (kept by its diagonal alone); conjugate gradients on C with that count what it costs. Made with sectors/src/year.jl on the processor.
#   julia -t 32 theory/scripts/leave_out.jl NETWORK.nc TIES.txt steps=1:2920 every=365 STATE_OR_CENTRE.jls [...]
using SparseArrays, LinearAlgebra, Printf, Serialization, Statistics, Random
const S = joinpath(@__DIR__, "..", "..", "sectors", "src"); include(joinpath(S, "network.jl")); using .SectorNetwork; include(joinpath(S, "centre.jl")); using .Centres; include(joinpath(S, "year.jl")); import .Years
r = parse.(Int, split(split(ARGS[3], "=")[2], ":")); every_ = parse(Int, split(ARGS[4], "=")[2]); tied = [(String(a), String(b), parse(Float64, x)) for (a, b, x) in split.(readlines(ARGS[2]), '\t')]; BLAS.set_num_threads(Threads.nthreads())
n, _ = ways_out(part_of(read_network(ARGS[1]; tied), collect(r[1]:every_:r[end])), 30000.0); p = Centres.assemble(n); T, nu, ns, nk = n.T, length(n.unit), length(n.level), length(n.caps); nx = (nu + ns) * T; shape = Years.Shape(n, p); G = p.G; m = size(G, 1)
"the scales of centre.jl for the limits"
function scales(A, G); gs = ones(size(G, 1)); cs = ones(size(G, 2)); for _ in 1:8; a = [maximum(abs, view(nonzeros(M), nzrange(M, j)); init=0.0) for M in (A, G), j in 1:size(G, 2)]; q = [v > 0 ? 1 / sqrt(v) : 1.0 for v in vec(maximum(a; dims=1))]; A, G = A * Diagonal(q), G * Diagonal(q); cs .*= q
    f(M) = (r = zeros(size(M, 1)); for (i, _, v) in zip(findnz(M)...); r[i] = max(r[i], abs(v)); end; [v > 0 ? 1 / sqrt(v) : 1.0 for v in r]); A = Diagonal(f(A)) * A; q = f(G); G = Diagonal(q) * G; gs .*= q; end; return cs, gs; end
"the capacities' own curvature, as Years.Year adds it up"
function own_part(s, d, soft); (; T, nu, ns, nk) = s; nx = (nu + ns) * T; h = copy(soft); phi = zeros(nx); of = zeros(Int, nx); own = zeros(nk); for i in eachindex(s.var); j, w, f, k = s.var[i], d[i], s.phi[i], s.of[i]; j > nx && (own[j-nx] += w; continue); k > 0 && (of[j] = k); w == 0 && continue; q = h[j] + w; of[j] > 0 && (own[of[j]] += h[j] * w / q * (phi[j] - f)^2); phi[j] = (h[j] * phi[j] + w * f) / q; h[j] = q; end; return own; end
function counted(C, E, b, tol)      # iterations of conjugate gradients, residual in the norm of the preconditioner
    F = setdiff(axes(C, 1), E); L = cholesky(Symmetric(C[E, E])); dF = diag(C)[F]; prec(r) = (z = similar(r); z[E] = L \ r[E]; z[F] = r[F] ./ dF; z); x = zero(b); r = copy(b); z = prec(r); q = copy(z); rz = dot(r, z); r0 = rz; out = Int[]; left = copy(tol)
    for it in 1:300; Cq = C * q; a = rz / dot(q, Cq); x .+= a .* q; r .-= a .* Cq; z = prec(r); new = dot(r, z); q .= z .+ (new / rz) .* q; rz = new; while !isempty(left) && sqrt(rz / r0) < left[1]; push!(out, it); popfirst!(left); end; isempty(left) && break; end; return out; end
for f in ARGS[5:end]
    q = deserialize(f); if hasproperty(q, :centres); c = q.centres[end]; x = vcat(vec(c.v), vec(c.e), c.K); s_ = G * x .- p.h; mu = 1e-3 / c.beta; dv = mu ./ s_ .^ 2; comp = mu; X0 = x[1:nx]; far = s_
    else; cs, gs = scales(p.A, G); length(q.s) == m || error("$f is of another program"); dv = (q.z ./ q.s) .* gs .^ 2; comp = dot(q.s, q.z) / m; X0 = q.x[1:nx] .* cs[1:nx]; far = q.s ./ gs; x = q.x .* cs; end
    soft = 1e-11 .* comp ./ max.(abs.(X0), 1.0, median(far)) .^ 2; took = @elapsed y = Years.Year(shape, dv, soft); L = y.C.c.L; C = Matrix(L * L'); C .*= y.C.d .* y.C.d'; nz = size(C, 1); own = own_part(shape, dv, soft); tie = [i <= nk ? max(0.0, 1 - own[i] / C[i, i]) : 1.0 for i in 1:nz]
    @printf("\n== %s: distance x price %.3e; %d capacities, %d last levels; matrix in %.0f s; capacities above 1 MW: %d\n", basename(f), comp, nk, nz - nk, took, count(>(1), x[nx+1:end])); y = nothing; GC.gc()
    b = randn(Xoshiro(1), nz) .* sqrt.(diag(C)); println("left out if the tie is below this share of the diagonal: capacities that stay (and last levels), work of the dense part, iterations to 1e-2, 1e-6")
    a, l, kk = Float64(ns), 2200.0, Float64(nk); work(k) = (a + k)^2 * a + k^2 * l + l^2 * k + 2a * l * k + 4a^2 * (a + k) + 12a^3 + l^3 / 3 + l^2 * a + a^2 * l
    for th in (0.0, 1e-4, 1e-3, 1e-2, 0.1, 0.3, 0.5, 0.9); E = findall(>=(th), tie); th == 0 || length(E) < nz || continue; k = count(<=(nk), E); @printf("  %7.0e %6d  %4.0f %%  %s\n", th, k, 100work(k) / work(kk), join(counted(C, E, b, [1e-2, 1e-6]), ", ")); flush(stdout); end
end
