# X45, step 2: the GPU's product, preconditioner and solve against the CPU's answers in the file of export.jl.   run.sh 4 check.jl FILE [inverse=false] [blocks=cublas] [coarse=cublas] [steps=cudss] [products=cusparse] [chunk=N] [exact=true|false]
# The preconditioner also part by part, every part fed with the CPU's numbers, so that a difference in one part does not hide the others. exact: where the two differ most, both against the answer in 256 bits.
include("solver.jl")
"largest difference per step, relative to the largest number of that kind in the step, or to `scale` number by number (what round-off can do there); returns the steps, the worst first"
function compare(name, X, Y, nx=0; worst=4, scale=nothing)
    first_ = Int[]
    for (k, I) in (nx > 0 ? (("coordinates", 1:nx), ("levels", nx+1:size(X, 1))) : (("", axes(X, 1)),))
        q = [scale === nothing ? maximum(abs, view(X, I, t) .- view(Y, I, t)) / max(maximum(abs, view(Y, I, t)), 1e-300) : maximum(i -> abs(X[i, t] - Y[i, t]) / max(scale[i, t], 1e-300), I) for t in axes(X, 2)]; o = sortperm(q; rev=true); isempty(first_) && (first_ = o)
        @printf("%-32s %-11s per step: median %.1e, 99 %% %.1e, largest %.1e; steps above 1e-9: %d, above 1e-6: %d; worst %s\n", name, k, median(q), quantile(q, 0.99), q[o[1]], count(>(1e-9), q), count(>(1e-6), q), join([@sprintf("%d (%.0e)", t, q[t]) for t in o[1:worst]], ", "))
    end
    return first_
end
"what the levels feel of step t, G'W A H^-1 R, in 256 bits: true weights, no capped limits, so neither the CPU's formula nor the GPU's"
function exact_step(d, t, R)
    S = d.step; nx = d.dims.nx; w = big.(d.r[(t-1)*d.dims.mx+1:t*d.dims.mx]) .^ 2 ./ d.q[(t-1)*d.dims.mx+1:t*d.dims.mx]; H = zeros(BigFloat, length(S.Li)); at(i, j) = S.Lp[j] - 1 + searchsortedfirst(view(S.Li, S.Lp[j]:S.Lp[j+1]-1), i)
    for a in 1:d.dims.m0, p in S.Ap[a]:S.Ap[a+1]-1, q in S.Ap[a]:S.Ap[a+1]-1; S.Ai[p] >= S.Ai[q] && (H[at(S.Ai[p], S.Ai[q])] += w[a] * S.Av[p] * S.Av[q]); end
    for j in 1:nx                                          # columns: H = L D L'
        for p in S.Lp[j]+1:S.Lp[j+1]-1, q in p:S.Lp[j+1]-1; H[at(S.Li[q], S.Li[p])] -= H[p] * H[q] / H[S.Lp[j]]; end; for p in S.Lp[j]+1:S.Lp[j+1]-1; H[p] /= H[S.Lp[j]]; end
    end
    v = big.(R[1:nx, t]); for j in 1:nx, p in S.Lp[j]+1:S.Lp[j+1]-1; v[S.Li[p]] -= H[p] * v[j]; end; for j in 1:nx; v[j] /= H[S.Lp[j]]; end; for j in nx:-1:1, p in S.Lp[j]+1:S.Lp[j+1]-1; v[j] -= H[p] * v[S.Li[p]]; end
    return [sum(p -> (a = d.g.i[p]; a <= d.dims.m0 ? w[a] * d.g.v[p] * sum(q -> S.Av[q] * v[S.Ai[q]], S.Ap[a]:S.Ap[a+1]-1) : big(0.0)), d.g.p[q]:d.g.p[q+1]-1; init=big(0.0)) for q in 1:d.dims.ns]
end
"the answer of the chain of store q (a block of one store) in 256 bits, by its couplings K and own energies; the couplings from the factors of the steps that go first"
function exact_chain(d, q, b)
    r = d.rings[findfirst(x -> x.o == q - 1 && x.b == 1, d.rings)]; T = d.dims.T; K = zeros(BigFloat, T); for t in 2:2:T; K[t] = big(r.D[1, 1, t]) * r.E[1, 1, t]; K[t-1] = big(r.D[1, 1, t]) * r.F[1, 1, t]; end; g = big.(d.coarse.lam[q, :])
    before(t) = t == 1 ? T : t - 1; e = zeros(BigFloat, T); u = zeros(BigFloat, T); f = big.(b[q, :]); D = [g[t] + K[t] + K[before(t)] for t in 1:T]; u[1] = -K[T]; u[T-1] = -K[T-1]; f = [f[1:T-1]; f[T]]      # step T apart: two right-hand sides on 1:T-1
    for t in 2:T-1; m = -K[t-1] / D[t-1]; D[t] += m * K[t-1]; f[t] -= m * f[t-1]; u[t] -= m * u[t-1]; end; x = zeros(BigFloat, T); y = zeros(BigFloat, T); x[T-1] = f[T-1] / D[T-1]; y[T-1] = u[T-1] / D[T-1]
    for t in T-2:-1:1; x[t] = (f[t] + K[t] * x[t+1]) / D[t]; y[t] = (u[t] + K[t] * y[t+1]) / D[t]; end; e[T] = (f[T] + K[T-1] * x[T-1] + K[T] * x[1]) / (g[T] + K[T] + K[T-1] + K[T-1] * y[T-1] + K[T] * y[1]); for t in 1:T-1; e[t] = x[t] - y[t] * e[T]; end; return e
end
"|A| q, limits by step"
function sizes(q, p, i, v, nx, ns, mx)
    T = size(q, 2); U = zeros(mx + 3ns, T); for t in 1:T; u = t == T ? 1 : t + 1
        for k in 1:mx; s = 0.0; for j in p[k]:p[k+1]-1; s += abs(v[j]) * (i[j] <= nx + ns ? q[i[j], t] : q[i[j]-ns, u]); end; U[k, t] = s; end; for k in 1:ns; U[mx+k, t] = U[mx+ns+k, t] = q[nx+k, t]; U[mx+2ns+k, t] = q[nx+k, t] + q[nx+k, u]; end; end; return U
end
far(x, e) = Float64(maximum(abs, x .- e) / maximum(abs, e))
function main(a)
    d = deserialize(a[1]); how = parse_how(a[2:end]); P, vec_, cpu, lim, s = load(d; how...); (; nx, T, ns, mx) = d.dims; W = P.work; S = P.S; m = 8 * (nx + NL + 1 + S.no + ns + 3NL)
    println(CUDA.name(CUDA.device()), "; ", how, "; set-up here ", round(s.setup; digits=2), " s, copy ", round(s.copy; digits=2), " s; MB: ", map(b -> round(b / 1e6; digits=1), s.bytes)); println("steps with capped limits ", length(d.tiny))
    abs_ = merge(S, (; rows=merge(S.rows, (; v=abs.(S.rows.v))), cols=merge(S.cols, (; v=abs.(S.cols.v))), next=merge(S.next, (; v=abs.(S.next.v))))); g = Array(P.g)
    for x in d.tests
        p = CuArray(vec_(x.p)); multiply!(W.d, P, p); bc = copy(P.bc); P.bc .= 0; W.e .= P.g .^ 2 .* W.d; Mp = similar(p); residual!(Mp, P, W.e); U = sizes(abs.(vec_(x.p)), Array(S.rows.p), Array(S.rows.i), Array(S.rows.v), nx, ns, mx)
        E = g .^ 2 .* U; E[mx+ns+1:end, :] .*= -1; E[mx+2ns+1:end, :] .= abs.(E[mx+2ns+1:end, :]); R = similar(p); W.e .= CuArray(E); @cuda threads=NL blocks=T shmem=8mx forces!(R, W.e, P.bc, abs_); B = Array(R); wall = E[mx+2ns+1:end, :]; B[nx+1:end, :] .+= 2 .* wall; P.bc .= bc      # |A|'W|A||p|: what round-off is a share of
        compare("iteration $(x.it): M p over |A|'W|A||p|", Array(Mp), vec_(x.Mp), nx; scale=B)
        precondition!(W.z, P, CuArray(vec_(x.R))); compare("iteration $(x.it): P^-1 R", Array(W.z), vec_(x.z), nx); zR = total(W); @printf("   z.R / c %.12e, CPU %.12e, relative %.1e\n", zR / P.c, d.cpu.zR[x.it], zR / P.c / d.cpu.zR[x.it] - 1)
        D = Array(W.z) .- vec_(x.z); en(v) = (multiply!(W.d, P, CuArray(v)); norm(g .* Array(W.d))); @printf("   difference in the norm of M: %.1e of z\n", en(D) / en(vec_(x.z)))
    end
    println("part by part, on the CPU's numbers of iteration $(d.tests[1].it)"); X = d.tests[1]; q = d.parts; R = CuArray(vec_(X.R)); y = q.y .- d.coarse.Z .* q.coef[d.coarse.zone, :]
    precondition!(W.z, P, R); c = Array(W.c); o = compare("steps 1: c", c, q.c)
    if !("exact=false" in a); for t in o[1:3]; e = exact_step(d, t, vec_(X.R)); @printf("   step %d, distance from the exact answer: GPU %.1e, CPU %.1e; capped limits %d\n", t, far(c[:, t], e), far(q.c[:, t], e), sum(x -> x.t == t ? length(x.a) : 0, d.tiny; init=0)); end; end
    W.c .= 0; Rb = zeros(nx + ns, T); Rb[nx+1:end, :] .= q.b; @cuda threads=ns blocks=T ring_side!(W.V, W.rb, CuArray(Rb), W.c, P.slot, nx, T); A_ = solve_chain!(W.V, P.R, P, P.blas.R, W.X); @cuda threads=ns blocks=T ring_take!(W.y, A_, P.slot); y2 = Array(W.y); compare("blocks", y2, y)
    e = [maximum(abs, y2[j, :] .- y[j, :]) / maximum(abs, y[j, :]) for j in 1:ns]; o = sortperm(e; rev=true); println("   stores above 1e-9: ", count(>(1e-9), e), ", above 1e-6: ", count(>(1e-6), e), "; worst ", join([@sprintf("%d (%.0e)", j, e[j]) for j in o[1:5]], ", "), "; the largest without a full block ", (l = [j for j in o if any(x -> x.b == 1 && x.o == j - 1, d.rings)]; l[1]))
    if !("exact=false" in a); for j in l[1:4]; x = exact_chain(d, j, q.b); @printf("   store %d, distance from the exact answer: GPU %.1e, CPU %.1e\n", j, far(y2[j, :], x), far(y[j, :], x)); end; end
    if P.K === nothing; @cuda threads=NL blocks=T shmem=m stiffness!(W.h, CuArray(y), P.w, P.own, S, P.Y)
    else; Y_ = CuArray(y); @cuda threads=NL blocks=T shmem=m before_levels!(W.v, W.u, Y_, P.w, S); steps_solve!(W.v, P.K, W.v); @cuda threads=NL blocks=T shmem=m after_stiffness!(W.h, W.v, W.u, Y_, P.w, P.own, S, P.Y); end; compare("steps 2: F (y_t - y_t+1)", Array(W.h), q.h)
    copyto!(W.y, y); copyto!(W.rb, q.b); copyto!(W.h, q.h); @cuda threads=size(W.Vc, 1) blocks=T coarse_side!(W.Vc, W.rb, W.y, W.h, P.C, false, T); A_ = solve_chain!(W.Vc, P.Rc, P, P.blas.Rc, W.Xc); compare("coarse chain", Array(A_), q.coef)
    P.K === nothing && (copyto!(W.y, q.y); @cuda threads=NL blocks=T shmem=m first!(W.z, W.c, R, P.w, S, P.Y); @cuda threads=NL blocks=T shmem=m last!(W.z, W.y, R, P.w, S, P.Y, W.red); compare("steps 3 (z of steps 1 by the GPU)", Array(W.z), vec_(X.z), nx))
    precondition!(W.z, P, CuArray(vec_(d.start_R)); start=true); compare("start: steps and coarse space", Array(W.z), vec_(d.start), nx)
    r = solve!(P); f = Array(W.f); solve!(P); X = vec_(d.f); A = Array(multiply!(W.d, P, CuArray(f .- X))); err = sqrt(P.c * sum((g .* A) .^ 2))
    @printf("solve: %d iterations (%d turns, finished %s), CPU %d (%d turns); f differs by %.2e of its norm, %.3f in the norm of M (tolerance %.3g); a second solve the same bit by bit: %s\n", r.its, r.turns, r.done, d.cpu.its, d.cpu.turns, norm(f .- X) / norm(X), err, P.tol, Array(W.f) == f)
    n = min(r.its, d.cpu.its); println("gains GPU / CPU at iterations 1, 10, 20, ...: ", join([@sprintf("%.4f", r.gains[i] / d.cpu.gains[i]) for i in [1; 10:10:n]], " "))
end
main(ARGS)
