# 38 §38.5, question 1: the year cut into NB pieces, everything inside them eliminated: the matrix on the levels at the cuts. How many passes (solves in every piece) does a solve need with preconditioners of several kinds?
#   julia --project=. -t 4 theory/scripts/check_cut_system.jl CASE STEP NB[,NB...] [OLD=20] [short]        CASE: d40, h40, d256 (theory/prototype_weeks/setup.jl)
# Matrix at the centre of the recorded capacities of STEP; right side as in a round: noise in the distance of every limit. Conjugate gradients in the levels at the cuts, one pass per iteration; passes until the error is 0.1 / 0.01 / 0.001 of the answer, in the norm of the matrix.
#   diag: the diagonal | store: every store's own ring over the cuts, the others held (the best that anything store by store can do) | cut: every cut by itself, all its stores | store+kinds: store, and the sums of every kind at every cut
#   store0: what is known beforehand: every store's chain through all steps of the year with the other stores held in every step (an energy per store and step), brought to the cuts | block0: the same for the stores of a node together
#   halves: every piece inverts its own matrix on its two ends, the answers averaged (Neumann-Neumann), with and without the sums of the kinds | old: the matrix of OLD steps before
include(joinpath(@__DIR__, "..", "prototype_weeks", "setup.jl")); using LinearAlgebra, SparseArrays, Statistics; case = getproperty(cases(), Symbol(ARGS[1])); j = parse(Int, ARGS[2]); NBs = parse.(Int, split(ARGS[3], ",")); OLD = length(ARGS) > 3 ? parse(Int, split(ARGS[4], "=")[2]) : 20; SHORT = "short" in ARGS; nt = Threads.nthreads(); BLAS.set_num_threads(nt)
q = deserialize(case[3]); d = deserialize(case[1]); d = merge(d, (; beta=(case[2] == 0 ? q.beta / d.beta : case[2]) .* d.beta)); C(j) = max.(q.kap[:, j], 2e-3); F = BR.free_dispatch(d, C(j)); Y = Year(F); W1 = Weeks(Y, 1); none = zeros(nstores(Y), 0); t0 = time(); ns = nstores(Y); kind = [string(d.scar[F.R.stores[i]]) for i in 1:ns]
n = cold!(W1, C(j)); h1 = W1.B[1].p ./ W1.B[1].s; m = 0; h0 = h1; if !SHORT; constants!(W1, C(j - OLD), none); m = centre!(W1.B[1]; nt); h0 = W1.B[1].p ./ W1.B[1].s; end; q = nothing; @printf("%s step %d: %d steps, %d stores (%s), %d + %d Newton steps, %.0f s\n", ARGS[1], j, Y.T, ns, join(["$k $(count(==(k), kind))" for k in unique(kind)], ", "), n, m, time() - t0); flush(stdout)
"the matrix on the levels at the cuts, its part from every piece (columns: levels at its two ends), the right side"
function at_cuts(W, h, noise)
    nb = length(W.B); H = zeros(ns * nb, ns * nb); g = zeros(ns * nb); parts = []
    for (b, B) in enumerate(W.B); hb = h[B.rows]; K = factor!(B, hb, nt); e = b == nb ? 1 : b + 1; cols = nb == 1 ? error("one piece") : [(b-1)*ns+1:b*ns; (e-1)*ns+1:e*ns]; S = W.S[B.rows, cols]; G = Matrix(B.At * (hb .* S)); X = K.d .* (B.fac \ (K.d .* G)); P = Matrix(S' * (hb .* S)) .- G' * X; P .= (P .+ P') ./ 2
        z = sqrt.(hb) .* noise[B.rows]; H[cols, cols] .+= P; g[cols] .+= S' * z .- X' * (B.At * z); push!(parts, (cols, P)); end
    return Symmetric(H), parts, g
end
function passes(H, M, g; tols=(1e-1, 1e-2, 1e-3), most=2000)
    x_ = H \ g; e0 = dot(x_, g); x = zero(g); r = copy(g); z = M(r); p = copy(z); rz = dot(r, z); out = Int[]
    for i in 1:most; Hp = H * p; a = rz / dot(p, Hp); x .+= a .* p; r .-= a .* Hp; e = x_ .- x; while length(out) < length(tols) && dot(e, H * e) <= tols[length(out)+1]^2 * e0; push!(out, i); end; length(out) == length(tols) && break; z = M(r); new = dot(r, z); p .= z .+ (new / rz) .* p; rz = new; end
    return out
end
"the energies of the levels in every step, its own coordinates eliminated: (group of stores, step) -> matrix on its levels at the begin and the end of the step"
function energies(h, groups)
    T = Y.T; own = [Int[] for _ in 1:T]; for j in eachindex(Y.order); Y.order[j] > 0 && push!(own[Y.step[j]], j); end; E = [Matrix{Matrix{Float64}}(undef, 1, T) for _ in groups]
    BLAS.set_num_threads(1); Threads.@threads for t in 1:T; r = (t-1)*Y.ms+1:t*Y.ms; hr = h[r]; u = t == T ? 1 : t + 1; Ao = Y.A[r, own[t]]; Al = Y.A[r, [Y.lev[:, t]; Y.lev[:, u]]]; M = Symmetric(Matrix(Ao' * (hr .* Ao))); s = 1 ./ sqrt.(diag(M)); K = cholesky(Symmetric(s .* M .* s')); G = s .* Matrix(Ao' * (hr .* Al)); X = K.L \ G
        for (g, I) in enumerate(groups); c = [I; I .+ ns]; Q = Al[:, c]; E[g][1, t] = Matrix(Q' * (hr .* Q)) .- X[:, c]' * X[:, c]; end; end
    BLAS.set_num_threads(nt); return E
end
"the inverse of every group's chain through the year, at the cuts: the preconditioner itself"
function chains(W, E, groups)
    T = Y.T; f = W.first; return map(enumerate(groups)) do (g, I)
        m = length(I); ia, ja, va = Int[], Int[], Float64[]; for t in 1:T; u = t == T ? 1 : t + 1; c = [(t-1)*m .+ (1:m); (u-1)*m .+ (1:m)]; for a in 1:2m, b in 1:2m; push!(ia, c[a]); push!(ja, c[b]); push!(va, E[g][1, t][a, b]); end; end
        S = sparse(ia, ja, va, m * T, m * T); s = 1 ./ sqrt.(diag(S)); K = cholesky(Symmetric(Diagonal(s) * S * Diagonal(s))); at_ = reduce(vcat, [(f[b]-1)*m .+ (1:m) for b in eachindex(f)]); R = zeros(m * T, length(at_)); for (k, a) in enumerate(at_); R[a, k] = s[a]; end; Q = (s .* (K \ R))[at_, :]; (reduce(vcat, [(b-1)*ns .+ I for b in eachindex(f)]), (Q .+ Q') ./ 2)
    end
end
node = [string(d.snode[F.R.stores[i]]) for i in 1:ns]; ones_ = [[i] for i in 1:ns]; nodes_ = [findall(==(k), node) for k in unique(node)]; t2 = time(); E1 = energies(h1, ones_); E2 = energies(h1, nodes_); @printf("energies %.0f s\n", time() - t2); flush(stdout)
noise = randn(Xoshiro(7), size(Y.A, 1))
for nb in NBs
    t1 = time(); W = Weeks(Y, nb); H, parts, g = at_cuts(W, h1, noise); N = size(H, 1); s = 1 ./ sqrt.(diag(H)); Hs = Symmetric(s .* Matrix(H) .* s'); g_ = s .* g; ev = N > 3000 ? [NaN, NaN] : eigvals(Hs); at(i, b) = (b - 1) * ns + i
    stores_ = [(I = [at(i, b) for b in 1:nb]; (I, cholesky(Hs[I, I]))) for i in 1:ns]; cuts_ = [(I = (b-1)*ns+1:b*ns; (I, cholesky(Hs[I, I]))) for b in 1:nb]; ks = unique(kind); Z = zeros(N, length(ks) * nb); for b in 1:nb, (k, name) in enumerate(ks), i in findall(==(name), kind); Z[at(i, b), (b-1)*length(ks)+k] = 1 / s[at(i, b)]; end; ZZ = cholesky(Symmetric(Z' * Hs * Z + 1e-12 * I * tr(Z' * Hs * Z)))
    local_(L) = r -> (z = zero(r); for (I, c) in L; z[I] .+= c \ r[I]; end; z); kinds_(r) = Z * (ZZ \ (Z' * r))
    half = [(I, (P = s[I] .* P .* s[I]'; e = eigen(Symmetric(P)); v = max.(e.values, 1e-3 * maximum(e.values)); e.vectors * Diagonal(1 ./ v) * e.vectors')) for (I, P) in parts]; halves(r) = (z = zero(r); for (I, Q) in half; z[I] .+= Q * (r[I] ./ 2) ./ 2; end; z)
    old = SHORT ? nothing : cholesky(Symmetric(s .* Matrix(at_cuts(W, h0, noise)[1]) .* s')); st = local_(stores_); cu = local_(cuts_)
    known(C) = r -> (z = zero(r); for (I, Q) in C; z[I] .+= Q * (r[I] ./ s[I]) ./ s[I]; end; z); s0 = known(chains(W, E1, ones_)); b0 = known(chains(W, E2, nodes_))
    arms = SHORT ? ["store" => st, "cut+store" => (r -> st(r) .+ cu(r)), "store0" => s0, "block0" => b0, "store0+kinds" => (r -> s0(r) .+ kinds_(r)), "block0+kinds" => (r -> b0(r) .+ kinds_(r))] : ["store0" => s0, "block0" => b0, "store0+kinds" => (r -> s0(r) .+ kinds_(r)), "block0+kinds" => (r -> b0(r) .+ kinds_(r)), "diag" => copy, "store" => st, "cut" => cu, "store+kinds" => (r -> st(r) .+ kinds_(r)), "cut+store" => (r -> st(r) .+ cu(r)), "halves" => halves, "halves+kinds" => (r -> halves(r) .+ kinds_(r)), "old" => (r -> old \ r)]
    @printf("%2d pieces: %d levels, eigenvalues of the scaled matrix %.1e to %.1f, below 0.01 / 0.1: %d / %d; passes to 0.1, 0.01, 0.001: %s   (%.0f s)\n", nb, N, ev[1], ev[end], count(<(0.01), ev), count(<(0.1), ev), join(["$a $(join(passes(Hs, M, g_), " "))" for (a, M) in arms], " | "), time() - t1); flush(stdout)
end
