# For theory/scripts/check_cut_system.jl and check_alternating_cuts.jl (38 §38.4a, §38.4b): the matrix of a solve on the levels at the cuts of the year, and conjugate gradients on it.
# Needs blocks.jl; W a year cut into pieces (`Weeks`), h the weights of its limits.
"the matrix on the levels at the cuts, its part from every piece (columns: levels at its two ends), the right side"
function at_cuts(W, h, noise)
    nb = length(W.B); ns = nstores(W.Y); H = zeros(ns * nb, ns * nb); g = zeros(ns * nb); parts = []
    for (b, B) in enumerate(W.B); hb = h[B.rows]; K = factor!(B, hb, Threads.nthreads()); e = b == nb ? 1 : b + 1; cols = nb == 1 ? error("one piece") : [(b-1)*ns+1:b*ns; (e-1)*ns+1:e*ns]; S = W.S[B.rows, cols]; G = Matrix(B.At * (hb .* S)); X = K.d .* (B.fac \ (K.d .* G)); P = Matrix(S' * (hb .* S)) .- G' * X; P .= (P .+ P') ./ 2
        z = sqrt.(hb) .* noise[B.rows]; H[cols, cols] .+= P; g[cols] .+= S' * z .- X' * (B.At * z); push!(parts, (cols, P)); end
    return Symmetric(H), parts, g
end
function passes(H, M, g; tols=(1e-1, 1e-2, 1e-3), most=2000)
    x_ = H \ g; e0 = dot(x_, g); x = zero(g); r = copy(g); z = M(r); p = copy(z); rz = dot(r, z); out = Int[]
    for i in 1:most; Hp = H * p; a = rz / dot(p, Hp); x .+= a .* p; r .-= a .* Hp; e = x_ .- x; while length(out) < length(tols) && dot(e, H * e) <= tols[length(out)+1]^2 * e0; push!(out, i); end; length(out) == length(tols) && break; z = M(r); new = dot(r, z); p .= z .+ (new / rz) .* p; rz = new; end
    return out
end
"the energies of the levels in every step, its own coordinates eliminated: (group of stores, step) -> matrix on its levels at the begin and the end of the step"
function energies(Y, h, groups)
    T = Y.T; ns = nstores(Y); own = [Int[] for _ in 1:T]; for j in eachindex(Y.order); Y.order[j] > 0 && push!(own[Y.step[j]], j); end; E = [Matrix{Matrix{Float64}}(undef, 1, T) for _ in groups]
    BLAS.set_num_threads(1); Threads.@threads for t in 1:T; r = (t-1)*Y.ms+1:t*Y.ms; hr = h[r]; u = t == T ? 1 : t + 1; Ao = Y.A[r, own[t]]; Al = Y.A[r, [Y.lev[:, t]; Y.lev[:, u]]]; M = Symmetric(Matrix(Ao' * (hr .* Ao))); s = 1 ./ sqrt.(diag(M)); K = cholesky(Symmetric(s .* M .* s')); G = s .* Matrix(Ao' * (hr .* Al)); X = K.L \ G
        for (g, I) in enumerate(groups); c = [I; I .+ ns]; Q = Al[:, c]; E[g][1, t] = Matrix(Q' * (hr .* Q)) .- X[:, c]' * X[:, c]; end; end
    BLAS.set_num_threads(Threads.nthreads()); return E
end
"the inverse of every group's chain through the year, at the cuts: the preconditioner itself"
function chains(W, E, groups)
    Y = W.Y; ns = nstores(Y); T = Y.T; f = W.first; return map(enumerate(groups)) do (g, I)
        m = length(I); ia, ja, va = Int[], Int[], Float64[]; for t in 1:T; u = t == T ? 1 : t + 1; c = [(t-1)*m .+ (1:m); (u-1)*m .+ (1:m)]; for a in 1:2m, b in 1:2m; push!(ia, c[a]); push!(ja, c[b]); push!(va, E[g][1, t][a, b]); end; end
        S = sparse(ia, ja, va, m * T, m * T); s = 1 ./ sqrt.(diag(S)); K = cholesky(Symmetric(Diagonal(s) * S * Diagonal(s))); at_ = reduce(vcat, [(f[b]-1)*m .+ (1:m) for b in eachindex(f)]); R = zeros(m * T, length(at_)); for (k, a) in enumerate(at_); R[a, k] = s[a]; end; Q = (s .* (K \ R))[at_, :]; (reduce(vcat, [(b-1)*ns .+ I for b in eachindex(f)]), (Q .+ Q') ./ 2)
    end
end
