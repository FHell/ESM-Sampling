# cuDSS for the steps' matrices as one uniform batch: times and memory by size of the batch and by option, and what CUDSS_DATA_DIAG returns.
#   run.sh 4 scripts/cudss_sizes.jl PATTERN.jls [batches=8760,2920,365] [ways=1,2,...]      (PATTERN: step_pattern.jl or export.jl; its steps are repeated to fill the batch, each copy times a factor)
using CUDA, CUDSS, LinearAlgebra, Serialization, Printf, Statistics
const WAYS = [("default", ()), ("AMD", ("reordering_alg" => "algo3",)), ("nested dissection", ("reordering_alg" => "algo4",)), ("our order", ("user_perm" => :ours,)), ("no superpanels", ("use_superpanels" => 0,)), ("default, off-diagonal blocks single", ("downcast_factors" => "keep_block_diagonal",)),
    ("nested dissection, 4 levels", ("reordering_alg" => "algo4", "nd_nlevels" => 4)), ("nested dissection, 12 levels", ("reordering_alg" => "algo4", "nd_nlevels" => 12))]
sync(f) = (CUDA.synchronize(); 1e3 * @elapsed((f(); CUDA.synchronize())))
function batch(p, i, V, n, N, opts)
    s = CudssSolver(CuVector{Cint}(p), CuVector{Cint}(i), V, "SPD", 'U'); cudss_set(s, "ubatch_size", N)
    for (k, v) in opts; cudss_set(s, k, v === :ours ? Vector{Cint}(1:n) : v); end; x, b = (CudssMatrix(Float64, n; nbatch=N) for _ in 1:2); return s, x, b
end
"diagonal of L of the lower triangle M (dense) in the order perm"
pivots(M, perm) = diag(cholesky(Symmetric(M[perm, perm], :L)).L)
function what_is_diag(D, Ms, perm, N)                      # D: what came back (n, N); which of L_jj, L_jj^2, 1/L_jj, by place in the order or by coordinate, or by batch first
    n = size(D, 1); ways = (("L_jj", identity), ("L_jj^2", abs2), ("1/L_jj", inv), ("1/L_jj^2", x -> 1 / x^2)); P = reduce(hcat, [pivots(M, perm) for M in Ms]); back = invperm(perm)
    Q = Dict("place in the order, step" => D, "coordinate, step" => D[perm, :], "step, place in the order" => permutedims(reshape(vec(D), N, n)), "step, coordinate" => permutedims(reshape(vec(D), N, n))[perm, :])
    for (o, E) in Q, (w, f) in ways; F = f.(P); e = maximum(abs.(E .- F) ./ F); println("   $o, $w: largest relative difference ", @sprintf("%.1e", e), e < 1e-6 ? "   <--" : ""); end
end
function small()
    n = 5; N = 3; A = [4.0 0 1 0 0; 0 9 0 2 0; 1 0 5 1 0; 0 2 1 7 1; 0 0 0 1 3]; Ms = [A + Diagonal((1:n) .* 0.1t) for t in 1:N]; L = [(i, j) for j in 1:n for i in j:n if A[i, j] != 0]; p = Cint[1; 1 .+ cumsum([count(x -> x[2] == j, L) for j in 1:n])]
    V = CuArray(reduce(hcat, [[M[i, j] for (i, j) in L] for M in Ms]))
    for (name, o) in (("identity order", ("user_perm" => :ours,)), ("its own order", ()))
        s, x, b = batch(p, first.(L), V, n, N, o); X = CUDA.zeros(Float64, n, N); B = CUDA.ones(Float64, n, N); cudss_update(x, X); cudss_update(b, B); cudss("analysis", s, x, b); cudss("factorization", s, x, b); CUDA.synchronize()
        perm = zeros(Cint, n); cudss_set(s, "perm_reorder_row", perm); cudss_get(s, "perm_reorder_row"); perm = Int.(perm) .+ (minimum(perm) == 0); println("$name: order $perm")
        for (mem, make) in (("GPU array", k -> CUDA.zeros(Float64, k)), ("CPU array", zeros)), all_ in (true, false)      # the batch at once, or matrix by matrix (ubatch_index)
            D = zeros(n, N); try; if all_; E = make(n * N); cudss_set(s, "diag", E); cudss_get(s, "diag"); CUDA.synchronize(); D .= reshape(Array(E), n, N)
                else; for t in 1:N; E = make(n); cudss_set(s, "ubatch_index", t - 1); cudss_set(s, "diag", E); cudss_get(s, "diag"); CUDA.synchronize(); D[:, t] .= Array(E); end; end
                println("  diag, ", all_ ? "whole batch" : "one matrix at a time", ", into a $mem, bytes written ", s.nbytes_written[], ": ", round.(D; digits=4)); what_is_diag(D, Ms, perm, N); catch e; println("  diag, ", all_ ? "whole batch" : "one matrix at a time", ", into a $mem: ", first(sprint(showerror, e), 200)); end; cudss_set(s, "ubatch_index", -1)
        end
    end
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[2:end]); d = deserialize(a[1]); S = d.step; n = d.dims.nx; println(CUDA.name(CUDA.device()), " on ", gethostname(), ", cuDSS ", CUDSS.version()); small()
    here = [any(!=(0), view(d.Mx, i, :)) for i in axes(d.Mx, 1)]; at = findall(here); p = Cint[1; 1 .+ cumsum([count(here[S.Lp[j]:S.Lp[j+1]-1]) for j in 1:n])]; T = size(d.Mx, 2); ours = length(S.Li)
    for N in parse.(Int, split(get(o, "batches", "8760,2920,365"), ",")), w in parse.(Int, split(get(o, "ways", N == 8760 ? "1,3" : "1,2,3,4,5,6,7,8"), ","))
        GC.gc(); CUDA.reclaim(); free = CUDA.free_memory(); name, opts = WAYS[w]; b_ = nothing
        try
            V0 = CuArray(d.Mx[at, :]); V = V0[:, [mod1(t, T) for t in 1:N]] .* CuArray(1 .+ 0.001 .* (1:N))'; V0 = nothing; s, x, b = batch(p, S.Li[at], V, n, N, opts); X = CUDA.zeros(Float64, n, N); B = CUDA.ones(Float64, n, N); cudss_update(x, X); cudss_update(b, B); GC.gc(); CUDA.reclaim()
            f0 = CUDA.free_memory(); t = [sync(() -> cudss(q, s, x, b)) for q in ("analysis", "factorization")]; mem = f0 - CUDA.free_memory(); r = median([sync(() -> cudss("refactorization", s, x, b)) for _ in 1:3]); sync(() -> cudss("solve", s, x, b)); z = median([sync(() -> cudss("solve", s, x, b)) for _ in 1:15])
            R = Array(X)[:, 1]; y = zeros(n); v = Array(V[:, 1]); for j in 1:n, q in p[j]:p[j+1]-1; i = S.Li[at[q]]; y[i] += v[q] * R[j]; i == j || (y[j] += v[q] * R[i]); end; ph = ("solve_fwd_perm", "solve_fwd", "solve_bwd", "solve_bwd_perm")
            parts = try; m = zeros(4, 9); for k in 1:9, (i, q) in enumerate(ph); m[i, k] = sync(() -> cudss(q, s, x, b)); end; join([@sprintf("%.2f", q) for q in median(m; dims=2)], " + "); catch e; first(sprint(showerror, e), 60); end
            nz = cudss_get(s, "lu_nnz"); @printf("n %d, batch %d, %s: analysis %.0f ms, factorisation %.1f, again %.1f; solve %.2f ms (permute, forward, backward, permute: %s); factor %d numbers a step (ours %d), %d superpanels; memory of the solver %.2f GB, two passes over the factor at 2.5 TB/s %.2f ms; residual %.0e\n",
                n, N, name, t..., r, z, parts, nz, ours, cudss_get(s, "nsuperpanels"), mem / 1e9, 2 * 8 * nz * N / 2.5e9, maximum(abs, y .- 1))
            if N == T && n < 1000 && w == 1; perm = zeros(Cint, n); cudss_set(s, "perm_reorder_row", perm); cudss_get(s, "perm_reorder_row"); perm = Int.(perm) .+ 1; D = CUDA.zeros(Float64, n, N); cudss("refactorization", s, x, b); cudss_set(s, "diag", D); println("   diag of the whole batch: ", @sprintf("%.2f ms", sync(() -> cudss_get(s, "diag")))); E = Array(D)
                for t in (1, 2, T); M = zeros(n, n); for j in 1:n, q in p[j]:p[j+1]-1; M[S.Li[at[q]], j] = d.Mx[at[q], t] * (1 + 0.001t); end; P = pivots(M, perm); for (c, F) in (("L_jj", P), ("L_jj^2", P .^ 2)); @printf("   step %d, %s by place in the order: largest relative difference %.1e; by coordinate %.1e\n", t, c, maximum(abs.(E[:, t] .- F) ./ F), maximum(abs.(E[perm, t] .- F) ./ F)); end; end; end
        catch e; println("n $n, batch $N, $name: ", first(sprint(showerror, e), 200)); end; flush(stdout)
    end
end
main(ARGS)
