# The steps' systems by cuDSS: one pattern, a batch of values ("uniform batch"), factored and solved on the GPU. d.Mx: the matrices with the weights that the CPU's factors have (a few limits capped).
# Its solves are one launch sequence per batch; `chunk` splits the steps into several batches (cuDSS 0.8.0 gave NaN in batches of hundreds, NVIDIA forum 384903; 1.0.0 is used here, `check_cudss.jl` looks for it).
using CUDA, CUDSS
struct StepSolver; solvers::Vector{Any}; ranges::Vector{UnitRange{Int}}; xs::Vector{Any}; bs::Vector{Any}; n::Int; times::NamedTuple; end
"order: own (cuDSS's reordering, `alg`) or ours (the elimination order of the CPU, in which Mx is written); kind: SPD (Cholesky) or S (LDL')"
function StepSolver(d; chunk=d.dims.T, order="own", alg="default", kind="SPD", refine=0, values=d.Mx)
    S = d.step; n = d.dims.nx; T = d.dims.T; here = [any(!=(0), view(d.Mx, i, :)) for i in axes(d.Mx, 1)]; at = findall(here)      # the pattern without the fill
    p = Cint[1; 1 .+ cumsum([count(here[S.Lp[j]:S.Lp[j+1]-1]) for j in 1:n])]; rowptr = CuVector{Cint}(p); col = CuVector{Cint}(S.Li[at]); V = CuArray(values[at, :])      # lower triangle by columns = upper triangle by rows
    ranges = [a:min(a + chunk - 1, T) for a in 1:chunk:T]; X = CUDA.zeros(Float64, n, T); B = CUDA.ones(Float64, n, T); solvers = []; xs = []; bs = []; t = zeros(3)
    for r in ranges
        s = CudssSolver(rowptr, col, V[:, r], String(kind), 'U'); cudss_set(s, "ubatch_size", length(r)); order == "ours" && cudss_set(s, "user_perm", Vector{Cint}(1:n)); alg == "default" || cudss_set(s, "reordering_alg", String(alg)); refine > 0 && cudss_set(s, "ir_n_steps", refine)
        x, b = (CudssMatrix(Float64, n; nbatch=length(r)) for _ in 1:2); x_, b_ = X[:, r], B[:, r]; cudss_update(x, x_); cudss_update(b, b_)
        CUDA.synchronize(); for (i, phase) in enumerate(("analysis", "factorization")); t[i] += @elapsed (cudss(phase, s, x, b); CUDA.synchronize()); end; push!(solvers, s); push!(xs, x); push!(bs, b)
    end
    for i in eachindex(solvers); cudss("solve", solvers[i], xs[i], bs[i]); end; CUDA.synchronize()
    t[3] = @elapsed (for s in solvers; cudss("refactorization", s, xs[1], bs[1]); end; CUDA.synchronize())      # what a later round needs: new values, the same analysis
    return StepSolver(solvers, ranges, xs, bs, n, (; analysis=t[1], factorization=t[2], again=t[3], nnz=cudss_get(solvers[1], "lu_nnz"), entries=length(at)))
end
"X <- H^-1 B, all steps"
function steps_solve!(X, K::StepSolver, B)
    for (i, r) in enumerate(K.ranges); cudss_update(K.xs[i], view(X, :, r)); cudss_update(K.bs[i], view(B, :, r)); cudss("solve", K.solvers[i], K.xs[i], K.bs[i]); end; return X
end
