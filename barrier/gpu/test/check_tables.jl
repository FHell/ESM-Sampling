# The tables of src/passes.jl against plain substitution, on the CPU, for one step of an exported state.   run.sh 1 test/check_tables.jl FILE
using LinearAlgebra, Serialization, Printf; include("../src/passes.jl")
d = deserialize(ARGS[1]); S = d.step; nx = d.dims.nx; m = length(S.Li)
"rows from columns, if the file has none"
function with_rows(S, nx)
    haskey(S, :Rp) && return S; R = [Tuple{Int,Int}[] for _ in 1:nx]; for j in 1:nx, p in S.Lp[j]+1:S.Lp[j+1]-1; push!(R[S.Li[p]], (j, p)); end; return merge(S, (; Rp=cumsum([1; length.(R)]), Rj=[x[1] for r in R for x in r], Rpos=[x[2] for r in R for x in r]))
end
S = with_rows(S, nx); Mx = haskey(d, :Mx) ? d.Mx[:, 1] : nothing; T = factor_table(S); println("n $nx, numbers $m, height $(T.n), pairs of the factorisation $(length(T.a))")
if Mx === nothing; L = d.parts.Lx[:, 1]; else
    L = copy(Mx); for q in 1:T.n; for i in T.ep[q]:T.ep[q+1]-1; for k in T.pp[i]:T.pp[i+1]-1; L[T.ents[i]] -= L[T.a[k]] * L[T.b[k]]; end; end; for i in T.cp[q]:T.cp[q+1]-1; c = S.Lp[T.cols[i]]; L[c] = sqrt(L[c]); end; for i in T.op[q]:T.op[q+1]-1; L[T.off[i]] /= L[S.Lp[T.oc[i]]]; end; end; end
D = zeros(nx, nx); for j in 1:nx, p in S.Lp[j]:S.Lp[j+1]-1; D[S.Li[p], j] = L[p]; end; D = LowerTriangular(D)
if Mx !== nothing; M = zeros(nx, nx); for j in 1:nx, p in S.Lp[j]:S.Lp[j+1]-1; M[S.Li[p], j] = M[j, S.Li[p]] = Mx[p]; end; println("L L' against the matrix: ", maximum(abs.(D * D' .- M) ./ sqrt.(diag(M) .* diag(M)'))); end
isdiag = falses(m); isdiag[S.Lp[1:nx]] .= true; b = randn(nx)
for blocks in (false, true)
    t = @elapsed (F, B, lists) = passes(S; blocks); st = block_starts(lists); W = zeros(st[end]); for (k, I) in enumerate(lists); X = Matrix(inv(LowerTriangular(Matrix(D)[I, I]))); W[st[k]+1:st[k+1]] .= vec(X + X' - Diagonal(X)); end
    f, vf = tables(F, st); g, vg = tables(B, st); y = run_passes!(copy(b), f, gather(vf, L, isdiag), W); x = run_passes!(copy(y), g, gather(vg, L, isdiag), W)
    @printf("blocks %s: %d and %d passes, cost %d and %d, blocks %s, numbers %d and %d, made in %.1f s; forward %.1e, backward %.1e\n", blocks, length(F), length(B), cost(F), cost(B), length.(lists), length(vf), length(vg), t, norm(y - D \ b) / norm(D \ b), norm(x - D' \ (D \ b)) / norm(x))
end
