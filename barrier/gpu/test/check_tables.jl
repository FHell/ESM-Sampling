# The tables of src/passes.jl against plain substitution, on the CPU, for one step of an exported state.   run.sh 1 test/check_tables.jl FILE
using LinearAlgebra, Serialization, Printf; include("../src/passes.jl")
d = deserialize(ARGS[1]); const S = d.step; const nx = d.dims.nx
Mx = haskey(d, :Mx) ? d.Mx[:, 1] : nothing; T = factor_table(S); println("n $nx, numbers $(length(S.Li)), height $(T.n), pairs of the factorisation $(length(T.a))")
if Mx === nothing; L = d.parts.Lx[:, 1]; else
    L = copy(Mx); for q in 1:T.n; for i in T.ep[q]:T.ep[q+1]-1; for k in T.pp[i]:T.pp[i+1]-1; L[T.ents[i]] -= L[T.a[k]] * L[T.b[k]]; end; end; for i in T.cp[q]:T.cp[q+1]-1; c = S.Lp[T.cols[i]]; L[c] = sqrt(L[c]); end; for i in T.op[q]:T.op[q+1]-1; L[T.off[i]] /= L[S.Lp[T.oc[i]]]; end; end; end
D = zeros(nx, nx); for j in 1:nx, p in S.Lp[j]:S.Lp[j+1]-1; D[S.Li[p], j] = L[p]; end; D = LowerTriangular(D)
if Mx !== nothing; M = zeros(nx, nx); for j in 1:nx, p in S.Lp[j]:S.Lp[j+1]-1; M[S.Li[p], j] = M[j, S.Li[p]] = Mx[p]; end; println("L L' against the matrix: ", maximum(abs.(D * D' .- M) ./ sqrt.(diag(M) .* diag(M)'))); end
b = randn(nx)
"the products of the layers for one step (`products!`), and one direction of the solve (`sweep!`), on the CPU"
products(X, L) = (P = zeros(X.n); for j in 1:nx; a = X.p[j] - 1; P[a+1] = 1.0; for (k, z) in enumerate(X.pp[j]:X.pp[j+1]-1); q = X.path[z]; x = P[a+k] /= L[S.Lp[q]]; for (e, p) in enumerate(S.Lp[q]+1:S.Lp[q+1]-1); P[a+X.map[X.mp[z]+e]] -= L[p] * x; end; end; end; P)
function sweep(b, X, G, P, m, back)
    v = [back ? zeros(nx) : b; zeros(G.most)]; x = copy(b); c = 1; q = 1
    for k in 1:G.nl
        I = G.order[G.op[k]:G.op[k+1]-1]; back && (v[I] = x[I])
        while X.pass[q+1] != 0; todo = []; for d in c:X.pass[q+1]-1, l in 1:X.count[d]; at = X.at[d] + l .+ (0:X.width[d]-1) .* X.count[d]; num = X.num[d] + l .+ (0:X.width[d]-1) .* X.count[d]; push!(todo, (X.out[(d-1)*m+l], X.num[d] < 0 ? sum(i -> i == 1 ? 0.0 : v[i], X.idx[at]) : sum((f == 0 ? 0.0 : P[f]) * v[i] for (f, i) in zip(X.from[num], X.idx[at])))); end
            allunique(first.(todo)) || error("two lanes write to one place"); for (i, r) in todo; i < 0 ? (x[-i] = r) : i > nx ? (v[i] = r) : (v[i] += r); end; c = X.pass[q+1]; q += 1; end; q += 1; back && (v[I] = x[I])
    end; return x
end
for m in (lanes_of(nx), 64)
    t = @elapsed X = layered(S, nx, m); P = products(X, L); y = sweep(b, X.F, X, P, m, false); x = sweep(y, X.B, X, P, m, true)
    @printf("%d lanes: layers of %s, numbers %.2f of the factor's, along the lanes %.2f and %.2f, passes %d and %d, made in %.1f s; forward %.1e, backward %.1e\n", m, X.sizes, X.n / length(L), length(X.F.from) / length(L), length(X.B.from) / length(L), count(>(0), X.F.pass) - 1, count(>(0), X.B.pass) - 1, t, norm(y - D \ b) / norm(D \ b), norm(x - D' \ (D \ b)) / norm(x))
end
