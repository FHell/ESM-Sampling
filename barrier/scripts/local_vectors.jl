# H82 (theory/28 par. 28.7, Prop. 83): coarse vectors of the capacity solver from one eigenproblem per block, at a kept state of a small problem (dense algebra: 40 nodes daily).
#   julia --project=. -t 4 barrier/scripts/local_vectors.jl data=FILE from=near_NAME.jls factor=F [region=4] [full=on|off] [its=1500]
# Block J: S = its matrix on levels and capacities (all else held, the steps' coordinates follow); S~ = only the limits given to J, minimised over all coordinates of the steps. Vectors with S~v = lambda S v, small
# lambda: cheap if the others take the difference. Every limit of a step belongs to one block: the one whose stores and capacities move it, the others the nearest one over shared coordinates (no names).
#   sums: capacities only, energies summed over the steps, stores held; follow: capacities, the levels follow as in the block; full: levels and capacities of the whole year.
# Then iterations with the vectors of all blocks as a coarse space, taken out (deflation) or added, on the second right-hand side of slow_vectors.jl.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, LinearAlgebra, Random
const BR = Barrier
function main(args)
    o = Dict(split(z, "="; limit=2) for z in args); opt(k, v) = String(get(o, k, v)); int(k, v) = parse(Int, opt(k, v)); d = deserialize(o["data"]); F = BR.free_system(d; start=0.5, factor=parse(Float64, o["factor"])); P = F.P
    V = BR.Joint(F; region=int("region", "4"), most=int("its", "1500"), rel=1e-3, tol=0.0); perm, lperm = V.pl.S.perm, V.pl.lperm; q = deserialize(o["from"]); h = (q.p ./ (P.A * q.x .+ P.a0))[lperm]; nt, m, n, k = V.n, length(h), length(perm), length(F.caps)
    lp, K, C = V.K.lp, V.K, V.C; T, nx, st = lp.T, lp.nx, lp.step; nl = nx * T; m0 = length(st.a0); ns = length(K.stores); nk = nl + ns * T; rng = Xoshiro(1); psum(a, b) = BR.psum(j -> a[j] * b[j], nt, length(a)); f(j, t) = BR.at(F.prof[j], t)
    rhs() = (b = zeros(n); BR.columns!(b, V.B, sqrt.(h) .* randn(rng, m), nt); b); rhs(); b2 = rhs(); product(x) = (Aq = zeros(m); z = zeros(n); BR.rows!(Aq, V.B, x, nt); Aq .*= h; BR.columns!(z, V.B, Aq, nt); z); BR.matrix!(V, h); V.again + K.again[1] == 0 || println("note: some steps have full answers")
    function cg(b; W=nothing, MW=nothing, E=nothing, add=false)
        R = copy(b); z, y = zeros(n), zeros(n); gains = Float64[]; rz = 0.0; W === nothing || add || (R .-= MW * (E \ (W' * b)))
        for i in 1:V.most
            BR.approx!(z, V, R); W === nothing || (add ? (z .+= W * (E \ (W' * R))) : (z .-= W * (E \ (MW' * z)))); new = psum(z, R); new > 0 || (println("   not positive at $i"); break); b_ = rz == 0 ? 0.0 : new / rz; rz = new; y .= z .+ b_ .* y; My = product(y); a = rz / psum(y, My); push!(gains, a * rz); R .-= a .* My
            i >= V.lag && sum(@view gains[end-V.lag+1:end]) < V.rel^2 * sum(gains) && break
        end
        return length(gains)
    end
    # owner of the limits of a step: by the columns that move it, then breadth first over the coordinates two limits share
    own = zeros(Int, m0); for (i, B) in enumerate(V.blocks), g in B.g, (a, _) in g; a <= m0 && own[a] == 0 && (own[a] = i); end; moved = count(>(0), own)
    rows = [Int[] for _ in 1:nx]; for a in 1:m0, y in st.Ap[a]:st.Ap[a+1]-1; push!(rows[st.Ai[y]], a); end; front = findall(>(0), own)
    while !isempty(front); new = Int[]; for a in front, y in st.Ap[a]:st.Ap[a+1]-1, c in rows[st.Ai[y]]; own[c] == 0 && (own[c] = own[a]; push!(new, c)); end; front = new; end
    @printf("%d coordinates, %d stores, %d capacities, %d blocks; limits of a step: %d, moved by a block's own columns %d, per block %s, of none %d\n", n, ns, k, length(V.blocks), m0, moved, [count(==(i), own) for i in eachindex(V.blocks)], count(==(0), own))
    # whole vectors: levels and capacities given, the steps' coordinates follow
    function whole(i, yl, yk)
        B, G = V.blocks[i], K.regions[i]; x = zeros(n); for s in 1:G.tree.b, t in 1:T; x[BR.level_at(lp, K.stores[G.o+s], t)] = yl[(s-1)*T+t]; end; for (j, a) in enumerate(B.caps); x[nk+a] = yk[j]; end
        r = product(x); for t in 1:T; v = r[(t-1)*nx+1:t*nx]; BR.solve_columns!(v, st.S, (C.loc::BR.Local).steps[t].Lx); x[(t-1)*nx+1:t*nx] .= .-v; end; return x
    end
    found = Dict(z => Tuple{Float64,Int,Vector{Float64}}[] for z in ("sums", "follow", "full")); worst = (0.0, 0.0); full = opt("full", "on") == "on"
    for (i, (B, G)) in enumerate(zip(V.blocks, K.regions))
        b, dk = G.tree.b, length(B.caps); nc = length(B.g); Ft = zeros(nc, nc, T); mine = findall(==(i), own); Al = zeros(length(mine), nx); Gl = zeros(length(mine), nc); at = Dict(a => l for (l, a) in enumerate(mine)); for (l, a) in enumerate(mine), y in st.Ap[a]:st.Ap[a+1]-1; Al[l, st.Ai[y]] = st.Av[y]; end; for (j, g) in enumerate(B.g), (a, v) in g; haskey(at, a) && (Gl[at[a], j] += v); end
        used = findall(j -> any(!=(0), view(Al, :, j)), 1:nx); Al = Al[:, used]
        BLAS.set_num_threads(1); Threads.@threads for t in 1:T
            w = sqrt.(h[(t-1)*lp.mx .+ mine]); U = svd(w .* Al); keep = U.S .> 1e-10 * U.S[1]; Z = w .* Gl; Z .-= U.U[:, keep] * (U.U[:, keep]' * Z); Ft[:, :, t] .= Z' * Z
        end; BLAS.set_num_threads(nt)
        lim(s, t) = BR.limit_at(lp, K.stores[G.o+s], t); N = b * T + dk; pos(s, t) = (s - 1) * T + (t > T ? 1 : t)
        function matrix(F3)
            local S = zeros(N, N); for t in 1:T
                D = zeros(nc, 0); id = Int[]; co = Tuple{Int,Float64}[]; for s in 1:b; push!(id, pos(s, t)); push!(co, (s, 1.0)); push!(id, pos(s, t + 1)); push!(co, (s, -1.0)); end; for j in 1:dk; push!(id, b * T + j); push!(co, (b + B.col[j], f(B.caps[j], t))); end
                for (y, (cy, ey)) in zip(id, co), (x, (cx, ex)) in zip(id, co); S[x, y] += ex * ey * F3[cx, cy, t]; end
                for s in 1:b; S[pos(s, t), pos(s, t)] += h[lim(s, t)] + h[lim(s, t)+1]; end; for (j, s, e) in B.own; w = h[lim(s, t)+1]; S[b*T+j, b*T+j] += e^2 * w; S[b*T+j, pos(s, t)] -= e * w; S[pos(s, t), b*T+j] -= e * w; end
            end; for (j, c) in enumerate(B.caps); S[b*T+j, b*T+j] += h[m-2k+c] + h[m-k+c]; end; return S
        end
        S, Sl = matrix(B.F), matrix(Ft); l, c = 1:b*T, b*T+1:N; L = cholesky(Symmetric(S[l, l])); X = .-(L \ S[l, c]); Sc = S[c, c] .+ S[c, l] * X; Sc = (Sc .+ Sc') ./ 2; Lk = LowerTriangular(B.S); Sk = Lk * Lk'; dif = Sc .- Sk; g0 = sqrt.(diag(S)[c]); g1 = sqrt.(diag(Sk)); worst = max.(worst, (maximum(abs, dif ./ g0 ./ g0'), maximum(abs, dif ./ g1 ./ g1')))
        solve(A, M) = (local U, H, r_; U = cholesky(Symmetric(M)).U; H = U' \ A / U; r_ = eigen(Symmetric((H .+ H') ./ 2), -1.0, 0.2); (r_.values, U \ r_.vectors)); (e, v) = solve(Sl[c, c], S[c, c]); for j in eachindex(e); push!(found["sums"], (e[j], i, whole(i, X * v[:, j], v[:, j]))); end
        Y = [X; Matrix(1.0I, dk, dk)]; (e2, v) = solve(Y' * Sl * Y, Sc); for j in eachindex(e2); push!(found["follow"], (e2[j], i, whole(i, X * v[:, j], v[:, j]))); end
        e3 = Float64[]; full && ((e3, v) = solve(Sl, S); for j in eachindex(e3); push!(found["full"], (e3[j], i, whole(i, v[l, j], v[c, j]))); end)
        show_(e) = "$(count(<(0.03), e)) $(count(<(0.1), e)) $(count(<(0.2), e)) (smallest $(join([@sprintf("%.1e", x) for x in e[1:min(4, end)]], " ")))"; @printf("block %2d: %d stores, %d capacities; lambda below 0.03, 0.1, 0.2: sums %s | follow %s | full %s\n", i, b, dk, show_(e), show_(e2), show_(e3)); flush(stdout)
    end
    @printf("dense blocks against the solver's, capacities after the levels are eliminated: %.1e of the diagonal before that, %.1e of the diagonal after\nsecond right-hand side: %d iterations\n", worst..., cg(b2))
    for name in ("sums", "follow", "full"), top in (0.01, 0.03, 0.1, 0.2)
        L = [z[3] for z in found[name] if z[1] < top]; isempty(L) && continue; length(L) > 1500 && (println("$name below $top: $(length(L)) vectors, left out"); continue); W = reduce(hcat, L); MW = reduce(hcat, [product(w) for w in L]); g = Symmetric(W' * MW); s = eigen(Symmetric(g ./ sqrt.(diag(g) * diag(g)'))); keep = s.values .> 1e-10; X = (s.vectors[:, keep] ./ sqrt.(s.values[keep])') ./ sqrt.(diag(g)); W = W * X; MW = MW * X; E = lu(W' * MW)
        @printf("%-6s lambda below %.2f: %3d vectors, at most %d per block: %d iterations taken out, %d added\n", name, top, length(L), maximum(i -> count(z -> z[1] < top && z[2] == i, found[name]), eachindex(V.blocks)), cg(b2; W, MW, E), cg(b2; W, E, add=true)); flush(stdout)
    end
end
main(ARGS)
