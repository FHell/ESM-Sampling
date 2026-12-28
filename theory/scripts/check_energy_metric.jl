# 33 §33.14: how exact must the energies of the coarse vectors be? Error of the half energies F = H - V V' (H: coordinates held; factor with twice the digits, then rounded, as on the card) in some steps of a real state, against 200 bits,
# measured as the tests do (in parts of the labels' own energies) and in the metric of F + own, which is what the preconditioner feels.
#   julia --project=. -t 32 theory/scripts/check_energy_metric.jl PROBLEM.jls RECORD.jls [zones=16] [alone=64: that many, chosen in four rounds; alone=record: those of the record] [steps=16]
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics, Random; const BR = Barrier; BLAS.set_num_threads(1)
"factor on the pattern of L, any number type"
function chol(S, W, st, m0, ::Type{F}) where F
    n = length(S.parent); L = zeros(F, length(S.Li)); at = [Dict(S.Li[p] => p for p in S.Lp[j]:S.Lp[j+1]-1) for j in 1:n]
    for a in 1:m0; W[a] == 0 && continue; J = st.Ap[a]:st.Ap[a+1]-1; for p in J, q in J; i, j = st.Ai[p], st.Ai[q]; i >= j && (L[at[j][i]] += F(W[a]) * F(st.Av[p]) * F(st.Av[q])); end; end
    for j in 1:n; P = S.Lp[j]:S.Lp[j+1]-1; d = sqrt(L[P[1]]); L[P[1]] = d; for p in P[2:end]; L[p] /= d; end; for x in 2:length(P), y in 2:x; L[at[S.Li[P[y]]][S.Li[P[x]]]] -= L[P[x]] * L[P[y]]; end; end; return L
end
forward!(v, S, L) = (for j in eachindex(v); s = v[j] /= L[S.Lp[j]]; s == 0 && continue; for p in S.Lp[j]+1:S.Lp[j+1]-1; v[S.Li[p]] -= L[p] * s; end; end; v)
backward!(v, S, L) = (for j in length(v):-1:1; s = v[j]; for p in S.Lp[j]+1:S.Lp[j+1]-1; s -= L[p] * v[S.Li[p]]; end; v[j] = s / L[S.Lp[j]]; end; v)
"the forces on the labels that the step's answer to the changes U e leaves, `solves` solves with the factor L, ordinary numbers: what the card's test compares F e with"
function forces(U, e, W, S, L, st, m0; solves=2)
    n = length(S.parent); u = U * e; v = zeros(n); for _ in 1:solves
        b = zeros(n); for a in 1:min(m0, length(u)), p in st.Ap[a]:st.Ap[a+1]-1; b[st.Ai[p]] -= W[a] * u[a] * st.Av[p]; end
        w = backward!(forward!(b, S, L), S, L); for a in 1:min(m0, length(u)), p in st.Ap[a]:st.Ap[a+1]-1; u[a] += st.Av[p] * w[st.Ai[p]]; end
    end; return U' * (view(W, 1:length(u)) .* u)
end
"(H, F): energies of the columns of U (limits, labels) with the coordinates held, and with them free; the second as H - V V' in numbers of type T"
function half(U, W, S, L::Vector{F}, st, m0) where F
    r = size(U, 2); V = zeros(F, length(S.parent), r); H = zeros(F, r, r); for a in axes(U, 1); on = findall(!=(0), view(U, a, :)); for j in on, i in on; H[i, j] += F(W[a]) * F(U[a, i]) * F(U[a, j]); end; a > m0 && continue; for j in on, p in st.Ap[a]:st.Ap[a+1]-1; V[st.Ai[p], j] -= F(W[a]) * F(U[a, j]) * F(st.Av[p]); end; end
    for j in 1:r; forward!(view(V, :, j), S, L); end; return H, H - V'V
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[3:end]); num(k, v) = parse(Int, get(o, k, v)); d, s = deserialize(a[1]), deserialize(a[2]); g = s.gauss; q = g.cg; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x
    make(alone) = (C = BR.Chain(lp, x0; k=s.k, seed=5, ntask=Threads.nthreads(), shifts=BR.level_shifts(sys)); G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, cg=(; q.tol, region=haskey(q, :chosen) ? q.chosen.blocks : q.region, zones=num("zones", "16"), tiny=true, anew=5, soft=true, sums=true, zsums=true, forces=true, split=true, few=num("few", string(get(q, :few, 16))), levels=true, fixed=1, alone)); G.z .= g.z; G.cg.ref .= q.ref; G)
    if get(o, "alone", "64") == "record"; own_ = q.chosen.single.stores; m = length(own_); G = make(own_); else; G = make(Int[]); m = num("alone", "64"); m > 0 && (G = make(BR.slow_stores(G).stores[1:m])); end; BR.step!(G); K = G.cg.P; B = K.coarse; C = G.C; st = lp.step; S = st.S; T = lp.T; ns = length(K.stores); m0 = length(st.a0); r = B.r
    e = zeros(T, r); for i in 1:ns, t in 1:T; e[t, B.zone[i]] += B.lam[i, t] * B.Z[i, t]^2; end; own = [BR.usual(view(e, :, j)) for j in 1:r]; al = BR.allowed(own)
    @printf("%s: %d labels, %d of single stores; allowed: %.2g of a label's own energy; steps with full answers on the CPU %.0f of %d; iterations of this round %d\n", basename(a[1]), r, m, al, B.lost[3], T, last(G.cg.its)); flush(stdout)
    steps = unique(round.(Int, range(1, T; length=num("steps", "16")))); out = Vector{Any}(undef, length(steps))
    Threads.@threads :dynamic for z in eachindex(steps); setprecision(BigFloat, 200) do
        t = steps[z]; ou = (t - 1) * lp.mx; w = BR.weights(K, C, t); W = [w[x]^2 / C.q[ou+x] for x in 1:lp.mx]; U = zeros(lp.mx, r); for i in 1:ns, (x, f) in K.g[i]; U[x, B.zone[i]] += f * B.Z[i, t]; end; U = U[1:maximum(findall(x -> any(!=(0), view(U, x, :)), axes(U, 1))), :]
        L = chol(S, W, st, m0, BigFloat); (_, F) = half(U, W, S, L, st, m0); (H, Fh) = half(U, W, S, Float64.(L), st, m0); D = Float64.(BigFloat.(Fh) .- F); on = findall(>(0), own); sc = 1 ./ sqrt.(own[on])
        rng = Xoshiro(z); L64 = Float64.(L); seen = zeros(2); for _ in 1:16; e1 = zeros(r); e1[on] .= rand(rng, (-1.0, 1.0), length(on)) .* sc; f = forces(U, e1, W, S, L64, st, m0); seen .= max.(seen, (maximum(abs.((Fh * e1 .- f)[on]) .* sc), maximum(abs.(Float64.(F * BigFloat.(e1) .- f)[on]) .* sc)) ./ al); end; F = Float64.(F)
        rough = maximum(eps() / 2 .* diag(H)[on] ./ (al .* own[on])); now_ = maximum(abs.(D[on, on]) .* sc .* sc') / al; M = Symmetric(F[on, on] .* sc .* sc' + I); ch = cholesky(M); X = ch.L \ ((D[on, on] .* sc .* sc') / ch.L'); fo = diag(F)[on] ./ own[on]; hf = diag(H)[on] ./ diag(F)[on]
        out[z] = (; t, rough, now_, seen, metric=opnorm(Symmetric((X + X') / 2)), fo=quantile(fo, (0.5, 1.0)), hf=quantile(hf, (0.5, 1.0)), least=eigmin(Symmetric(F[on, on] ./ sqrt.(diag(F)[on]) ./ sqrt.(diag(F)[on])')), capped=K.tiny[t] !== nothing, worst=on[argmax(diag(H)[on] ./ own[on])], diag_=maximum(abs.(diag(D)[on]) ./ (diag(F)[on] .+ own[on])))
    end; end
    println(" step capped | round-off / allowed, largest error / allowed | over 16 sign vectors, in parts of the allowed: F e against the forces of the answers, these forces against 200 bits | error in the metric of F + own | largest error of a diagonal entry over F_jj + own | F_jj / own: median, largest | held / F_jj: median, largest | least eigenvalue of F, diagonal 1 | label with the most held")
    for q in out; @printf(" %5d %s | %9.2g %9.2g | %9.2g %9.2g | %8.1e | %8.1e | %8.1e %8.1e | %8.1e %8.1e | %8.1e | %d%s\n", q.t, q.capped ? "yes" : " no", q.rough, q.now_, q.seen..., q.metric, q.diag_, q.fo..., q.hf..., q.least, q.worst, count(==(q.worst), B.zone) == 1 ? " (a single store)" : ""); end
    @printf("steps sent to full answers by the present tests: %d of %d; steps with an error above 0.01 in the metric: %d, above 0.1: %d\n", count(q -> q.rough > 1 || q.seen[1] > 1, out), length(out), count(q -> q.metric > 0.01, out), count(q -> q.metric > 0.1, out))
end
main(ARGS)
