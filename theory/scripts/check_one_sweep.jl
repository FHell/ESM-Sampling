# 33 §33.7, Lemma 115: the coarse right-hand side Z'S y from the forward sweep q = L^-1 G d alone, with Y = L^-1 G Z kept, against the way through the full solve. One real state, a random round, all steps.
#   julia --project=. -t 4 theory/scripts/check_one_sweep.jl PROBLEM.jls RECORD.jls [zones=64] [thin=Z,KW]
# Printed: the error of a label's entry in units of sqrt(E_jj d'F d), E_jj the label's energy in the chain (both steps and own limits), for q and Y in double and with Y rounded to single; d = the stores' steps scaled to equal energies, random signs.
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics, Random; const BR = Barrier; BLAS.set_num_threads(1)
forward!(v, S, Lx) = (@inbounds for j in eachindex(v); s = v[j] /= Lx[S.Lp[j]]; s == 0 && continue; for p in S.Lp[j]+1:S.Lp[j+1]-1; v[S.Li[p]] -= Lx[p] * s; end; end; v)
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[3:end]); d, s = deserialize(a[1]), deserialize(a[2]); g = s.gauss; q = g.cg; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x
    thin, kw = haskey(o, "thin") ? parse.(Float64, split(o["thin"], ",")) : (0.0, 50.0); C = BR.Chain(lp, x0; k=s.k, seed=5, ntask=Threads.nthreads(), shifts=BR.level_shifts(sys))
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin, kw, cg=(; q.tol, region=haskey(q, :chosen) ? q.chosen.blocks : q.region, zones=parse(Int, get(o, "zones", "64")), tiny=true, anew=5, soft=true, sums=true, zsums=true, forces=true, split=true, few=16, levels=true, fixed=1))
    G.z .= g.z; G.cg.ref .= q.ref; BR.step!(G); K = G.cg.P; B = K.coarse; st = lp.step; S = st.S; T = lp.T; ns = length(K.stores); r = B.r; nx = lp.nx; m0 = length(st.a0); Ap, Ai, Av = st.Ap, st.Ai, st.Av; walls = G.cg.walls
    @printf("full products of the coarse energies in %d of %d steps, capped limits in %d\n", B.lost[3], T, count(!isnothing, K.tiny)); worst = zeros(T, 3); at = [j for (j, Q) in enumerate(K.regions) for _ in 1:Q.tree.b]
    Threads.@threads for z in 1:Threads.nthreads()
        u, h, b, bs = zeros(lp.mx), zeros(ns), zeros(nx), zeros(nx); Y = zeros(nx, r); U = zeros(lp.mx, r)
        for t in z:Threads.nthreads():T
            v = t == T ? 1 : t + 1; w = BR.weights(K, C, t); ou = (t - 1) * lp.mx; W(a) = w[a]^2 / C.q[ou+a]; Lx = (C.loc::BR.Local).steps[t].Lx; rng = Xoshiro(t); X = K.tiny[t]
            own(i) = (R_ = K.regions[at[i]]; R_.own[i-R_.o, t]); d_ = [rand(rng, (-1, 1)) / sqrt(own(i)) for i in 1:ns]
            fill!(u, 0.0); for i in 1:ns, (l, e) in K.g[i]; u[l] += e * d_[i]; end; direct = zeros(r); for i in 1:ns, (l, e) in K.g[i]; direct[B.zone[i]] += B.Z[i, t] * e * W(l) * u[l]; end
            fill!(b, 0.0); for l in 1:m0; f = W(l) * u[l]; f == 0 && continue; for i in Ap[l]:Ap[l+1]-1; b[Ai[i]] += f * Av[i]; end; end; qf = forward!(copy(b), S, Lx); x = -BR.solve_columns!(b, S, Lx)
            for l in 1:m0, i in Ap[l]:Ap[l+1]-1; u[l] += Av[i] * x[Ai[i]]; end; full = zeros(r); en = 0.0; for i in 1:ns; e_ = sum(((l, e),) -> e * W(l) * u[l], K.g[i]; init=0.0); full[B.zone[i]] += B.Z[i, t] * e_; en += e_ * d_[i]; end
            fill!(U, 0.0); for i in 1:ns, (l, e) in K.g[i]; U[l, B.zone[i]] += B.Z[i, t] * e; end; Ejj = zeros(r)
            for j in 1:r; y = view(Y, :, j); fill!(y, 0.0); for l in 1:m0; f = W(l) * U[l, j]; f == 0 && continue; for i in Ap[l]:Ap[l+1]-1; y[Ai[i]] += f * Av[i]; end; end; forward!(y, S, Lx); end
            for i in 1:ns; j = B.zone[i]; Ejj[j] += B.lam[i, t] * B.Z[i, t]^2; end; for j in 1:r; Ejj[j] += max(sum(W(l) * U[l, j]^2 for l in 1:lp.mx) - sum(abs2, view(Y, :, j)), 0.0); end      # own limits and what is left in this step
            one_ = direct .- Y' * qf; single = direct .- Float64.(Float32.(Y))' * qf; un = sqrt.(max.(Ejj, 1e-300) .* max(en, 1e-300)); worst[t, 1] = maximum(abs.(one_ .- full) ./ un); worst[t, 2] = maximum(abs.(single .- full) ./ un); worst[t, 3] = maximum(abs.(full) ./ un)
        end
    end
    for (i, n) in enumerate(("Y in double", "Y in single", "size of the entries")); @printf("%-20s: median %.1e, 90 %% %.1e, 99 %% %.1e, largest %.1e; steps above 0.01: %d\n", n, quantile(worst[:, i], (0.5, 0.9, 0.99, 1.0))..., count(>(0.01), worst[:, i])); end
end
main(ARGS)
