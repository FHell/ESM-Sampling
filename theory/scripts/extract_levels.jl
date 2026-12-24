# What the preconditioner of the rounds has to solve, from an arrived state of a run (theory/18 par. 18.5, X26): per step the energy F_t of the level changes of all stores
# (everything inside the step follows; walls of the kinks included), k rho^2 of the level limits, one right-hand side. For check_regions.py. Read only on the run; 1 GB and 2.5 minutes at 256 nodes.
#   export ESM_REACTANT_VARIANT=cpu; . hpc/env.sh; esm_load_julia; nice -n 19 julia --startup-file=no --project=. -t 4 theory/scripts/extract_levels.jl RUN.jls DATA.jls OUTDIR
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl"))
using Serialization, Printf, LinearAlgebra, Statistics
const BR = Barrier; BLAS.set_num_threads(1)
s = deserialize(ARGS[1]); d = deserialize(ARGS[2]); out = ARGS[3]; mkpath(out)
t0 = time(); R = BR.real_system(d; burn=false); sys = R.sys; P = BR.weigh(sys, "zero"); lp = BR.LocalPlan(sys, P); PM = BR.PairMoves(lp.pl, sys.lines)
C = BR.Chain(lp, BR.from_device(R, d.states[1], 1; inner=0.02); k=s.k, seed=100s.seed + (s.start == "A" ? 1 : 2), shifts=BR.level_shifts(sys))
G = BR.Gauss(C; alpha=s.gauss.alpha, lines=reduce(vcat, PM.groups), sys, cg=(; tol=0.1, region=4)); C.x .= s.x; C.u .= s.u; C.round = s.round; G.z .= s.gauss.z; G.cg.ref .= s.gauss.cg.ref
@printf("set-up %.0f s\n", time() - t0)
for i in 1:3; BR.step!(G); @printf("round: iterations %d, accepted %s, residual's factor %.2g\n", G.cg.its, G.last.ok, G.last.fix); end
# next round by hand up to the first residual
C.round += 1; C.pass = 1; BR.refresh!(C); foreach(i -> BR.shift!(C, i), eachindex(C.shifts)); BR.auxiliaries!(G); Q = G.cg; K = Q.P
BR.wall_energies!(Q, C, G.W, G.S.k); BR.setup!(K, C, Q.walls); C.round -= 1
T = lp.T; ns = length(K.stores); F = zeros(ns, ns, T)
BR.run_chunks(min(C.ntask, T), T) do t, z
    Z = BR.answers!(K.Z[z], K.V[z], K, C, t); H = Z'Z; for i in 1:ns; H[i, i] += Q.walls[K.stores[i], t]; end; F[:, :, t] .= H
end
lam = [(a = BR.limit_at(lp, K.stores[i], t); C.r[a]^2 / C.q[a] + C.r[a+1]^2 / C.q[a+1]) for i in 1:ns, t in 1:T]
rho = copy(C.r); C.round += 1; W = G.W; S = Q; pl = C.pl; k, al = G.S.k, G.alpha; kap = (1 + al) / (1 - al); nt = C.ntask; m = length(C.u)      # as draw_cg!
BR.normals!(S.s, C, C.round, (1 << 28) + 1); for a in 1:m; S.s[a] = sqrt(C.q[a]) * G.t[a] + sqrt(kap) * S.s[a]; end
for q in eachindex(W.h); S.hw[q] = W.h[q] / sqrt(k); W.h[q] == 0 && continue; g = sign(W.h[q]); S.s[m+q] = sqrt(k) * W.t[q] + sqrt(kap) * S.s[m+q]; S.a0w[q] = -g * W.inflow[q] - W.s[q]; end
S.f .= 2 .* S.ref; BR.rowsw!(S.U, S, W, S.f, nt); for a in 1:m; S.U[a] += 2pl.a0[a]; end; for w in eachindex(S.hw); S.hw[w] == 0 || (S.U[m+w] += 2S.a0w[w]); end
BR.residual!(S, C.r, C.q, kap, nt); BR.wall_residual!(S, W, k, kap); z = zeros(length(S.f)); BR.precondition!(z, K, C, S.R); c = K.c      # K.c: the steps' part
rhs = [S.R[BR.level_at(lp, K.stores[i], t)] - c[i, t] + c[i, t == 1 ? T : t - 1] for i in 1:ns, t in 1:T] ./ sqrt(1 + 1 / kap)                 # so that the energy of the solution / (1 + 1/kap) is the squared error in the norm of M
sol = (BR.solve!(S, C, W, k, kap); S.its); @printf("this right-hand side: %d iterations of the prototype\n", sol)
write(joinpath(out, "F.f64"), F); write(joinpath(out, "lam.f64"), lam); write(joinpath(out, "rhs.f64"), rhs)
gmax = [maximum(abs(g) for (_, g) in K.g[i]) for i in 1:ns]
o = sortperm(lp.pl.lperm[1:length(lp.step.a0)]); st = lp.step; A = BR.permutedims(BR.SparseMatrixCSC(lp.nx, length(st.a0), copy(st.Ap), copy(st.Ai), copy(st.Av))); _, _, hop = BR.step_graph(A[o, :], sys.kind[lp.pl.lperm[o]]); write(joinpath(out, "hop.i64"), Int.(hop))
reg = zeros(Int, ns); for (j, Q) in enumerate(K.regions); reg[Q.o+1:Q.o+Q.tree.b] .= j; end
open(joinpath(out, "stores.txt"), "w") do f; for i in 1:ns; q = K.stores[i]; r = R.stores[q]; println(f, join((sys.lines[q].node, d.scar[r], d.ks[r], d.h[r], reg[i], d.dt), " ")); end; end
@printf("stores %d, steps %d, nodes %d, regions %d; total %.0f s; %.1f GB\n", ns, T, size(hop, 1), length(K.regions), time() - t0, Sys.maxrss() / 2^30)
