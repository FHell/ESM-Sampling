# 33 §33.7: what one sweep up and one down per iteration would have to store (the half solves Y = L^-1 G Z of the coarse vectors), and other counts from the pattern of a step's factor. Pattern only, no state's numbers.
#   julia --project=. -t 4 theory/scripts/check_gpu_counts.jl PROBLEM.jls RECORD.jls [zones=16] [steps=8760]
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[3:end]); d, s = deserialize(a[1]), deserialize(a[2]); R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x
    C = BR.Chain(lp, x0; k=s.k, seed=1, ntask=Threads.nthreads(), shifts=BR.level_shifts(sys)); q = s.gauss.cg; blocks = haskey(q, :chosen) ? q.chosen.blocks : q.region; T = parse(Int, get(o, "steps", "8760"))
    K = BR.Cheap(C, sys, blocks; zones=parse(Int, get(o, "zones", "16")), dense=16, tiny=true, split=true, sums=true, zsums=true); st = lp.step; S = st.S; nx = lp.nx; m0 = length(st.a0); B = K.coarse; ns = length(K.stores); col = diff(S.Lp)
    @printf("%s: %d coordinates, %d stores, %d limits with coordinates (%d numbers), factor %d numbers, height %d; %d blocks (largest %d), %d coarse vectors\n", basename(a[1]), nx, ns, m0, length(st.Ai), length(S.Li), maximum(S.depth), length(K.regions), maximum(R -> R.tree.b, K.regions), B.r)
    sup = [BR.reached(st, m0, K.g[findall(==(z), B.zone)]) for z in 1:B.r]; one_ = [BR.reached(st, m0, K.g[i:i]) for i in 1:ns]; blk = [BR.reached(st, m0, K.g[R.o+1:R.o+R.tree.b]) for R in K.regions]
    top = findall(j -> S.depth[j] <= maximum(S.depth) * 115 ÷ 201, 1:nx); intop = falses(nx); intop[top] .= true; nY = sum(length, sup); nt = sum(I -> count(i -> intop[i], I), sup); G(n, b=8) = n * b * T / 1e9
    @printf("Y = L^-1 G Z: per vector %d coordinates (median; largest %d), together %.0f thousand per step and side (%.0f %% in the upper part of the tree, %d coordinates); L has %.0f thousand\n", median(length.(sup)), maximum(length, sup), nY / 1e3, 100nt / nY, length(top), length(S.Li) / 1e3)
    @printf("at %d steps: L %.1f GB in double; Y for Z_t and Z_(t+1) %.1f GB in double, %.1f in single\n", T, G(length(S.Li)), G(2nY), G(2nY, 4))
    @printf("read per iteration, double: two solves (4 sweeps) %.1f GB; one up, one down and Y twice %.1f GB (Y in single: %.1f)\n", 4G(length(S.Li)), 2G(length(S.Li)) + 2G(2nY), 2G(length(S.Li)) + 2G(2nY, 4))
    f1 = sum(I -> 2sum(j -> col[j], I), one_); fb = sum(((I, R),) -> length(I) * R.tree.b^2, zip(blk, K.regions)); rows = zeros(Int, nx); foreach(I -> rows[I] .+= 1, sup); fz = 2 * 2 * sum(I -> 2sum(j -> col[j], I), sup); fE = sum(r -> 3r^2, rows); full = 2B.r * (4length(S.Li) + 2length(st.Ai)) + (2B.r)^2 * m0
    @printf("operations per step, thousand millions of the year in brackets: half solves of all stores %.2g (%.0f), block energies from them %.2g (%.0f); half solves of the coarse vectors %.2g (%.0f), their energies %.2g (%.0f); coarse energies from full answers %.2g (%.0f)\n", f1, f1*T/1e9, fb, fb*T/1e9, fz, fz*T/1e9, fE, fE*T/1e9, full, full*T/1e9)
    leaf = findall(j -> all(p -> true, S.Lp[j]:S.Lp[j]) && S.first[j] == j, 1:nx); lone = [j for j in leaf if col[j] <= 4]; w = [count(j -> S.depth[j] == h, 1:nx) for h in 1:maximum(S.depth)]
    @printf("leaves of the tree: %d coordinates with %d numbers of L (%.0f %%); coordinates per level of the tree: 1 or 2 in %d levels, at most 10 in %d, of %d\n", length(leaf), sum(col[leaf]), 100sum(col[leaf]) / length(S.Li), count(<=(2), w), count(<=(10), w), length(w))
    @printf("block chains: sum of b^2 %d, so 3 matrices in single %.1f GB; coarse chain %.1f GB\n", sum(R -> R.tree.b^2, K.regions), G(3sum(R -> R.tree.b^2, K.regions), 4), G(3B.r^2, 4))
end
main(ARGS)
