# X37 (theory/NEXT_EXPERIMENTS.md): what a solve's iterations are spent on. One round's system at a saved state, solved once by the prototype's conjugate gradients; from their coefficients the Lanczos matrix, its
# eigenvalues (of the preconditioned matrix) and the directions at the lower end: energy by step, by store, groups they connect, how long their levels stay away from 0.
#   julia --project=. -t 8 theory/scripts/check_slow_solve.jl PROBLEM.jls RECORD.jls [zones=16] [nodes=0|1] [most=24] [show=6] [seed=2] [tol=: smaller than the run's, 1e-7, so that the lower end converges]      (40 nodes: 24 h 20 s, 3 h 1 min)
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
opt(k, v) = (z = filter(startswith(k * "="), ARGS); isempty(z) ? v : parse(typeof(v), split(z[1], "=")[2]))
# nodes=1: groups that never split a node: node by node (largest coupling group first) all its stores go to the group that holds most of them (ties: the largest), if it stays below `most`; else to a group of their own
function whole_nodes(BL, node, most)
    lab = zeros(Int, length(node)); for (b, l) in enumerate(BL), q in l; lab[q] = b; end; new = zeros(Int, length(node)); size_ = zeros(Int, length(BL) + length(unique(node))); extra = length(BL); old = length.(BL)
    for v in sort(unique(node); by=v -> -maximum(old[lab[q]] for q in findall(==(v), node))); I = findall(==(v), node); c = sort(unique(lab[I]); by=b -> (-count(==(b), lab[I]), -old[b])); j = findfirst(b -> size_[b] + length(I) <= most, c); b = j === nothing ? (extra += 1) : c[j]; new[I] .= b; size_[b] += length(I); end
    out = [findall(==(b), new) for b in unique(new)]; println("groups that split no node: ", length(out), ", sizes ", join(sort(length.(out); rev=true), " "), "; sum b^2 ", sum(abs2, length.(out)), " (before ", sum(abs2, old), ")"); return out
end
function main()
    t0 = time(); d, s = deserialize(ARGS[1]), deserialize(ARGS[2]); g = s.gauss; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); BL = g.cg.chosen.blocks; opt("nodes", 0) == 0 || (BL = whole_nodes(BL, [d.snode[q] for q in R.stores], opt("most", 24)))
    perm = lp.pl.S.perm; x = similar(s.x); x[perm] .= s.x; C = BR.Chain(lp, x; k=s.k, seed=opt("seed", 2), ntask=Threads.nthreads(), shifts=BR.level_shifts(sys))
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin=g.thin, kw=g.kw, cg=(; tol=opt("tol", g.cg.tol), region=BL, zones=opt("zones", 16), tiny=true)); G.z .= g.z; G.cg.ref .= g.cg.ref; S = G.cg
    C.round += 1; C.pass = 1; BR.refresh!(C); foreach(i -> BR.shift!(C, i), eachindex(C.shifts)); BR.auxiliaries!(G); BR.wall_energies!(S, C, G.W, G.S.k); BR.setup!(S.P, C, S.walls); BR.right_side!(G)
    @printf("%s: ready %.0f s, k %.0f, %d coordinates\n", basename(ARGS[2]), time() - t0, s.k, length(S.f)); flush(stdout)
    V = Vector{Float32}[]; rz = Float64[]; be = Float64[]; al = Float64[]; kap = (1 + G.alpha) / (1 - G.alpha); f0 = S.fails; t1 = time()
    BR.solve!(S, C, G.W, G.S.k, kap; watch=(z, a, b, c) -> (push!(V, Float32.(z)); push!(rz, a); push!(be, b); push!(al, c)))
    J = length(al); @printf("%d iterations, %s, %.0f s\n", J, S.fails == f0 ? "finished" : "BROKE", time() - t1); c = 1 + 1 / kap     # rz = z.R / c, al = rz / p'Mp
    D = [1 / al[j] + (j > 1 ? be[j] / al[j-1] : 0.0) for j in 1:J]; O = [sqrt(be[j+1]) / al[j] for j in 1:J-1]; E = eigen(SymTridiagonal(D, O)); th = E.values; err = [abs(E.vectors[J, i]) * (J > 1 ? O[end] : 0.0) for i in 1:J]
    gap = [min(i > 1 ? th[i] - th[i-1] : Inf, i < J ? th[i+1] - th[i] : Inf) for i in 1:J]; ok = [min(err[i], err[i]^2 / max(gap[i], 1e-300)) < 0.2 * abs(th[i]) for i in 1:J]; @printf("eigenvalues of the preconditioned matrix: smallest %s; largest %s; converged below 0.02: %d, 0.05: %d, 0.1: %d, 0.2: %d; above 2: %d, 4: %d, 8: %d\n", join([@sprintf("%.4f", v) for v in th[1:min(8, J)]], " "), join([@sprintf("%.2f", v) for v in th[max(1, J-3):J]], " "), (count(ok .& (th .< b)) for b in (0.02, 0.05, 0.1, 0.2))..., (count(ok .& (th .> b)) for b in (2, 4, 8))...)
    ip = invperm(perm); T, nx, mx = lp.T, lp.nx, lp.mx; m = length(C.u); ns = length(R.stores); grp = zeros(Int, ns); for (b, l) in enumerate(BL), q in l; grp[q] = b; end; name(i) = "$(d.scar[R.stores[i]]) n$(d.snode[R.stores[i]])"; last = -1.0; shown = 0
    for i in 1:J
        shown >= opt("show", 6) && break; ok[i] || continue; th[i] < last * 1.02 && continue; last = th[i]; shown += 1        # copies by lost orthogonality left out
        y = zeros(length(S.f)); for j in 1:J; y .+= (iseven(j) ? 1 : -1) * E.vectors[j, i] / sqrt(rz[j]) .* V[j]; end
        dl = zeros(m + length(S.hw)); BR.rowsw!(dl, S, G.W, y, C.ntask); e = [C.r[a]^2 / C.q[a] * dl[a]^2 for a in 1:m]; et = [sum(@view e[(t-1)*mx+1:t*mx]) for t in 1:T]; tot = sum(e); o = sort(et; rev=true); half = findfirst(>=(sum(et) / 2), cumsum(o))
        L = [y[ip[R.idx.lev[q, t]]] for q in 1:ns, t in 1:T]; P = L .- circshift(L, (0, 1)); w = [sum(abs2, @view P[q, :]) for q in 1:ns]; big = sortperm(w; rev=true)[1:5]; gw = zeros(length(BL)); for q in 1:ns; gw[grp[q]] += w[q]; end; gb = sortperm(gw; rev=true)[1:2]
        tstar = argmax(et); spell = sum(abs2, L) / max(sum(abs2, P), 1e-300); cc = cor(L[big[1], :], L[big[2], :]); net = sum(abs2, sum(P; dims=1)) / sum(abs2, P)
        kinds = String.(sys.kind)[lp.pl.lperm]; ek = Dict{String,Float64}(); for a in 1:m; ek[kinds[a]] = get(ek, kinds[a], 0.0) + e[a]; end; tk = sort(collect(ek); by=last_ -> -last_[2])[1:min(4, end)]
        @printf(" %.4f (+- %.4f): half of the energy in %d of %d steps (largest step %d) | stores by power: %s | their groups %s, two largest groups hold %.2f, %.2f | sum of powers against separate %.2f | level over power %.1f steps | correlation of the two largest levels %.2f | three heaviest steps %s | limits: %s\n", th[i], min(err[i], err[i]^2 / max(gap[i], 1e-300)), half, T, tstar, join([@sprintf("%s %.2f", name(q), w[q] / sum(w)) for q in big], ", "), join(grp[big], " "), gw[gb[1]] / sum(gw), gw[gb[2]] / sum(gw), net, sqrt(spell), cc, join([@sprintf("%d %.2f", q, et[q] / tot) for q in sortperm(et; rev=true)[1:3]], ", "), join([@sprintf("%s %.2f", a, b / tot) for (a, b) in tk], ", ")); flush(stdout)
    end
    @printf("%.0f s\n", time() - t0)
end
main()
