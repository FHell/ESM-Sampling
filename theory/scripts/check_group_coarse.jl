# X37 (theory/NEXT_EXPERIMENTS.md): the coarse space of the solver with one vector per GROUP of stores and step (or per group and zone) in place of one per zone, so that swaps between groups are in it.
# One round's system at a saved state, solved by the same conjugate gradients; the prototype's own `Coarse` with other labels, and other weights by a patch of its set-up in memory.
#   julia --project=. -t 8 theory/scripts/check_group_coarse.jl PROBLEM.jls RECORD.jls CASE...     CASE = labels:weights:zones, labels z (zones), g (groups), gz (both), s (groups of two or more, all other stores by zone), sz (the same, groups cut by zone; a fourth number: groups of at least so many stores, else 2); weights 1 (1 / diagonal, as now), 2 (S_kk,tt^-1 times what the others' movement asks); e.g. z:1:16 sz:1:16 sz:1:16:16; blocks=64: groups of at most so many stores, chosen anew
include("check_time_windows.jl")
const HOOK = Ref(zeros(0, 0))
let src = read(joinpath(@__DIR__, "..", "..", "barrier", "src", "cg.jl"), String), i = findfirst("function setup!(B::Coarse", src)[1], j = findnext("\nend\n", src, i)[end], f = src[i:j]
    a = "top = zeros(r); for q in 1:ns; top[B.zone[q]] = max(top[B.zone[q]], B.Z[q, t]); end"; occursin(a, f) || error("the set-up of the coarse space has changed")
    BR.eval(Meta.parse(replace(f, a => "H = Main.HOOK[]; isempty(H) || (B.Z[:, t] .= view(H, :, t)); top = zeros(r); for q in 1:ns; top[B.zone[q]] = max(top[B.zone[q]], abs(B.Z[q, t])); end")))
end
function relabel(P, lab, T)
    k = maximum(lab); ns = length(lab); J = BR.TimeTree(k, T); nl = length(J.S.Li); l = length(J.t); a(d...) = zeros(d..., T)
    B = BR.Coarse(k, lab, J, a(ns), a(ns), a(ns, k), a(ns, k), a(k, 3k), zeros(nl), zeros(Bool, l), zeros(l), zeros(l), a(k), a(ns), a(ns), a(k), [0], [0.0]); return BR.Cheap((f === :coarse ? B : getfield(P, f) for f in fieldnames(BR.Cheap))...)
end
function cases()
    t0 = time(); d, s = deserialize(ARGS[1]), deserialize(ARGS[2]); g = s.gauss; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); BL = g.cg.chosen.blocks
    perm = lp.pl.S.perm; x = similar(s.x); x[perm] .= s.x; C = BR.Chain(lp, x; k=s.k, seed=2, ntask=Threads.nthreads(), shifts=BR.level_shifts(sys)); build(BL) = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin=g.thin, kw=g.kw, cg=(; g.cg.tol, region=BL, zones=16, tiny=true)); G = build(BL)
    b = opt("blocks", 0); b > 0 && (G.z .= g.z; G.cg.ref .= g.cg.ref; r0 = C.round; BL = BR.choose_blocks(G, b; every=:pick, sys); C.round = r0; G.cg.P = BR.Cheap(C, sys, BL; zones=16, dense=48, tiny=true)); G.z .= g.z; G.cg.ref .= g.cg.ref; S = G.cg
    C.round += 1; C.pass = 1; BR.refresh!(C); foreach(i -> BR.shift!(C, i), eachindex(C.shifts)); BR.auxiliaries!(G); BR.wall_energies!(S, C, G.W, G.S.k); BR.setup!(S.P, C, S.walls); BR.right_side!(G)
    kap = (1 + G.alpha) / (1 - G.alpha); w = C.r .^ 2 ./ C.q; T = lp.T; P0 = S.P; ns = length(P0.stores); lam = copy(P0.coarse.lam); before(t) = t == 1 ? T : t - 1; grp = zeros(Int, ns); for (i, Q) in enumerate(P0.regions); grp[Q.o+1:Q.o+Q.tree.b] .= i; end
    @printf("%s: %d stores, %d steps, %d groups (%s stores); ready %.0f s\n", basename(ARGS[2]), ns, T, maximum(grp), join(first(sort([Q.tree.b for Q in P0.regions]; rev=true), 30), " "), time() - t0); flush(stdout)
    W2 = zeros(ns, T); if any(a -> occursin(":2:", a), ARGS)      # n x n numbers per step: small grids only
        F = zeros(ns, ns, T); BR.run_chunks(C.ntask, T) do t, z; Z = BR.answers!(P0.Z[z], P0.V[z], P0, C, t); H = Matrix(Symmetric(BR.squares!(Z'Z, P0, t), :U)); for i in 1:ns; H[i, i] += S.walls[P0.stores[i], t]; end; F[:, :, t] .= H; end
        W1 = zeros(ns, T); for t in 1:T, i in 1:ns; W1[i, t] = 1 / (F[i, i, t] + F[i, i, before(t)] + lam[i, t]); end
        BR.run_chunks(C.ntask, T) do t, _; A = F[:, :, t] .+ F[:, :, before(t)]; for i in 1:ns; A[i, i] += lam[i, t]; end; for k in 1:maximum(grp); I = findall(==(k), grp); O = findall(!=(k), grp); W2[I, t] .= cholesky(Symmetric(A[I, I] + 1e-13 * Diagonal(A[I, I]))) \ (A[I, O] * W1[O, t]); end; end
    end
    @printf("energies of the steps and weights: %.0f s\n", time() - t0); flush(stdout)
    for c in filter(a -> count(==(':'), a) >= 2, ARGS)
        l, wt, z, least = split(c * ":2", ":"); z = parse(Int, z); least = parse(Int, least); lab = z == 16 ? P0.coarse.zone : BR.Cheap(C, sys, BL; like=P0, zones=z).coarse.zone; l == "g" && (lab = grp); l == "gz" && (u = sort(unique(tuple.(grp, lab))); lab = [searchsortedfirst(u, q) for q in tuple.(grp, lab)])
        if l in ("s", "sz"); many = [count(==(grp[i]), grp) >= least for i in 1:ns]; key = [many[i] ? (grp[i], l == "sz" ? lab[i] : 0) : (0, lab[i]) for i in 1:ns]; u = sort(unique(key)); lab = [searchsortedfirst(u, q) for q in key]; end
        S.P = relabel(P0, collect(Int, lab), T); HOOK[] = wt == "2" ? W2 : zeros(0, 0); t1 = time(); Base.invokelatest(BR.setup!, S.P.coarse, S.P, C, S.walls); t2 = time() - t1; t1 = time()
        its, done, E, = pcg(S, C, G, w, 0, (z, r) -> BR.precondition!(z, S.P, C, r), kap); e = E.values; e = e[e .> 1e-9]
        @printf("%-9s %3d vectors per step | %3d iterations, %s, %.0f s (set-up %.1f s) | smallest %s | largest %s | below 0.1: %d\n", c, maximum(lab), its, done ? "finished" : "BROKE", time() - t1, t2, join([@sprintf("%.4f", q) for q in e[1:min(6, end)]], " "), join([@sprintf("%.2f", q) for q in e[max(1, end-1):end]], " "), count(<(0.1), e)); flush(stdout)
    end
    @printf("%.0f s\n", time() - t0)
end
abspath(PROGRAM_FILE) == @__FILE__() && cases()
