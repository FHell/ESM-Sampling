# One round's solve for the GPU's code: a chain goes on from a saved record up to the solve; what set-up and solve read goes into one file of plain arrays (the environment of barrier/gpu needs neither the package nor its types),
# with the CPU's answers part by part and its times. In the repository's own environment:
#   ESM_REACTANT_VARIANT=cpu; julia --project=. -t 32 barrier/gpu/scripts/export.jl PROBLEM.jls RECORD.jls OUT.jls [zones=64] [blocks=new|record|FILE] [solves=3]
include(joinpath(@__DIR__, "..", "..", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics, Random; const BR = Barrier; BLAS.set_num_threads(1)
function gauss(lp, sys, PM, s, zones, bl)
    g = s.gauss; q = g.cg; get(g, :thin, 0.0) == 0 || error("the record has thin = $(g.thin)"); C = BR.Chain(lp, (x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x; x0); k=s.k, seed=2, ntask=Threads.nthreads(), shifts=BR.level_shifts(sys))
    cg(region) = (; q.tol, region, zones, tiny=true, anew=5, soft=true, sums=true, zsums=true, forces=true, split=true, few=get(q, :few, 16), levels=true)      # as stage_c.jl has them for new runs
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin=0.0, kw=get(g, :kw, 50.0), cg=cg(bl in ("new", "record") ? (haskey(q, :chosen) ? q.chosen.blocks : q.region) : deserialize(bl))); G.z .= g.z; G.cg.ref .= q.ref
    if bl == "new"                                         # the choice moves the chain's variables: back to the record after it
        b = (copy(C.x), copy(C.u), copy(G.z), C.round, copy(C.r), copy(G.t), G.done); lists = BR.choose_blocks(G, q.chosen.most; every=:pick, least=get(q.chosen, :least, 0.02), sys)
        C.x .= b[1]; C.u .= b[2]; G.z .= b[3]; C.round = b[4]; C.r .= b[5]; G.t .= b[6]; G.done = b[7]; G.cg = BR.CG(C, G.W, sys; cg(lists)...); G.cg.ref .= q.ref
    end
    return G
end
csr(v) = (p = cumsum([1; length.(v)]); (; p, i=Int[x[1] for l in v for x in l], v=Float64[x[2] for l in v for x in l]))      # lists of (number, value)
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end]); d, s = deserialize(a[1]), deserialize(a[2]); sys = BR.real_system(d; burn=false).sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines)
    G = gauss(lp, sys, PM, s, parse(Int, get(o, "zones", "64")), get(o, "blocks", "new")); C = G.C; S = G.cg; K = S.P; B = K.coarse; L = S.levels; W = G.W; k = G.S.k; kap = (1 + G.alpha) / (1 - G.alpha)
    BR.step!(G); @printf("one round first (compilation): %d iterations\n", S.its); flush(stdout)
    C.round += 1; C.pass = 1; BR.refresh!(C); foreach(i -> BR.shift!(C, i), eachindex(C.shifts)); BR.auxiliaries!(G)      # `step!` up to the solve
    setup = @elapsed (BR.wall_energies!(S, C, W, k); lost = BR.setup!(K, C, S.walls)); BR.right_side!(G); all(isempty, K.Y) || error("steps with full answers kept")
    T, nx, mx, ns = lp.T, lp.nx, lp.mx, length(K.stores); n, m = length(S.f), length(C.r); st = lp.step; Y = lp.pl.year; nt = C.ntask; m0 = length(st.a0); P = st.S; solve_() = (fill!(L.time, 0.0); w = BR.solve_levels!(S, L, C, W, k, kap); w === :none || error("not finished: $w"))
    solve_(); f, its, gains, more, again = copy(S.f), S.its, copy(S.gains), L.more, L.again; t = [(e = @elapsed solve_(); [e; L.time]) for _ in 1:parse(Int, get(o, "solves", "3"))]; S.f == f || println("the solve is not repeatable"); ms = [median(getindex.(t, i)) for i in 1:6]
    # the parts, each for its own right-hand side. levels: (store, step) in the order of K.stores
    rng = Xoshiro(1); v = randn(rng, ns, T) ./ sqrt.(BR.own_energies(K) .+ B.lam); b = randn(rng, ns, T) .* sqrt.(BR.own_energies(K) .+ B.lam); Sv, by, bw, zero_ = zeros(ns, T), zeros(ns, T), zeros(ns, T), zeros(ns, T); BR.times_S!(Sv, v, L, S, C)
    BR.block_answers!((q, t, x) -> (@inbounds by[q, t] = x), (q, t) -> (@inbounds b[q, t]), K, C); BR.coarse_answer!(bw, B, L.ring, C, b, zero_); f0 = 2 .* S.ref; S.f .= f0; BR.fresh!(S, C, W, k, kap); R = copy(S.R); z1, z0, x = zeros(n), zeros(n), zeros(n)
    BR.precondition!(z0, K, C, R; start=true); BR.steps_first!(x, K, C, R); c1 = copy(K.c); BR.precondition!(z1, K, C, R); own = BR.own_energies(K); H = [copy(Q.H) for Q in K.regions]; rw = reduce(hcat, [copy(BR.weights(K, C, t)) for t in 1:T])
    walls = zeros(ns, T, 3); for w in eachindex(S.hw); i = W.i[w] - nx * T; q, t = fld1(i, T), mod1(i, T); W.j[w] == nx * T + (q - 1) * T + mod1(t + 1, T) || error("a wall between other levels"); walls[q, t, :] .= (S.hw[w], S.s[m+w], S.a0w[w]); end      # order: sys.lines
    tiny = [(; t, a=X.a, X.Di, X.U, X.L, X.X, X.lost) for (t, X) in enumerate(K.tiny) if X !== nothing]
    out = (; dims=(; T, nx, mx, ns, m0, r=B.r), k, kap, S.tol, S.lag, S.most, bc=copy(lp.pl.bc), a0=copy(lp.pl.a0), ref=copy(S.ref), r=copy(C.r), q=copy(C.q), s=S.s[1:m], walls, wallk=copy(S.walls),      # what the round gives: r, q, s, walls, wallk
             rows=(; Y.rows[1].p, Y.rows[1].i, Y.rows[1].v), stores=copy(K.stores), g=csr(K.g), step=(; st.Ap, st.Ai, st.Av, P.Lp, P.Li, P.Rp, P.Rj, P.Rpos, P.first, P.depth, st.asm_ptr, st.asm), blocks=[Q.tree.b for Q in K.regions], zone=copy(B.zone),
             cpu=(; node=gethostname(), threads=nt, its, more, again, gains, f, error=L.error, setup_s=setup, setup_parts=copy(K.time), setup_coarse=B.time[1], solve_s=ms[1], solve_parts=ms[2:6], lost, stiff=B.lost[2], need=K.need[]),
             parts=(; Lx=reduce(hcat, [D.Lx for D in C.loc.steps]), rw, tiny, own, H, B.Z, B.lam, v, Sv, b, by, bw, f0, R, z0, x, c1, z1))
    serialize(a[3], out)
    @printf("%s\nT %d, nx %d, mx %d (%d with coordinates), stores %d, coarse vectors %d; nnz(L) of a step %d, height %d; steps with capped limits %d, most in one %d\nblocks %s\n", a[3], T, nx, mx, m0, ns, B.r, length(P.Li), maximum(P.depth), length(tiny), isempty(tiny) ? 0 : maximum(x -> length(x.a), tiny), join(sort(out.blocks; rev=true), " "))
    @printf("CPU %s, %d threads: set-up %.3f s (steps %.3f, energies of the blocks %.3f, their chains %.3f, coarse space %.3f), %d steps made even; solve %.3f s, %d iterations, %d repair steps more, %d further starts (blocks %.3f, coarse chain %.3f, S %.3f, vectors %.3f, start and end %.3f)\n",
        out.cpu.node, nt, setup, K.time..., B.time[1], B.lost[2], ms[1], its, more, again, ms[2:6]...)
end
main(ARGS)
