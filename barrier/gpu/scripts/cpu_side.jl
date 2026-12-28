# What export.jl and rounds.jl share, in the repository's own environment: a chain with the solver options of new runs from a saved record, and the fixed data of its problem as plain arrays (`Problem` and `Chain` of src/ read them).
include(joinpath(@__DIR__, "..", "..", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics, Random; const BR = Barrier; BLAS.set_num_threads(1)
"the stores (numbers in sys.lines) that have a label of their own in the coarse space of a record (single=M of stage_c.jl)"
own_labels(s) = (q = get(s.gauss.cg, :chosen, (;)); haskey(q, :single) ? Vector{Int}(q.single.stores) : Int[])
"thin, kw, most (stores of a block, for blocks chosen anew), alone (`own_labels`): nothing: as the record has them. single: so many labels of their own, learned here (`slow_stores`), in place of alone"
function gauss(lp, sys, PM, s, zones, bl; most=nothing, thin=nothing, kw=nothing, walls=true, seed=2, alone=nothing, single=0)
    g = s.gauss; q = g.cg; thin = something(thin, Float64(get(g, :thin, 0.0))); kw = something(kw, Float64(get(g, :kw, 50.0))); C = BR.Chain(lp, (x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x; x0); k=s.k, seed, ntask=Threads.nthreads(), shifts=BR.level_shifts(sys))
    cg(region, alone=single > 0 ? Int[] : something(alone, own_labels(s))) = (; q.tol, region, zones, tiny=true, anew=5, soft=true, sums=true, zsums=true, forces=true, split=true, few=get(q, :few, 16), levels=true, alone)      # as stage_c.jl has them for new runs
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin, kw, walls, cg=cg(bl in ("new", "record") ? (haskey(q, :chosen) ? q.chosen.blocks : q.region) : deserialize(bl))); G.z .= g.z; G.cg.ref .= q.ref
    b = (copy(C.x), copy(C.u), copy(G.z), C.round, copy(C.r), copy(G.t), G.done); back!() = (C.x .= b[1]; C.u .= b[2]; G.z .= b[3]; C.round = b[4]; C.r .= b[5]; G.t .= b[6]; G.done = b[7])      # both choices move the chain's variables: back to the record after them
    remake!(k...) = (back!(); G.cg = BR.CG(C, G.W, sys; cg(k...)...); G.cg.ref .= q.ref); lists = [Q.o+1:Q.o+Q.tree.b for Q in G.cg.P.regions]; lists = [G.cg.P.stores[I] for I in lists]
    bl == "new" && (lists = BR.choose_blocks(G, something(most, q.chosen.most); every=:pick, least=get(q.chosen, :least, 0.02), sys); remake!(lists))
    if single > 0; t = @elapsed Q = BR.slow_stores(G); n = Q.seen == 0 ? 0 : min(single, length(Q.stores)); @printf("labels of their own: %d learned in %.0f s from %d slow directions, smallest value %.2g, share %.2f\n", n, t, Q.seen, Q.least, sum(Q.shares[1:n])); remake!(lists, Q.stores[1:n]); end
    return G
end
csr(v) = (p = cumsum([1; length.(v)]); (; p, i=Int[x[1] for l in v for x in l], v=Float64[x[2] for l in v for x in l]))      # lists of (number, value)
"store of the polytope whose level at some step is coordinate i"
store_of(lp, i) = fld1(i - lp.nx * lp.T, lp.T)
"walls as (store of the polytope, step, 3): signed sqrt(k) rho (0: none), noise s, the constant of the distance"
function wall_arrays(G)
    S = G.cg; W = G.W; lp = S.P.lp; T = lp.T; m = length(G.C.r); walls = zeros(length(S.P.stores), T, 3); for w in eachindex(S.hw); q, t = store_of(lp, W.i[w]), mod1(W.i[w] - lp.nx * T, T); W.j[w] == lp.nx * T + (q - 1) * T + mod1(t + 1, T) || error("a wall between other levels"); walls[q, t, :] .= (S.hw[w], S.s[m+w], S.a0w[w]); end; return walls
end
"the fixed data: dims to most for the solve, the rest for the round. Vectors over coordinates and limits in the CPU's positions, over stores in the order of the polytope"
function fixed(G)
    C = G.C; S = G.cg; K = S.P; B = K.coarse; lp = K.lp; st = lp.step; P = st.S; T, nx, mx, ns = lp.T, lp.nx, lp.mx, length(K.stores); m0 = length(st.a0); Y = lp.pl.year; tab(s) = (; s.k, s.z0, s.hz, s.y, s.y0, s.hy, s.z); net = !isempty(lp.kink); H = G.thin; thin = nothing
    if H !== nothing                                       # a level's box limits stand at the same place of every step
        rows = zeros(Int, 4, ns); g = zeros(4, ns); E = zeros(ns); order = [fld1((s.lev[1, 1] - mx * T + 1) ÷ 2, T) for s in H.stores]; at(v) = (a = v[1]; v == a .+ mx .* (0:T-1) && a <= mx || error("a limit of a change that moves within the step"); a)
        for (i, s) in enumerate(H.stores); q = order[i]; s.lev[1, 1] == BR.limit_at(lp, q, 1) || error("stores in another order"); E[q] = s.E; for (j, b) in enumerate(s.boxes); rows[2j-1:2j, q] .= (at(b.up), at(b.lo)); g[2j-1:2j, q] .= (b.gu, b.gl); end; end
        thin = (; H.z, H.k, H.kw, H.i1, H.rel, H.y0, H.hy, H.ratio, H.sd, rows, g, E, order)
    end
    return (; dims=(; T, nx, mx, ns, m0, r=B.r), k=G.S.k, kap=(1 + G.alpha) / (1 - G.alpha), S.tol, S.lag, S.most, bc=copy(lp.pl.bc), a0=copy(lp.pl.a0), ref=copy(S.ref), rows=(; Y.rows[1].p, Y.rows[1].i, Y.rows[1].v), stores=copy(K.stores), g=csr(K.g),
        step=(; st.Ap, st.Ai, st.Av, P.Lp, P.Li, P.Rp, P.Rj, P.Rpos, P.first, P.depth, st.asm_ptr, st.asm), blocks=[Q.tree.b for Q in K.regions], zone=copy(B.zone),
        G.alpha, kw=H === nothing ? G.S.k : H.kw, seed=C.seed, scores=tab(G.S), scoresw=H === nothing ? nothing : tab(G.Sw), kink=net ? copy(lp.kink) : zeros(ns), inflow=net ? copy(lp.inflow) : zeros(ns), slope=[Z.s for Z in C.shifts], wall=!isempty(G.W.a) || !any(>(0), lp.kink), wall_order=[store_of(lp, G.W.i[j]) for j in 1:T:length(G.W.i)], thin)
end
