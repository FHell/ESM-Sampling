# X45 (theory/NEXT_EXPERIMENTS.md), step 1, on the CPU in the repository's own environment: a chain goes on from a saved record up to the solve of one round; everything that this solve reads, and the CPU's
# answers and times, go into one file of plain arrays, so that the GPU project needs neither this package nor its types.
#   ESM_REACTANT_VARIANT=cpu; julia --project=. -t 32 gpu_trial/export.jl PROBLEM.jls RECORD.jls OUT.jls [zones=64] [blocks=new|record] [keep=1,10,40,80] [solves=3]
# The present solver without thin, as barrier/scripts/thin_time.jl builds it with solver=now (its first arm).
include(joinpath(@__DIR__, "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
function gauss(lp, sys, PM, s, zones, new)
    g = s.gauss; g.thin == 0 || error("the record has thin = $(g.thin)"); x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x; C = BR.Chain(lp, x0; k=s.k, seed=2, ntask=Threads.nthreads(), shifts=BR.level_shifts(sys))
    cg(region) = (; g.cg.tol, region, zones, tiny=true, anew=5, soft=true, sums=true, zsums=true, forces=true, split=true, few=get(g.cg, :few, 16))
    q = g.cg.chosen; make(b) = (G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin=g.thin, kw=g.kw, cg=cg(b)); G.z .= g.z; G.cg.ref .= g.cg.ref; G); G = make(q.blocks)
    if new                                                 # the choice moves the chain's variables: back to the record after it
        b = (copy(C.x), copy(C.u), copy(G.z), C.round, copy(C.r), copy(G.t), G.done); bl = BR.choose_blocks(G, q.most; every=:pick, least=get(q, :least, 0.02), sys)
        C.x .= b[1]; C.u .= b[2]; G.z .= b[3]; C.round = b[4]; C.r .= b[5]; G.t .= b[6]; G.done = b[7]; G.cg = BR.CG(C, G.W, sys; cg(bl)...); G.cg.ref .= g.cg.ref
    end
    return G
end
"a block's chain as a ring with row sums, whatever its size: small blocks have a sparse factor on the CPU (the same matrix, so the same answer but for round-off)"
function ring_of(K, C, R)
    R.ring === nothing || return R.ring; b = R.tree.b; A = BR.DenseRing(b, R.tree.T; sums=true); A.E .= R.H
    for t in 1:A.T, i in 1:b; a = BR.limit_at(K.lp, K.stores[R.o+i], t); A.D[i, i, t] = C.r[a]^2 / C.q[a] + C.r[a+1]^2 / C.q[a+1]; end
    bad = BR.factor!(A, C.ntask); bad == 0 || println("block of $b stores: $bad steps with lost digits in the ring"); return A
end
"the matrices of the steps before factoring (place in the pattern of L, step), with the weights that the factors have (rw: a few limits capped); with the true weights: the same sum with r^2/q"
function step_matrices(st, rw, q, mx)
    M = zeros(length(st.S.Li), size(rw, 2))
    Threads.@threads for t in axes(M, 2); for a in eachindex(st.a0); h = rw[a, t]^2 / q[(t-1)*mx+a]; z = st.asm_ptr[a]; for i in st.Ap[a]:st.Ap[a+1]-1, p in i:st.Ap[a+1]-1; M[st.asm[z], t] += h * st.Av[i] * st.Av[p]; z += 1; end; end; end; return M
end
csr(v) = (p = cumsum([1; length.(v)]); (; p, i=Int[x[1] for l in v for x in l], v=Float64[x[2] for l in v for x in l]))      # lists of (number, value)
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end]); keep = parse.(Int, split(get(o, "keep", "1,10,40,80"), ",")); d = deserialize(a[1])
    R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); s = deserialize(a[2])
    G = gauss(lp, sys, PM, s, parse(Int, get(o, "zones", "64")), get(o, "blocks", "new") == "new"); C = G.C; S = G.cg; K = S.P; B = K.coarse; W = G.W; k = G.S.k; kap = (1 + G.alpha) / (1 - G.alpha)
    BR.step!(G); @printf("one round first (compilation): %d iterations\n", S.its); flush(stdout)
    C.round += 1; C.pass = 1; BR.refresh!(C); foreach(i -> BR.shift!(C, i), eachindex(C.shifts)); BR.auxiliaries!(G)      # `step!` up to the solve
    setup = @elapsed (BR.wall_energies!(S, C, W, k); lost = BR.setup!(K, C, S.walls)); BR.right_side!(G)
    T, nx, mx, ns = lp.T, lp.nx, lp.mx, length(K.stores); n, m = length(S.f), length(C.r); st = lp.step; Y = lp.pl.year; nt = C.ntask; dims = (; T, nx, mx, ns, m0=length(st.a0), r=B.r)
    tests = NamedTuple[]; zR = Float64[]; at = Ref(0)
    function watch(z, new, b, al)                          # R is still the one that z was made from
        at[] += 1; push!(zR, new); at[] in keep || return; Mp = zeros(n); e = S.hw .^ 2 .* view(S.d, m+1:m+length(S.hw)); BR.columns!(Mp, S.B, view(S.d, 1:m) .* C.r .^ 2 ./ C.q, nt)
        for w in eachindex(e); y = sign(S.hw[w]) * e[w]; Mp[W.j[w]] += y; Mp[W.i[w]] -= y; end; push!(tests, (; it=at[], R=copy(S.R), z=copy(z), p=copy(S.p), Mp))
    end
    BR.solve!(S, C, W, k, kap; watch); its, turns, gains, f = S.its, S.turns, copy(S.gains), copy(S.f); fails = S.fails
    # the same solve again, timed; the answer must be the same to the last bit
    T0 = Vector{Float64}[]; for _ in 1:parse(Int, get(o, "solves", "3")); fill!(S.time, 0.0); push!(T0, [@elapsed(BR.solve!(S, C, W, k, kap)); S.time[2:3]]); S.f == f && S.its == its || println("the solve is not repeatable: $(S.its) iterations, $(norm(S.f - f) / norm(f))"); end
    ms = 1e3 .* [median(getindex.(T0, i)) for i in 1:3] ./ its; pre = zeros(n); one_ = 1e3median([@elapsed(BR.precondition!(pre, K, C, tests[1].R)) for _ in 1:10]); pre == tests[1].z || println("the preconditioner is not repeatable")
    parts = (; c=copy(K.c), b=copy(B.b), y=copy(B.y), h=copy(B.h), coef=copy(B.ring.v))      # inside the preconditioner, for tests[1]
    coarse_ms = 1e3 * median([(BR.precondition!(pre, K, C, tests[1].R); B.time[2] = 0.0; BR.precondition!(pre, K, C, tests[1].R); B.time[2]) for _ in 1:5]); BR.precondition!(pre, K, C, tests[1].R; start=true)
    cpu = (; node=gethostname(), threads=nt, its, fails, turns, gains, zR, setup_s=setup, setup_parts=copy(K.time), setup_coarse=B.time[1], ms_iteration=ms[1], ms_product=ms[2], ms_preconditioner=ms[3], ms_one_preconditioner=one_, ms_correct=coarse_ms, lost)
    tiny = [(; t, a=X.a, g=csr(X.g), X.Di, X.U, X.L, X.X) for (t, X) in enumerate(K.tiny) if X !== nothing]; rw = zeros(mx, T); for t in 1:T; rw[:, t] .= BR.weights(K, C, t); end
    all(isempty, K.Y) || error("steps with full answers"); lam = [(a_ = BR.limit_at(lp, K.stores[q], t); C.r[a_]^2 / C.q[a_] + C.r[a_+1]^2 / C.q[a_+1]) for q in 1:ns, t in 1:T]; lam == B.lam || error("lam")
    walls = zeros(ns, T, 3); for w in eachindex(S.hw); i = W.i[w] - nx * T; q, t = fld1(i, T), mod1(i, T); W.j[w] == nx * T + (q - 1) * T + mod1(t + 1, T) || error("a wall between other levels"); walls[q, t, :] .= (S.hw[w], S.s[m+w], S.a0w[w]); end      # order: sys.lines
    ringtime = @elapsed rings = [(A = ring_of(K, C, Q); (; Q.o, A.b, A.D, A.E, A.F)) for Q in K.regions]; g = K.g; A = B.ring
    out = (; dims, cpu, tests, start=pre, start_R=tests[1].R, parts, f, ref=copy(S.ref), S.tol, S.lag, S.anew, S.most, kap, k, bc=copy(lp.pl.bc), a0=copy(lp.pl.a0), r=copy(C.r), q=copy(C.q), s=copy(S.s)[1:m], walls, wallk=copy(S.walls),
             rows=(; Y.rows[1].p, Y.rows[1].i, Y.rows[1].v), stores=copy(K.stores), g=csr(g), on=copy(B.on), step=(; st.Ap, st.Ai, st.Av, st.S.Lp, st.S.Li, st.S.Rp, st.S.Rj, st.S.Rpos, st.S.parent, st.S.depth, st.S.perm),
             Mx=step_matrices(st, rw, C.q, mx),      # lower triangle on the pattern Lp, Li, which has the fill; step.perm: position -> coordinate of a step, the elimination order
             Lx=reduce(hcat, [D.Lx for D in C.loc.steps]), rw, tiny, rings, coarse=(; b=A.b, A.D, A.E, A.F, B.zone, B.Z, B.lam))
    serialize(a[3], out); lv = [count(==(j), st.S.depth) for j in 1:maximum(st.S.depth)]
    @printf("%s\nT %d, nx %d, mx %d (%d with coordinates), stores %d, coarse vectors %d; nnz(L) of a step %d, height %d, entries of A per step %d, g %d, limits shared %d\n", a[3], T, nx, mx, dims.m0, ns, B.r, length(st.S.Li), length(lv), length(Y.rows[1].v), sum(length, g), length(B.on))
    println("blocks ", sort([Q.tree.b for Q in K.regions]; rev=true), "; steps with capped limits ", length(tiny), ", limits in them ", isempty(tiny) ? 0 : (maximum(x -> length(x.a), tiny), mean(x -> length(x.a), tiny)), "; coordinates per depth ", lv)
    @printf("CPU %s, %d threads: %d iterations (%d turns, %d not finished); per iteration %.2f ms: product and vectors %.2f, preconditioner %.2f (alone %.2f, of this the coarse chain's part %.2f); set-up %.2f s; small blocks as rings %.2f s\n", cpu.node, nt, its, turns, fails, ms..., one_, coarse_ms, setup, ringtime)
end
main(ARGS)
