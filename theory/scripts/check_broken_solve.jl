# theory/31 par. 31.17: the solve of H68 that broke off, repeated from its exact state (barrier/scripts/thin_check.jl dump=) with single groups of limits changed, and with tiny rooms as a correction (Lemma 55, here added for the
# whole year, in solve! itself). VARIANTS, comma separated: a as it is; b, c, d, e, f rooms of some limits at least 0.01 MW (see V); x, y the rule of X35, two seeds; 5, 6, v, t, u: preconditioner with capped weights and correction (see W_).
#   julia --project=. -t 8 theory/scripts/check_broken_solve.jl PROBLEM.jls RECORD.jls STATE.jls VARIANTS      (40 nodes, 2 920 steps: 45 s, then 5 to 30 s per variant)
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Random; const BR = Barrier; BLAS.set_num_threads(1)
t0 = time(); d, s, b = deserialize(ARGS[1]), deserialize(ARGS[2]), deserialize(ARGS[3]); which = split(ARGS[4], ","); g = s.gauss; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); BL = g.cg.chosen.blocks
x = similar(b.x); x[lp.pl.S.perm] .= b.x; C = BR.Chain(lp, x; k=s.k, seed=2, ntask=Threads.nthreads(), shifts=BR.level_shifts(sys)); G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, b.thin, b.kw, cg=(; g.cg.tol, region=BL, zones=16)); G.z .= b.z; G.cg.ref .= b.ref; C.round = b.round - 1; G.done = 1
C.round += 1; C.pass = 1; BR.refresh!(C); foreach(i -> BR.shift!(C, i), eachindex(C.shifts)); BR.auxiliaries!(G); S = G.cg
@printf("ready %.0f s; u as kept to %.1g\n", time() - t0, maximum(abs, C.u .- b.u)); flush(stdout)
r0, tt0, q0 = copy(C.r), copy(G.t), copy(C.q); u = C.u; m = length(u); T, nx, mx = lp.T, lp.nx, lp.mx; kc = String.(sys.kind)[lp.pl.lperm]; stp(a) = a <= T * mx ? (a - 1) ÷ mx + 1 : 0
bad = [58, 374, 416, 557, 1954]; L = PM.groups; H = G.thin; first_ = cumsum(vcat(0, length.(L)))
function rule!(seed)               # X35: branches in random order, one implied by z deviations by a named one gets no variable; k = kw for those with one
    rng = Xoshiro(seed); named = 0; all_ = 0; tiny = 0; tinyout = 0
    for (n, I) in enumerate(L); li = I; nb = length(li[1].dump); nb > 1 || continue
        for t in 1:T; e = [BR.estimate(H, H.stores[first_[n]+x].boxes[1], r0, t) for x in eachindex(li)]; est = zeros(nb); on = Int[]
            for j in randperm(rng, nb); a = li[1].lim[8+j, t]; all_ += 1
                imp = any(on) do j0; v = est[j0]; va = (H.rel * est[j0])^2; for (x, l) in enumerate(li); db = l.dump[j] - l.dump[j0]; v += db * e[x][1]; va += db^2 * e[x][2]; end; v > H.z * sqrt(va); end
                u[a] < 1e-2 && (tiny += 1; tinyout += imp); if imp; C.r[a] = 0.0; continue; end
                G.t[a] = BR.from_score(G.Sw, randn(rng)); C.q[a] = H.kw; C.r[a] = H.kw * G.t[a] / u[a]; est[j] = H.kw / C.r[a] / H.i1; push!(on, j); named += 1
            end; end; end
    @printf("   rule: %d of %d branch limits named; %d have a room below 1e-2, of these left out: %d\n", named, all_, tiny, tinyout)
end
cap!(ok, c) = for a in 1:m; u[a] < c && ok(a) && (C.r[a] *= u[a] / c); end
function go(name, change!)
    C.r .= r0; G.t .= tt0; C.q .= q0; change!(); t1 = time(); BR.wall_energies!(S, C, G.W, G.S.k); BR.setup!(S.P, C, S.walls); BR.right_side!(G); f0 = S.fails; BR.solve!(S, C, G.W, G.S.k, (1 + G.alpha) / (1 - G.alpha))
    w = S.f .- 2 .* C.x; fx = w .* S.R ./ 2; by = [sum(@view fx[(t-1)*nx+1:t*nx]) for t in 1:T]; o = sortperm(abs.(by); rev=true)[1:4]
    @printf("%-44s its %3d %s log factor %8.3g (levels %.2g; largest steps %s) again %s  %.0f s\n", name, S.its, S.fails == f0 ? "finished" : "BROKE", sum(fx), sum(@view fx[T*nx+1:end]), join([@sprintf("%d: %.2g", t, by[t]) for t in o], ", "), S.P.again, time() - t1); flush(stdout)
end
V = Dict("a" => ("as it is", () -> nothing), "b" => ("dump_branch at least 1e-2", () -> cap!(a -> kc[a] in ("dump_branch",), 1e-2)), "c" => ("dump and dump_branch at least 1e-2", () -> cap!(a -> kc[a] in ("dump", "dump_branch"), 1e-2)),
    "d" => ("all but these at least 1e-2", () -> cap!(a -> !(kc[a] in ("dump", "dump_branch")), 1e-2)), "e" => ("dump, dump_branch, the 5 steps only", () -> cap!(a -> kc[a] in ("dump", "dump_branch") && stp(a) in bad, 1e-2)),
    "f" => ("dump, dump_branch, all but the 5 steps", () -> cap!(a -> kc[a] in ("dump", "dump_branch") && !(stp(a) in bad), 1e-2)), "x" => ("X35, seed 1", () -> rule!(1)), "y" => ("X35, seed 2", () -> rule!(2)))
RT = copy(C.r)
src = read(joinpath(@__DIR__, "..", "..", "barrier", "src", "cg.jl"), String); i0 = findfirst("function solve!(S::CG", src)[1]; i1 = findnext("
end", src, i0)[end]; body = src[i0:i1]
@assert occursin("r, q = C.r, C.q;", body); Base.include_string(BR, replace(body, "function solve!(" => "function solve_true!(", "precondition!(z, S.P, C, R)" => "Main.pre!(z, S.P, C, R)", "r, q = C.r, C.q;" => "r, q = Main.RT, C.q;"))
Ap = lp.pl.Ap; many = [count(q -> lp.pl.Ai[q] <= T * nx, Ap[a]:Ap[a+1]-1) >= 2 for a in 1:m]      # limits with at least two coordinates of the step: only these can cost digits
QB = zeros(0, 0); NB = nothing; Brow = Vector{Tuple{Vector{Int},Vector{Float64}}}()
function pre!(z, K, C, R)
    BR.precondition!(z, K, C, R); isempty(Brow) && return z
    y = NB \ [dot(@view(QB[:, i]), R) for i in eachindex(Brow)]; for i in eachindex(Brow); BLAS.axpy!(-y[i], @view(QB[:, i]), z); end; return z      # P^-1 = Pc^-1 - Q (D^-1 + B'Q)^-1 Q'
end
function correct!(set, c)
    global QB, NB, Brow; empty!(Brow); isempty(set) && return; for a in set; q = Ap[a]:Ap[a+1]-1; push!(Brow, (lp.pl.Ai[q], lp.pl.Av[q])); end; n = length(C.x); Q = zeros(n, length(set)); e = zeros(n)
    for (i, (j, v)) in enumerate(Brow); fill!(e, 0.0); e[j] .= v; w = zeros(n); BR.precondition!(w, S.P, C, e); Q[:, i] .= w; end
    N = [dot(v, Q[j, l]) for (j, v) in Brow, l in eachindex(set)]; asym = norm(N - N') / norm(N); D = [1 / (RT[a]^2 / C.q[a] - C.r[a]^2 / C.q[a]) for a in set]; QB = Q; NB = cholesky(Symmetric((N .+ N') ./ 2 .+ Diagonal(D)))
    @printf("   correction of rank %d, asymmetry %.1g, D^-1 / N at most %.1g\n", length(set), asym, maximum(D ./ diag(N)))
end
function pcap(name, steps, c; only=true)
    C.r .= r0; G.t .= tt0; C.q .= q0; RT .= r0; n = 0; set = Int[]; for a in 1:m; (u[a] < c && (!only || many[a]) && (steps === nothing ? stp(a) > 0 : stp(a) in steps)) || continue; C.r[a] *= u[a] / c; n += 1; push!(set, a); end
    t1 = time(); BR.wall_energies!(S, C, G.W, G.S.k); BR.setup!(S.P, C, S.walls); correct!(set, c); t2 = time(); BR.right_side!(G); f0 = S.fails; BR.solve_true!(S, C, G.W, G.S.k, (1 + G.alpha) / (1 - G.alpha))
    w = S.f .- 2 .* C.x; fx = w .* S.R ./ 2; by = [sum(@view fx[(t-1)*nx+1:t*nx]) for t in 1:T]; o = sortperm(abs.(by); rev=true)[1:3]
    @printf("%-46s capped %4d | its %3d %s log factor %8.3g (largest steps %s) again %s  setup %.1f s, solve %.1f s
", name, n, S.its, S.fails == f0 ? "finished" : "BROKE", sum(fx), join([@sprintf("%d: %.2g", t, by[t]) for t in o], ", "), S.P.again, t2 - t1, time() - t2); flush(stdout)
end
W_ = Dict("5" => () -> pcap("P: 5 steps, rooms at least 1e-2", bad, 1e-2), "6" => () -> pcap("P: 5 steps, rooms at least 1e-1", bad, 1e-1), 
    "t" => () -> pcap("P: all steps, rooms at least 1e-2", nothing, 1e-2), "u" => () -> pcap("P: all steps, rooms at least 1e-1", nothing, 1e-1), "v" => () -> pcap("P: 5 steps, all limits, at least 1e-2", bad, 1e-2; only=false))
for v in which; haskey(V, v) ? go(V[v]...) : W_[v](); end
