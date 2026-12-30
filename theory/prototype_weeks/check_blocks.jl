# S1: deterministic checks of blocks.jl, 40 nodes daily. (a) derivatives of Phi against central differences, (b) one block against the solver of barrier/src, (c) at the best levels the blocks together give the year.
#   julia --project=. -t 4 theory/prototype_weeks/check_blocks.jl
include("setup.jl"); d, c = small_case(); F = BR.free_dispatch(d, c); Y = Year(F); M = Moves(Y); k = ncaps(Y); ns = nstores(Y); rel(a, b) = maximum(abs, a .- b) / maximum(abs, b); tight = (; off=1e-9, dual=1e-9)
W1 = Weeks(Y, 1); none = zeros(ns, 0); @printf("%d capacities, %d stores, %d coordinates, %d limits a step; first centre %d steps\n", k, ns, size(Y.A, 2), Y.ms, cold!(W1, c)); centres!(W1; tight...); year = phi(W1, none); z = point(W1, none)
# prices of the year in EUR/MWh: would the clipping of `price_sums` act on them?
@printf("largest price %.0f EUR/MWh, clipped there beyond %.0f\n", maximum(z.p) / Y.beta / d.dt, d.c_shed + 20 * 160)
# (b) the existing solver, from a point far from the end: the centre of the products 100
centre!(W1.B[1]; g=100.0, nt=4); far = point(W1, none); put!(W1, z)
L = BR.LongSteps(F, c, far.x; acc=1e-5, stop=1e-7); V = L.V; pl = L.G.C.pl; r = BR.weighted_centre(V, ones(length(L.u)), L.x, L.u, L.p; tol=1e-7, dual=1e-7, most=200); lam = zeros(length(r.p)); lam[pl.lperm] .= r.p; x = zeros(length(r.x)); x[pl.S.perm] .= r.x; s_ = BR.price_sums(F, lam, c)[1]
@printf("(b) existing solver: ok %s, %d steps. Price sums differ by at most %.1e of the largest, %.1e of its own; levels by at most %.1e of a store's content; value by %.1e\n", r.ok, r.steps, rel(year.kap, s_), maximum(abs.(year.kap ./ s_ .- 1)), maximum(abs, (x.-z.x)[Y.lev] ./ contents(Y, c)), sum(log, r.u) - dot(Y.bc, x) - year.value)
for nb in (12, 52)
    W = Weeks(Y, nb); best = cuts(W, z); put!(W, z); constants!(W, c, best); n = centres!(W; tight...); q = phi(W, best); @printf("%d blocks\n(c) value of the blocks - of the year %.1e; forces on the capacities differ by %.1e of the largest, %.1e of its own; largest force on a level times its content %.1e\n", nb, q.value - year.value, rel(q.kap, year.kap), maximum(abs.(q.kap ./ year.kap .- 1)), maximum(abs, q.s .* contents(Y, c)))
    # (a) at levels away from the best ones: between them and those of the centre with little cost (products 1e4)
    B = W1.B[1]; put!(W1, z); foreach(g -> centre!(B; g, nt=4, most=200), (1e2, 1e4)); s = 0.7 .* best .+ 0.3 .* cuts(W, point(W1, none)); put!(W1, z); println("    these levels are possible: ", possible(W, M, c, s)); E = contents(Y, c); sig = s ./ E; rng = Xoshiro(1); own = max.(Y.H[Y.hi[:, 1], :], 0.0)
    at(c, sig) = (s = sig .* contents(Y, c); constants!(W, c, s); all(>=(0), centres!(W; tight...)) || error("no centre"); phi(W, s)); q = at(c, sig); f_c = q.kap .+ own' * vec(sum(sig .* q.s; dims=2)); f_s = q.s .* E      # at held shares a level moves with the content
    for (name, dc, ds) in (("all capacities", c .* randn(rng, k), zero(s)), ("shares", zeros(k), sig .* (1 .- sig) .* randn(rng, size(s)...)), ("both", c .* randn(rng, k), sig .* (1 .- sig) .* randn(rng, size(s)...)))
        for h in (1e-3, 1e-4); u, v = at(c .+ h .* dc, sig .+ h .* ds).value, at(c .- h .* dc, sig .- h .* ds).value; a = dot(f_c, dc) + dot(f_s, ds); @printf("(a) %-15s step %.0e: derivative %.8g, central difference %.8g, relative %.1e\n", name, h, a, (u - v) / 2h, abs((u - v) / 2h / a - 1)); end; end
    worst = 0.0; for j in vcat([(1, j) for j in rand(rng, 1:k, 6)], [(2, j) for j in rand(rng, eachindex(s), 6)]); dc, ds = zeros(k), zero(s); j[1] == 1 ? (dc[j[2]] = c[j[2]]) : (ds[j[2]] = sig[j[2]] * (1 - sig[j[2]])); h = 1e-3; u, v = at(c .+ h .* dc, sig .+ h .* ds).value, at(c .- h .* dc, sig .- h .* ds).value; a = dot(f_c, dc) + dot(f_s, ds); worst = max(worst, abs((u - v) / 2h - a) / max(1, abs(a))); end
    @printf("(a) 12 single ones, step 1e-3: largest error %.1e (relative, or absolute below 1)\n", worst)
    # (d) the test of possible levels: one level moved to just inside and just outside of where its store can get to
    lo, hi = reach(W, M, c, s); right = 0; tried = 0; bound = [(i, b, e, z) for i in 1:ns for b in 1:nb for (e, z) in ((lo[i, b], 1), (hi[i, b], -1)) if 0 < e < E[i]]; print("(d) $(length(bound)) of $(2ns * nb) bounds on the next level lie inside the store; ")
    for (i, b, e, sign_) in shuffle(rng, bound)[1:min(end, 12)]; n = mod1(b + 1, nb); for inside in (true, false)
        s2 = copy(s); s2[i, n] = e + (inside ? 1 : -1) * sign_ * 1e-4 * (hi[i, b] - lo[i, b]); says = possible(W, M, c, s2); put!(W, z); constants!(W, c, s2); is = all(>=(0), centres!(W; most=300)); tried += 1; right += says == is; end; end
    println("levels just inside and just outside: the test of `possible` is right in $right of $tried")
end
