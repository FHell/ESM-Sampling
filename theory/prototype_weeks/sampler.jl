# X69: Langevin steps of the capacities (law A) or of capacities and filling shares at the cuts (law B), forces from the centres of the blocks, no rounds.
#   julia --project=. -t 12 theory/prototype_weeks/sampler.jl BLOCKS SEED STEPS [eps=0.1] [gamma=0.5] [learn=400] [out=NAME] [resume=yes]      1 block: law A
# U(kappa, sigma) = r (beta K.kappa - Phi(kappa, E sigma)), r = beta_k / beta, E(kappa) the stores' contents; flat in kappa and sigma between their bounds. Phi holds the logarithms of the level limits at the cuts too, so the measure of a share is
# (sigma (1 - sigma))^r with r = 2.5e-4: flat for every purpose, and with it the best shares give the year exactly (check_blocks.jl (c)).
# Coordinates: kappa = w [log(1 + e^(z/w)) - log(1 + e^(z/w - hi/w))], w = 1 / (r beta capital cost) (35 §35.1); sigma = 1 / (1 + e^-y), which is the same map for w -> infinity. All capacities alike, all shares alike.
# What a store can reach from one cut to the next limits its shares (`reach`), whatever the capacities and the other stores do. So the possible set is a product over the stores, and a half drift that would take a store out of it
# is refused for this store alone: its shares stay, its velocities turn round. Such a drift keeps volume and |v| and undoes itself after a flip of v, as one without walls does.
include("setup.jl"); nb, seed, steps = parse.(Int, ARGS[1:3]); opt = Dict(split(a, "=") for a in ARGS[4:end]); num(k, v) = parse(typeof(v), String(get(opt, k, string(v)))); eps_, gamma, learn = num("eps", 0.1), num("gamma", 0.5), num("learn", 400); file = joinpath(OUT, get(opt, "out", "law_$(nb)_$seed") * ".jls")
d, _ = small_case(); rec = deserialize(cases().h40[3]); c = max.(rec.kap[:, isodd(seed) ? 700 : 1500], 1.0); F = BR.free_dispatch(d, c); Y = Year(F); M = Moves(Y); W = Weeks(Y, nb); W1 = nb == 1 ? W : Weeks(Y, 1); k, ns = ncaps(Y), nstores(Y); nc = size(W.cut, 2); nt = Threads.nthreads(); nb == 1 && BLAS.set_num_threads(nt)
cost = [Float64(q.cost) for q in F.caps]; hi = [Float64(q.hi) for q in F.caps]; maximum(q.lo for q in F.caps) <= 1 || error("lower bounds"); car = [q.carrier for q in F.caps]; kinds = unique(car); what = d.scar[F.R.stores]; sorts = unique(what)
const r = 217 / 5.5e9 / Y.beta; w = 1 ./ (r .* Y.beta .* cost); own = max.(Y.H[Y.hi[:, 1], :], 0.0)
soft(x) = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x)); step_(x) = 1 / (1 + exp(-x))
kap(z) = w .* (soft.(z ./ w) .- soft.((z .- hi) ./ w)); place(c) = c .+ w .* (log.(-expm1.(-c ./ w)) .- log.(-expm1.((c .- hi) ./ w)))
"dkappa/dz and its logarithmic derivative"
slope(z) = (a = step_.(z ./ w); b = step_.((z .- hi) ./ w); g = a .- b; (g, (a .* (1 .- a) .- b .* (1 .- b)) ./ w ./ g))
# what a store can do, in shares of its content per step: the same at all capacities
shares(c) = (E = contents(Y, c); q = rates(Y, M, Y.a00 .+ Y.H * c); (q[1] ./ E, q[2] ./ E)); lo_, hi_ = shares(c); all(isapprox.(shares(2c)[1], lo_)) && all(isapprox.(shares(2c)[2], hi_)) || error("reach depends on the capacities")
"may store i have the shares s at the cuts? A thousandth of what it can reach is kept free at both ends: nearer the force r / distance is stronger than a step can follow, and the measure of that margin is nothing"
function fits(i, s)
    all(x -> 1e-6 < x < 1 - 1e-6, s) || return false
    for (b, B) in enumerate(W.B); l = h = s[b]; for t in B.steps; l += lo_[i, t]; h += hi_[i, t]; t == last(B.steps) || (l = max(l, 0.0); h = min(h, 1.0)); end; e = 1e-3 * (h - l); l + e < s[mod1(b + 1, nc)] < h - e || return false; end; return true
end
"Centres at capacities c and shares sig from where the blocks are; in two halves if a block does not arrive. Returns steps in years, of every block."
function go!(c, sig, c0, sig0; depth=4)
    kept = [(copy(B.x), copy(B.s), copy(B.p)) for B in W.B]; constants!(W, c, sig .* contents(Y, c)); n = centres!(W; nt, most=60); y = years(W, n .* (n .> 0) .+ 60 .* (n .< 0)); all(>=(0), n) && return y, n
    depth > 0 || error("no centre: blocks $(findall(<(0), n))"); for (B, q) in zip(W.B, kept); B.x .= q[1]; B.s .= q[2]; B.p .= q[3]; end; cm, sm = (c .+ c0) ./ 2, (sig .+ sig0) ./ 2; a = go!(cm, sm, c0, sig0; depth=depth - 1); b = go!(c, sig, cm, sm; depth=depth - 1); return y + a[1] + b[1], n
end
"forces on z and y"
function forces(z, y)
    c, sig = kap(z), step_.(y); q = phi(W, sig .* contents(Y, c)); f = r .* (q.kap .- Y.beta .* F.K); nc > 0 && (f .+= r .* (own' * vec(sum(sig .* q.s; dims=2)))); g, l = slope(z); return g .* f .+ l, sig .* (1 .- sig) .* (r .* contents(Y, c) .* q.s) .+ (1 .- 2sig)
end
mutable struct State; z; y; vz; vy; Dz; Dy; q; rho; step; rng; blocks; end
if isfile(file) && haskey(opt, "resume"); old = deserialize(file); S = old.state; H = old.hist; for (B, q) in zip(W.B, S.blocks); B.x .= q[1]; B.s .= q[2]; B.p .= q[3]; end; go!(kap(S.z), step_.(S.y), kap(S.z), step_.(S.y))
else
    n0 = cold!(W1, c); none = zeros(ns, 0); z1 = point(W1, none); E = contents(Y, c); sig = zeros(ns, 0)
    if nb > 1; best = cuts(W, z1) ./ E; centre!(W1.B[1]; g=1e2, nt); centre!(W1.B[1]; g=1e4, nt, most=200); sig = 0.9 .* best .+ 0.1 .* cuts(W, point(W1, none)) ./ E; all(i -> fits(i, sig[i, :]), 1:ns) || error("the first shares are not possible"); put!(W, z1); end
    rng = Xoshiro(seed); wr = rec.law.w; S = State(place(clamp.(c, 1e-3, 0.999hi)), log.(sig ./ (1 .- sig)), randn(rng, k), randn(rng, ns, nc), min.(copy(rec.widths[end][2]), 2w), ones(ns, nc), copy(rec.law.q), rec.law.rho, 0, rng, Any[]); go!(kap(S.z), step_.(S.y), c, sig)
    H = (; kap=Vector{Float32}[], z=Vector{Float64}[], f=Vector{Float64}[], sig=Matrix{Float32}[], fy=Matrix{Float32}[], y=Matrix{Float32}[], lev=Matrix{Float32}[], cost=Float64[], years=Float64[], n=Vector{Int}[], turned=Matrix{Bool}[], vv=Vector{Float64}[], seconds=Float64[], widths=Any[])
end
# The widths of a store's shares: it moves by U^-1 v, U'U = diag(1 / Dy^2) + for every block ((change of the share in it) / play)^2. So neighbours of a large reservoir, which bind each other closely, move together. Nothing couples two stores, as the refusal of single stores asks for.
# play: how much the change in a block can vary. It lies between lo and hi of the block, and over the ring the changes add up to 0: so the room left to the upper ends adds up to sum(hi), that to the lower ends to -sum(lo), and a flat law gives every block a spread of one part of these sums, or of the interval / root 12.
play = nc > 0 ? [(u = [sum(q[i, t] for t in B.steps) for B in W.B, q in (lo_, hi_)]; min((u[b, 2] - u[b, 1]) / sqrt(12), sum(u[:, 2]) / nc, -sum(u[:, 1]) / nc)) for i in 1:ns, b in 1:nc] : zeros(ns, 0)
slope_y = !isempty(H.widths) && haskey(H.widths[end], :slope_y) ? H.widths[end].slope_y : step_.(S.y) .* (1 .- step_.(S.y))      # d share / d y: at the start, later at the mean shares
function chain(i); Q = diagm(1 ./ S.Dy[i, :] .^ 2); for b in 1:nc; n = mod1(b + 1, nc); n == b && continue; e = zeros(nc); e[b] = -slope_y[i, b] / play[i, b]; e[n] = slope_y[i, n] / play[i, b]; Q .+= e .* e'; end; return cholesky(Symmetric(Q)).U; end
U = nc > 0 ? [chain(i) for i in 1:ns] : []
pull_y(f) = nc == 0 ? f : reduce(vcat, [permutedims(U[i]' \ f[i, :]) for i in 1:ns]; init=zeros(0, nc))
stride_(v) = S.Dz .* (v .- (1 - S.rho) * dot(S.q, v) .* S.q); pull(f) = (u = S.Dz .* f; u .- (1 - S.rho) * dot(S.q, u) .* S.q)      # as in longstep.jl: one direction of the capacities has a width of its own
"half a drift; which stores were turned round"
function drift!(h)
    S.z .+= h .* stride_(S.vz); turned = falses(ns)
    nc > 0 && for i in 1:ns; y = S.y[i, :] .+ h .* (U[i] \ S.vy[i, :]); if fits(i, step_.(y)); S.y[i, :] .= y; else; S.vy[i, :] .*= -1; turned[i] = true; end; end; return turned
end
"widths from the later half of the steps so far: the root of (spread of the coordinate / spread of the force), at most three spreads (a share that is flat between walls has next to no force); the stiffest direction of the capacities from their forces"
function widths!()
    u = length(H.z)÷2+1:length(H.z); Z, G = reduce(hcat, H.z[u]), reduce(hcat, H.f[u]); a, b = std(Z; dims=2), std(G; dims=2); S.Dz = vec(min.(sqrt.(a ./ b), 3 .* a)); q = BR.stiff_direction([(; Z, F=G, N=zeros(k, 1))], S.Dz); S.q, S.rho = q.q, q.rho
    if nc > 0; a, b = std(H.y[u]), std(H.fy[u]); S.Dy = Float64.(min.(sqrt.(a ./ max.(b, 1e-9)), 3 .* a)); m = Float64.(mean(H.sig[u])); global slope_y = m .* (1 .- m); global U = [chain(i) for i in 1:ns]; end; push!(H.widths, (; S.step, D=copy(S.Dz), Dy=copy(S.Dy), slope_y, S.q, S.rho, q.freq))
    @printf("   widths renewed at step %d: median %.0f MW, shares %.2f; stiff direction: frequency %.1f, width %.2f, %s\n", S.step, median(S.Dz), nc > 0 ? median(S.Dy) : NaN, q.freq, q.rho, join(["$t $(round(sum(abs2, q.q[car.==t]); digits=2))" for t in kinds], " "))
end
save() = (S.blocks = [(copy(B.x), copy(B.s), copy(B.p)) for B in W.B]; serialize(file * "-tmp", (; state=S, hist=H, car, what, kinds, sorts, nb, seed, eps_, gamma, learn, r, w, hi, cost, first=W.first, beta=Y.beta)); mv(file * "-tmp", file; force=true))
fz, fy = forces(S.z, S.y); @printf("%d blocks, seed %d: %d capacities, %d shares, r %.3g, eps %.2f, gamma %.2f, %d threads, start at step %d\n", nb, seed, k, length(S.y), r, eps_, gamma, nt, S.step); flush(stdout); t0 = time()
while S.step < steps
    global fz, fy; S.step += 1; h = eps_ / 2; o = exp(-gamma * eps_); c0, s0 = kap(S.z), step_.(S.y)
    S.vz .+= h .* pull(fz); S.vy .+= h .* pull_y(fy); a = drift!(h); S.vz .= o .* S.vz .+ sqrt(1 - o^2) .* randn(S.rng, k); S.vy .= o .* S.vy .+ sqrt(1 - o^2) .* randn(S.rng, ns, nc); b = drift!(h); c1, s1 = kap(S.z), step_.(S.y)
    sec = @elapsed q = go!(c1, s1, c0, s0); fz, fy = forces(S.z, S.y); S.vz .+= h .* pull(fz); S.vy .+= h .* pull_y(fy); x = point(W, s1 .* contents(Y, c1)).x; L = [sum(x[Y.lev[i, t]] for i in findall(==(m), what)) for t in 1:Y.T, m in sorts]
    push!(H.kap, c1); push!(H.z, copy(S.z)); push!(H.f, copy(fz)); push!(H.sig, s1); push!(H.fy, fy); push!(H.y, S.y); push!(H.lev, L .* d.dt ./ 1e6); push!(H.cost, BR.total_cost(F, x, c1)); push!(H.years, q[1]); push!(H.n, q[2]); push!(H.turned, [a b]); push!(H.vv, [[mean(abs2, S.vz[car.==t]) for t in kinds]; nc > 0 ? mean(abs2, S.vy) : NaN; nc > 0 ? maximum(mean(abs2, S.vy; dims=2)) : NaN]); push!(H.seconds, sec)
    S.step <= learn && S.step in (50, 100, 200, 400, 800) && widths!()
    if S.step % 20 == 0; u = max(1, S.step - 19):S.step; @printf("step %d: cost %.3f bn, %s GW; Newton steps in years %.2f, longest %d; stores turned round a step %.2f; v^2 %s; %.2f s a step\n", S.step, H.cost[end] / 1e9, join(["$t $(round(sum(c1[car.==t]) / 1e3; digits=1))" for t in kinds], ", "), mean(H.years[u]), maximum(maximum, H.n[u]), mean(sum, H.turned[u]), join([@sprintf("%.2f", mean(v[j] for v in H.vv[u])) for j in eachindex(H.vv[1])], " "), mean(H.seconds[u])); flush(stdout); end
    S.step % 200 == 0 && save()
end
save(); @printf("done: %.0f s\n", time() - t0)
