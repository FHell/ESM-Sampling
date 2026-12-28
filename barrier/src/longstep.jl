# Moving capacities at a fixed weather year (theory/27 §27.1, §27.5; experiment E74, X17): law of the capacities ~ exp(-U), U = r (beta K(kappa) - log Z(kappa)), beta the coldness of the dispatch,
# r = beta_k / beta, Z the integral of the dispatch's density at these capacities (form without burning, kinks included). Few long steps with momentum; the dispatch is brought along from CENTRE to centre.
#
# What a capacity moves: only the constants a0 of the limits, linearly: a0 = a00 + H kappa. The upper limit of a unit; charge, release and upper level of a store without inflow; all branches of a
# node's dump for a renewable (availability x capacity). So plans, blocks and symbolic parts stay. K: what a capacity costs apart from the dispatch coordinates, capital and, for a renewable,
# its variable cost and the dump's price on all it could give (`cost` in `free_system`).
# The coordinates of the chain are y = log kappa, for every capacity (theory/27: next to capacity 0 the force on kappa grows like r T / kappa, in y it stays bounded): density of y ~ kappa exp(-U), force on y
#       r kappa (s - beta K') + 1.
# With w (theory session after H57): z = w log(exp(kappa / w) - 1) instead, log kappa near zero and kappa above w = 1 / (r beta capital cost); g = dkappa/dz = 1 - exp(-kappa / w), force on z: g r (s - beta K') + (1 - g) / w.
# With q, rho: z moves by L v = D (v - (1 - rho) q (q.v)) in place of D v, D the widths, and v gets L'f: the sum of the capacities of one kind, along which the prices are steep (their exchange costs next to nothing),
# has a width of its own, rho |D a| (q = D a / |D a|, a = 1 for this kind). Any fixed L leaves the law as it is.
# Here -dU/dkappa = r (s - beta K'), s = d log Z / d kappa = mean over rho of sum h_a lam_a, lam_a = k rho_a (1 - rho_a u_a(xh)), xh the mean of the round's Gaussian (theory/23, Prop. 20).
# The walls that stand for the kinks do not depend on a capacity (no inflow), so they are more limits of the Gaussian, with h = 0.
#
# The price without a solve of its own. A round by conjugate gradients solves (1 + 1/kap) M f = 2 (h + v / kap) with v = A'(W^1/2 s), s = W^1/2 u(x) + kap^1/2 n (cg.jl). Its forces per limit e give
#       e / 2 = lam(xh) + kap^-1/2 W^1/2 (1 - Pi) n,     Pi the projection onto the range of W^1/2 A,
# whatever the state x: x drops out. So given rho the mean over n is the price exactly, A'(e / 2) = beta c holds in every round as for lam (up to the residual), and the extra variance of a price sum is
# min_y sum W_a (h_a + a_a y)^2 / kap: 1/kap = (1 - alpha) / (1 + alpha) of the bound of Prop. 20 (3) for the variance of the price sum itself. An error of the solve enters it directly.

struct FreeDispatch
    R::Dispatch; caps::Vector{NamedTuple}                 # R: built at some capacities, only its constants know them; caps: carrier, node, lo, hi, cost (EUR/MW/a), k (reference LP)
    parts::Vector{Vector{Tuple{Matrix{Int},Vector{Float64}}}}      # per capacity: limits (branch, step), and by how much per MW in every step; the branches of a dump stand together
    a00::Vector{Float64}; K::Vector{Float64}; const_::Float64      # constants of the limits at capacity 0; EUR/MW/a; the cost that nothing moves
end
"the problem's fields at capacities c (order of `free_caps`)"
function at_capacities(d, c)
    f = d.free; kg, Acap, ks, net = copy(d.kg), copy(d.Acap), copy(d.ks), copy(f.load); ng = length(f.gens)
    for (j, g) in enumerate(f.gens); g.unit > 0 ? (all(==(1), g.avail) || error("a unit with availability"); kg[g.unit] = Acap[g.unit] = c[j]) : (net[g.node, :] .-= c[j] .* g.avail); end
    for (j, s) in enumerate(f.stores); d.qt[s.store] == 0 && d.etain[s.store] > 0 || error("free capacity of a store with inflow"); ks[s.store] = c[ng+j]; end
    return merge(d, (; kg, Acap, ks, dnet=reshape(permutedims(net), 1, d.T, d.N)))
end
"""
The same with what else hangs on capacities and `at_capacities` leaves out, as extract_c.jl has it: the running cost of the renewables, the long stores that are watched, the pairs of a store and the gas unit of its node.
For problem files at these capacities.
"""
function fixed_problem(d, c)
    p = at_capacities(d, c); f = d.free; cren = get(f, :cren0, 0.0); for (j, g) in enumerate(f.gens); g.unit == 0 && (cren += d.dt * g.mc * c[j] * sum(g.avail)); end
    gas = Dict(n => i for (i, n) in enumerate(d.unode) if d.ucar[i] == "gas"); obsq = [q for q in eachindex(d.scar) if d.scar[q] in ("hydro", "PHS", "H2") && p.ks[q] > 0]
    pairs = [(q, gas[d.snode[q]], d.snode[q]) for q in obsq if d.h[q] >= d.long_hours && haskey(gas, d.snode[q]) && p.ks[q] * d.h[q] / d.dt >= 1 && p.Acap[gas[d.snode[q]]] >= 1]; return merge(p, (; cren=fill(cren, d.C), obsq, pairs))
end
free_caps(d) = NamedTuple[(; g.carrier, g.node, g.lo, g.hi, g.cost, g.k) for g in vcat(NamedTuple.(d.free.gens), NamedTuple.(d.free.stores))]
"d: fields of extract_c.jl and `free` (extract_capacity.jl); c: any capacities above 1e-3 MW, where the system is built"
function free_dispatch(d, c; burn=false)
    minimum(c) > 1e-3 || error("free_dispatch: a capacity of $(minimum(c)) MW"); f = d.free; T = d.T; caps = free_caps(d); ng = length(f.gens); R = real_system(at_capacities(d, c); burn); sys = R.sys; ms = length(sys.kind) ÷ T; k1 = sys.kind[1:ms]
    dump = Vector{Int}[]; for a in 1:ms; k1[a] == :dump ? push!(dump, [a]) : k1[a] == :dump_branch && push!(dump[end], a); end; all_t(A) = [a + (t - 1) * ms for a in A, t in 1:T]; At = sparse(sys.P.A')
    parts = Vector{Tuple{Matrix{Int},Vector{Float64}}}[]; K = Float64[]
    for (j, q) in enumerate(caps)
        if j > ng; s = f.stores[j-ng].store; L = sys.lines[findfirst(==(s), R.stores)].lim; up = burn ? 4 : 5; push!(parts, [(L[up:up, :], ones(T)), (L[6:6, :], ones(T)), (L[2:2, :], fill(d.h[s] / d.dt, T))]); push!(K, q.cost)
        elseif f.gens[j].unit > 0; i = R.idx.unit[findfirst(==(f.gens[j].unit), R.units), 1]; a = only(a for a in 1:ms if endswith(String(k1[a]), "_hi") && At.rowval[nzrange(At, a)] == [i]); push!(parts, [(all_t([a]), ones(T))]); push!(K, q.cost)
        else; g = f.gens[j]; push!(parts, [(all_t(dump[q.node]), Float64.(g.avail))]); push!(K, q.cost + d.dt * (g.mc + d.c_dump) * sum(g.avail)); end
    end
    F0 = FreeDispatch(R, caps, parts, zeros(0), K, 0.0); a00 = copy(sys.P.a0); constants!(a00, F0, -c); x = zeros(ncoord(sys.P))      # the cost is a sum: any point tells its constant
    w = extras(R, x)[4] - d.cren[1] + sum(q.cost * c[j] + (j <= ng && f.gens[j].unit == 0 ? d.dt * f.gens[j].mc * sum(f.gens[j].avail) * c[j] : 0.0) for (j, q) in enumerate(caps))
    return FreeDispatch(R, caps, parts, a00, K, w - dispatch_cost(R, x) - dot(K, c))
end
"a <- a + H c"
constants!(a, F::FreeDispatch, c) = (@inbounds for j in eachindex(c), (A, h) in F.parts[j], t in eachindex(h), b in axes(A, 1); a[A[b, t]] += h[t] * c[j]; end; a)
"the part of the cost that the coordinates move, kinks included, EUR/a"
dispatch_cost(R::Dispatch, x) = dot(R.sys.P.c, x) + sum(s.kink * abs(x[s.lev[mod1(t + 1, length(s.lev))]] - x[s.lev[t]] - s.inflow) for s in R.sys.lines for t in eachindex(s.lev); init=0.0)
"operation and capital, EUR/a"
total_cost(F::FreeDispatch, x, c) = dispatch_cost(F.R, x) + dot(F.K, c) + F.const_
"""
Sums s = H'lam of the prices lam (order of the polytope) over the limits of every capacity c, each price clipped to at most max(big, small / (c h)) either way (theory/27: big = the price of shed + 20 x 160 EUR/MWh,
small = 10 sqrt(k): what a limit gives to the force on log c is of order sqrt(k) whatever its price, so a small capacity may have high prices). Symmetric, so that noise is not cut on one side only. The branches of one
dump count as one price: which of them holds is as noisy as sqrt(k) / u where they nearly meet, their sum is not. Returns s, the part cut off (with its sign), and how many prices were clipped, per capacity.
"""
function price_sums(F::FreeDispatch, lam, c; big=Inf, small=0.0)
    n = length(F.caps); s, cut, hit = zeros(n), zeros(n), zeros(Int, n)
    @inbounds for j in 1:n, (A, h) in F.parts[j], t in eachindex(h); v = 0.0; for b in axes(A, 1); v += lam[A[b, t]]; end; top = max(big, small / (c[j] * h[t])); w = clamp(v, -top, top); s[j] += h[t] * w; cut[j] += h[t] * (v - w); hit[j] += v != w; end
    return s, cut, hit
end

"The chain of the capacities. The state is kappa, v, sigma, force (these three for log kappa) and the last centre (x, u, prices), positions of the plan; a step draws its dispatch anew from the centre, or from the last state moved along with it."
mutable struct LongSteps
    F::FreeDispatch; G::Gauss; V::Centring
    r::Float64; eps::Float64; gamma::Float64; relax::Int; calm::Int; learn::Int; seed::UInt64; stop::Float64; along::Bool      # calm: exact rounds thrown away before the `relax` whose prices count (relax = 0: the prices of the centre, no rounds); learn: widths renewed every ten steps up to this one; stop: products distance x price of a centre within this share of 1; along: `move_along!` before the rounds, not `to_centre!`
    lo::Vector{Float64}; hi::Vector{Float64}; big::Float64; small::Float64      # lo: at least 0.1 MW; big, small: `price_sums`
    kap::Vector{Float64}; v::Vector{Float64}; sig::Vector{Float64}; force::Vector{Float64}
    x::Vector{Float64}; u::Vector{Float64}; p::Vector{Float64}
    step::Int; Ks::Vector{Vector{Float64}}; Fs::Vector{Vector{Float64}}; info::NamedTuple      # capacities and forces of all steps
    w::Vector{Float64}; q::Vector{Float64}; rho::Float64      # empty: log kappa; one width per capacity
end
"A Gaussian round and the solver of the centres on one set of factors. x0: a point strictly inside at capacities c (order of the polytope). region: as in `Cheap`, or blocks."
function LongSteps(F::FreeDispatch, c, x0; k=32, alpha=0.85, tol=0.1, region=4, acc=1e-3, r=1e-3, eps=0.1, gamma=1.0, relax=3, calm=0, learn=166, seed=1, stop=0.3, along=false, w=Float64[], ntask=Threads.nthreads())
    sys = F.R.sys; P = weigh(sys, "zero"); P = Polytope(P.A, constants!(copy(F.a00), F, c), P.c, P.b, P.beta); lp = LocalPlan(sys, P); pl = lp.pl; C = Chain(lp, x0; k, seed, ntask, shifts=level_shifts(sys)); PM = PairMoves(pl, sys.lines)
    G = Gauss(C; alpha, lines=reduce(vcat, PM.groups), sys, cg=(; tol, region)); n, m = length(C.x), length(C.u); V = Centring(C, G.cg.P, G.cg.B, ntask, 0.0, acc, 5, 2000, ones(Bool, m), zeros(n), zeros(n), zeros(n), zeros(m), zeros(m), Int[], 0, 0, 0, (NaN, NaN), zeros(2), nothing)
    d = F.R.d; nk = length(F.caps); lo, hi, cost = (Float64[q[f] for q in F.caps] for f in (:lo, :hi, :cost)); beta = P.beta; lo = max.(lo, 0.1); all(lo .< hi) || error("a free capacity without room"); c = inside(c, lo, hi); sig = 0.3 .* min.(1, 1 ./ (r * beta .* cost .* c)); v = randn(keyed(seed, 0, 1 << 25, 1), nk)
    L = LongSteps(F, G, V, r, eps, gamma, relax, calm, learn, seed, stop, along, lo, hi, beta * d.dt * (d.c_shed + 20 * 160), 10 * sqrt(k), c, v, sig, zeros(nk), copy(C.x), copy(C.u), 1 ./ C.u, 0, Vector{Float64}[], Vector{Float64}[], (;), w, Float64[], 1.0)
    return L
end
"the coordinate of the chain at capacities c, and back; per MW"
place(w, c) = isempty(w) ? log.(c) : c .+ w .* log.(-expm1.(-c ./ w))
capacity(w, z) = isempty(w) ? exp.(z) : [z[i] > 0 ? z[i] + w[i] * log1p(exp(-z[i] / w[i])) : w[i] * log1p(exp(z[i] / w[i])) for i in eachindex(z)]
"force on the coordinate from the force f on the capacities"
on_place(w, c, f) = isempty(w) ? c .* f .+ 1 : (g = -expm1.(-c ./ w); g .* f .+ (1 .- g) ./ w)
"L v and L'f"
stride_(L::LongSteps, v) = isempty(L.q) ? L.sig .* v : L.sig .* (v .- (1 - L.rho) * dot(L.q, v) .* L.q)
pull(L::LongSteps, f) = (u = L.sig .* f; isempty(L.q) ? u : u .- (1 - L.rho) * dot(L.q, u) .* L.q)
"widths D for the whole run, and the width `own` (MW) for the sum of the capacities of kind `kind` (own = 0: none)"
function set_widths!(L::LongSteps, D, kind="gas", own=0.0)
    L.sig .= D; a = [Float64(q.carrier == kind) for q in L.F.caps]; u = D .* a; L.q = own > 0 ? u ./ norm(u) : Float64[]; L.rho = own > 0 ? own / norm(u) : 1.0; return L
end
"The same with a direction of its own given as such: q a unit vector in the scaled coordinates (z / D), rho its width there."
function set_widths!(L::LongSteps, D, q::AbstractVector, rho::Real)
    length(q) == length(D) == length(L.sig) && abs(norm(q) - 1) < 1e-8 && 0 < rho <= 1 || error("set_widths!: a unit vector and 0 < rho <= 1"); L.sig .= D; L.q = collect(Float64, q); L.rho = rho; return L
end
"""
The direction along which the prices are steepest, learned from runs, without the name of any unit type (theory/30 §30.11). runs: (; Z, F, N) with the coordinates z, the forces on them and the variance of
the forces' own noise (capacities x steps), each run taken about its own mean. The energy of the forces H = cov(F) - diag(mean N) in units of the widths, D H D, has q as first eigenvector and freq^2 as
first eigenvalue; spread: that of z / D along q; rho = sqrt(spread / freq), the width that balances the two, at most 1.
"""
function stiff_direction(runs, D)
    n = sum(size(r.F, 2) for r in runs); o(X) = X .- mean(X; dims=2); H = sum(o(r.F) * o(r.F)' for r in runs) ./ n; H -= Diagonal(sum(vec(sum(r.N; dims=2)) for r in runs) ./ n)
    e = eigen(Symmetric(D .* H .* D'); sortby=v -> -v); e.values[1] > 0 || error("stiff_direction: only noise"); q = e.vectors[:, 1]; q .*= sign(sum(q)); freq = sqrt(e.values[1])
    spread = sqrt(sum(sum(abs2, q' * (o(r.Z) ./ D)) for r in runs) / n); return (; q, rho=min(sqrt(spread / freq), 1.0), freq, spread, values=e.values, H)
end
"a start: at least 1 MW, within the bounds"
inside(c, lo, hi) = clamp.(max.(c, 1.0), max.(lo, 0.1), hi)

"""
The capacities become c and the centre that of the new polytope: primal-dual steps from the last centre with its distances and prices, the new constants violated on the way (`weighted_centre`; weights 1, kinks left out).
If they do not arrive, half the way first. Returns the steps, the solves' iterations, and how often the way was halved.
"""
function jump!(L::LongSteps, c; depth=4)
    V, pl = L.V, L.G.C.pl; empty!(V.its); a = constants!(copy(L.F.a00), L.F, c); pl.P.a0 .= a; pl.a0 .= @view a[pl.lperm]
    y = weighted_centre(V, ones(length(L.u)), L.x, L.u, L.p; tol=L.stop, dual=min(0.01, L.stop), most=80); its = sum(V.its)
    if y.ok; L.x, L.u, L.p, L.kap = y.x, y.u, y.p, copy(c); return (; y.steps, its, halved=0); end
    depth > 0 || error("jump!: no centre after $(y.steps) steps, capacities moved by at most $(maximum(abs, c .- L.kap)) MW"); q1 = jump!(L, (L.kap .+ c) ./ 2; depth=depth - 1); q2 = jump!(L, c; depth=depth - 1)
    return (; steps=y.steps + q1.steps + q2.steps, its=its + q1.its + q2.its, halved=1 + q1.halved + q2.halved)
end
"the dispatch at the centre, with fresh variables; the start of the solves is the centre too: fixed for the rounds that follow, whatever they do"
function to_centre!(L::LongSteps)
    G = L.G; C = G.C; C.x .= L.x; C.u .= L.u; G.cg.ref .= L.x; normals!(G.z, C, C.round, (1 << 28) + 7); return L
end
"""
The dispatch moved along with the centre instead: new centre + theta (state - old centre (x, u)), theta 0.95 of the largest that stays inside, at most 1. The distances are linear, so those of the new state
are the same combination. A state that has arrived stays nearly one; from the centre the prices need 10 (gas, stores) to 30 rounds (renewables) to arrive. Returns theta.
"""
function move_along!(L::LongSteps, x, u)
    C = L.G.C; dx, du = C.x .- x, C.u .- u; th = 1.0; for a in eachindex(du); du[a] < 0 && (th = min(th, -0.95 * L.u[a] / du[a])); end
    to_centre!(L); C.x .+= th .* dx; C.u .+= th .* du; return th
end
"one exact round: its price sums (`price_sums`), from the forces of its solve"
function price_round!(L::LongSteps)
    G = L.G; S = G.cg; step!(G); lam = zeros(length(G.C.u)); lp = G.C.pl.lperm; @inbounds for a in eachindex(lam); lam[lp[a]] = S.e[a] / 2; end
    return price_sums(L.F, lam, L.kap; L.big, L.small)
end
"Centre at capacities c, exact rounds from there, the force on their coordinates from the mean of the price sums (`on_place`). Fills L.info."
function force!(L::LongSteps, c)
    G = L.G; x, u = L.x, L.u; t1 = @elapsed q = jump!(L, c); theta = 0.0; n = length(c); s2, s, cut, hit = zeros(n), zeros(n), zeros(n), zeros(Int, n); its = Int[]; ok = Bool[]; fix = 0.0; beta = G.C.pl.P.beta
    t2 = @elapsed begin
        L.along && L.step > 0 ? (theta = move_along!(L, x, u)) : to_centre!(L)
        for i in 1:L.calm+L.relax
            a, b, h = price_round!(L); push!(its, G.cg.its); push!(ok, G.last.ok); fix = max(fix, abs(G.last.fix)); i > L.calm || continue; s .+= a ./ L.relax; s2 .+= a .^ 2 ./ L.relax; cut .+= b ./ L.relax; hit .+= h
        end
    end
    L.relax == 0 && (lam = zeros(length(L.p)); lam[G.C.pl.lperm] .= L.p; (s, cut, hit) = price_sums(L.F, lam, c; L.big, L.small))
    L.force = on_place(L.w, c, L.r .* (s .- beta .* L.F.K)); noise = L.relax > 1 ? sqrt.(max.(s2 .- s .^ 2, 0.0) .* (L.relax / (L.relax - 1))) : fill(NaN, n)      # of one round
    L.info = (; theta, q.steps, drag=q.its, q.halved, its, ok, fix, s, noise, cut, hit, cost=total_cost(L.F, coordinates(G.C), c), seconds=(t1, t2)); return L.force
end
"coordinates and velocities turned round at the bounds"
function reflect!(c, v, lo, hi)
    @inbounds for i in eachindex(c); while !(lo[i] <= c[i] <= hi[i]); c[i] = 2(c[i] < lo[i] ? lo[i] : hi[i]) - c[i]; v[i] = -v[i]; end; end; return c
end
"""
The coordinates y moved by L v for the time T, with v turned round at the bounds, one after the other in the order in which the path meets them: row l of L (l = e_i - (1 - rho) q_i q, without its factor D_i),
v <- v - 2 l (l.v) / |l|^2, which keeps |v| and turns the velocity of coordinate i. With a width for a sum this changes the way of the others too, so turning round one coordinate afterwards would not be exact.
"""
function drift!(L::LongSteps, y, T)
    lo, hi = place(L.w, L.lo), place(L.w, L.hi)
    for hit in 1:10^5
        dy = stride_(L, L.v); t = T; at = 0
        for i in eachindex(y); dy[i] == 0 && continue; ti = max(0.0, ((dy[i] > 0 ? hi[i] : lo[i]) - y[i]) / dy[i]); ti < t && ((t, at) = (ti, i)); end
        y .+= t .* dy; T -= t; at == 0 && return y; y[at] = dy[at] > 0 ? hi[at] : lo[at]
        l = isempty(L.q) ? zeros(length(y)) : -(1 - L.rho) * L.q[at] .* L.q; l[at] += 1; L.v .-= 2dot(l, L.v) / dot(l, l) .* l
    end
    error("drift!: too many reflections")
end
"One capacity step in y = log kappa (or z, with w): half kick, half way, friction and noise, half way, reflection, centre and prices at the new capacities, half kick. noise = false: neither friction nor noise (tests)."
function capacity_step!(L::LongSteps; noise=true)
    h = L.eps / 2; L.step += 1; L.v .+= h .* pull(L, L.force); y = place(L.w, L.kap); one_ = isempty(L.q); one_ ? (y .+= h .* L.sig .* L.v) : drift!(L, y, h)
    noise && (o = exp(-L.gamma * L.eps); L.v .= o .* L.v .+ sqrt(1 - o^2) .* randn(keyed(L.seed, L.step, 1 << 25, 1), length(y)))
    one_ ? (y .+= h .* L.sig .* L.v; reflect!(y, L.v, place(L.w, L.lo), place(L.w, L.hi))) : drift!(L, y, h); force!(L, clamp.(capacity(L.w, y), L.lo, L.hi)); L.v .+= h .* pull(L, L.force)
    push!(L.Ks, copy(L.kap)); push!(L.Fs, copy(L.force)); L.step <= L.learn && L.step % 10 == 0 && widths!(L); return L
end
"sigma = min[(spread of log kappa / spread of the force)^1/2, 2 / |mean force|, log(hi / lo) / 3] over the later half of the steps so far"
function widths!(L::LongSteps)
    w = length(L.Ks)÷2+1:length(L.Ks)
    for i in eachindex(L.sig); k, f = [log(L.Ks[t][i]) for t in w], [L.Fs[t][i] for t in w]; L.sig[i] = min(sqrt(std(k) / std(f)), 2 / max(abs(mean(f)), 1e-300), log(L.hi[i] / L.lo[i]) / 3); end
end

"What a run needs to go on bit by bit (`restore!` into one made with the same options and blocks)"
state(L::LongSteps) = (; cx=copy(L.G.C.x), cu=copy(L.G.C.u), L.kap, L.v, L.sig, L.force, L.x, L.u, L.p, L.step, round=L.G.C.round, Ks=reduce(hcat, L.Ks; init=zeros(length(L.kap), 0)), Fs=reduce(hcat, L.Fs; init=zeros(length(L.kap), 0)))
function restore!(L::LongSteps, s)
    L.kap, L.v, L.sig, L.force, L.x, L.u, L.p = copy.((s.kap, s.v, s.sig, s.force, s.x, s.u, s.p)); L.step = s.step; L.G.C.round = s.round; L.G.C.x .= s.cx; L.G.C.u .= s.cu; L.Ks, L.Fs = collect.(eachcol(s.Ks)), collect.(eachcol(s.Fs)); return L
end

"""
How wrong the prices of the last step are (theory/27 §27.8): after `capacity_step!` `rounds` more exact rounds at the same capacities, from where its rounds ended. An error that is the same in every step acts
like another capital cost: no velocity, identity or second start shows it. Returns b, per capacity (price sum of the step - mean over the later half of these rounds) / (beta x capital cost), and the standard error
of that mean in the same unit, from batches of 5 rounds. Everything the chain depends on is put back, and the round numbers lie beyond those of any step (2^40 step): the run is the same, bit by bit, with and without.
"""
function side_check!(L::LongSteps; rounds=60)
    G, C = L.G, L.G.C; w = rounds ÷ 2; rounds >= 20 && rounds % 10 == 0 || error("side_check!: 20, 30, ... rounds"); ref = C.pl.P.beta .* [q.cost for q in L.F.caps]; own = L.info.s
    vecs = (C.x, C.u, C.r, G.t, G.tn, G.z, G.un, G.w, G.cg.ref, G.cg.f, G.W.h, G.W.t, G.W.tn, G.W.s); kept = copy.(vecs); C0 = (C.round, C.pass, C.kept, C.lost, C.drift); G0 = (G.done, G.accepted, G.outside, G.lostrounds, G.last, G.cg.its, G.cg.fails)
    C.round = (1 << 40) + L.step * (1 << 20); S = zeros(length(ref), rounds); for i in 1:rounds; S[:, i] .= price_round!(L)[1]; end; ok = G.accepted - G0[2]
    foreach((v, z) -> v .= z, vecs, kept); C.round, C.pass, C.kept, C.lost, C.drift = C0; G.done, G.accepted, G.outside, G.lostrounds, G.last, G.cg.its, G.cg.fails = G0
    late = @view S[:, w+1:end]; batch = reduce(hcat, [mean(late[:, i:i+4]; dims=2) for i in 1:5:w]); return (; b=(own .- vec(mean(late; dims=2))) ./ ref, se=vec(std(batch; dims=2)) ./ sqrt(size(batch, 2)) ./ ref, ok)
end
