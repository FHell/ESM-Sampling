# The round with a Gaussian second step (theory/22, Theorem 16; experiment E61), for pi(x) ~ exp(-beta c.x) on u(x) > 0 (b = 0): given one variable per
# limit all coordinates of the year are jointly Gaussian, so one factorisation and one solve replace the line draws of a pass.
#
# Per limit t_a ~ g(t) = t^-1 exp(-k(1-t)^2/2) (1 - exp(-2kt)) / c, rho = t/u. Given rho, x has the density G(x) w(x), G the Gaussian of
# H(x) = beta c.x + k/2 sum (1 - rho u(x))^2, matrix M = k sum rho^2 a a', and w = prod (1 - exp(-2k rho u)) inside, 0 outside. Proposal
# y = xh - alpha (x - xh) + sqrt(1 - alpha^2) L^-T xi, xh the centre of G; accepted with min(1, w(y)/w(x)). alpha also reflects the t_a, in their normal score.
# In differences: L'(y - x) = (1 + alpha) L^-1 g(x) + sqrt(1 - alpha^2) xi, g = -grad H = A'(k rho (1 - t)) - beta c.
#
# Lost pivots (factor!): then L L' is not M, and x + (L L')^-1 g(x) not the centre. The same proposal is still a fixed law given x and rho, so the full
# Metropolis-Hastings ratio (one more half solve, for the way back) keeps the round exact; without lost pivots it reduces to w(y)/w(x).
#
# The form without burning (real.jl) has a factor exp(a|d|), a > 0, per store and step, d = change of the level - inflow. exp(a|d|) = 1 + int_0^|d| a e^(as) ds:
# given x, v = U exp(a|d|); v < 1: nothing, else the wall sign(d) d >= s, s = log(v)/a, for this round (theory/22, Prop. 18). A wall is one more limit, its t
# always fresh; it touches the two levels of the release limits, so M keeps its pattern. Then the kink is not in the test. walls=false: it is, all at once.
#
# thin > 0: a level limit that others already imply gets no variable (thin.jl; theory/26): rho = 0, no term in M, g and w, its t kept for the reflection; it is still
# checked to be positive. The level limits then have a k of their own, kw. k per limit stands in C.q.
# Without those limits whole levels are soft beside limits with u ~ 1e-6, and round-off in the factor shows more: the full ratio is then taken in every round.

"t as a function of its normal score z and back: linear in log t between the points of two tables."
struct Scores
    k::Float64; z0::Float64; hz::Float64; y::Vector{Float64}      # log t at z0, z0 + hz, ...
    y0::Float64; hy::Float64; z::Vector{Float64}                  # z at log t = y0, y0 + hy, ...
    J::Float64                                                    # variance of the score 1 + t d/dt log g
end
function Scores(k; n=2^17, zmax=8.5)
    y0, y1 = log(1e-20), log(1 + 10 / sqrt(k)); hy = (y1 - y0) / (n - 1); y = y0 .+ hy .* (0:n-1); t = exp.(y)
    d = @. exp(-k * (1 - t)^2 / 2) * -expm1(-2k * t)              # density of log t
    m = (d[1:end-1] .+ d[2:end]) .* hy ./ 2; lo = vcat(d[1], d[1] .+ cumsum(m)); up = vcat(reverse(cumsum(reverse(m))), 0.0); c = lo[end]
    z = [lo[i] < up[i] ? -sqrt(2) * erfcinv(2lo[i] / c) : sqrt(2) * erfcinv(2max(up[i], 1e-300) / c) for i in 1:n]
    hz = 2zmax / (n - 1); inv_ = zeros(n); i = 1
    for q in 1:n
        s = -zmax + (q - 1) * hz
        while i < n - 1 && z[i+1] < s; i += 1; end
        inv_[q] = y[i] + clamp((s - z[i]) / (z[i+1] - z[i]), 0, 1) * hy
    end
    s = @. k * t * (1 - t) + 2k * t * exp(-2k * t) / -expm1(-2k * t)      # t d/dt log(t g) = 1 + t d/dt log g
    return Scores(k, -zmax, hz, inv_, y0, hy, z, sum(s .^ 2 .* d) / sum(d))
end
@inline function between(v, x)                                    # v at place x (from 0), linear, held at the ends
    i = clamp(floor(Int, x), 0, length(v) - 2); f = clamp(x - i, 0.0, 1.0)
    return @inbounds v[i+1] + f * (v[i+2] - v[i+1])
end
from_score(S::Scores, z) = exp(between(S.y, (z - S.z0) / S.hz))
to_score(S::Scores, t) = between(S.z, (log(t) - S.y0) / S.hy)

"One possible wall per kink: sign (x[j] - x[i] - inflow) >= s. h = sign k rho, 0 without a wall this round."
struct Walls
    i::Vector{Int}; j::Vector{Int}; ii::Vector{Int}; jj::Vector{Int}; ij::Vector{Int}      # coordinates; their places in the pattern of L
    a::Vector{Float64}; inflow::Vector{Float64}; h::Vector{Float64}; t::Vector{Float64}; tn::Vector{Float64}; s::Vector{Float64}      # s: of this round
end
function Walls(pl::Plan, lines)
    S = pl.S; W = Walls(Int[], Int[], Int[], Int[], Int[], Float64[], Float64[], Float64[], Float64[], Float64[], Float64[]); tree = !isempty(S.Lp)      # no tree: solved without the factor of the year (cg.jl)
    at(j, i) = tree ? place(j, i) : 0; place(j, i) = (p = S.Lp[j] - 1 + searchsortedfirst(view(S.Li, S.Lp[j]:S.Lp[j+1]-1), i); p < S.Lp[j+1] && S.Li[p] == i || error("a pair of levels outside the pattern"); p)
    for s in lines, t in eachindex(s.lev)
        a = -pl.P.beta * s.kink; a > 0 || error("a kink that favours small |d| (a = $a, node $(s.node)): walls need a > 0")
        i, j = s.lev[t], s.lev[mod1(t + 1, length(s.lev))]
        for (v, x) in ((W.i, i), (W.j, j), (W.ii, at(i, i)), (W.jj, at(j, j)), (W.ij, at(minmax(i, j)...)), (W.a, a), (W.inflow, s.inflow), (W.h, 0.0), (W.t, 1.0), (W.tn, 1.0), (W.s, 0.0)); push!(v, x); end
    end
    return W
end

mutable struct Gauss
    C::Chain; S::Scores; alpha::Float64
    lines::Vector{StoreLines}; W::Walls                           # stores with a kink (real.jl, burn = false), in positions; W: empty if the kink is tested
    t::Vector{Float64}; z::Vector{Float64}                        # per limit; z kept between the rounds only for alpha > 0
    xi::Vector{Float64}; v::Vector{Float64}; w::Vector{Float64}; g::Vector{Float64}; un::Vector{Float64}; tn::Vector{Float64}
    done::Int; accepted::Int; outside::Int; lostrounds::Int       # rounds, accepted, refused for a distance below 0, rounds with lost pivots
    last::NamedTuple                                              # the last test, by its parts
    always::Bool                                                  # the full ratio also without lost pivots (checks)
    time::Vector{Float64}                                         # seconds: shifts and t, factor, solves, products and test
    slot::Vector{Int}; lam::Vector{Float64}                       # prices: the group of every limit (0: none), sum over the group (prices!)
    thin::Union{Nothing,Thin}; Sw::Scores                         # the rule for level limits, their table
    cg::Union{Nothing,CG}                                         # conjugate gradients instead of exact solves (cg.jl)
end
"the table of limit a; has it a variable this round?"
scores(G::Gauss, a) = G.thin === nothing || !(@inbounds G.thin.wall[a]) ? G.S : G.Sw
drawn(G::Gauss, a) = G.thin === nothing || @inbounds G.thin.on[a]

"C: a chain on the full tree (its k, b = 0). lines: the stores of `PairMoves` groups, for the kink; walls: drawn as walls, else in the test.
thin = z > 0: level limits implied by z standard deviations get no variable, the others k = kw (set in C); needs the lines of all stores.
cg = (; tol, region, ...): the solve of cg.jl, C on a `LocalPlan`; needs sys."
function Gauss(C::Chain; alpha=0.0, lines=StoreLines[], walls=true, always=false, thin=0, kw=50, cg=nothing, sys=nothing)
    (C.loc === nothing) == (cg === nothing) && all(==(0.0), C.pl.b) && all(==(C.k[1]), C.k) && 0 <= alpha < 1 || error("Gauss: full tree, b = 0, one k, 0 <= alpha < 1")
    n, m = length(C.x), length(C.u); S = Scores(C.k[1]); H = nothing; Sw = S
    if thin != 0; isempty(lines) && error("Gauss: thin needs the lines of the stores"); H = Thin(C.pl, lines; z=thin, k=S.k, kw); Sw = Scores(kw); C.k[H.wall] .= kw; C.q[H.wall] .= kw; C.p = kw == S.k ? C.p : 0.0; end
    lines = filter(s -> s.kink != 0, lines)
    G = Gauss(C, S, alpha, lines, Walls(C.pl, walls ? lines : StoreLines[]), zeros(m), zeros(m), zeros(n), zeros(n), zeros(n), zeros(n), zeros(m), zeros(m), 0, 0, 0, 0, (;), always || H !== nothing, zeros(4), Int[], Float64[], H, Sw, nothing)
    cg === nothing || (G.cg = CG(C, G.W, sys; cg...))
    normals!(G.z, C, 0, 1 << 28); return G                        # the first scores: a draw, as at equilibrium
end

"Independent normal numbers, keyed by the round; not by the threads."
function normals!(z, C::Chain, round, tag)
    q = 4096; nc = cld(length(z), q)
    run_chunks(min(C.ntask, cld(nc, 4)), nc) do i, _
        rng = keyed(C.seed, round, tag, i); randn!(rng, @view z[(i-1)*q+1:min(i * q, length(z))])
    end
end

"v <- L^-1 v, by rows: the subtrees of the factorisation side by side, then the rest."
function forward!(v, C::Chain)
    S = C.pl.S; Lx = C.Lx
    row(k) = @inbounds begin s = v[k]; for q in S.Rp[k]:S.Rp[k+1]-1; s -= Lx[S.Rpos[q]] * v[S.Rj[q]]; end; v[k] = s / Lx[S.Lp[k]]; end
    over_trees(j -> foreach(row, S.first[j]:j), C); foreach(row, C.rest)
    return v
end
"v <- L^-T v, by columns: the rest first."
function backward!(v, C::Chain)
    S = C.pl.S; Lx = C.Lx
    col(i) = @inbounds begin s = v[i]; for p in S.Lp[i]+1:S.Lp[i+1]-1; s -= Lx[p] * v[S.Li[p]]; end; v[i] = s / Lx[S.Lp[i]]; end
    foreach(col, Iterators.reverse(C.rest)); over_trees(j -> foreach(col, j:-1:S.first[j]), C)
    return v
end
function over_trees(f, C::Chain)
    isempty(C.subtrees) && return
    next = Threads.Atomic{Int}(1)
    @sync for _ in 1:C.ntask; Threads.@spawn while (i = Threads.atomic_add!(next, 1)) <= length(C.subtrees); f(C.subtrees[i]); end; end
end

"g = A'(k rho (1 - t)) - beta c, with k rho in C.r; tw: t of the walls"
function force!(g, C::Chain, t, W, tw)
    pl = C.pl; g .= .-pl.bc
    Ap, Ai, Av = pl.Ap, pl.Ai, pl.Av
    @inbounds for a in eachindex(t); h = C.r[a] * (1 - t[a]); for q in Ap[a]:Ap[a+1]-1; g[Ai[q]] += h * Av[q]; end; end
    @inbounds for q in eachindex(tw); h = W.h[q] * (1 - tw[q]); g[W.j[q]] += h; g[W.i[q]] -= h; end
    return g
end
"the most refusals in a row; tests: (accepted, ...) per round"
longest_refusal(tests) = (n = m = 0; for q in tests; n = q[1] == 1 ? 0 : n + 1; m = max(m, n); end; m)
logw(k, t) = 2k * t > 40 ? 0.0 : log(-expm1(-2k * t))
"sum of beta kink (|d(x)| - |d(x + s)|) over stores and steps: the change of log pi by the kinks"
kink_change(G::Gauss, x, s) = -G.C.pl.P.beta * sum((S.kink * sum(abs(netto(x, S, t) + netto(s, S, t) + S.inflow) - abs(netto(x, S, t)) for t in eachindex(S.lev)) for S in G.lines); init=0.0)

"Step 1: t and rho = t/u anew (reflected), the matrix and its factor. C.r = k rho, so that assemble! gives k sum rho^2 a a'."
function auxiliaries!(G::Gauss)
    C = G.C; s = sqrt(1 - G.alpha^2); normals!(G.tn, C, C.round, 1 << 28)
    @inbounds @simd for a in eachindex(G.z); G.z[a] = s * G.tn[a] - G.alpha * G.z[a]; end
    run_chunks(C.ntask, C.ntask) do i, _
        m = length(G.t); @inbounds for a in (m*(i-1))÷C.ntask+1:(m*i)÷C.ntask; G.t[a] = from_score(scores(G, a), G.z[a]); C.r[a] = C.q[a] * G.t[a] / C.u[a]; end
    end
    G.thin === nothing || thin!(C, G.thin)
    W = G.W; rng = keyed(C.seed, C.round, (1 << 28) + 3, 1)
    @inbounds for q in eachindex(W.a)
        d = C.x[W.j[q]] - C.x[W.i[q]] - W.inflow[q]; u = randexp(rng) / W.a[q]; z = randn(rng)      # |d| - s = -log(U) / a
        W.s[q] = abs(d) - u; W.h[q] = 0 < u < abs(d) ? (W.t[q] = from_score(G.S, z); sign(d) * G.S.k * W.t[q] / u) : 0.0
    end
end
"the walls' part of M"
add_walls!(Mx, W::Walls, k) = @inbounds for q in eachindex(W.h); h = W.h[q]^2 / k; Mx[W.ii[q]] += h; Mx[W.jj[q]] += h; Mx[W.ij[q]] -= h; end

"Prices at the mean xh of the Gaussian, k rho (1 - rho u(xh)) per limit, summed over the groups G.slot. v: L^-1 g(x). One more half solve."
function prices!(G::Gauss, v)
    C = G.C; pl = C.pl; w = backward!(copy(v), C); fill!(G.lam, 0.0)
    Ap, Ai, Av = pl.Ap, pl.Ai, pl.Av
    @inbounds for a in eachindex(G.slot)
        G.slot[a] == 0 && continue
        d = 0.0; for q in Ap[a]:Ap[a+1]-1; d += Av[q] * w[Ai[q]]; end
        G.lam[G.slot[a]] += C.r[a] * (1 - G.t[a] - C.r[a] / C.q[a] * d)
    end
end

"Step 2 and 3: y, the test, the move. Returns whether y was accepted."
function draw!(G::Gauss, lost)
    C = G.C; pl = C.pl; k, al = G.S.k, G.alpha; s = sqrt(1 - al^2); v, w, xi = G.v, G.w, G.xi
    Ap, Ai, Av = pl.Ap, pl.Ai, pl.Av
    G.time[4] += @elapsed (normals!(xi, C, C.round, (1 << 28) + 1); force!(v, C, G.t, G.W, G.W.t))
    G.time[3] += @elapsed (forward!(v, C); isempty(G.slot) || prices!(G, v); w .= (1 + al) .* v .+ s .* xi; G.g .= w; backward!(w, C))      # g: L' (y - x), w: y - x
    t0 = time_ns(); un, tn = G.un, G.tn; low = Inf; lw = 0.0; dH = -dot(pl.bc, w)
    @inbounds for a in eachindex(un)
        d = 0.0; for q in Ap[a]:Ap[a+1]-1; d += Av[q] * w[Ai[q]]; end
        un[a] = C.u[a] + d; low = min(low, un[a]); drawn(G, a) || (tn[a] = G.t[a]; continue)
        ka = C.q[a]; rho = C.r[a] / ka; tn[a] = rho * un[a]; h = rho * d
        dH += ka * h * (1 - G.t[a] - h / 2); un[a] > 0 && (lw += logw(ka, tn[a]) - logw(ka, G.t[a]))
    end
    W = G.W; nw = 0; hit = 0
    @inbounds for q in eachindex(W.h)
        W.h[q] == 0 && continue
        nw += 1; h = W.h[q] / k * (w[W.j[q]] - w[W.i[q]]); W.tn[q] = W.t[q] + h; dH += k * h * (1 - W.t[q] - h / 2)
        W.tn[q] > 0 ? (lw += logw(k, W.tn[q]) - logw(k, W.t[q])) : (hit += 1; low = min(low, W.tn[q]))
    end
    kink = isempty(W.h) ? kink_change(G, C.x, w) : 0.0; G.time[4] += 1e-9 * (time_ns() - t0); fix = 0.0
    if low > 0 && (lost > 0 || G.always)                          # log of G(y) q(y -> x) / (G(x) q(x -> y)); 0 if L L' = M
        G.time[4] += @elapsed force!(v, C, tn, W, W.tn); G.time[3] += @elapsed forward!(v, C)
        fix = dH + sum(abs2, xi) / 2 - sum(((1 + al) * v[i] + G.g[i])^2 for i in eachindex(v)) / (2s^2)
    end
    ok = low > 0 && -randexp(keyed(C.seed, C.round, (1 << 28) + 2, 1)) < lw + kink + fix
    G.last = (; ok, lost, outside=count(<=(0), un) + hit, walls=nw, hit, logw=lw, kink, fix); G.done += 1; G.accepted += ok; G.outside += !(low > 0); G.lostrounds += lost > 0
    ok && take!(G)
    return ok
end

"One round. Moves of pi itself (shifts here, pairs! before it) keep t, which is independent of x; rho = t/u follows."
function step!(G::Gauss)
    C = G.C; C.round += 1; C.pass = 1
    G.time[1] += @elapsed (C.round > 1 && refresh!(C); foreach(i -> shift!(C, i), eachindex(C.shifts)); auxiliaries!(G))
    if G.cg !== nothing
        S = G.cg; t = @elapsed (wall_energies!(S, C, G.W, G.S.k); lost = setup!(S.P, C, S.walls))
        S.time[1] += t; C.lost += lost; return draw_cg!(G, lost)
    end
    G.time[2] += @elapsed (lost = factor!(C, Mx -> add_walls!(Mx, G.W, G.S.k))); C.lost += lost
    return draw!(G, lost)
end

"""
One round of the damped warm-up (theory/22 §22.5): a damped Newton step with noise, for a start whose Gaussian mean lies beyond a limit. The step of the mean is
shortened so that no distance (walls included) loses more than `part` of itself by it; y is taken if it is inside, without the test by w. NOT exact: it makes
the start only. No shifts, no pairs: alone they carry a far state further off. Returns whether y was taken, the factor theta of the step, and whether the
step would have needed no shortening with `calm` in place of `part`, and the limit that decided theta (order of the polytope; 0: a wall).
"""
function damped!(G::Gauss; part=0.5, calm=0.9)
    C = G.C; pl = C.pl; al = G.alpha; v, w = G.v, G.w; C.round += 1; C.pass = 1; C.round > 1 && refresh!(C); auxiliaries!(G)
    Ap, Ai, Av = pl.Ap, pl.Ai, pl.Av
    C.lost += factor!(C, Mx -> add_walls!(Mx, G.W, G.S.k)); normals!(G.xi, C, C.round, (1 << 28) + 1)
    force!(v, C, G.t, G.W, G.W.t); forward!(v, C); backward!(v, C); w .= sqrt(1 - al^2) .* G.xi; backward!(w, C)      # v: xh - x, w: the noise
    row(z, a) = (e = 0.0; @inbounds for q in Ap[a]:Ap[a+1]-1; e += Av[q] * z[Ai[q]]; end; e)
    W = G.W; on = findall(!=(0.0), W.h); wall(z, q) = W.h[q] / G.S.k * (z[W.j[q]] - z[W.i[q]])                         # change of the wall's t
    m, at = findmax(a -> -row(v, a) / C.u[a], eachindex(C.u)); mw = maximum(q -> -wall(v, q) / W.t[q], on; init=0.0); need = (1 + al) * max(m, mw, 1e-300)
    theta = min(1.0, part / need); w .+= (theta * (1 + al)) .* v
    for a in eachindex(C.u); G.un[a] = C.u[a] + row(w, a); end
    ok = minimum(G.un) > 0 && all(q -> W.t[q] + wall(w, q) > 0, on)
    if ok
        for a in eachindex(C.u); drawn(G, a) || continue; G.t[a] = C.r[a] / C.q[a] * G.un[a]; G.z[a] = to_score(scores(G, a), G.t[a]); end
        C.x .+= w; C.u .= G.un
    end
    return (; ok, theta, calm=need <= calm, at=mw > m ? 0 : pl.lperm[at])
end

"""
The minimum of beta c.x - sum log u(x) (weight 1 per limit) by Newton steps from C.x, with the factorisation of the rounds; c in the order of the polytope's
coordinates, kinks left out. Step: the minimum on the line, at most 0.95 of the way to the nearest limit. Stops at decrement^2 <= tol. Returns the number of steps.
"""
function centre!(C::Chain, c; tol=1e-3, most=200)
    pl = C.pl; bc = pl.P.beta .* c[pl.S.perm]; g = similar(C.x); dec = Inf; n = 0
    Ap, Ai, Av = pl.Ap, pl.Ai, pl.Av
    while true
        C.r .= sqrt.(C.q) ./ C.u; factor!(C); g .= .-bc
        @inbounds for a in eachindex(C.u), q in Ap[a]:Ap[a+1]-1; g[Ai[q]] += Av[q] / C.u[a]; end
        forward!(g, C); dec = sum(abs2, g); (dec <= tol || n >= most) && return (; steps=n, dec)
        backward!(g, C); s = dot(bc, g); rho = zeros(length(C.u))
        @inbounds for a in eachindex(rho); for q in Ap[a]:Ap[a+1]-1; rho[a] += Av[q] * g[Ai[q]]; end; rho[a] /= C.u[a]; end
        lo, hi = 0.0, 0.95 / max(-minimum(rho), 1e-300); slope(h) = s - sum(r -> r / (1 + h * r), rho)
        if slope(min(hi, 1e6)) > 0; for _ in 1:40; h = (lo + hi) / 2; slope(h) > 0 ? (hi = h) : (lo = h); end; end
        C.x .+= min(hi, 1e6) .* g; slack!(C.u, pl, C.x); n += 1; minimum(C.u) > 0 || error("centre!: a distance is not positive")
    end
end

"""
The cost of a real system (real.jl) tilted to one side, sg = 1 or -1 the other, for far-apart starts of the Gaussian rounds: every store towards full (empty), 20 / 3 per
capacity and step in units of the temperature (P.beta of `weigh(sys, "zero")` is a third of sys.P.beta); hydro towards full in the first and empty in the second half of the year, pumped storage the opposite, half as strong; gas dearer by 0.3 in
the first half of the nodes (d.cuts[2], the top cut of the node tree) and cheaper in the other. store, gas: factors on these two parts. The part of the gas is a share of
the price, so it grows with beta in units of the temperature; the part of the stores does not.
"""
function tilted(R, sg; store=1.0, gas=1.0)
    d = R.d; c = copy(R.sys.P.c); T = d.T; first_ = Set(d.cuts[2][1])
    for (i, q) in enumerate(R.stores), t in 1:T
        half = (t <= T ÷ 2 ? 1 : -1) * (d.scar[q] == "hydro" ? 1 : d.scar[q] == "PHS" ? -1 : 0)
        c[R.idx.lev[i, t]] -= store * sg * (20 + 10half) / (d.ks[q] * d.h[q] / d.dt) / R.sys.P.beta
    end
    for (i, g) in enumerate(R.units), t in 1:T; d.ucar[g] == "gas" && (c[R.idx.unit[i, t]] += gas * sg * 0.3 * d.dt * d.mc[g] * (d.unode[g] in first_ ? 1 : -1)); end
    return c
end

"The observables of a system without their constants, one per column, sparse (dense at 1 730 nodes: 16 GB)."
obs_matrix(sys, n) = (a = last.(sys.obs); sparse(reduce(vcat, [q.i for q in a]), reduce(vcat, [fill(j, length(q.i)) for (j, q) in enumerate(a)]), reduce(vcat, [q.v for q in a]), n, length(a)))

"""
The slow contrasts of a real system as the columns of a matrix over the coordinates of the polytope, with their names: hydro and pumped storage first against second half of the year (as in sys.obs), gas
energy (TWh) of one side of each cut minus the other (cuts: numbers in d.cuts).
"""
function contrasts(R, cuts)
    d = R.d; n = ncoord(R.sys.P); G = zeros(n, 2 + length(cuts)); names = ["Khyd", "Kphs"]
    for (j, q) in enumerate(names); G[:, j] .= dense(R.sys.obs[findfirst(z -> z.first == q, R.sys.obs)].second, n); end
    for (j, c) in enumerate(cuts)
        A, D = Set.(d.cuts[c]); push!(names, "gas$c")
        for (i, g) in enumerate(R.units), t in 1:d.T; d.ucar[g] == "gas" && (G[R.idx.unit[i, t], 2+j] += ((d.unode[g] in A) - (d.unode[g] in D)) * d.dt / 1e6); end
    end
    return names, G
end

"""
The cost tilted along the contrasts G themselves (theory session, X25b): side sum_j D / sd_j g_j in units of the temperature is taken off, which moves the mean of each contrast by about D of its spreads sd
to that side (exactly so for a Gaussian with uncorrelated contrasts; else contrast i by D signs_i times its row sum, `push_signs`) and a single step by little, whatever beta is. signs: the side of each contrast.
"""
pushed(R, side, G, sd; D=10.0, signs=ones(Int, length(sd))) = R.sys.P.c .- (side * D / weigh(R.sys, "zero").beta) .* (G * (signs ./ sd))
"""
Signs for `pushed` from the correlations K of the contrasts: linear response moves contrast i by D sum_j K_ij signs_j of its spreads, so a contrast correlated the wrong way with the others starts too near its mean.
All choices are tried (the first sign +, 2^(n-1) of them): the one whose smallest row sum signs_i sum_j K_ij signs_j is largest, on a tie the one found first, starting from all +. Returns signs and row sums.
"""
function push_signs(K)
    n = size(K, 1); n <= 20 || error("$n contrasts: too many signs to try"); row(s) = s .* (K * s); best = ones(Int, n); low = minimum(row(best))
    for c in 1:2^(n-1)-1; s = [1; [isodd(c >> (j - 1)) ? -1 : 1 for j in 1:n-1]]; q = minimum(row(s)); q > low + 1e-12 && ((best, low) = (s, q)); end
    return best, row(best)
end
