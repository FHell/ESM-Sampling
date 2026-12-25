# E59, step 1 (docs/barrier_test.md, "Far moments"; theory/18 §18.3): what the chains' draws would cost if a store kept its own followers near by,
# shared q far responses with the stores of its region, and the far limits entered a draw through moments and a bound. A measurement on recorded
# states of H36 (form without burning, followers anywhere) with fresh Gamma variables; no sampler. Output also to results/barrier/e59/.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/far_moments.jl check                    directions, bounds and laws against full sums and quadrature
#   nice -n 19 julia --project=. -t 4 barrier/scripts/far_moments.jl tune [q=4] [variant]     total work against the threshold of the list, 76 nodes
#   nice -n 19 julia --project=. -t 4 barrier/scripts/far_moments.jl run [SIZE ...] [variants=2region,...] [states=4] [q=2,4,8] [allsteps]   one file per state and variant, then the report
#   nice -n 19 julia --project=. -t 4 barrier/scripts/far_moments.jl report
# States: the last state of each of the four runs (starts A, B; seeds 1, 2), Float64 from the run's own record: Float32 levels round to 0.5 MW.
# Directions, from r alone. Regions: average linkage of the store nodes by hops, about 16 each. Per region and step: phi_1..q, the leading
# responses of its store nodes to an injection, in the energy M(r) of the step. A store node answers with least energy within (region + 2 hops) +
# span(phi). So limits without a coordinate of that set (far) move by c.Phi_a, c in R^q.
# Draws. x_a = Phi_a.s / u_a, s the sum of the coefficients drawn since the moments were taken (at u_a). Far part of the log density along s + h c:
#   k sum_a log(1 + x_a) = k (m1.s - s'm2 s / 2 [+ m3(s,s,s) / 3]) + rest,  |rest(h) - rest(0)| <= k/(1-X) int sum_a |y| (|x| + tau |y|)^p, p = 2 [3],
# x at the start, y the change. With sum x^2 = s'm2 s =: A^2, sum y^2 = B^2 and |x_a| <= e |s|, |y_a| <= e |h c| (e the largest |Phi_a| / u_a off the
# list) every term of the integrand is bounded by Cauchy-Schwarz: `bound`. phi is scaled so that V = sum_v c H^-1 c' (what one draw of
# all chains of the region moves c at most, from r alone) is 1: then |Phi_a| / u_a is the change of limit a, relative to its distance, that the region
# typically makes. The list: far limits with |Phi_a| / u_a > theta when the moments are taken.
# Work: a limit x evaluation counts 1 (as `local_counts`); a multiply-add of the moments and of the q^2 per step and evaluation counts 1 too; a full
# sum 2 per far limit (its distance now and after the move). Left aside: the kink of the form without burning (its own acceptance test, 0.999).
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, LinearAlgebra, SparseArrays, Random
const BR = Barrier
BLAS.set_num_threads(1)
const DATA = "/p/projects/coen/esm/campaigns/H35/data"; const RUNS = "/p/tmp/hellmann/esm/runs/H36"; const OUT = normpath(joinpath(@__DIR__, "..", "..", "results", "barrier", "e59"))
const K = 4.0; const XCAP = 0.5; const XRE = 0.25        # the bound is used where all |x_a| <= XCAP; moments are taken again for a step whose |x_a| may exceed XRE
const EV0 = 8.2                                          # evaluations per draw in H36

# ---- system, regions, states
struct Region
    v::Vector{Int}; X::Vector{Int}; pl::BR.Plan          # store nodes (places in nodes); followers; their own elimination
    N::Vector{Int}; F::Vector{Int}                       # near and far limits, positions within a step
end
struct Setup
    name::String; sys::BR.System; lp::BR.LocalPlan; R::BR.Dispatch
    A::SparseMatrixCSC{Float64,Int}; At::SparseMatrixCSC{Float64,Int}; h::Matrix{Int}      # limits x coordinates of a step, positions; hops
    nodes::Vector{Int}; stores::Vector{Vector{Int}}; g::Vector{Vector{Tuple{Int,Float64}}}; dump::Vector{Vector{Int}}; regions::Vector{Region}
end
"average linkage by hops, cut at n / m clusters (as theory/scripts/check_reach.py)"
function clusters(D, m)
    cl = [[i] for i in axes(D, 1)]; k = max(1, round(Int, size(D, 1) / m))
    while length(cl) > k
        _, i, j = minimum((mean(D[a, b] for a in cl[i], b in cl[j]), i, j) for i in eachindex(cl) for j in i+1:length(cl)); append!(cl[i], cl[j]); deleteat!(cl, j)
    end
    return sort.(cl)
end
const SETUPS = Dict{String,Setup}()
setup(size; regionsize=16, reach=2) = get!(SETUPS, "$size $regionsize $reach") do
    d = deserialize("$DATA/$(size)_t24.jls"); R = BR.real_system(d; burn=false); sys = R.sys; P = BR.weigh(sys, "zero"); lp = BR.LocalPlan(sys, P; reach=99); st = lp.step; m0 = length(st.a0)
    At = SparseMatrixCSC(lp.nx, m0, copy(st.Ap), copy(st.Ai), copy(st.Av)); A = permutedims(At); o = sortperm(lp.pl.lperm[1:m0]); at, ends, hop = BR.step_graph(A[o, :], sys.kind[lp.pl.lperm[o]])      # nodes in their own order
    nodes = sort(unique(S.node for S in sys.lines)); mine = [[q for q in eachindex(sys.lines) if sys.lines[q].node == v] for v in nodes]
    g = Vector{Vector{Tuple{Int,Float64}}}(undef, length(sys.lines)); for G in lp.groups, (i, q) in enumerate(G.stores); g[q] = G.g[i]; end
    dump = [sort(unique(a for q in s for (a, _) in g[q] if a <= m0)) for s in mine]; all(all(==(A[j[1], :]), [A[a, :] for a in j]) for j in dump) || error("dump limits of a node differ")
    regions = map(clusters(float(hop[nodes, nodes]), regionsize)) do v
        near = [any(hop[i, nodes[a]] <= reach for a in v) for i in axes(hop, 1)]; X = [j for j in 1:lp.nx if (at[j] > 0 ? near[at[j]] : all(near[ends[j]]))]
        N = findall(>(0), vec(sum(abs, A[:, X]; dims=2))); z(n) = zeros(n); pl = BR.Plan(BR.Polytope(A[N, X], z(length(N)), z(length(X)), z(length(N)), 1.0); order=collect(eachindex(X)))
        Region(v, X[pl.S.perm], pl, N[pl.lperm], setdiff(1:m0, N))
    end
    Setup(size, sys, lp, R, A, At, hop, nodes, mine, g, dump, regions)
end

"the last state of run i (A1, B1, A2, B2) with fresh Gamma variables, the steps factored"
function state(S::Setup, i)
    start, seed = ("A", "B", "A", "B")[i], (1, 1, 2, 2)[i]; f = "C_$(start)_k4_np1_s$(seed)netL99_$(S.name)_t24.jls"
    path = only(filter(isfile, [joinpath(RUNS, p, f) for p in readdir(RUNS) if startswith(p, "H36-$(S.name)_t24")])); s = deserialize(path)
    C = BR.Chain(S.lp, BR.from_device(S.R, S.R.d.states[1], start == "A" ? 1 : 3; inner=0.02); k=K, seed=5900 + i); C.x .= s.x; C.u .= s.u; C.round = 1; u = BR.slack!(similar(C.u), C.pl, C.x)
    maximum(abs.(u .- C.u) ./ (abs.(C.u) .+ 1e-3)) < 0.1 || error("$f: not the distances of its state"); BR.draw_r!(C); L = C.loc
    BR.run_chunks(C.ntask, S.lp.T) do t, z; D = L.steps[t]; B = L.pool[z]; D.p = C.p; D.Mx = B.Mx; D.rows = B.rows; BR.factor!(D); end
    return C
end

# ---- directions
function solve!(S::BR.Symbolic, Lx, B)
    @inbounds for c in axes(B, 2)
        for j in axes(B, 1); s = B[j, c]; s == 0 && continue; s /= Lx[S.Lp[j]]; B[j, c] = s; for p in S.Lp[j]+1:S.Lp[j+1]-1; B[S.Li[p], c] -= Lx[p] * s; end; end
        for j in size(B, 1):-1:1; s = B[j, c]; for p in S.Lp[j]+1:S.Lp[j+1]-1; s -= Lx[p] * B[S.Li[p], c]; end; B[j, c] = s / Lx[S.Lp[j]]; end
    end
    return B
end
at_step(C, S, v, t) = view(v, (t-1)*S.lp.mx+1:t*S.lp.mx)
"""
The answers of a region's store nodes at step t to one unit of injection, for every q of qs: W (near limits, node), Phi (limits, q), c (q, node), slope of
log pi_r along the answers; energies H[node] (store, store) of the stores' level changes. sigma: injection per unit of a store's level change, weighted.
"""
function respond(S::Setup, C, G::Region, t, qs)
    st = S.lp.step; m0 = length(st.a0); r = at_step(C, S, C.r, t); w = r .^ 2 ./ K; nr = length(G.v); b = Matrix(S.At[:, [S.dump[v][1] for v in G.v]]); bc = view(C.pl.bc, (t-1)*S.lp.nx+1:t*S.lp.nx)
    Y = solve!(st.S, C.loc.steps[t].Lx, copy(b)); E = b' * Y; s = 1 ./ sqrt.(diag(E)); ev = eigen(Symmetric((E + E') ./ 2 .* s .* s'))
    pl = G.pl; M = zeros(length(pl.S.Li)); Lx = similar(M); wN = w[G.N]
    @inbounds for a in eachindex(G.N); z = pl.asm_ptr[a]; for q in pl.Ap[a]:pl.Ap[a+1]-1; hv = wN[a] * pl.Av[q]; for p in q:pl.Ap[a+1]-1; M[pl.asm[z]] += hv * pl.Av[p]; z += 1; end; end; end
    BR.factor_rows!(pl.S, M, Lx, zeros(Bool, length(G.X)), eachindex(G.X), zeros(length(G.X))); AXt = SparseMatrixCSC(length(G.X), length(G.N), pl.Ap, pl.Ai, pl.Av)
    bX = b[G.X, :]; Y0 = solve!(pl.S, Lx, copy(bX)); rN = r[G.N]
    return map(qs) do q
        n = min(q, count(>(1e-10 * ev.values[end]), ev.values)); top = nr:-1:nr-n+1; phi = Y * (s .* ev.vectors[:, top]) ./ sqrt.(ev.values[top])'; Phi = S.At' * phi
        P = AXt * (wN .* Phi[G.N, :]); Q = solve!(pl.S, Lx, copy(P)); D = Phi' * (w[1:m0] .* Phi) - P' * Q; f = eigen(Symmetric((D + D') / 2)); keep = f.values .> 1e-9
        c = -f.vectors[:, keep] * ((f.vectors[:, keep]' * (phi' * b - P' * Y0)) ./ f.values[keep]); y = -(Y0 + Q * c); W = AXt' * y + Phi[G.N, :] * c
        EF = Phi[G.F, :]' * (w[G.F] .* Phi[G.F, :]); slope = vec(bc[G.X]' * y) .+ c' * (phi' * bc + Phi[G.F, :]' * r[G.F]) .+ vec(rN' * W)
        (; W, Phi, c, EF, slope, y, phi)
    end, w, r
end
"of node i of the region: sigma, z on the near limits (limit, store), own limits' g (2, store), energies, slopes"
function store_part(S::Setup, G::Region, where_, A, w, r, i)
    m0 = length(S.lp.step.a0); qs = S.stores[G.v[i]]; b = length(qs); sg = zeros(b); Z = zeros(length(G.N), b); own = zeros(2, b); sl = zeros(b)
    for (p, q) in enumerate(qs)
        sg[p] = sum(w[a] * g for (a, g) in S.g[q] if a <= m0); Z[:, p] .= sg[p] .* view(A.W, :, i); o = 0; sl[p] = sg[p] * A.slope[i]
        for (a, g) in S.g[q]; if a <= m0; Z[where_[a], p] += g; else; o += 1; own[o, p] = g; end; sl[p] += r[a] * g; end
    end
    H = Z' * (w[G.N] .* Z) + sg * sg' * sum(A.c[:, i] .* (A.EF * A.c[:, i]); init=0.0); for (p, q) in enumerate(qs), (a, g) in S.g[q]; a > m0 && (H[p, p] += w[a] * g^2); end
    return sg, Z, own, (H + H') / 2, sl
end
whereN(S, G) = (z = zeros(Int, length(S.lp.step.a0)); z[G.N] .= eachindex(G.N); z)

"largest eigenvalue of the store nodes' blocks against the energy of all level changes with followers anywhere: for followers anywhere, then for every q (0: near ones only)"
function loss(S::Setup, C, t, qs)
    st = S.lp.step; m0 = length(st.a0); r = at_step(C, S, C.r, t); w = r .^ 2 ./ K; ns = length(S.g); Yn = S.At' * solve!(st.S, C.loc.steps[t].Lx, Matrix(S.At[:, [j[1] for j in S.dump]])); Z = zeros(m0, ns); own = zeros(ns)
    for (i, s) in enumerate(S.stores), q in s
        Z[:, q] .= -sum(w[a] * g for (a, g) in S.g[q] if a <= m0) .* view(Yn, :, i); for (a, g) in S.g[q]; a <= m0 ? (Z[a, q] += g) : (own[q] += w[a] * g^2); end
    end
    Z .*= sqrt.(w[1:m0]); F = Z' * Z + Diagonal(own); d = 1 ./ sqrt.(diag(F)); L = cholesky(Symmetric(F .* d .* d')).L
    top(B) = (M = L \ (B .* d .* d'); M = L \ M'; eigmax(Symmetric((M + M') / 2)))
    B = [zeros(ns, ns) for _ in 0:length(qs)]; for s in S.stores; B[1][s, s] .= F[s, s]; end
    for G in S.regions; As, wt, rt = respond(S, C, G, t, qs); wh = whereN(S, G); for (l, A) in enumerate(As), i in eachindex(G.v); s = S.stores[G.v[i]]; B[l+1][s, s] .= store_part(S, G, wh, A, wt, rt, i)[4]; end; end
    return top.(B)
end

# ---- the far limits of one step
mutable struct Far
    PL::Matrix{Float64}; uL::Vector{Float64}; iL::Vector{Int}      # the list: Phi, distances now
    PR::Matrix{Float64}; uR::Vector{Float64}; iR::Vector{Int}      # the others: Phi / distance when the moments were taken, that distance
    S::Vector{Float64}; m1::Vector{Float64}; m2::Matrix{Float64}; m3::Matrix{Float64}; e::Float64; A2::Float64; nS::Float64
end
function Far(P, u, theta, order)
    q = size(P, 2); n = [norm(view(P, a, :)) / u[a] for a in axes(P, 1)]; iL = findall(>(theta), n); iR = findall(<=(theta), n); PR = P[iR, :] ./ u[iR]
    m3 = order == 3 ? reduce(hcat, [PR' * (PR .* PR[:, i]) for i in 1:q]) : zeros(q, 0)
    return Far(P[iL, :], u[iL], iL, PR, u[iR], iR, zeros(q), vec(sum(PR; dims=1)), PR' * PR, m3, maximum(n[iR]; init=0.0) * (1 + 1e-9), 0.0, 0.0)
end
distances!(u, f::Far) = (u[f.iL] .= f.uL; u[f.iR] .= f.uR .* (1 .+ f.PR * f.S); u)
"m3(a, b, c)"
function third(m3, a, b, c); q = length(a); s = 0.0; @inbounds for i in 1:q, j in 1:q, l in 1:q; s += m3[l, (i-1)*q+j] * a[i] * b[j] * c[l]; end; return s; end
moment_work(nF, nR, q, order) = nF * 2q + nR * (q + q * (q + 1) ÷ 2 + (order == 3 ? q * (q + 1) * (q + 2) ÷ 6 : 0))      # norms and final distances; moments

# ---- a line: density exp(K sum log(1 + h rho) - s h + far part), near and listed limits explicit, the others by polynomial p and bound c
mutable struct Line
    n::Int; near::Int; list::Int; rest::Int; s::Float64; lo::Float64; hi::Float64; H::Float64
    p::Vector{Float64}; c::Vector{Float64}; X0::Float64; X1::Float64
    rho::Vector{Float64}; far::Vector{Float64}; C::Matrix{Float64}; steps::UnitRange{Int}; filled::Bool
    env::BR.Envelope; cells::Vector{NTuple{5,Float64}}
end
Line(n, nf, q, T) = (e = BR.Envelope(); resize!(e.big, n); Line(0, 0, 0, 0, 0, 0, 0, 0, zeros(3), zeros(4), 0, 0, zeros(n), zeros(nf), zeros(q, T), 1:0, false, e, NTuple{5,Float64}[]))
bound(l::Line, h) = (h = abs(h); c = l.c; K * h * (c[1] + h * (c[2] + h * (c[3] + h * c[4]))) / (1 - l.X0 - h * l.X1))
dbound(l::Line, h) = (h = abs(h); c = l.c; K * (c[1] + h * (2c[2] + h * (3c[3] + h * 4c[4]))) / (1 - l.X0 - h * l.X1))
poly(l::Line, h) = h * (l.p[1] + h * (l.p[2] + h * l.p[3]))
approx(l::Line, h) = BR.logprod(l.env.big, l.env.nb, K, Float64[], 0, h) + K * BR.series(l.env.S, h)[1] + poly(l, h) - l.s * h
function dapprox(l::Line, h)
    _, a, b = BR.series(l.env.S, h); g, c = BR.slopes(l.env.big, l.env.nb, K, Float64[], 0, h); return g + K * a - l.s + l.p[1] + h * (2l.p[2] + h * 3l.p[3]), c + K * b + 2l.p[2] + 6h * l.p[3]
end
"exact far part less its polynomial"
function rest!(l::Line, far, h)
    if !l.filled
        n = 0; for (i, t) in enumerate(l.steps); f = far[t]; m = length(f.uR); x = f.PR * f.S; y = f.PR * view(l.C, :, i); @inbounds @simd for a in 1:m; l.far[n+a] = y[a] / (1 + x[a]); end; n += m; end; l.filled = true
    end
    r = view(l.far, 1:l.rest); lo, hi = extrema(r); (1 + h * lo > 0 && 1 + h * hi > 0) || return -Inf
    return BR.logprod(l.far, l.rest, K, Float64[], 0, h) - poly(l, h)
end
const GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
"pieces of the envelope (log area, from, to, tangent, bound); tangent 0, -1: the tails beyond the range of the bound"
function cells!(l::Line)
    E = l.env; c = empty!(l.cells); lo, hi = max(l.lo, -l.H), min(l.hi, l.H); BR.hull!(E, lo, hi)
    for i in 1:E.n
        a = E.z[i]
        while a < E.z[i+1]
            b = E.z[i+1]; for g in GRID, x in (-g, g); a < x < b && (b = x); end; a < 0 < b && (b = 0.0); U = bound(l, max(abs(a), abs(b)))
            push!(c, (BR.log_area(E.h[i], E.g[i], E.t[i], a, b) + U, a, b, i, U)); a = b
        end
    end
    n = E.n; ok = true
    if l.lo < lo; g = E.g[1] - dbound(l, lo); g > 0 ? push!(c, (BR.log_area(E.h[1] + E.g[1] * (lo - E.t[1]) + bound(l, lo), g, lo, l.lo, lo), l.lo, lo, 0, g)) : (ok = false); end
    if l.hi > hi; g = E.g[n] + dbound(l, hi); g < 0 ? push!(c, (BR.log_area(E.h[n] + E.g[n] * (hi - E.t[n]) + bound(l, hi), g, hi, hi, l.hi), hi, l.hi, -1, g)) : (ok = false); end
    return ok
end
"tangents as `sample_line!` of line.jl places them; false: the mode is not where the bound holds. Returns the evaluations too."
function tangents!(l::Line)
    E = l.env; lo, hi = max(l.lo, -l.H), min(l.hi, l.H); inside(x, y) = clamp(y, lo + 0.1 * (x - lo), hi - 0.1 * (hi - x)); t0 = 0.0; g0, c0 = dapprox(l, 0.0); ev = 1; E.n = 0
    for it in 1:60
        lam = g0 / sqrt(-c0); abs(lam) < 0.4 && break; it > 25 && return false, ev
        t0 = inside(t0, t0 - g0 / c0 / (abs(lam) > 1 ? 1 + abs(lam) / 3 : 1)); g0, c0 = dapprox(l, t0); ev += 1
    end
    sd = 1 / sqrt(-c0); mode = t0 - g0 / c0; BR.insert!(E, t0, approx(l, t0), g0); ev += 1
    for sg in (-1.0, 1.0); t = inside(t0, mode + sg * 1.3 * sd); BR.insert!(E, t, approx(l, t), dapprox(l, t)[1]); ev += 2; end
    return cells!(l), ev
end
"Exact draw. Returns h, evaluations of the near and listed limits, full sums of the others, decisions, undecided ones, whole line by full sums"
function draw!(rng, l::Line, far)
    ok, ev = tangents!(l); full = dec = und = 0; E = l.env
    if !ok; rest!(l, far, 0.0); all_ = vcat(view(l.rho, 1:l.n), view(l.far, 1:l.rest)); length(E.big) < length(all_) && resize!(E.big, length(all_)); h, e2 = BR.draw_line!(rng, E, all_, length(all_), K, Float64[], 0, l.s); return h, ev + e2, e2, 1, 1, true; end
    while true
        top = maximum(first, l.cells); v = rand(rng) * sum(exp(c[1] - top) for c in l.cells); k = 1; while k < length(l.cells) && v > exp(l.cells[k][1] - top); v -= exp(l.cells[k][1] - top); k += 1; end
        _, a, b, i, U = l.cells[k]; e = -randexp(rng); w = 1 - rand(rng); dec += 1; ev += 1
        if i <= 0                                         # a tail: the true density
            g = U; h = BR.trunc_exp(w, g, a, b); l.lo < h < l.hi || continue; full += 1; und += 1; n = i == 0 ? 1 : E.n; z = i == 0 ? b : a
            f = (abs(h) <= 8 ? approx(l, h) : BR.logprod(l.rho, l.n, K, Float64[], 0, h) + poly(l, h) - l.s * h) + rest!(l, far, h); e < f - (E.h[n] + E.g[n] * (z - E.t[n]) + bound(l, z) + g * (h - z)) && return h, ev, full, dec, und, false; continue
        end
        j = Int(i); h = BR.trunc_exp(w, E.g[j], a, b); f = approx(l, h); d = f - (E.h[j] + E.g[j] * (h - E.t[j])) - U; B = bound(l, h); acc = e < d - B
        if !acc && e <= d + B; und += 1; full += 1; acc = e < d + rest!(l, far, h); end
        acc && return h, ev, full, dec, und, false
        E.n < BR.MAXT && (ev += 1; BR.insert!(E, h, f, dapprox(l, h)[1]); cells!(l) || error("the tail lost its slope"))
    end
end

# the distances now, into the order of the state (for the checks)
function put!(u, S, G, qs, oi, uN, uF, uO, uV, far)
    mx = S.lp.mx; for t in 1:S.lp.T; o = (t - 1) * mx; u[o.+G.N] .= uN[:, t]; u[o.+G.F] .= distances!(uF[:, t], far[t]); for (z, q) in enumerate(qs), x in 1:2; u[o+oi[z][x]] = uO[x, z, t]; u[BR.limit_at(S.lp, q, t)+x-1] = uV[x, z, t]; end; end
    return u
end

# ---- one region: all chains of its store nodes once
const NBIN = 9; bin(m) = clamp(ceil(Int, log2(m)), 1, NBIN)
struct Count; bins::Matrix{Float64}; work::Vector{Float64}; end
Count() = Count(zeros(11, NBIN), zeros(7))
const BINS = ("lines", "evaluations", "decisions", "undecided", "full sums", "whole lines by full sums", "bound at the draw", "with a full sum", "listed per step", "left per step", "beyond the bound's range")
const WORK = ("near", "list", "q^2 per step", "full sums", "moments", "takes (region x step)", "steps x stores moved")
function region_pass!(S::Setup, C, G::Region, q, theta, order, when, cnt::Count; probe=nothing, final=nothing)
    T = S.lp.T; nN, nF, nr = length(G.N), length(G.F), length(G.v); wh = whereN(S, G); u = C.u; mx = S.lp.mx; n0 = min(q, nr); m0 = length(S.lp.step.a0); bmax = maximum(length(S.stores[v]) for v in G.v)
    PF = zeros(nF, n0, T); uF = zeros(nF, T); uN = zeros(nN, T); parts = [(Z=zeros(nN, length(S.stores[v]), T), own=zeros(2, length(S.stores[v]), T), H=zeros(length(S.stores[v]), length(S.stores[v]), T), sl=zeros(length(S.stores[v]), T), c=zeros(n0, length(S.stores[v]), T)) for v in G.v]
    for t in 1:T
        (A,), w, r = respond(S, C, G, t, (q,)); n = size(A.c, 1); V = zeros(n, n); ut = at_step(C, S, u, t); uF[:, t] .= ut[G.F]; uN[:, t] .= ut[G.N]
        for i in 1:nr; sg, Z, own, H, sl = store_part(S, G, wh, A, w, r, i); p = parts[i]; p.Z[:, :, t] .= Z; p.own[:, :, t] .= own; p.H[:, :, t] .= H; p.sl[:, t] .= sl; p.c[1:n, :, t] .= A.c[:, i] * sg'; V += (A.c[:, i] * sg') * (cholesky(Symmetric(H)) \ (sg * A.c[:, i]')); end
        L = cholesky(Symmetric(V + (tr(V) > 0 ? 1e-9 * tr(V) : 1.0) * I)).L; PF[:, 1:n, t] .= A.Phi[G.F, :] * L; for p in parts; p.c[1:n, :, t] .= L \ p.c[1:n, :, t]; end      # scale: V = 1
    end
    take(t) = (cnt.work[5] += moment_work(nF, nF, n0, order); cnt.work[6] += 1; Far(PF[:, :, t], uF[:, t], theta, order)); far = [take(t) for t in 1:T]
    l = Line(T * (nN + 2bmax + nF) + 2bmax * T, T * nF, n0, T); env = l.env; E = zeros(BR.NB, T + 1); D = zeros(bmax)
    for (i, v) in enumerate(G.v)
        qs = S.stores[v]; b = length(qs); tree = first(n.tree for g in S.lp.groups for n in g.nodes if n.node == S.nodes[v]); p = parts[i]; Sy = tree.S; M = zeros(length(Sy.Li)); Lx = similar(M); w = zeros(length(tree.t))
        oi = [(o = [a for (a, _) in S.g[q] if a > m0]; (o[1], o[2])) for q in qs]; uO = [u[(t-1)*mx+oi[z][o]] for o in 1:2, z in 1:b, t in 1:T]; lim(z, t) = BR.limit_at(S.lp, qs[z], t); uV = [u[lim(z, t)+o-1] for o in 1:2, z in 1:b, t in 1:T]
        for t in 1:T, x in 1:b
            s = t == 1 ? T : t - 1; a = lim(x, t); for y in 1:x; M[tree.own[x, y, t]] = p.H[x, y, t] + p.H[x, y, s]; end
            M[tree.own[x, x, t]] += (C.r[a]^2 + C.r[a+1]^2) / K; for y in 1:b; M[tree.next[x, y, t]] = -p.H[x, y, t]; end
        end
        BR.factor_rows!(Sy, M, Lx, zeros(Bool, length(tree.t)), eachindex(tree.t), zeros(length(tree.t)))
        when == :node && i > 1 && for t in 1:T; distances!(view(uF, :, t), far[t]); far[t] = take(t); end
        for j in length(tree.t):-1:1
            f0 = Sy.first[j]; BR.levels!(E, w, tree, Lx, j); steps = BR.moved_steps(tree, j); m = length(steps); n = 0; l.p .= 0; l.c .= 0; l.X0 = l.X1 = l.s = 0.0; l.rest = l.list = 0; l.steps = steps; l.filled = false; rho = l.rho
            for (x, t) in enumerate(steps)
                f = far[t]; if f.e * f.nS > XRE && f.A2 > XRE^2; distances!(view(uF, :, t), f); f = far[t] = take(t); end
                c = view(l.C, :, x); c .= 0
                @inbounds for z in 1:b
                    d = E[z, t] - E[z, t+1]; D[z] = d; l.s += d * p.sl[z, t]; for y in 1:n0; c[y] += d * p.c[y, z, t]; end
                    if z == 1; @simd for a in 1:nN; rho[n+a] = d * p.Z[a, z, t]; end; else; @simd for a in 1:nN; rho[n+a] += d * p.Z[a, z, t]; end; end
                end
                @inbounds @simd for a in 1:nN; rho[n+a] /= uN[a, t]; end; n += nN
                @inbounds for z in 1:b, o in 1:2; n += 1; rho[n] = D[z] * p.own[o, z, t] / uO[o, z, t]; end
                @inbounds for a in eachindex(f.uL); y = 0.0; for z in 1:n0; y += f.PL[a, z] * c[z]; end; n += 1; rho[n] = y / f.uL[a]; end; l.list += length(f.uL); l.rest += length(f.uR)
                B2 = SC = 0.0; @inbounds for y in 1:n0, z in 1:n0; B2 += c[z] * f.m2[z, y] * c[y]; SC += f.S[z] * f.m2[z, y] * c[y]; end
                l.p[1] += K * (dot(f.m1, c) - SC); l.p[2] -= K / 2 * B2; nc = norm(c); A, B = sqrt(max(f.A2, 0.0)), sqrt(max(B2, 0.0)); a, bb = min(f.e * f.nS, A), min(f.e * nc, B); l.X0 = max(l.X0, a); l.X1 = max(l.X1, bb)
                if order == 2; l.c[1] += min(bb * A^2, a * A * B); l.c[2] += min(a * B^2, bb * A * B); l.c[3] += bb * B^2 / 3
                else
                    l.p[1] += K * third(f.m3, f.S, f.S, c); l.p[2] += K * third(f.m3, f.S, c, c); l.p[3] += K / 3 * third(f.m3, c, c, c)
                    l.c[1] += min(a * bb * A^2, a^2 * A * B); l.c[2] += 1.5 * min(a^2 * B^2, bb^2 * A^2, a * bb * A * B); l.c[3] += min(a * bb * B^2, bb^2 * A * B); l.c[4] += bb^2 * B^2 / 4
                end
            end
            nv = n; for x in f0:j; z, t = tree.q[x], tree.t[x]; a = lim(z, t); y = w[x-f0+1]; l.s += y * (C.pl.bc[BR.level_at(S.lp, qs[z], t)] + C.r[a] - C.r[a+1]); rho[n+1] = y / uV[1, z, t]; rho[n+2] = -y / uV[2, z, t]; n += 2; end
            l.n = n; l.near = n - l.list; lo, hi = extrema(view(rho, 1:n)); l.lo = hi > 0 ? -1 / hi : -Inf; l.hi = lo < 0 ? -1 / lo : Inf; l.H = min(8.0, (XCAP - l.X0) / max(l.X1, 1e-300)); BR.split!(env, rho, n, 8.0)
            probe === nothing || probe(l, far, (; G, i, j, m, E, tree, p, qs, uN, uF, uO, uV, oi, w, f0))
            h, ev, full, dec, und, whole = draw!(BR.keyed(C.seed, C.round, 1 << 27, S.nodes[v] << 32 + j), l, far)
            cnt.bins[:, bin(m)] .+= (1, ev, dec, und, full, whole, abs(h) < l.H ? bound(l, h) : 0.0, full > 0, l.list / m, l.rest / m, abs(h) >= l.H); cnt.work .+= (l.near * ev, l.list * ev, m * n0^2 * ev, 2.0 * l.rest * full, 0, 0, m)
            n = 0
            for (x, t) in enumerate(steps)
                @inbounds @simd for a in 1:nN; uN[a, t] *= 1 + h * rho[n+a]; end; n += nN; @inbounds for z in 1:b, o in 1:2; n += 1; uO[o, z, t] *= 1 + h * rho[n]; end
                f = far[t]; @inbounds for a in eachindex(f.uL); n += 1; f.uL[a] *= 1 + h * rho[n]; end; f.S .+= h .* view(l.C, :, x); f.nS = norm(f.S); f.A2 = dot(f.S, f.m2, f.S)
            end
            for x in f0:j; z, t = tree.q[x], tree.t[x]; uV[1, z, t] *= 1 + h * rho[nv+1]; uV[2, z, t] *= 1 + h * rho[nv+2]; nv += 2; E[z, t] = 0.0; final === nothing || (final.e[qs[z], t] += h * w[x-f0+1]); end
        end
        final === nothing || put!(final.u, S, G, qs, oi, uN, uF, uO, uV, far)
    end
    return cnt
end

# ---- work of the directions, multiply-adds per round: the factors of the steps are there already
function direction_work(S::Setup, q)
    st = S.lp.step; T = S.lp.T; o = BR.op_counts(st.S); nx = S.lp.nx; w = zeros(5)
    for G in S.regions
        n = length(G.v); p = BR.op_counts(G.pl.S); nq = sum(length(S.stores[v]) for v in G.v); near = length(G.N)
        w[1] += n * 2o.nnzL                                                                                              # responses of the store nodes
        w[2] += 8n^2 + 10n^3 + n * q * nx + q * nnz(S.A)                                                                 # their energies, eigenvectors, the common ones on coordinates and limits
        w[3] += p.factor + length(G.pl.asm) + (n + q) * 2p.nnzL                                                          # followers of the region
        w[4] += 2q * length(G.pl.Ai) + (length(G.X) + length(G.F)) * q^2 + 10q^3 + n * q * (length(G.X) + q)              # the small dense part
        w[5] += n * (length(G.pl.Ai) + q * near) + sum(length(S.stores[v])^2 for v in G.v) * near + nq * near + q * nx + n * length(G.X)      # near answers, energies, slopes, coordinates at the end
    end
    return T .* w
end

# ---- check
"log(1 + z) less its polynomial of the given order, without cancellation, and the rest of the far part from it"
const SERIES = ntuple(j -> (isodd(j) ? 1 : -1) / (j + 2), 10)
remainder(z, order) = abs(z) > 0.03 ? log1p(z) - z + z^2 / 2 - (order == 3 ? z^3 / 3 : 0.0) : order == 3 ? z^4 * evalpoly(z, Base.tail(SERIES)) : z^3 * evalpoly(z, SERIES)
relative(l::Line, far) = (reduce(vcat, [far[t].PR * far[t].S for t in l.steps]), reduce(vcat, [far[t].PR * l.C[:, i] for (i, t) in enumerate(l.steps)]))
rest_direct(x, y, h, order) = (s = 0.0; for a in eachindex(x); s += remainder(x[a] + h * y[a], order) - remainder(x[a], order); end; K * s)
function check()
    println("1. Directions. One region of all 40 nodes with all coordinates as followers against `answer!` of the sampler, largest difference over the largest entry, 5 steps")
    S = setup("n40"; regionsize=1000, reach=99); C = state(S, 1); L = C.loc; e = zeros(2); G = S.regions[1]; wh = whereN(S, G); nR = S.lp.mx; m0 = length(S.lp.step.a0)
    for t in (1, 80, 170, 260, 350), g in S.lp.groups
        BR.room!(L); BR.answer!(C, L, g, t, L.scratch[1]); (A,), w, r = respond(S, C, G, t, (2,)); ng = length(g.stores)
        for n in g.nodes; i = findfirst(==(n.node), S.nodes[G.v]); _, Z, _, H, _ = store_part(S, G, wh, A, w, r, i); o = n.o+1:n.o+n.tree.b
            for (p, q) in enumerate(o); z = L.Z[nR*(ng*(t-1)+q-1).+G.N]; e[1] = max(e[1], maximum(abs, z .- Z[:, p]) / maximum(abs, z)); end
            h = L.H[o, o, t]; d = sqrt.(diag(h)); e[2] = max(e[2], maximum(abs, (h .- H) ./ d ./ d')); end
    end
    @printf("   changes of the limits %.1e, energies %.1e\n", e...)
    for size in ("n40", "n76"); S = setup(size); C = state(S, 2); d = [(k = loss(S, C, t, (1000,)); k[2] / k[1] - 1) for t in 5:40:365]; @printf("   %s: K_t with all responses of a region in common against followers anywhere: relative difference at most %.1e (10 steps)\n", size, maximum(abs, d)); end
    println("2. Lines (a random sample, 20 of every length; all limits of the system summed from the coordinates' direction, nothing shared with the fast form but r)")
    println("   size q order theta | lines, points | density: largest |fast - full| | rest / bound: largest, violations | envelope: points below the density | law: largest total variation | final distances from the coordinates, largest relative difference")
    cases = (("n40", 1, 2, 4, 2, 0.1), ("n40", 2, 2, 4, 3, 0.3), ("n76", 1, 3, 2, 2, 0.1), ("n76", 2, 3, 4, 2, 0.1), ("n76", 2, 5, 4, 2, 1.0), ("n76", 3, 5, 8, 2, 0.3), ("n76", 4, 1, 4, 3, 1.0)); foreach(setup, ("n40", "n76")); foreach(println, over(k -> check_lines(cases[k]...), length(cases), ones(length(cases))))
end
"one region's pass with every line of a random sample compared; the numbers of one row"
function check_lines(size, i, reg, q, order, theta)
    S = setup(size); C = state(S, i); G = S.regions[reg]; T, nx, mx, lp = S.lp.T, S.lp.nx, S.lp.mx, S.lp; dirs = [respond(S, C, G, t, (q,))[1][1] for t in 1:T]; st = lp.step; m0 = length(st.a0)
    sg(z, t) = (r = at_step(C, S, C.r, t); sum(r[a]^2 / K * g for (a, g) in S.g[z] if a <= m0)); s_ = [sg(z, t) for z in eachindex(S.g), t in 1:T]
    answer(o, k, z, t, d) = (A = dirs[t]; y = view(o, (t-1)*nx+1:t*nx); f = d * s_[z, t]; y[G.X] .+= f .* view(A.y, :, k); y .+= f .* (A.phi * view(A.c, :, k)))
    lines = points = viol = below = 0; dmax = rmax = tv = 0.0; u = copy(C.u); rng = Xoshiro(1); seen = zeros(Int, NBIN); pl = C.pl
    function probe(l, far, a)
        seen[bin(a.m)] < 20 && rand(rng) < (a.m < 10 ? 0.02 : 0.5) || return; seen[bin(a.m)] += 1; lines += 1
        x = zeros(length(C.x)); for (z, p) in enumerate(a.qs), t in a.steps_; d = a.E[z, t] - a.E[z, t+1]; answer(x, a.i, p, t, d); end
        for y in a.f0:a.j; x[BR.level_at(lp, a.qs[a.tree.q[y]], a.tree.t[y])] = a.w[y-a.f0+1]; end
        put!(u, S, G, a.qs, a.oi, a.uN, a.uF, a.uO, a.uV, far); D = zeros(length(u)); s = dot(pl.bc, x); for b in eachindex(D); for k in pl.Ap[b]:pl.Ap[b+1]-1; D[b] += pl.Av[k] * x[pl.Ai[k]]; end; s += C.r[b] * D[b]; end
        rho = filter(!=(0.0), D ./ u); lo, hi = -1 / maximum(rho), -1 / minimum(rho); full = let s = s, rho = rho; h -> K * sum(y -> log1p(h * y), rho) - s * h; end
        ok, _ = tangents!(l); ok || return; E = l.env; xr, yr = relative(l, far); X = Float64[]; F = Float64[]; Q = Float64[]; W = Float64[]
        for (_, b0, b1, k, U) in l.cells
            if k <= 0; b0 = max(b0, b1 - 6 / abs(U)); b1 = min(b1, b0 + 6 / abs(U)); k == 0 || (b1 = min(b1, l.H + 6 / abs(U))); end
            for g in 1:6
                h = b0 + (b1 - b0) * (g - 0.5) / 6; lo < h < hi || continue; f = full(h); points += 1; R = rest!(l, far, h); a_ = abs(h) <= 8 ? approx(l, h) : BR.logprod(l.rho, l.n, K, Float64[], 0, h) + poly(l, h) - l.s * h
                dmax = max(dmax, abs(a_ + R - f) / (1 + abs(f)))
                if k > 0; j = Int(k); B = bound(l, h); D_ = abs(rest_direct(xr, yr, h, order)); rmax = max(rmax, D_ / B); viol += D_ > B * (1 + 1e-9); env = E.h[j] + E.g[j] * (h - E.t[j]) + U; q_ = env + min(a_ + clamp(R, -B, B) - env, 0.0)
                else; n = k == 0 ? 1 : E.n; z = k == 0 ? b1 : b0; env = E.h[n] + E.g[n] * (z - E.t[n]) + bound(l, z) + U * (h - z); q_ = min(env, a_ + R); end
                below += f > env + 1e-9 * (1 + abs(f)); push!(X, h); push!(F, f); push!(Q, q_); push!(W, (b1 - b0) / 6)
            end
        end
        m = maximum(F); p = W .* exp.(F .- m); r = W .* exp.(Q .- m); tv = max(tv, sum(abs, p ./ sum(p) .- r ./ sum(r)) / 2)
    end
    fin = (u=copy(C.u), e=zeros(length(S.g), T)); region_pass!(S, C, G, q, theta, order, :region, Count(); probe=(l, far, a) -> probe(l, far, merge(a, (; steps_=l.steps))), final=fin)
    x = copy(C.x); for (k, v) in enumerate(G.v), z in S.stores[v], t in 1:T; answer(view(x, 1:length(x)), k, z, t, fin.e[z, t] - fin.e[z, t==T ? 1 : t + 1]); x[BR.level_at(lp, z, t)] += fin.e[z, t]; end
    v = BR.slack!(similar(u), pl, x); v0 = BR.slack!(similar(u), pl, C.x); big = [b for b in eachindex(v) if fin.u[b] > 1.0]
    return @sprintf("   %s %d %d %.2f | %d, %d | %.1e | %.3f, %d | %d | %.1e | %.1e\n", size, q, order, theta, lines, points, dmax, rmax, viol, below, tv, maximum(abs(v[b] - fin.u[b] - (v0[b] - C.u[b])) / fin.u[b] for b in big)) * "      lines by length (2, 3-4, ..., 257-512): " * join(seen, " ")
end

# ---- runs: one file per size, state, q, order of the moments, when they are taken, threshold
const THETA = Dict(2 => 0.2, 4 => 0.3, 8 => 0.2)         # least total work at 76 nodes (`tune`)
cached(f, name) = (p = joinpath(OUT, name); isfile(p) ? deserialize(p) : (v = f(); mkpath(OUT); serialize(p * ".tmp", v); mv(p * ".tmp", p; force=true); v))
"f(region) on the threads, the largest first"
function over(f, n, cost)
    o = sortperm(cost; rev=true); out = Vector{Any}(undef, n); next = Threads.Atomic{Int}(1)
    @sync for _ in 1:Threads.nthreads(); Threads.@spawn while (i = Threads.atomic_add!(next, 1)) <= n; out[o[i]] = f(o[i]); end; end
    return out
end
losses(size, i, stride=size == "n256" ? 6 : 1) = cached("loss_$(size)_$(i)$(size == "n256" && stride == 1 ? "_all" : "").jls") do
    S = setup(size); C = state(S, i); steps = 1:stride:S.lp.T; permutedims(reduce(hcat, over(k -> loss(S, C, steps[k], (0, 2, 4, 8)), length(steps), ones(length(steps)))))
end
chains(size, i, q, order, when, theta) = cached("chains_$(size)_$(i)_q$(q)_o$(order)_$(when)_$theta.jls") do
    S = setup(size); C = state(S, i); t = @elapsed c = over(length(S.regions), [length(G.v) * length(G.N) for G in S.regions]) do k; n = Count(); region_pass!(S, C, S.regions[k], q, theta, order, when, n); (n.bins, n.work); end
    (bins=sum(first, c), work=sum(last, c), seconds=t, regions=[(length(G.v), length(G.X), length(G.N), length(G.F)) for G in S.regions])
end
"what the report needs of a system, without building it"
facts(size) = cached("facts_$size.jls") do
    S = setup(size); o = S.lp.ops; n = length(S.nodes); m0 = length(S.lp.step.a0)
    (nodes=n, T=S.lp.T, stores=length(S.g), touched=o.chain_touched, answers=o.answers, step_factor=o.step_factor, limits=S.lp.mx, moving=m0, nx=S.lp.nx, dirs=Dict(q => direction_work(S, q) for q in (2, 4, 8)), regions=[(length(G.v), length(G.X), length(G.N), length(G.F)) for G in S.regions])
end
total(w) = sum(w[1:5])
function tune(qs, order, when)
    println("total work of the chains at 76 nodes, two states, against the threshold theta: 1e6 limits x evaluations per round (list, full sums); share of lines with a full sum")
    for q in qs, th in (0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 1.0, 3.0)
        c = [chains("n76", i, q, order, when, th) for i in 1:2]; w = mean(z.work for z in c); b = sum(z.bins for z in c)
        @printf("  q %d theta %.2f: %.1f (list %.2f, full %.2f), %.2e, whole lines %d, moments taken %.2f per region and step\n", q, th, total(w) / 1e6, w[2] / 1e6, w[4] / 1e6, sum(b[8, :]) / sum(b[1, :]), sum(b[6, :]), w[6] / length(c[1].regions) / 365); flush(stdout)
    end
end
stat(v) = @sprintf("%.3g / %.3g / %.3g", median(v), quantile(v, 0.9), maximum(v))
"tables from the cached files: every state, q and variant that is there"
function report(io)
    sizes = ("n40", "n76", "n256"); have(f) = isfile(joinpath(OUT, f)); F = Dict(z => facts(z) for z in sizes); bl(z) = F[z].touched * EV0; files = readdir(OUT); node(z) = F[z].nodes * F[z].T
    println(io, "E59 step 1, far moments: directions 'region + 2 hops + q common', last states of H36 with fresh Gamma variables\n\nSystems")
    for z in sizes; f = F[z]; n = sum(first, f.regions)
        @printf(io, "  %-4s %3d store nodes, %3d stores, %3d steps; per step %d coordinates, %d limits, of these %d with a coordinate of the step; %d regions: store nodes %s; followers %s (mean per store node %.0f); near limits %s (%.0f), far %.0f\n", z, f.nodes, f.stores, f.T, f.nx, f.limits, f.moving, length(f.regions),
            join(getindex.(f.regions, 1), " "), join(getindex.(f.regions, 2), " "), sum(r[1] * r[2] for r in f.regions) / n, join(getindex.(f.regions, 3), " "), sum(r[1] * r[3] for r in f.regions) / n, sum(r[1] * r[4] for r in f.regions) / n); end
    println(io, "\n1. K_t against followers anywhere (all stores together): median / 90 % / largest; share of the steps above 10; largest 90 % value of a single state"); L = Dict()
    for z in sizes
        for all_ in ("", "_all")
        l = [deserialize(joinpath(OUT, "loss_$(z)_$i$all_.jls")) for i in 1:4 if have("loss_$(z)_$i$all_.jls")]; isempty(l) && continue; M = reduce(vcat, l); println(io, "  $z: $(length(l)) states x $(size(l[1], 1)) steps", all_ == "" ? "" : " (added after the numbers above were seen)")
        for (j, nm) in enumerate(("one chain per store node, followers anywhere", "region + 2 hops, no common response", "  + 2 common", "  + 4 common", "  + 8 common")); v = M[:, j]; q90 = quantile(v, 0.9); L[z, (0, -1, 2, 4, 8)[j], all_] = q90; @printf(io, "    %-46s %-24s %5.1f %%  %.3g\n", nm, stat(v), 100mean(>(10), v), maximum(quantile(x[:, j], 0.9) for x in l)); end
        end
    end
    names = unique([match(r"_q\d+_(o\d_[a-z]+)_", f)[1] for f in files if startswith(f, "chains_n256")]); W = Dict(); file(z, i, q, nm) = "chains_$(z)_$(i)_q$(q)_$(nm)_$(THETA[q]).jls"
    println(io, "\n2. The draws. Shares of all draws; the far sum is needed when the bound does not decide. Pooled over the states")
    for nm in names, z in sizes, q in (2, 4, 8)
        c = [deserialize(joinpath(OUT, file(z, i, q, nm))) for i in 1:4 if have(file(z, i, q, nm))]; isempty(c) && continue
        b = sum(x.bins for x in c); w = mean(x.work for x in c); W[z, q, nm] = w; tb = vec(sum(b; dims=2)); weight = 2.0 .^ (1:NBIN)
        @printf(io, "  %s q %d %s (%d states, %d draws): evaluations per draw %.2f, decisions %.2f; undecided %.2e per decision; draws with a full sum %.2e; beyond the range of the bound %.1e; whole lines by full sums %d; listed %.2f and left %.0f far limits per step; moments taken %.3f per region and step\n", z, q, nm, length(c), tb[1], tb[2] / tb[1], tb[3] / tb[1], tb[4] / tb[3], tb[8] / tb[1], tb[11] / tb[1], tb[6],
            sum(b[9, :] .* weight) / sum(b[1, :] .* weight), sum(b[10, :] .* weight) / sum(b[1, :] .* weight), w[6] / length(F[z].regions) / F[z].T)
        println(io, "      by steps moved (2, 3-4, 5-8, ..., 257-512): undecided per decision ", join([@sprintf("%.1e", b[4, k] / b[3, k]) for k in 1:NBIN], " ")); println(io, "      mean bound at the point drawn                                          ", join([@sprintf("%.1e", b[7, k] / b[1, k]) for k in 1:NBIN], " "))
    end
    println(io, "\n3. Work per round, millions (limits x evaluations; a multiply-add of moments and small matrices counts as one). H36: limits touched x $EV0")
    @printf(io, "  %-34s %8s %8s %8s %8s %8s | %9s %8s | %s\n", "", "near", "list", "q^2", "full", "moments", "chains", "of H36", "directions (responses, common, followers, small, near) sum; of H36")
    for z in sizes
        f = F[z]; @printf(io, "  %-34s %50s %9.4g %8s | %.4g\n", "$z H36, followers anywhere", "|", bl(z) / 1e6, "1", (f.answers + f.step_factor) / 1e6)
        for nm in names, q in (2, 4, 8); haskey(W, (z, q, nm)) || continue; w = W[z, q, nm]; d = f.dirs[q]
            @printf(io, "  %-34s %8.4g %8.3g %8.3g %8.3g %8.3g | %9.4g %8.3f | (%s) %.4g; %.3f\n", "$z q $q $nm", (w[1:5] ./ 1e6)..., total(w) / 1e6, total(w) / bl(z), join((@sprintf("%.3g", x / 1e6) for x in d), ", "), sum(d) / 1e6, sum(d) / f.answers); end
    end
    for (t, a) in (("random reach r1", 1351), ("random reach r0.5", 2300)); @printf(io, "  n256 %-29s %50s %9.4g %8.3f\n", t, "|", a * EV0, a * EV0 * 1e6 / bl("n256")); end
    println(io, "  H36 counts all limits of a step, also the charge and release limits of the other stores, which a chain does not move. Without them H36 is ", join((@sprintf("%s %.4g", z, bl(z) * (F[z].moving + 2F[z].stores / F[z].nodes) / F[z].limits / 1e6) for z in sizes), ", "))
    println(io, "\n4. Work per store node and step (thousands), chains; with the directions; growth 76 -> 256")
    pn(z, x) = x / node(z) / 1e3; row(nm, v, g) = @printf(io, "  %-34s chains %s, growth %.2f; with directions %s, growth %.2f\n", nm, join((@sprintf("%.4g", x) for x in v), " "), v[3] / v[2], join((@sprintf("%.4g", x) for x in g), " "), g[3] / g[2])
    row("H36, followers anywhere", [pn(z, bl(z)) for z in sizes], [pn(z, bl(z) + F[z].answers) for z in sizes]); all3(q, nm) = all(z -> haskey(W, (z, q, nm)), sizes)
    for nm in names, q in (2, 4, 8); all3(q, nm) && row("q $q $nm", [pn(z, total(W[z, q, nm])) for z in sizes], [pn(z, total(W[z, q, nm]) + sum(F[z].dirs[q])) for z in sizes]); end
    println(io, "\n5. The rule at 256 nodes: chains at most 1/5 of followers anywhere; K_t at most 10 for 90 % of the steps; work per store node and step 76 -> 256 at most 1.5")
    for nm in names, q in (2, 4, 8)
        all3(q, nm) && haskey(L, ("n256", q, "")) || continue; a, k, g = total(W["n256", q, nm]) / bl("n256"), L["n256", q, ""], pn("n256", total(W["n256", q, nm])) / pn("n76", total(W["n76", q, nm])); g2 = (pn("n256", total(W["n256", q, nm]) + sum(F["n256"].dirs[q]))) / pn("n76", total(W["n76", q, nm]) + sum(F["n76"].dirs[q]))
        yes(x) = x ? "met" : "NOT met"; @printf(io, "  q %d %s: work %.3f %s; K_t %.3g %s; growth %.2f %s (%.2f with the directions): %s\n", q, nm, a, yes(a <= 0.2), k, yes(k <= 10), g, yes(g <= 1.5), g2, a <= 0.2 && k <= 10 && g <= 1.5 ? "WORTH BUILDING" : a > 1 / 3 || k > 10 ? "not worth it with this q" : "between")
    end
    println(io, "\n6. Beside the rule, 256 nodes: the same ratio against H36 without the limits that a chain does not move; and with q^2 counted once per step and line, as the script does it, not per evaluation")
    for nm in names, q in (2, 4, 8); all3(q, nm) || continue; f = F["n256"]; w = W["n256", q, nm]; u = total(w) - w[3] * (1 - 1 / EV0); m = bl("n256") * (f.moving + 2f.stores / f.nodes) / f.limits; @printf(io, "  q %d %s: %.3f of H36, %.3f without the limits not moved; q^2 once: %.3f, %.3f%s\n", q, nm, total(w) / bl("n256"), total(w) / m, u / bl("n256"), u / m, haskey(L, ("n256", q, "_all")) ? @sprintf("; K_t of all steps, 90 %%: %.3g", L["n256", q, "_all"]) : ""); end
end
function main(args)
    a = filter(z -> !occursin("=", z), args); o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); opt(k, v) = String(get(o, k, v)); mode = isempty(a) ? error("check, tune, run or report") : a[1]; qs = parse.(Int, split(opt("q", mode == "tune" ? "4" : "2,4,8"), ","))
    variants = [(parse(Int, v[1:1]), Symbol(v[2:end])) for v in split(opt("variants", "2region"), ",")]; mkpath(OUT)      # order of the moments, taken once per region or before every node
    mode == "check" && return check()
    mode == "tune" && return foreach(v -> (println("order $(v[1]), moments taken per $(v[2])"); tune(qs, v...)), variants)
    if mode == "run"
        for z in (any(startswith("n"), a) ? filter(startswith("n"), a) : ["n40", "n76", "n256"]), i in 1:parse(Int, opt("states", "4"))
            facts(z); t = @elapsed losses(z, i); println("$z state $i: K_t $(round(t; digits=1)) s"); flush(stdout)
            "allsteps" in args && z == "n256" && losses(z, i, 1)
            for (order, when) in variants, q in qs; t = @elapsed c = chains(z, i, q, order, when, THETA[q]); println("$z state $i q $q order $order per $when: work $(round(total(c.work) / 1e6; digits=1)) M, $(round(t; digits=1)) s"); flush(stdout); end
        end
    end
    open(report, joinpath(OUT, "report.txt"), "w"); print(read(joinpath(OUT, "report.txt"), String))
end
abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
