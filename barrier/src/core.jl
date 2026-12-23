# The sampler for pi(x) ~ exp(-beta c.x) prod_a u_a(x)^b_a on u(x) = A x + a0 >= 0 (docs/barrier_test.md §1). Knows nothing else.
#
# Round: r_a ~ Gamma(k, rate u_a); then passes of heat baths for pi_r(x) ~ exp(-(beta c + A'r).x) prod u_a^(b_a+k) along w_j, the columns
# of L^-T, LL' = M = sum_a (b_a+k)/v_a^2 a_a a_a', v_a = (b_a+k)/r_a. The w_j depend on r alone.
# Storage: coordinates in postorder of the elimination tree, limits sorted by their deepest coordinate. Then w_j lives on the contiguous
# range first[j]:j and A w_j on the contiguous range la[j]:lb[j], and directions of one depth have disjoint ranges.

struct Polytope
    A::SparseMatrixCSC{Float64,Int}   # limits x coordinates
    a0::Vector{Float64}
    c::Vector{Float64}
    b::Vector{Float64}
    beta::Float64
end
ncoord(P::Polytope) = size(P.A, 2)
nlimit(P::Polytope) = size(P.A, 1)
slacks(P::Polytope, x) = P.A * x .+ P.a0

struct Plan
    P::Polytope
    S::Symbolic
    lperm::Vector{Int}                                   # position -> limit
    Ap::Vector{Int}; Ai::Vector{Int}; Av::Vector{Float64}   # rows of A in positions, coordinates ascending
    a0::Vector{Float64}; b::Vector{Float64}; bc::Vector{Float64}
    la::Vector{Int}; lb::Vector{Int}                     # limits touched by w_j
    asm_ptr::Vector{Int}; asm::Vector{Int}               # where a_a a_a' goes in the pattern of L
    offw::Vector{Int}; offd::Vector{Int}                 # storage of directions
end

function Plan(P::Polytope; order=min_degree(coordinate_graph(P.A)))
    n, m = ncoord(P), nlimit(P)
    adj = coordinate_graph(P.A); S = analyse(adj, order); ip = invperm(S.perm)
    At = sparse(P.A')
    all(diff(At.colptr) .> 0) || error("a limit without coordinates")
    minpos = [minimum(ip[i] for i in view(At.rowval, nzrange(At, a))) for a in 1:m]
    lperm = sortperm(minpos)
    Ap = [1]; Ai = Int[]; Av = Float64[]
    for a in lperm
        rg = nzrange(At, a); q = sort(collect(rg); by=p -> ip[At.rowval[p]])
        append!(Ai, ip[At.rowval[q]]); append!(Av, At.nzval[q]); push!(Ap, length(Ai) + 1)
    end
    mp = minpos[lperm]
    la = [searchsortedfirst(mp, S.first[j]) for j in 1:n]; lb = [searchsortedlast(mp, j) for j in 1:n]
    asm_ptr = [1]; asm = Int[]
    for a in 1:m
        for q in Ap[a]:Ap[a+1]-1, p in q:Ap[a+1]-1       # column Ai[q], row Ai[p]
            j, i = Ai[q], Ai[p]
            push!(asm, S.Lp[j] - 1 + searchsortedfirst(view(S.Li, S.Lp[j]:S.Lp[j+1]-1), i))
        end
        push!(asm_ptr, length(asm) + 1)
    end
    offw = cumsum(vcat(0, [j - S.first[j] + 1 for j in 1:n])); offd = cumsum(vcat(0, max.(lb .- la .+ 1, 0)))
    return Plan(P, S, lperm, Ap, Ai, Av, P.a0[lperm], P.b[lperm], P.beta .* P.c[S.perm], la, lb, asm_ptr, asm, offw, offd)
end

"""
A fixed direction, independent of the state and of r: here the shift of one store's whole level path. Its draw is one for pi itself (exponents
b_a, r not held), so it is made at the start of a round, before r is drawn anew: a heat bath of pi, exact for every b >= 0.
"""
struct Shift
    i::Vector{Int}; w::Vector{Float64}                    # coordinates (positions)
    a::Vector{Int}; d::Vector{Float64}                    # limits it changes (positions)
    q::Vector{Float64}; s::Float64                        # their exponents b_a; beta c.w
end
function Shift(pl::Plan, w)
    P = pl.P; d = (P.A * w)[pl.lperm]; wp = w[pl.S.perm]; i = findall(!=(0.0), wp); a = findall(!=(0.0), d)
    return Shift(i, wp[i], a, d[a], pl.b[a], dot(pl.bc, wp))
end

mutable struct Work                                       # per task
    w::Vector{Float64}; d::Vector{Float64}; rho::Vector{Float64}
    evals::Int; draws::Int; terms::Int                    # evaluations of the line density, draws, limits x evaluations
    env::Envelope
end

mutable struct Chain
    pl::Plan
    k::Vector{Float64}; q::Vector{Float64}; p::Float64    # k and b + k per limit; p: their common value, 0 if they differ
    seed::UInt64; round::Int; pass::Int
    x::Vector{Float64}; u::Vector{Float64}; r::Vector{Float64}
    Mx::Vector{Float64}; Lx::Vector{Float64}; row::Vector{Float64}; dropped::Vector{Bool}
    W::Vector{Float64}; D::Vector{Float64}; store::Bool
    ntask::Int; work::Vector{Work}; chunks::Vector{Vector{UnitRange{Int}}}
    shifts::Vector{Shift}; kept::Int; lost::Int                    # fixed directions; distances kept at round-off level (new_round!), pivots lost (factor!)
    drift::Float64
    time::Vector{Float64}                                 # seconds: Gamma variables, factorisation, passes
end

"k: one number, or one per limit (in the order of the polytope). shifts: fixed directions (coordinates of the polytope), one draw of each per round. store: keep all directions of a round (for more than one pass per round). ntask: threads; the result does not depend on it."
function Chain(pl::Plan, x0; k=8, seed=1, store=false, ntask=Threads.nthreads(), shifts=Vector{Float64}[])
    S = pl.S; n, m = length(pl.bc), length(pl.a0)
    x = x0[S.perm]
    ch = [Work(zeros(n), zeros(m), zeros(m), 0, 0, 0, Envelope()) for _ in 1:ntask]
    c = diff(S.Lp); cost = [0.0 for _ in 1:n]; acc = float.(c)
    for j in 1:n; S.parent[j] != 0 && (acc[S.parent[j]] += acc[j]); end
    for j in 1:n; cost[j] = 200 + acc[j] + 8 * (pl.lb[j] - pl.la[j] + 1); end      # rough work of a direction
    chunks = map(S.levels) do lev
        tot = sum(cost[lev]); nt = clamp(ceil(Int, tot / 2e4), 1, min(ntask, length(lev)))
        out = UnitRange{Int}[]; a = 1; s = 0.0
        for i in eachindex(lev)
            s += cost[lev[i]]
            if (s >= tot * (length(out) + 1) / nt && length(out) < nt - 1) || i == length(lev); push!(out, a:i); a = i + 1; end
        end
        out
    end
    ks = k isa Number ? fill(float(k), m) : float.(k)[pl.lperm]; q = pl.b .+ ks
    C = Chain(pl, ks, q, all(==(q[1]), q) ? q[1] : 0.0, seed, 0, 0, x, zeros(m), zeros(m), zeros(length(S.Li)), zeros(length(S.Li)), zeros(n), zeros(Bool, n),
              store ? zeros(pl.offw[end]) : Float64[], store ? zeros(pl.offd[end]) : Float64[], store, ntask, ch, chunks, [Shift(pl, w) for w in shifts], 0, 0, 0.0, zeros(3))
    slack!(C.u, pl, x)
    minimum(C.u) > 0 || error("the start is not interior: smallest distance $(minimum(C.u))")
    return C
end

function slack!(u, pl::Plan, x)
    @inbounds for a in eachindex(u)
        s = pl.a0[a]
        for q in pl.Ap[a]:pl.Ap[a+1]-1; s += pl.Av[q] * x[pl.Ai[q]]; end
        u[a] = s
    end
    return u
end

coordinates(C::Chain) = (x = similar(C.x); x[C.pl.S.perm] .= C.x; x)
"distances in the order of the polytope's limits"
distances(C::Chain) = (u = similar(C.u); u[C.pl.lperm] .= C.u; u)

# ---- step 1

const GAMMA_CHUNK = 512
function draw_r!(C::Chain)
    m = length(C.u); nc = cld(m, GAMMA_CHUNK)
    run_chunks(min(C.ntask, cld(nc, 8)), nc) do i, _
        rng = keyed(C.seed, C.round, 0, i)
        @inbounds for a in (i-1)*GAMMA_CHUNK+1:min(i * GAMMA_CHUNK, m); C.r[a] = rand_gamma(rng, C.k[a]) / C.u[a]; end
    end
end

"f(i, task) for i in 1:n on nt tasks, contiguous blocks."
function run_chunks(f, nt, n)
    nt <= 1 && (for i in 1:n; f(i, 1); end; return)
    @sync for t in 1:nt
        Threads.@spawn for i in (n*(t-1))÷nt+1:(n*t)÷nt; f(i, t); end
    end
end

"M = A' diag(r^2 / (b+k)) A  in the pattern of L"
function assemble!(C::Chain)
    pl = C.pl; Mx = C.Mx
    fill!(Mx, 0.0)
    @inbounds for a in eachindex(C.r)
        h = C.r[a]^2 / C.q[a]; z = pl.asm_ptr[a]
        for q in pl.Ap[a]:pl.Ap[a+1]-1
            hv = h * pl.Av[q]
            for p in q:pl.Ap[a+1]-1; Mx[pl.asm[z]] += hv * pl.Av[p]; z += 1; end
        end
    end
end

"M, then L (up-looking, by rows)"
function factor!(C::Chain)
    assemble!(C); S = C.pl.S; Mx, Lx, x = C.Mx, C.Lx, C.row
    bad = 0
    @inbounds for k in eachindex(C.row)
        dg = d0 = Mx[S.Lp[k]]
        for q in S.Rp[k]:S.Rp[k+1]-1; x[S.Rj[q]] = Mx[S.Rpos[q]]; end
        for q in S.Rp[k]:S.Rp[k+1]-1
            j = S.Rj[q]; e = S.Rpos[q]
            l = C.dropped[j] ? 0.0 : x[j] / Lx[S.Lp[j]]; x[j] = 0.0
            @simd ivdep for p in S.Lp[j]+1:e-1; x[S.Li[p]] -= Lx[p] * l; end
            dg -= l * l; Lx[e] = l
        end
        # A pivot lost to round-off (distances of 1e-4 MW beside 1e4 MW, at b = 0): the rest of its column is noise too and would grow without
        # bound. The column is dropped (as interior-point codes do), which decouples the coordinate from its ancestors for this round. The
        # decision is a function of r alone: it costs speed, not exactness.
        C.dropped[k] = !(dg > 1e-12 * d0); C.dropped[k] && (bad += 1; dg = d0)
        Lx[S.Lp[k]] = sqrt(dg)
    end
    return bad
end

"w_j on first[j]:j (written to w at offset ow) and A w_j on la[j]:lb[j] (to d at offset od)."
function direction!(w, ow, d, od, pl::Plan, Lx, j)
    S = pl.S; f = S.first[j]; o = ow - f + 1
    @inbounds begin
        w[o+j] = 1 / Lx[S.Lp[j]]
        for i in j-1:-1:f
            s = 0.0
            for p in S.Lp[i]+1:S.Lp[i+1]-1
                r = S.Li[p]; r > j && break
                s += Lx[p] * w[o+r]
            end
            w[o+i] = -s / Lx[S.Lp[i]]
        end
        oo = od - pl.la[j] + 1
        for a in pl.la[j]:pl.lb[j]
            s = 0.0
            for q in pl.Ap[a]:pl.Ap[a+1]-1
                i = pl.Ai[q]; i > j && break
                s += pl.Av[q] * w[o+i]
            end
            d[oo+a] = s
        end
    end
end

function move!(C::Chain, W::Work, j)
    pl = C.pl; f = pl.S.first[j]; la, lb = pl.la[j], pl.lb[j]; nl = lb - la + 1
    w, ow, d, od = C.store ? (C.W, pl.offw[j], C.D, pl.offd[j]) : (W.w, 0, W.d, 0)
    C.store || direction!(w, ow, d, od, pl, C.Lx, j)
    s = 0.0
    @inbounds @simd for i in 0:j-f; s += pl.bc[f+i] * w[ow+1+i]; end
    @inbounds @simd for i in 0:nl-1; s += C.r[la+i] * d[od+1+i]; W.rho[1+i] = d[od+1+i] / C.u[la+i]; end
    rng = keyed(C.seed, C.round, C.pass, j)
    t, ev = draw_line!(rng, W.env, W.rho, nl, C.p, C.q, la - 1, s)
    W.evals += ev; W.draws += 1; W.terms += ev * nl
    @inbounds @simd for i in 0:j-f; C.x[f+i] += t * w[ow+1+i]; end
    @inbounds @simd for i in 0:nl-1; C.u[la+i] += t * d[od+1+i]; end
    return
end

"Heat bath of pi along fixed direction i."
function shift!(C::Chain, i)
    Z = C.shifts[i]; W = C.work[1]; nl = length(Z.a); rng = keyed(C.seed, C.round, 1 << 30, i)
    @inbounds for j in 1:nl; W.rho[j] = Z.d[j] / C.u[Z.a[j]]; end
    if all(==(0.0), Z.q)                                  # exp(-s t) on an interval
        rho = @view W.rho[1:nl]; up, dn = maximum(rho), minimum(rho)
        lo = up > 0 ? -1 / up : -Inf; hi = dn < 0 ? -1 / dn : Inf
        t = lo
        while !(lo < t < hi); t = trunc_exp(1 - rand(rng), -Z.s, lo, hi); end
    else
        t, _ = draw_line!(rng, W.env, W.rho, nl, 0.0, Z.q, 0, Z.s)
    end
    @inbounds for j in eachindex(Z.i); C.x[Z.i[j]] += t * Z.w[j]; end
    @inbounds for j in 1:nl; C.u[Z.a[j]] += t * Z.d[j]; end
    return t
end

function new_round!(C::Chain)
    C.round += 1; C.pass = 0
    if C.round > 1                                        # remove the round-off of the updates
        old = copy(C.u); slack!(C.u, C.pl, C.x)
        for a in eachindex(old)                           # at b = 0 a distance can be as small as the round-off: keep the updated value
            C.u[a] <= 0 && old[a] < 1e-7 && (C.u[a] = old[a]; C.kept += 1)
        end
        C.drift = max(C.drift, maximum(abs(C.u[a] - old[a]) / old[a] for a in eachindex(old)))
        minimum(C.u) > 0 || error("a distance is not positive after recomputation: $(minimum(C.u))")
    end
    C.time[1] += @elapsed (foreach(i -> shift!(C, i), eachindex(C.shifts)); draw_r!(C))
    C.time[2] += @elapsed (C.lost += factor!(C); C.store && run_chunks((j, _) -> direction!(C.W, C.pl.offw[j], C.D, C.pl.offd[j], C.pl, C.Lx, j), C.ntask, length(C.x)))
    return C
end

"Every level once, from the roots to the leaves."
function pass!(C::Chain)
    C.pass += 1
    C.time[3] += @elapsed for l in eachindex(C.chunks)
        lev = C.pl.S.levels[l]; ch = C.chunks[l]
        if length(ch) == 1
            for j in lev; move!(C, C.work[1], j); end
        else
            @sync for (t, rg) in enumerate(ch)
                Threads.@spawn for i in rg; move!(C, C.work[t], lev[i]); end
            end
        end
    end
    return C
end

"One pass, preceded by a new round every `npass` passes."
step!(C::Chain, npass) = ((C.round == 0 || C.pass >= npass) && new_round!(C); pass!(C))
