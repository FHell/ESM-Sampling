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

"Rows of a sparse matrix"
struct Rows; p::Vector{Int32}; i::Vector{Int32}; v::Vector{Float64}; end
"""
A of a system whose steps are all the same (local.jl), from the entries of one step: the matrix of the year read from memory costs more than the products with it. Step t: coordinates (t-1) nx + 1:t nx, limits
(t-1) mx + 1:t mx; then the levels, store by store, and their two limits each (`level_at`, `limit_at`). The sums run in the order of the coordinates and limits of the polytope, as they do in `Plan`, to the last bit;
in the last step level t+1 is level 1 and comes before level t: hence rows of its own.
"""
struct Year
    T::Int; nx::Int; mx::Int; ns::Int
    rows::NTuple{2,Rows}                                  # limits of a step before the last, of the last; coordinates 1:nx, nx + q: level t of store q, nx + ns + q: level t+1
    cols::Rows; now::Rows; next::Rows                     # limits of a step by coordinate, by level t, by level t+1
    top::Float64                                          # the level in its upper limit: -1 (`absolute`: 1)
    kept::Base.RefValue{Any}                              # the whole matrix, once somebody has asked for it (`entries`)
end
struct Plan
    P::Polytope
    S::Symbolic
    lperm::Vector{Int}                                   # position -> limit
    Ap::Vector{Int}; Ai::Vector{Int}; Av::Vector{Float64}   # rows of A in positions, coordinates ascending
    a0::Vector{Float64}; b::Vector{Float64}; bc::Vector{Float64}
    la::Vector{Int}; lb::Vector{Int}                     # limits touched by w_j
    asm_ptr::Vector{Int}; asm::Vector{Int}               # where a_a a_a' goes in the pattern of L
    offw::Vector{Int}; offd::Vector{Int}                 # storage of directions
    year::Union{Nothing,Year}                            # stands for Ap, Ai, Av, which are then made only if they are read (tests, scripts)
end
Plan(a...) = Plan(a..., nothing)
@inline Base.getproperty(p::Plan, s::Symbol) = (s === :Ap || s === :Ai || s === :Av) && getfield(p, :year) !== nothing ? getfield(entries(getfield(p, :year)), s) : getfield(p, s)
"Ap, Ai, Av of the whole year"
function entries(Y::Year)
    Y.kept[] === nothing || return Y.kept[]::@NamedTuple{Ap::Vector{Int}, Ai::Vector{Int}, Av::Vector{Float64}}
    T, nx, ns = Y.T, Y.nx, Y.ns; Ap = [1]; Ai = Int[]; Av = Float64[]; at(i, t) = i <= nx ? (t - 1) * nx + i : i <= nx + ns ? nx * T + (i - nx - 1) * T + t : nx * T + (i - nx - ns - 1) * T + mod1(t + 1, T)
    for t in 1:T; R = Y.rows[t == T ? 2 : 1]; for a in 1:Y.mx; for z in R.p[a]:R.p[a+1]-1; push!(Ai, at(R.i[z], t)); push!(Av, R.v[z]); end; push!(Ap, length(Ai) + 1); end; end
    for l in 1:ns*T, v in (1.0, Y.top); push!(Ai, nx * T + l); push!(Av, v); push!(Ap, length(Ai) + 1); end
    return Y.kept[] = (; Ap, Ai, Av)
end
"y = A x + a0 (nothing: 0)"
function rows!(y, Y::Year, x, nt, a0=nothing)
    T, nx, mx, ns = Y.T, Y.nx, Y.mx, Y.ns; nt = min(nt, T); L = nx * T; w = [zeros(nx + 2ns) for _ in 1:nt]; start(a) = a0 === nothing ? 0.0 : @inbounds a0[a]
    run_chunks(nt, T) do t, z
        c = w[z]; R = Y.rows[t == T ? 2 : 1]; o, ou = (t - 1) * nx, (t - 1) * mx; u = t == T ? 1 : t + 1
        @inbounds begin
            for i in 1:nx; c[i] = x[o+i]; end; for q in 1:ns; c[nx+q] = x[L+(q-1)*T+t]; c[nx+ns+q] = x[L+(q-1)*T+u]; end
            for a in 1:mx; s = start(ou + a); for p in R.p[a]:R.p[a+1]-1; s += R.v[p] * c[R.i[p]]; end; y[ou+a] = s; end
        end
    end
    run_chunks(min(nt, ns), ns) do q, _; @inbounds for t in 1:T; l = (q - 1) * T + t; a = mx * T + 2l - 1; y[a] = start(a) + x[L+l]; y[a+1] = start(a + 1) + Y.top * x[L+l]; end; end
    return y
end
"z = A'y"
function columns!(z, Y::Year, y, nt)
    T, nx, mx, ns = Y.T, Y.nx, Y.mx, Y.ns; L = nx * T
    run_chunks(min(nt, T), T) do t, _
        o, ou = (t - 1) * nx, (t - 1) * mx; on = t == 1 ? (T - 1) * mx : ou - mx; C = Y.cols
        @inbounds for j in 1:nx; s = 0.0; for p in C.p[j]:C.p[j+1]-1; s += C.v[p] * y[ou+C.i[p]]; end; z[o+j] = s; end
        @inbounds for q in 1:ns
            s = 0.0; for (R, b) in (t == 1 ? ((Y.now, ou), (Y.next, on)) : ((Y.next, on), (Y.now, ou))), p in R.p[q]:R.p[q+1]-1; s += R.v[p] * y[b+R.i[p]]; end
            l = (q - 1) * T + t; a = mx * T + 2l - 1; s += y[a]; z[L+l] = s + Y.top * y[a+1]
        end
    end
    return z
end
absolute(Y::Year) = (f(R) = Rows(R.p, R.i, abs.(R.v)); Year(Y.T, Y.nx, Y.mx, Y.ns, f.(Y.rows), f(Y.cols), f(Y.now), f(Y.next), 1.0, Ref{Any}(nothing)))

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
"The same from a sparse vector, by its entries only; ip, il: the inverses of pl.S.perm and pl.lperm."
function Shift(pl::Plan, w::SparseVector, ip, il)
    J, v = findnz(w); o = sortperm(ip[J]); D = Dict{Int,Float64}(); A = pl.P.A; for (j, h) in zip(J, v), z in nzrange(A, j); a = il[A.rowval[z]]; D[a] = get(D, a, 0.0) + A.nzval[z] * h; end
    a = sort!([p for (p, h) in D if h != 0]); i = ip[J][o]; return Shift(i, v[o], a, [D[p] for p in a], pl.b[a], dot(view(pl.bc, i), v[o]))
end
Shifts(pl::Plan, ws) = eltype(ws) <: SparseVector ? (ip = invperm(pl.S.perm); il = invperm(pl.lperm); Shift[Shift(pl, w, ip, il) for w in ws]) : Shift[Shift(pl, w) for w in ws]

mutable struct Work                                       # per task
    w::Vector{Float64}; d::Vector{Float64}; rho::Vector{Float64}
    evals::Int; draws::Int; terms::Int                    # evaluations of the line density, draws, limits x evaluations
    env::Envelope
    solve::Float64                                        # seconds spent on directions (the rest of a pass: draws and waiting)
end

abstract type Directions end                               # another set of directions than the full tree's: local.jl
mutable struct Chain
    pl::Plan
    k::Vector{Float64}; q::Vector{Float64}; p::Float64    # k and b + k per limit; p: their common value, 0 if they differ
    seed::UInt64; round::Int; pass::Int
    x::Vector{Float64}; u::Vector{Float64}; r::Vector{Float64}
    Mx::Vector{Float64}; Lx::Vector{Float64}; dropped::Vector{Bool}
    W::Vector{Float64}; D::Vector{Float64}; store::Bool
    ntask::Int; work::Vector{Work}; chunks::Vector{Vector{UnitRange{Int}}}
    shifts::Vector{Shift}; kept::Int; lost::Int                    # fixed directions; distances kept at round-off level (new_round!), pivots lost (factor!)
    head::Vector{Int}; slot::Vector{Int}; BW::Matrix{Float64}; BD::Matrix{Float64}   # directions computed several at a time (block!)
    subtrees::Vector{Int}; rest::Vector{Int}; rows::Vector{Vector{Float64}}          # rows of L factored side by side, then the others
    drift::Float64
    time::Vector{Float64}                                 # seconds: Gamma variables, factorisation, passes
    loc::Union{Nothing,Directions}
end

"The full tree, for a cost that is linear in the coordinates: it knows nothing of the kinks of the form without burning (real.jl), which needs LocalPlan.
k: one number, or one per limit (in the order of the polytope). shifts: fixed directions (coordinates of the polytope), one draw of each per round. store: keep all directions of a round (for more than one pass per round). ntask: threads; the result does not depend on it."
function Chain(pl::Plan, x0; k=8, seed=1, store=false, ntask=Threads.nthreads(), shifts=Vector{Float64}[])
    S = pl.S; n, m = length(pl.bc), length(pl.a0)
    x = x0[S.perm]
    ch = [Work(zeros(n), zeros(m), zeros(m), 0, 0, 0, Envelope(), 0.0) for _ in 1:ntask]
    c = diff(S.Lp); cost = [0.0 for _ in 1:n]; acc = float.(c)
    for j in 1:n; S.parent[j] != 0 && (acc[S.parent[j]] += acc[j]); end
    head, slot = store ? (zeros(Int, n), zeros(Int, n)) : paths(S); blocked = any(>(0), head); subtrees, rest = split_tree(S, ntask)
    for j in 1:n; cost[j] = 200 + (head[j] == 0 ? acc[j] : head[j] == j ? 2acc[j] : 0.0) + 8 * (pl.lb[j] - pl.la[j] + 1); end      # rough work of a direction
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
    C = Chain(pl, ks, q, all(==(q[1]), q) ? q[1] : 0.0, seed, 0, 0, x, zeros(m), zeros(m), zeros(length(S.Li)), zeros(length(S.Li)), zeros(Bool, n),
              store ? zeros(pl.offw[end]) : Float64[], store ? zeros(pl.offd[end]) : Float64[], store, ntask, ch, chunks, Shifts(pl, shifts), 0, 0,
              head, slot, zeros(NB, blocked ? n : 0), zeros(NB, blocked ? m : 0), subtrees, rest, [zeros(n) for _ in 1:ntask], 0.0, zeros(3), nothing)
    slack!(C.u, pl, x)
    minimum(C.u) > 0 || error("the start is not interior: smallest distance $(minimum(C.u))")
    return C
end

function slack!(u, pl::Plan, x, nt=1)
    pl.year === nothing || return rows!(u, pl.year, x, nt, pl.a0)
    Ap, Ai, Av = pl.Ap, pl.Ai, pl.Av
    @inbounds for a in eachindex(u)
        s = pl.a0[a]
        for q in Ap[a]:Ap[a+1]-1; s += Av[q] * x[Ai[q]]; end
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

"The same, every i for the task that is free next: for work of very different size. What f does must not depend on the task."
function run_free(f, nt, n)
    nt <= 1 && (for i in 1:n; f(i, 1); end; return); next = Threads.Atomic{Int}(1)
    @sync for t in 1:nt
        Threads.@spawn while (i = Threads.atomic_add!(next, 1)) <= n; f(i, t); end
    end
end

"M = A' diag(r^2 / (b+k)) A  in the pattern of L"
function assemble!(C::Chain)
    pl = C.pl; Mx = C.Mx
    Ap, Ai, Av = pl.Ap, pl.Ai, pl.Av
    fill!(Mx, 0.0)
    @inbounds for a in eachindex(C.r)
        h = C.r[a]^2 / C.q[a]; z = pl.asm_ptr[a]
        for q in Ap[a]:Ap[a+1]-1
            hv = h * Av[q]
            for p in q:Ap[a+1]-1; Mx[pl.asm[z]] += hv * Av[p]; z += 1; end
        end
    end
end

"""
Rows of L that can be factored side by side: disjoint subtrees of at most a (4 ntask)-th of the rows; the rest one after the other. A row needs
the rows and columns of its own subtree only, so the result does not depend on the split.
"""
function split_tree(S::Symbolic, ntask)
    n = length(S.parent); size_(j) = j - S.first[j] + 1; big(j) = size_(j) > max(n ÷ (4ntask), 200)
    (ntask == 1 || !any(big, 1:n)) && return Int[], collect(1:n)
    roots = [j for j in 1:n if !big(j) && (S.parent[j] == 0 || big(S.parent[j]))]
    return sort(roots; by=size_, rev=true), [j for j in 1:n if big(j)]
end

"M, then L (up-looking, by rows). more: adds to M in the pattern of L (gauss.jl)."
function factor!(C::Chain, more=nothing)
    assemble!(C); more === nothing || more(C.Mx); S = C.pl.S
    isempty(C.subtrees) && return factor_rows!(C, C.rest, C.rows[1])
    bad = Threads.Atomic{Int}(0); next = Threads.Atomic{Int}(1)
    @sync for t in 1:C.ntask
        Threads.@spawn while (i = Threads.atomic_add!(next, 1)) <= length(C.subtrees)
            j = C.subtrees[i]; Threads.atomic_add!(bad, factor_rows!(C, S.first[j]:j, C.rows[t]))
        end
    end
    return bad[] + factor_rows!(C, C.rest, C.rows[1])
end

factor_rows!(C::Chain, which, x) = factor_rows!(C.pl.S, C.Mx, C.Lx, C.dropped, which, x)
function factor_rows!(S::Symbolic, Mx, Lx, dropped, which, x)
    bad = 0
    @inbounds for k in which
        dg = d0 = Mx[S.Lp[k]]
        for q in S.Rp[k]:S.Rp[k+1]-1; x[S.Rj[q]] = Mx[S.Rpos[q]]; end
        for q in S.Rp[k]:S.Rp[k+1]-1
            j = S.Rj[q]; e = S.Rpos[q]
            l = dropped[j] ? 0.0 : x[j] / Lx[S.Lp[j]]; x[j] = 0.0
            @simd ivdep for p in S.Lp[j]+1:e-1; x[S.Li[p]] -= Lx[p] * l; end
            dg -= l * l; Lx[e] = l
        end
        # A pivot lost to round-off (distances of 1e-4 MW beside 1e4 MW, at b = 0): the rest of its column is noise too and would grow without
        # bound. The column is dropped (as interior-point codes do), which decouples the coordinate from its ancestors for this round. The
        # decision is a function of r alone: it costs speed, not exactness.
        dropped[k] = !(dg > 1e-12 * d0); dropped[k] && (bad += 1; dg = d0)
        Lx[S.Lp[k]] = sqrt(dg)
    end
    return bad
end

"w_j, column j of L^-T, on first[j]:j; written to w with offset o"
function column!(w, o, S::Symbolic, Lx, j)
    @inbounds begin
        w[o+j] = 1 / Lx[S.Lp[j]]
        for i in j-1:-1:S.first[j]
            s = 0.0
            for p in S.Lp[i]+1:S.Lp[i+1]-1
                r = S.Li[p]; r > j && break
                s += Lx[p] * w[o+r]
            end
            w[o+i] = -s / Lx[S.Lp[i]]
        end
    end
end

"w_j on first[j]:j (written to w at offset ow) and A w_j on la[j]:lb[j] (to d at offset od)."
function direction!(w, ow, d, od, pl::Plan, Lx, j)
    Ap, Ai, Av = pl.Ap, pl.Ai, pl.Av
    o = ow - pl.S.first[j] + 1; column!(w, o, pl.S, Lx, j)
    @inbounds begin
        oo = od - pl.la[j] + 1
        for a in pl.la[j]:pl.lb[j]
            s = 0.0
            for q in Ap[a]:Ap[a+1]-1
                i = Ai[q]; i > j && break
                s += Av[q] * w[o+i]
            end
            d[oo+a] = s
        end
    end
end

# Several directions in one sweep through L. The w_j of a path down the tree have nested ranges, so NB of them share one backward solve, which
# reads L once instead of NB times. All live blocks share one array: a block below a branch overwrites only rows of directions already drawn
# (those of its ancestors), as directions are drawn from the roots to the leaves.
const NB = 8
"head[j]: the first node of j's block (0: solved alone), slot[j]: its place in it. A path goes on to the child with the largest subtree."
function paths(S::Symbolic; small=100)
    n = length(S.parent); head = zeros(Int, n); slot = zeros(Int, n); size_(j) = j - S.first[j] + 1; heir = zeros(Int, n)
    for j in 1:n; p = S.parent[j]; p > 0 && (heir[p] == 0 || size_(j) > size_(heir[p])) && (heir[p] = j); end
    for j in n:-1:1
        size_(j) < small && continue
        p = S.parent[j]
        if p > 0 && heir[p] == j && slot[p] < NB && 2size_(j) > size_(head[p]); head[j] = head[p]; slot[j] = slot[p] + 1; else head[j] = j; slot[j] = 1; end
    end
    return head, slot
end

"Directions of the block with head h: w to BW[:, first[h]:h], A w to BD[:, la[h]:lb[h]]."
function block!(C::Chain, h)
    pl = C.pl; S = pl.S; Lx, BW, BD = C.Lx, C.BW, C.BD; f = S.first[h]
    Ap, Ai, Av = pl.Ap, pl.Ai, pl.Av
    @inbounds for i in h:-1:f
        Base.Cartesian.@nexprs 8 q -> (s_q = 0.0)
        for p in S.Lp[i]+1:S.Lp[i+1]-1
            r = S.Li[p]; r > h && break
            l = Lx[p]; o = NB * (r - 1)
            Base.Cartesian.@nexprs 8 q -> (s_q = muladd(l, BW[o+q], s_q))
        end
        v = -1 / Lx[S.Lp[i]]; o = NB * (i - 1)
        Base.Cartesian.@nexprs 8 q -> (BW[o+q] = v * s_q)
        C.head[i] == h && (BW[o+C.slot[i]] = -v)
    end
    @inbounds for a in pl.la[h]:pl.lb[h]
        Base.Cartesian.@nexprs 8 q -> (s_q = 0.0)
        for z in Ap[a]:Ap[a+1]-1
            i = Ai[z]; i > h && break
            l = Av[z]; o = NB * (i - 1)
            Base.Cartesian.@nexprs 8 q -> (s_q = muladd(l, BW[o+q], s_q))
        end
        o = NB * (a - 1)
        Base.Cartesian.@nexprs 8 q -> (BD[o+q] = s_q)
    end
end

"Direction j into the task's own vectors."
function fetch!(C::Chain, W::Work, j)
    h = C.head[j]
    h == 0 && return direction!(W.w, 0, W.d, 0, C.pl, C.Lx, j)
    h == j && block!(C, j)
    f = C.pl.S.first[j]; la = C.pl.la[j]; q = C.slot[j]
    @inbounds @simd for i in f:j; W.w[i-f+1] = C.BW[NB*(i-1)+q]; end
    @inbounds @simd for a in la:C.pl.lb[j]; W.d[a-la+1] = C.BD[NB*(a-1)+q]; end
    return
end

function move!(C::Chain, W::Work, j)
    pl = C.pl; f = pl.S.first[j]; la, lb = pl.la[j], pl.lb[j]; nl = lb - la + 1
    w, ow, d, od = C.store ? (C.W, pl.offw[j], C.D, pl.offd[j]) : (W.w, 0, W.d, 0)
    C.store || (t0 = time_ns(); fetch!(C, W, j); W.solve += 1e-9 * (time_ns() - t0))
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

"The distances from the coordinates: removes the round-off of the updates."
function refresh!(C::Chain)
    old = C.r; copyto!(old, C.u); slack!(C.u, C.pl, C.x, C.ntask); m = length(old); n = 64; kept = zeros(Int, n); drift = zeros(n); low = fill(Inf, n)      # r is drawn anew after this
    run_chunks(C.ntask, n) do i, _
        k = 0; d = 0.0; l = Inf
        @inbounds for a in (m*(i-1))÷n+1:(m*i)÷n             # at b = 0 a distance can be as small as the round-off: keep the updated value
            C.u[a] <= 0 && old[a] < 1e-7 && (C.u[a] = old[a]; k += 1); d = max(d, abs(C.u[a] - old[a]) / old[a]); l = min(l, C.u[a])
        end
        kept[i] = k; drift[i] = d; low[i] = l
    end
    C.kept += sum(kept); C.drift = max(C.drift, maximum(drift)); minimum(low) > 0 || error("a distance is not positive after recomputation: $(minimum(low))")
end

function new_round!(C::Chain)
    C.round += 1; C.pass = 0
    C.round > 1 && refresh!(C)
    C.time[1] += @elapsed (foreach(i -> shift!(C, i), eachindex(C.shifts)); draw_r!(C))
    C.loc === nothing || return C                          # its factors belong to its pass
    C.time[2] += @elapsed (C.lost += factor!(C); C.store && run_chunks((j, _) -> direction!(C.W, C.pl.offw[j], C.D, C.pl.offd[j], C.pl, C.Lx, j), C.ntask, length(C.x)))
    return C
end

"Every level once, from the roots to the leaves."
function pass!(C::Chain)
    C.pass += 1
    C.loc === nothing || (C.time[3] += @elapsed local_pass!(C, C.loc); return C)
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
