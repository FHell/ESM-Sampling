# Rung R5: a meshed L x L grid at one step, DC flow. State: unit outputs x, potentials th, flows f with
#   L th = injections (sum x - load at every node),  f = b (th_from - th_to),  |f| <= F.
# Moves (every one a Gibbs draw along a one-parameter family with constant Jacobian or the tilt's):
#   pair   exchange between the two units of a node (no flows change)
#   bump   potential of one node shifted; the node's and its neighbours' units close (the loop smoother), O(1)
#   gcell  tilt exchange E between the two halves of a rectangle (bisection, offsets in quarters); potentials follow
#          th += G dp with a FIXED linear operator G: the global solve for large cells, else the Dirichlet solve on the
#          cell plus a halo, the leak into the ring around the domain taken by the ring nodes' units (each node by its
#          own tilt). Triangular map: log-Jacobian = sum over tilt groups.
#   gprice gcell with every line within eps of its limit held fixed: its end potentials move together and its end
#          nodes are followers (they absorb the multiplier), no other line may come within eps (so the set is
#          unchanged along the move: reversible).
#   gadd   the additive control: every unit of a half by E/m, same operator and followers (nearest wall).

struct GridSys
    L::Int
    N::Int
    lfrom::Vector{Int}
    lto::Vector{Int}
    b::Vector{Float64}
    F::Float64
    adj::Vector{Vector{Tuple{Int,Int}}}   # per node: (neighbour, line)
    lap::SparseMatrixCSC{Float64,Int}
    ucost::Vector{Float64}                # 2 units per node: units 2n-1, 2n
    hi::Float64
    load::Float64
end

nnodes_(s::GridSys) = s.N
gunits(n) = (2n - 1, 2n)

function GridSys(L; F=Inf, seed=1, hi=2.0, load=1.0, spread=0.5)
    rng = Xoshiro(4000 + seed)
    N = L^2
    lf = Int[]
    lt = Int[]
    for c in 1:L, r in 1:L
        n = (c - 1) * L + r
        r < L && (push!(lf, n); push!(lt, n + 1))
        c < L && (push!(lf, n); push!(lt, n + L))
    end
    b = [exp(spread * randn(rng)) for _ in lf]
    adj = [Tuple{Int,Int}[] for _ in 1:N]
    for l in eachindex(lf)
        push!(adj[lf[l]], (lt[l], l))
        push!(adj[lt[l]], (lf[l], l))
    end
    I = vcat(lf, lt, lf, lt)
    J = vcat(lf, lt, lt, lf)
    V = vcat(b, b, -b, -b)
    lap = sparse(I, J, V, N, N)
    c = rand(rng, 2N)
    return GridSys(L, N, lf, lt, b, F, adj, lap, c, hi, load)
end

with_F(s::GridSys, F) = GridSys(s.L, s.N, s.lfrom, s.lto, s.b, F, s.adj, s.lap, s.ucost, s.hi, s.load)

struct GridState
    x::Vector{Float64}
    th::Vector{Float64}
    f::Vector{Float64}
end
Base.copy(a::GridState) = GridState(copy(a.x), copy(a.th), copy(a.f))

function cost(s::GridSys, st::GridState)
    c = 0.0
    @inbounds for u in eachindex(st.x)
        c += s.ucost[u] * st.x[u]
    end
    return c
end

function violation(s::GridSys, st::GridState)
    inj = [st.x[2n-1] + st.x[2n] - s.load for n in 1:s.N]
    v = 0.0
    for l in eachindex(s.b)
        f = s.b[l] * (st.th[s.lfrom[l]] - st.th[s.lto[l]])
        v = max(v, abs(f - st.f[l]), abs(st.f[l]) - s.F)
        inj[s.lfrom[l]] -= st.f[l]
        inj[s.lto[l]] += st.f[l]
    end
    v = max(v, maximum(abs, inj))
    for x in st.x
        v = max(v, -x, x - s.hi)
    end
    return v
end

# ---- LP ----
function grid_lp(s::GridSys, obj; margin=0.0)
    lock(LP_LOCK) do
        m = Model(HiGHS.Optimizer)
        set_silent(m)
        set_attribute(m, "threads", 1)
        δ = margin
        @variable(m, δ <= x[u=1:2s.N] <= s.hi - δ)
        @variable(m, th[1:s.N])
        fix(th[1], 0.0)
        @expression(m, f[l=1:length(s.b)], s.b[l] * (th[s.lfrom[l]] - th[s.lto[l]]))
        if isfinite(s.F)
            Fm = s.F - min(margin, 0.5s.F)
            @constraint(m, [l = 1:length(s.b)], -Fm <= f[l] <= Fm)
        end
        @constraint(m, [n = 1:s.N], x[2n-1] + x[2n] - s.load == sum(s.b[l] * (th[n] - th[k]) for (k, l) in s.adj[n]))
        @objective(m, Min, obj(x, th, f))
        optimize!(m)
        termination_status(m) == MOI.OPTIMAL || return nothing
        t = value.(th)
        return GridState(value.(x), t, [s.b[l] * (t[s.lfrom[l]] - t[s.lto[l]]) for l in eachindex(s.b)])
    end
end

grid_costobj(s) = (x, th, f) -> sum(s.ucost[u] * x[u] for u in 1:2s.N)
function lp_optimum(s::GridSys)
    st = grid_lp(s, grid_costobj(s))
    return st, cost(s, st)
end
binding_fraction(s::GridSys, st::GridState; tol=1e-6) = count(f -> abs(f) >= s.F - tol, st.f) / length(st.f)

"Line limit F (uniform) such that about `frac` of the lines bind at the LP optimum (bisection)."
function cap_for(s::GridSys, frac)
    a = grid_lp(s, grid_costobj(s))
    lo, hi = 0.0, maximum(abs, a.f)
    for _ in 1:14
        m = (lo + hi) / 2
        sm = with_F(s, m)
        st = grid_lp(sm, grid_costobj(sm))
        (st === nothing || binding_fraction(sm, st) > frac) ? (lo = m) : (hi = m)
    end
    return hi
end

const GRID_CAPS = Dict{Tuple{Int,Int,String},Float64}()

"`cap_for`, kept in a file (14 LPs per size)."
function cached_cap(s, frac, key; dir=joinpath("results", "ladder", "caps"))
    path = joinpath(dir, key * ".toml")
    isfile(path) && return TOML.parsefile(path)["F"]
    F = cap_for(s, frac)
    mkpath(dir)
    st = grid_lp(with_F(s, F), grid_costobj(s))
    open(io -> TOML.print(io, Dict("F" => F, "binding" => binding_fraction(with_F(s, F), st))), path, "w")
    return F
end

"R5 rung: variant slack, b05 or b20 (about 5 % / 20 % of the lines bind at the LP optimum)."
struct GridRung
    sys::GridSys
    name::String
    variant::String
    n::Int
    beta::Float64
    obs::Vector{String}
end

function grid_rung(N, variant; seed=1, beta=10.0)
    L = round(Int, sqrt(N))
    L^2 == N || error("R5: N must be a square")
    s = GridSys(L; seed)
    if variant != "slack"
        frac = variant == "b05" ? 0.05 : variant == "b20" ? 0.20 : error("variant $variant")
        F = lock(LP_LOCK) do
            get!(GRID_CAPS, (L, seed, variant)) do
                cached_cap(s, frac, "L$(L)_seed$(seed)_$(variant)")
            end
        end
        s = with_F(s, F)
    end
    return GridRung(s, "R5", variant, N, beta, ["left-half net export", "top-half net export", "cost"])
end

function observe!(out, r::GridRung, st::GridState)
    s = r.sys
    L = s.L
    a = 0.0
    b = 0.0
    @inbounds for c in 1:L, row in 1:L
        n = (c - 1) * L + row
        inj = st.x[2n-1] + st.x[2n] - s.load
        c <= L ÷ 2 && (a += inj)
        row <= L ÷ 2 && (b += inj)
    end
    out[1] = a
    out[2] = b
    out[3] = cost(s, st)
    return out
end

"Starts: the left-right export pushed to its two extremes."
function far_starts(r::GridRung)
    s = r.sys
    left(x) = sum(x[2n-1] + x[2n] - s.load for n in 1:(s.L÷2)*s.L)
    a = grid_lp(s, (x, th, f) -> -left(x) + 1e-3 * sum(s.ucost[u] * x[u] for u in 1:2s.N); margin=0.02)
    b = grid_lp(s, (x, th, f) -> left(x) + 1e-3 * sum(s.ucost[u] * x[u] for u in 1:2s.N); margin=0.02)
    return a, b
end

near_start(r::GridRung, δ) = grid_lp(r.sys, grid_costobj(r.sys); margin=δ)

# ---- smoother ----

"x[u] += k[u] D for the listed units: the exact truncated-exponential draw of D within [lo, hi] and the unit boxes."
@inline function line_draw!(rng, s::GridSys, x, ids, ks, n, lo, hi, β)
    g = 0.0
    @inbounds for i in 1:n
        u, k = ids[i], ks[i]
        a, b = -x[u] / k, (s.hi - x[u]) / k
        lo = max(lo, min(a, b))
        hi = min(hi, max(a, b))
        g += s.ucost[u] * k
    end
    (hi > lo && lo <= 0 <= hi) || return 0.0
    D = trunc_exp(rng, β * g, lo, hi)
    @inbounds for i in 1:n
        x[ids[i]] += ks[i] * D
    end
    return D
end

function sweep_gpair!(rng, s::GridSys, st::GridState, β)
    x = st.x
    @inbounds for n in 1:s.N
        a, b = gunits(n)
        lo = max(-x[a], x[b] - s.hi)
        hi = min(s.hi - x[a], x[b])
        hi > lo || continue
        D = trunc_exp(rng, β * (s.ucost[a] - s.ucost[b]), lo, hi)
        x[a] += D
        x[b] -= D
    end
    return
end

"th[k] += D: injections of k and its neighbours change; one random unit of each takes it."
function move_bump!(rng, s::GridSys, st::GridState, k, β, ids, ks)
    nb = s.adj[k]
    lo, hi = -Inf, Inf
    deg = 0.0
    n = 1
    for (j, l) in nb
        bl = s.b[l]
        deg += bl
        ids[n+=1] = 2j - rand(rng, 0:1)
        ks[n] = -bl
        if isfinite(s.F)
            sg = s.lfrom[l] == k ? 1.0 : -1.0          # f_l changes by sg bl D
            a, c = (-s.F - st.f[l]) / (sg * bl), (s.F - st.f[l]) / (sg * bl)
            lo = max(lo, min(a, c))
            hi = min(hi, max(a, c))
        end
    end
    ids[1] = 2k - rand(rng, 0:1)
    ks[1] = deg
    D = line_draw!(rng, s, st.x, ids, ks, n, lo, hi, β)
    D == 0 && return
    st.th[k] += D
    for (j, l) in nb
        st.f[l] += (s.lfrom[l] == k ? 1.0 : -1.0) * s.b[l] * D
    end
    return
end

function sweep_bump!(rng, s::GridSys, st::GridState, β)
    ids = zeros(Int, 8)
    ks = zeros(8)
    for _ in 1:s.N
        move_bump!(rng, s, st, rand(rng, 1:s.N), β, ids, ks)
    end
    return
end

# ---- coarse cells ----

"A fixed linear operator dp -> dth on a domain, plus the sets the move touches."
struct CellOp
    A::Vector{Int}                 # nodes of the raised half that are in its tilt group
    B::Vector{Int}
    D::Vector{Int}                 # solve domain
    follow::Vector{Int}            # follower nodes (ring, and ends of held lines)
    lines::Vector{Int}             # lines whose flow can change
    held::Vector{Int}              # lines held fixed
    # solve: y = G \ (P' dp_D),  dth_D = P y
    red::Vector{Int}               # per domain node: reduced unknown (0: dth = 0)
    nred::Int
    Ginv::Union{Nothing,Matrix{Float64}}
    fac::Union{Nothing,SparseArrays.CHOLMOD.Factor{Float64,Int}}
    global_::Bool
    pos::Dict{Int,Int}             # node -> index in D
end

"""
The operator of the cell with halves A, B (node lists): domain = dilation of their rectangle by `halo` (the whole
grid if `global_`), `held` lines held (their ends move together, and are followers).
"""
function cell_op(s::GridSys, A, B, rect, halo, global_, held::Vector{Int})
    L = s.L
    r1, r2, c1, c2 = rect
    D = if global_
        collect(1:s.N)
    else
        [(c - 1) * L + r for c in max(1, c1 - halo):min(L, c2 + halo) for r in max(1, r1 - halo):min(L, r2 + halo)]
    end
    length(D) == s.N && (global_ = true)
    pos = Dict(n => i for (i, n) in enumerate(D))
    # union-find over the held lines; index 0 = grounded (outside the domain)
    par = collect(0:length(D))             # par[i+1]: parent of domain index i
    find(i) = (while par[i+1] != i
                   par[i+1] = par[par[i+1]+1]
                   i = par[i+1]
               end; i)
    function unite(i, j)
        a, b = find(i), find(j)
        a == b && return
        a, b = minmax(a, b)
        par[b+1] = a
    end
    ends = Set{Int}()
    hd = Int[]
    for l in held
        i, j = get(pos, s.lfrom[l], 0), get(pos, s.lto[l], 0)
        (i == 0 && j == 0) && continue
        unite(i, j)
        push!(hd, l)
        i != 0 && push!(ends, s.lfrom[l])
        j != 0 && push!(ends, s.lto[l])
    end
    global_ && unite(0, 1)                 # ground node 1 (zero-sum dp)
    roots = Dict{Int,Int}()
    red = zeros(Int, length(D))
    for i in 1:length(D)
        r = find(i)
        r == 0 && continue
        red[i] = get!(roots, r, length(roots) + 1)
    end
    nred = length(roots)
    Ginv = nothing
    fac = nothing
    I = Int[]
    J = Int[]
    V = Float64[]
    lines = Int[]
    ring = Set{Int}()
    seen = Set{Int}()
    for n in D, (k, l) in s.adj[n]
        i = pos[n]
        if red[i] != 0
            push!(I, red[i]); push!(J, red[i]); push!(V, s.b[l])
            kk = get(pos, k, 0)
            kk != 0 && red[kk] != 0 && (push!(I, red[i]); push!(J, red[kk]); push!(V, -s.b[l]))
        end
        haskey(pos, k) || push!(ring, k)
        if !(l in seen)
            push!(seen, l)
            l in hd || push!(lines, l)
        end
    end
    if nred > 0
        M = sparse(I, J, V, nred, nred)
        if nred <= 150
            Ginv = inv(Symmetric(Matrix(M)))
        else
            fac = cholesky(Symmetric(M))
        end
    end
    follow = sort!(collect(union(ring, ends)))
    Ag = [n for n in A if !(n in ends)]
    Bg = [n for n in B if !(n in ends)]
    return CellOp(Ag, Bg, D, follow, lines, hd, red, nred, Ginv, fac, global_, pos)
end

mutable struct GridWork
    dp::Vector{Float64}        # per node, zero outside the current move
    dth::Vector{Float64}       # per node
    rhs::Vector{Float64}
    sol::Vector{Float64}
end
GridWork(N) = GridWork(zeros(N), zeros(N), zeros(N), zeros(N))

"Potentials of the injection change `w.dp` (nonzero only on the group nodes): w.dth on the domain."
function solve_cell!(w::GridWork, op::CellOp)
    nred = op.nred
    rhs = view(w.rhs, 1:nred)
    fill!(rhs, 0.0)
    @inbounds for (i, n) in enumerate(op.D)
        r = op.red[i]
        r != 0 && (rhs[r] += w.dp[n])
    end
    sol = view(w.sol, 1:nred)
    if op.Ginv !== nothing
        mul!(sol, op.Ginv, rhs)
    elseif op.fac !== nothing
        sol .= op.fac \ Vector(rhs)
    end
    @inbounds for (i, n) in enumerate(op.D)
        r = op.red[i]
        w.dth[n] = r == 0 ? 0.0 : sol[r]
    end
    return
end

"(L dth)_n: the injection change of node n that the potentials imply (dth = 0 outside the domain)."
@inline function implied(s::GridSys, w::GridWork, op::CellOp, n)
    v = 0.0
    dn = haskey(op.pos, n) ? w.dth[n] : 0.0
    @inbounds for (k, l) in s.adj[n]
        dk = haskey(op.pos, k) ? w.dth[k] : 0.0
        v += s.b[l] * (dn - dk)
    end
    return v
end

"Slots: group A, group B, then one group per follower node. Returns false if A or B is empty."
function prep_grid!(ws::Workspace, s::GridSys, st::GridState, op::CellOp)
    reset!(ws)
    for half in (op.A, op.B)
        first = ws.n + 1
        @inbounds for n in half, u in gunits(n)
            add_slot!(ws, st.x[u], 0.0, s.hi, s.ucost[u], u)
        end
        close_group!(ws, first) == 0 && return false
    end
    @inbounds for (i, n) in enumerate(op.follow)
        first = ws.n + 1
        for u in gunits(n)
            add_slot!(ws, st.x[u], 0.0, s.hi, s.ucost[u], u)
        end
        ws.pos_group[i] = close_group!(ws, first)
    end
    return true
end

@inline function set_dp!(w::GridWork, ws::Workspace, g)
    @inbounds for i in ws.g1[g]:ws.g2[g]
        w.dp[(ws.id[i]+1)>>1] += ws.xn[i] - ws.x0[i]
    end
    return
end

# rejection causes: 1 group box, 2 follower box, 3 line limit
mutable struct GridStats
    moves::Vector{Int}          # per level
    blocked::Vector{Int}        # moves with no draw (E = 0)
    held_in::Vector{Int}        # moves whose domain had a line within eps of its limit
    reject::Matrix{Int}         # (3, level)
    E::Vector{Float64}          # sum |E|
    linehit::Vector{Int}        # per line
end
GridStats(nlev, nl) = GridStats(zeros(Int, nlev), zeros(Int, nlev), zeros(Int, nlev), zeros(Int, 3, nlev), zeros(nlev), zeros(Int, nl))

"Log-Jacobian of the move by E (and `w.dp`, `w.dth`, the slots' xn); (-Inf, cause) if infeasible."
function eval_grid_J(ws::Workspace, w::GridWork, s::GridSys, op::CellOp, E)
    J1 = tilt!(ws, 1, E)
    J1 == -Inf && return -Inf, 1
    J2 = tilt!(ws, 2, -E)
    J2 == -Inf && return -Inf, 1
    J = J1 + J2
    set_dp!(w, ws, 1)
    set_dp!(w, ws, 2)
    solve_cell!(w, op)
    cause = 0
    @inbounds for (i, n) in enumerate(op.follow)
        q = implied(s, w, op, n)
        g = ws.pos_group[i]
        if g == 0
            abs(q) > 1e-12 && (cause = 2; break)
            continue
        end
        JF = tilt!(ws, g, q)
        JF == -Inf && (cause = 2; break)
        J += JF
    end
    for n in op.A
        w.dp[n] = 0.0
    end
    for n in op.B
        w.dp[n] = 0.0
    end
    cause != 0 && return -Inf, cause
    return J, 0
end

"Line limits after the move (margin: the lines must keep a distance `eps` from the limit, gprice). 0 or the line."
function grid_lines(w::GridWork, s::GridSys, st::GridState, op::CellOp, margin)
    isfinite(s.F) || return 0
    lim = s.F - margin
    @inbounds for l in op.lines
        a, b = s.lfrom[l], s.lto[l]
        d = (haskey(op.pos, a) ? w.dth[a] : 0.0) - (haskey(op.pos, b) ? w.dth[b] : 0.0)
        abs(st.f[l] + s.b[l] * d) <= lim || return l
    end
    return 0
end

function commit_grid!(ws::Workspace, w::GridWork, s::GridSys, st::GridState, op::CellOp)
    @inbounds for i in 1:ws.n
        st.x[ws.id[i]] = ws.xn[i]
    end
    for n in op.D
        st.th[n] += w.dth[n]
    end
    for l in Iterators.flatten((op.lines, op.held))
        st.f[l] = s.b[l] * (st.th[s.lfrom[l]] - st.th[s.lto[l]])
    end
    return
end

function move_gcell!(rng, ws::Workspace, w::GridWork, s::GridSys, st::GridState, op::CellOp, β, margin, stats, lev)
    stats.moves[lev] += 1
    (isempty(op.A) || isempty(op.B) || !prep_grid!(ws, s, st, op)) && (stats.blocked[lev] += 1; return 0.0)
    lo, hi = cell_range(ws)
    hi - lo > 1e-12 || (stats.blocked[lev] += 1; return 0.0)
    f = E -> begin
        J, cause = eval_grid_J(ws, w, s, op, E)
        if cause != 0
            stats.reject[cause, lev] += 1
            return -Inf
        end
        l = grid_lines(w, s, st, op, margin)
        if l != 0
            stats.reject[3, lev] += 1
            stats.linehit[l] += 1
            return -Inf
        end
        c = 0.0
        for g in 1:ws.ng
            c += group_cost(ws, g)
        end
        return J - β * c
    end
    m = 1e-10 * (hi - lo)
    E, ok = slice_draw(rng, ws, f, min(lo + m, 0.0), max(hi - m, 0.0))
    (ok && E != 0) || (stats.blocked[lev] += 1; return 0.0)
    f(E)
    commit_grid!(ws, w, s, st, op)
    stats.E[lev] += abs(E)
    return E
end

"""
Additive control: every unit of half A by +E/m_A, of B by -E/m_B; the followers' two units each by half of their
injection change. All linear in E: bounds and a truncated-exponential draw.
"""
function move_gadd!(rng, w::GridWork, s::GridSys, st::GridState, op::CellOp, β, ids, ks)
    (isempty(op.A) || isempty(op.B)) && return 0.0
    mA, mB = 2length(op.A), 2length(op.B)
    for n in op.A
        w.dp[n] = 2 / mA
    end
    for n in op.B
        w.dp[n] = -2 / mB
    end
    solve_cell!(w, op)
    n_ = 0
    for (half, k) in ((op.A, 1 / mA), (op.B, -1 / mB)), n in half, u in gunits(n)
        ids[n_+=1] = u
        ks[n_] = k
    end
    for n in op.follow
        q = implied(s, w, op, n)
        abs(q) > 1e-14 || continue
        for u in gunits(n)
            ids[n_+=1] = u
            ks[n_] = q / 2
        end
    end
    lo, hi = -Inf, Inf
    if isfinite(s.F)
        for l in op.lines
            a, b = s.lfrom[l], s.lto[l]
            d = s.b[l] * ((haskey(op.pos, a) ? w.dth[a] : 0.0) - (haskey(op.pos, b) ? w.dth[b] : 0.0))
            abs(d) > 1e-14 || continue
            x1, x2 = (-s.F - st.f[l]) / d, (s.F - st.f[l]) / d
            lo = max(lo, min(x1, x2))
            hi = min(hi, max(x1, x2))
        end
    end
    E = line_draw!(rng, s, st.x, ids, ks, n_, lo, hi, β)
    for n in op.A
        w.dp[n] = 0.0
    end
    for n in op.B
        w.dp[n] = 0.0
    end
    E == 0 && return 0.0
    for n in op.D
        st.th[n] += E * w.dth[n]
    end
    for l in op.lines
        st.f[l] = s.b[l] * (st.th[s.lfrom[l]] - st.th[s.lto[l]])
    end
    return E
end

"Parent rectangles (height, width) of the bisection levels: 2x1, 2x2, 4x2, 4x4, ..., L x L."
function grid_levels(L)
    lv = Tuple{Int,Int}[]
    h, w = 1, 1
    while h < L || w < L
        h <= w ? (h *= 2) : (w *= 2)
        push!(lv, (min(h, L), min(w, L)))
    end
    return lv
end

struct GridSampler
    r::GridRung
    ws::Workspace
    w::GridWork
    levels::Vector{Tuple{Int,Int}}
    cache::Dict{NTuple{5,Int},CellOp}
    kind::Symbol               # :none, :gcell, :gcellg (global solves only), :gprice, :gadd
    stats::GridStats
    eps::Float64
    ids::Vector{Int}
    ks::Vector{Float64}
    halo::Float64              # halo / longer side of the parent
    gfrac::Float64             # global solve for parents of area >= N * gfrac
end

"Arms: smoother (pair + bump), smoother+gcell, +gcellg, +gprice, +gadd."
function Sampler(r::GridRung, arm::String; halo=0.5, gfrac=1 / 8, eps=0.02)
    s = r.sys
    parts = split(arm, '+')
    kinds = [p for p in parts if p != "smoother"]
    length(kinds) <= 1 && all(p -> p in ("gcell", "gcellg", "gprice", "gadd"), kinds) || error("unknown arm $arm")
    kind = isempty(kinds) ? :none : Symbol(kinds[1])
    lv = grid_levels(s.L)
    return GridSampler(r, Workspace(4s.N + 64), GridWork(s.N), lv, Dict{NTuple{5,Int},CellOp}(), kind,
                       GridStats(length(lv), length(s.b)), eps, zeros(Int, 4s.N), zeros(4s.N), halo, gfrac)
end

"The halves of the parent (h x w) with upper-left corner (r0, c0), clipped to the grid: node lists and rectangle."
function halves(L, h, w, r0, c0)
    byrows = h > w
    A = Int[]
    B = Int[]
    rs_ = max(r0, 1):min(r0 + h - 1, L)
    cs = max(c0, 1):min(c0 + w - 1, L)
    for c in cs, r in rs_
        first = byrows ? r < r0 + h ÷ 2 : c < c0 + w ÷ 2
        push!(first ? A : B, (c - 1) * L + r)
    end
    return A, B, (first_(rs_), last_(rs_), first_(cs), last_(cs))
end
first_(r) = isempty(r) ? 0 : first(r)
last_(r) = isempty(r) ? 0 : last(r)

function sweep_cells_grid!(rng, sm::GridSampler, st::GridState, β)
    s = sm.r.sys
    L = s.L
    for (lev, (h, w)) in enumerate(sm.levels)
        # offsets in quarters of the parent: a finite, state-independent family of cells
        oh = rand(rng, 0:min(3, h - 1)) * max(1, h ÷ 4)
        ow = rand(rng, 0:min(3, w - 1)) * max(1, w ÷ 4)
        glob = sm.kind === :gcellg || h * w >= s.N * sm.gfrac
        halo = max(1, round(Int, sm.halo * max(h, w)))
        for c0 in (1-ow):w:L, r0 in (1-oh):h:L
            A, B, rect = halves(L, h, w, r0, c0)
            (isempty(A) || isempty(B)) && continue
            key = (lev, r0, c0, 0, 0)
            op = get(sm.cache, key, nothing)
            if op === nothing
                op = cell_op(s, A, B, rect, halo, glob, Int[])
                # cache the local operators and the few global ones
                sm.cache[key] = op
            end
            if sm.kind === :gprice && isfinite(s.F)
                held = [l for l in op.lines if s.F - abs(st.f[l]) < sm.eps]
                if !isempty(held)
                    sm.stats.held_in[lev] += 1
                    opx = cell_op(s, A, B, rect, halo, glob, held)
                    move_gcell!(rng, sm.ws, sm.w, s, st, opx, β, sm.eps, sm.stats, lev)
                else
                    move_gcell!(rng, sm.ws, sm.w, s, st, op, β, sm.eps, sm.stats, lev)
                end
            elseif sm.kind === :gadd
                move_gadd!(rng, sm.w, s, st, op, β, sm.ids, sm.ks)
            else
                isfinite(s.F) && any(l -> s.F - abs(st.f[l]) < sm.eps, op.lines) && (sm.stats.held_in[lev] += 1)
                move_gcell!(rng, sm.ws, sm.w, s, st, op, β, 0.0, sm.stats, lev)
            end
        end
    end
    return
end

function sweep!(rng, sm::GridSampler, st::GridState, β)
    s = sm.r.sys
    sweep_gpair!(rng, s, st, β)
    sweep_bump!(rng, s, st, β)
    sm.kind === :none || sweep_cells_grid!(rng, sm, st, β)
    return
end

"Per level: moves, moves without a draw, moves with a line within eps in the domain, rejected slice points by cause."
function extra_stats!(res, sm::GridSampler)
    st = sm.stats
    res["cells"] = Dict("parents" => ["$(h)x$(w)" for (h, w) in sm.levels], "moves" => st.moves, "blocked" => st.blocked,
                        "held_in" => st.held_in, "reject_group" => st.reject[1, :], "reject_follow" => st.reject[2, :],
                        "reject_line" => st.reject[3, :], "meanE" => st.E ./ max.(1, st.moves),
                        "lines_hit_top10" => sort(st.linehit; rev=true)[1:min(10, end)], "lines_hit_total" => sum(st.linehit),
                        "F" => sm.r.sys.F)
    return res
end
