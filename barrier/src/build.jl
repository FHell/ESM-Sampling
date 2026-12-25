# Test systems as polytopes. Power in MW, stored energy in MW x step (one step = 24 h), cost in EUR; prices of the 40-node model
# (results/diag76/steps.h5): gas 120.5, nuclear 11.4, run of river 0.01, shed 3000, dump 5 EUR/MWh.
# Physical quantities are affine functions of the coordinates; balances and storage equations are solved for the dump and the release, so they
# hold by construction (checked in the tests from the values of the physical quantities).

const HOURS = 24.0
const PRICE = (gas=120.5, nuclear=11.4, ror=0.01, shed=3000.0, dump=5.0, store=0.01)

struct Aff
    i::Vector{Int}; v::Vector{Float64}; c::Float64
end
Aff(c::Real) = Aff(Int[], Float64[], c)
Base.:+(a::Aff, b::Aff) = Aff(vcat(a.i, b.i), vcat(a.v, b.v), a.c + b.c)
Base.:*(s::Real, a::Aff) = Aff(a.i, s .* a.v, s * a.c)
Base.:-(a::Aff, b::Aff) = a + (-1.0) * b
Base.:+(a::Aff, s::Real) = Aff(a.i, a.v, a.c + s)
Base.:-(a::Aff, s::Real) = a + (-s)
Base.:-(s::Real, a::Aff) = (-1.0) * a + s
value(a::Aff, x) = a.c + sum(a.v[q] * x[a.i[q]] for q in eachindex(a.i); init=0.0)
total(v, s=1.0) = (v = collect(v); isempty(v) ? Aff(0.0) : Aff(reduce(vcat, [a.i for a in v]), s .* reduce(vcat, [a.v for a in v]), s * sum(a.c for a in v)))
function compact(a::Aff, n)
    s = sparsevec(a.i, a.v, n); droptol!(s, 0.0)
    return Aff(copy(s.nzind), copy(s.nzval), a.c)
end
dense(a::Aff, n) = Vector(sparsevec(a.i, a.v, n))
"Many affine functions in four vectors: a system has millions, and two small arrays for each take several times the numbers in them."
struct Affs <: AbstractVector{Aff}
    p::Vector{Int}; i::Vector{Int}; v::Vector{Float64}; c::Vector{Float64}      # function j: entries p[j] to p[j+1]-1
end
Affs() = Affs([1], Int[], Float64[], Float64[])
Base.size(A::Affs) = (length(A.c),)
Base.getindex(A::Affs, j::Int) = (r = A.p[j]:A.p[j+1]-1; Aff(A.i[r], A.v[r], A.c[j]))
Base.push!(A::Affs, a::Aff) = (append!(A.i, a.i); append!(A.v, a.v); push!(A.p, length(A.i) + 1); push!(A.c, a.c); A)
Base.empty!(A::Affs) = (resize!(A.p, 1); empty!(A.i); empty!(A.v); empty!(A.c); A)
"gives the memory back that `push!` has kept for more"
tight!(A::Affs) = foreach(v -> sizehint!(v, length(v)), (A.p, A.i, A.v, A.c))
"Their matrix (functions x coordinates); in every function the coordinates ascend, each once (`compact`)."
function matrix(A::Affs, n)
    cp = zeros(Int, n + 1); cp[1] = 1; for i in A.i; cp[i+1] += 1; end; cumsum!(cp, cp); at = copy(cp); rows = zeros(Int, length(A.i)); v = zeros(length(A.i))
    for j in eachindex(A), z in A.p[j]:A.p[j+1]-1; q = at[A.i[z]]; at[A.i[z]] += 1; rows[q] = j; v[q] = A.v[z]; end
    return SparseMatrixCSC(length(A), n, cp, rows, v)
end

mutable struct Builder
    scale::Vector{Float64}; step::Vector{Int}; couples::Vector{Bool}; pos::Vector{NTuple{2,Float64}}
    lim::Affs; kind::Vector{Symbol}; width::Vector{Float64}      # lim: compact
    cost::Affs; paid::Vector{Float64}                     # paid: what `settle!` has taken out of cost, per coordinate
    q::Dict{Symbol,Affs}                                  # physical quantities by name
    stores::Vector{Vector{Int}}                           # the level coordinates of every store
    lines::Vector{StoreLines}                             # what the pairs in time need (pairs.jl)
    hours::Float64                                        # per step
end
Builder(hours=HOURS) = Builder(Float64[], Int[], Bool[], NTuple{2,Float64}[], Affs(), Symbol[], Float64[], Affs(), Float64[], Dict{Symbol,Affs}(), Vector{Int}[], StoreLines[], hours)

function var!(B, scale; step=1, couples=false, pos=(0.0, 0.0))
    push!(B.scale, scale); push!(B.step, step); push!(B.couples, couples); push!(B.pos, pos)
    return Aff([length(B.scale)], [1.0], 0.0)
end
"a >= 0; width: the typical size of the distance"
limit!(B, a, kind, width) = (push!(B.lim, compact(a, length(B.scale))); push!(B.kind, kind); push!(B.width, width); a)
box!(B, a, hi, kind) = (limit!(B, a, Symbol(kind, :_lo), hi); limit!(B, hi - a, Symbol(kind, :_hi), hi))
pay!(B, a, price) = push!(B.cost, (price * B.hours) * a)
note!(B, name, a) = push!(get!(Affs, B.q, name), a)
"The costs so far as numbers per coordinate, added up in their order; their constants are left out."
function settle!(B)
    append!(B.paid, zeros(length(B.scale) - length(B.paid))); for z in eachindex(B.cost.i); B.paid[B.cost.i[z]] += B.cost.v[z]; end; empty!(B.cost); return B.paid
end
islevel(kind) = startswith(String(kind), "level")

"A system: the polytope (weights b: see `weigh`), an elimination order, and what the runs record. obs: name => affine function."
struct System
    name::String
    P::Polytope
    T::Int
    order::Vector{Int}
    kind::Vector{Symbol}; width::Vector{Float64}; scale::Vector{Float64}
    q::Dict{Symbol,Affs}
    obs::Vector{Pair{String,Aff}}
    alt::Vector{Vector{Float64}}                          # costs whose LP optima are the far-apart starts
    stores::Vector{Vector{Int}}
    lines::Vector{StoreLines}
end

"alt: the altered costs of the starts A and B, affine."
function finish(B::Builder, name, T, obs, alt; beta=2e-4, dissection=false)
    n = length(B.scale); m = length(B.lim); foreach(tight!, values(B.q)); A = matrix(B.lim, n); P = Polytope(A, B.lim.c, settle!(B), fill(2.0, m), beta)
    dissection || (order = time_order(Neighbours(A, B.lim.p, B.lim.i), B.step, B.couples); return System(name, P, T, order, B.kind, B.width, B.scale, B.q, [k => compact(a, n) for (k, a) in obs], [dense(a, n) for a in alt], B.stores, B.lines))
    adj = coordinate_graph(A)
    cands = [time_order(adj, B.step, B.couples)]
    push!(cands, time_order(adj, B.step, B.couples, [p[i] for i in 1:2, p in B.pos]))
    order = cands[argmin([op_counts(analyse(adj, o)).directions for o in cands])]
    return System(name, P, T, order, B.kind, B.width, B.scale, B.q, [k => compact(a, n) for (k, a) in obs], [dense(a, n) for a in alt], B.stores, B.lines)
end
"The shift of every store's whole level path, all other coordinates held (charge, release, units: unchanged)."
level_shifts(sys::System) = [sparsevec(s, ones(length(s)), ncoord(sys.P)) for s in sys.stores]      # sparse: dense they take 100 GB at 1 730 nodes

"""
The weights b_a. "flat": b on every limit. "level": b on every limit except those of stored energies, which get b/T per step
(theory/11_weights.md §11.2), so that the weight of a store's level limits summed over the horizon does not depend on T.
"zero": no factor at all and a third of beta (the same expected excess cost); needs k_a given by itself, and the level shifts.
"""
function weigh(sys::System, setting; b=2.0)
    P = sys.P
    setting == "zero" && return Polytope(P.A, P.a0, P.c, zeros(nlimit(P)), P.beta / 3)
    w = setting == "flat" ? fill(b, length(sys.kind)) : setting == "level" ? [islevel(k) ? b / sys.T : b for k in sys.kind] : error("weights $setting")
    return Polytope(P.A, P.a0, P.c, w, P.beta)
end

const TWH = HOURS / 1e6
energies(B) = [String(k) * " TWh" => total(B.q[k], TWH) for k in (:gas, :dump, :shed)]
gas_price(B) = total(B.q[:gas], PRICE.gas * HOURS)
contrast(v, shift=0) = (T = length(v); h = T ÷ 2; total([(mod(t - 1 - shift, T) < h ? 1.0 : -1.0) * v[t] for t in 1:T], 2 / T))

"Residual load of one node, MW: a season over the whole horizon, weather with a memory of a few steps, surplus in part of the steps."
function residual_load(rng, T; mean=2500.0, season=2500.0, noise=3000.0, memory=0.75)
    z = zeros(T); s = randn(rng)
    for t in 1:T; s = memory * s + sqrt(1 - memory^2) * randn(rng); z[t] = s; end
    return [mean + season * cos(2pi * (t - 0.5) / T) + noise * z[t] for t in 1:T]
end

"B1: T independent steps of one node, gas and surplus."
function independent_steps(T; seed=1)
    rng = Xoshiro(1000 + seed); B = Builder(); load = residual_load(rng, T)
    for t in 1:T
        g = var!(B, 8000.0; step=t); s = var!(B, 100.0; step=t)
        box!(B, g, 16000.0, :gas); limit!(B, s, :shed, 100.0); d = limit!(B, g + s - load[t], :dump, 1000.0)
        pay!(B, g, PRICE.gas); pay!(B, s, PRICE.shed); pay!(B, d, PRICE.dump)
        note!(B, :gas, g); note!(B, :shed, s); note!(B, :dump, d); note!(B, :balance, g + s - d - load[t])
    end
    c = total(B.cost)
    return finish(B, "B1_T$T", T, energies(B), [c - 2.2 * gas_price(B), c])
end

"""
B2: one node with one store over T cyclic steps; charge and release separate, efficiency eta each way.
size: "season" (0.1 T times the rating) or "short" (6 steps at the rating, for every T).
Coordinates per step: level, charge, gas, shed. Release from the storage equation, dump from the balance.
"""
function one_store(T; size="season", seed=1, rating=1500.0, eta=0.87, gas=16000.0)
    rng = Xoshiro(2000 + seed); B = Builder(); load = residual_load(rng, T)
    E = size == "season" ? 0.1 * T * rating : size == "short" ? 6.0 * rating : error("size $size")
    e = [var!(B, E; step=t, couples=true) for t in 1:T]; push!(B.stores, [a.i[1] for a in e])
    push!(B.lines, StoreLines(1, eta, eta, copy(B.stores[1]), [T + 3(t - 1) + 1 for t in 1:T], [T + 3(t - 1) + 2 for t in 1:T], [10(t - 1) + (j < 9 ? j : 10) for j in 1:9, t in 1:T]))
    for t in 1:T
        ch = var!(B, rating; step=t); g = var!(B, gas; step=t); s = var!(B, 100.0; step=t)
        p = eta * (e[t] + eta * ch - e[mod1(t + 1, T)])
        box!(B, e[t], E, :level); box!(B, ch, rating, :charge); box!(B, p, rating, :release)
        box!(B, g, gas, :gas); limit!(B, s, :shed, 100.0); d = limit!(B, g + s + p - ch - load[t], :dump, 1000.0)
        pay!(B, g, PRICE.gas); pay!(B, s, PRICE.shed); pay!(B, d, PRICE.dump); pay!(B, p + ch, PRICE.store)
        for (k, a) in (:gas => g, :shed => s, :dump => d, :charge => ch, :release => p, :level => e[t]); note!(B, k, a); end
        note!(B, :balance, g + s + p - ch - d - load[t])
        note!(B, :storage, e[mod1(t + 1, T)] - e[t] - eta * ch + (1 / eta) * p)
    end
    lv = [(1 / E) * a for a in B.q[:level]]; c = total(B.cost)
    obs = vcat(energies(B), ["level contrast, half year" => contrast(lv), "level contrast, shifted" => contrast(lv, T ÷ 4),
                             "mean level 1" => total(lv, 1 / T), "charge TWh" => total(B.q[:charge], TWH)])
    pull = total([(t <= T ÷ 2 ? 500.0 : -500.0) * B.q[:level][t] for t in 1:T])
    return finish(B, "B2$(size)_T$T", T, obs, [c - 2.2 * gas_price(B) - pull, c + pull])
end

"""
L x L grid data: positions, lines (nearest neighbours, random susceptances and limits spread as in the 40-node model: b 0.08 to 5,
limits 1 to 27 GW), N/8 DC links of 2 to 4 steps length, units.
"""
function grid_data(N; seed=1)
    L = round(Int, sqrt(N)); L^2 == N || error("N must be a square")
    rng = Xoshiro(4000 + seed)
    pos = [(Float64(mod1(n, L)), Float64(cld(n, L))) for n in 1:N]
    lines = Tuple{Int,Int}[]
    for n in 1:N
        mod1(n, L) < L && push!(lines, (n, n + 1)); n + L <= N && push!(lines, (n, n + L))
    end
    b = [0.8e4 * exp(0.8 * randn(rng)) for _ in lines]; lim = [7500.0 * exp(0.7 * clamp(randn(rng), -2, 2)) for _ in lines]
    links = Tuple{Int,Int}[]
    while length(links) < N ÷ 8
        a, c = rand(rng, 1:N), rand(rng, 1:N); d = abs(pos[a][1] - pos[c][1]) + abs(pos[a][2] - pos[c][2])
        2 <= d <= 4 && !((a, c) in links) && !((c, a) in links) && push!(links, (a, c))
    end
    gas = [clamp(5400.0 * exp(0.7 * randn(rng)), 1100, 19000) for _ in 1:N]
    ror = [rand(rng) < 0.6 ? 60.0 * exp(1.5 * randn(rng)) : 0.0 for _ in 1:N]; nuc = [rand(rng) < 0.1 ? 2400.0 : 0.0 for _ in 1:N]
    return (; N, L, pos, lines, b, lim, links, linkcap=3000.0, gas, ror, nuc)
end

"Residual load per node (MW) of T steps: a front across the grid (moving once around in T), regional weather (3 x 3 nodes), local noise."
function grid_load(G, T; seed=1)
    rng = Xoshiro(5000 + seed); N, L = G.N, G.L; out = zeros(N, T); z = randn(rng, L + 2, L + 2)
    for t in 1:T
        t > 1 && (z = 0.75 .* z .+ sqrt(1 - 0.75^2) .* randn(rng, L + 2, L + 2))
        for n in 1:N
            i, j = Int(G.pos[n][1]), Int(G.pos[n][2]); reg = sum(@view z[i:i+2, j:j+2]) / 3
            out[n, t] = 0.45 * G.gas[n] * (0.45 + 0.5 * cos(pi * (j - 0.5) / L + 2pi * (t - 1) / T) + 0.8 * reg + 0.3 * randn(rng))
        end
    end
    return out
end

"""
Meshed grid with voltage law (B3: T = 1; B4: stores at every `every`-th node, T cyclic steps). Coordinates per step: angles but one, links,
units, shed, and per store charge and level. scale: factor on all line limits.
"""
function meshed(N, T=1; every=0, seed=1, scale=1.0, rating=1500.0, hours=0.1T, eta=0.87)
    G = grid_data(N; seed); load = grid_load(G, T; seed); B = Builder()
    stores = every > 0 ? collect(1:every:N) : Int[]; E = hours * rating
    lev = [var!(B, E; step=t, couples=true, pos=G.pos[n]) for n in stores, t in 1:T]
    for q in eachindex(stores)
        push!(B.stores, [a.i[1] for a in lev[q, :]])
        push!(B.lines, StoreLines(stores[q], eta, eta, copy(B.stores[q]), zeros(Int, T), zeros(Int, T), zeros(Int, 9, T)))      # filled below
    end
    for t in 1:T
        ref = cld(N, 2)
        th = [n == ref ? Aff(0.0) : var!(B, 1.0; step=t, pos=G.pos[n]) for n in 1:N]
        inj = [Aff(-load[n, t]) for n in 1:N]; own = [Aff(0.0) for n in 1:N]        # own: units, shed and stores of the node
        for (l, (a, c)) in enumerate(G.lines)
            f = compact(G.b[l] * (th[a] - th[c]), length(B.scale)); F = scale * G.lim[l]
            limit!(B, F - f, :line, F); limit!(B, f + F, :line, F)
            inj[a] = inj[a] - f; inj[c] = inj[c] + f; note!(B, :flow, f)
        end
        for (a, c) in G.links
            p = ((G.pos[a][1] + G.pos[c][1]) / 2, (G.pos[a][2] + G.pos[c][2]) / 2)
            f = var!(B, G.linkcap; step=t, pos=p); limit!(B, G.linkcap - f, :link, G.linkcap); limit!(B, f + G.linkcap, :link, G.linkcap)
            inj[a] = inj[a] - f; inj[c] = inj[c] + f; note!(B, :linkflow, f)
        end
        for (q, n) in enumerate(stores)
            ch = var!(B, rating; step=t, pos=G.pos[n]); p = eta * (lev[q, t] + eta * ch - lev[q, mod1(t + 1, T)])
            B.lines[q].ch[t] = ch.i[1]; B.lines[q].lim[1:6, t] .= length(B.lim) .+ (1:6)
            box!(B, lev[q, t], E, :level); box!(B, ch, rating, :charge); box!(B, p, rating, :release)
            pay!(B, p + ch, PRICE.store); own[n] = own[n] + p - ch
        end
        for n in 1:N
            for (cap, kind) in ((G.gas[n], :gas), (G.ror[n], :ror), (G.nuc[n], :nuclear))
                cap > 0 || continue
                g = var!(B, cap; step=t, pos=G.pos[n])
                kind == :gas && for S in B.lines; S.node == n && (S.gas[t] = g.i[1]; S.lim[7:8, t] .= length(B.lim) .+ (1:2)); end
                box!(B, g, cap, kind); pay!(B, g, getfield(PRICE, kind)); own[n] = own[n] + g; note!(B, kind, g)
            end
            s = var!(B, 100.0; step=t, pos=G.pos[n]); limit!(B, s, :shed, 100.0); pay!(B, s, PRICE.shed); own[n] = own[n] + s; note!(B, :shed, s)
            for S in B.lines; S.node == n && (S.lim[9, t] = length(B.lim) + 1); end
            d = compact(inj[n] + own[n], length(B.scale)); limit!(B, d, :dump, 1000.0); pay!(B, d, PRICE.dump); note!(B, :dump, d); note!(B, :own, own[n])
        end
    end
    half(sel) = total([(sel(n) ? 1.0 : -1.0) * (B.q[:gas][(t-1)*N+n] - B.q[:dump][(t-1)*N+n]) for t in 1:T for n in 1:N], 1e-3 / T)
    H1, H2 = half(n -> G.pos[n][2] <= G.L / 2), half(n -> G.pos[n][1] <= G.L / 2)      # what the halves exchange
    c = total(B.cost); obs = vcat(energies(B), ["gas-dump left-right GW" => H1, "gas-dump top-bottom GW" => H2])
    pull = (300.0 * HOURS * 1e3 * T) * H1
    alt = [c - 2.2 * gas_price(B) - pull, c + pull]
    if !isempty(stores)
        ns = length(stores); lv = [(1 / E) * lev[q, t] for q in 1:ns, t in 1:T]; av = [total(lv[:, t], 1 / ns) for t in 1:T]
        append!(obs, ["level contrast, half year" => contrast(av), "level contrast, shifted" => contrast(av, T ÷ 4)])
        append!(obs, ["mean level $q" => total(lv[q, :], 1 / T) for q in 1:ns])
        up = total([(t <= T ÷ 2 ? 500.0 : -500.0) * lev[q, t] for q in 1:ns for t in 1:T])
        alt = [alt[1] - up, alt[2] + up]
    end
    return finish(B, T == 1 ? "B3_N$N" : "B4_N$(N)_T$T", T, obs, alt; dissection=true)
end
