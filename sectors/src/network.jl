# A PyPSA network file as a linear program in the form of theory/43 §43.3: variables of a step with one lower and one upper bound each, balances, levels, capacities, limits over the whole time. Rung S0 of the sector model.
# No carrier is named here. What the reader takes from the file, and what it leaves out, stands in `Network.left`; an attribute it does not know and that is not at its default value is an error (`known=false` lists it instead).
#
# Variables of a step t ("units"), v[u, t], all in MW (or t/h) as in the file:
#   generator p; link p0; store p (> 0: out of the store; no bound); storage unit: dispatch, store, spill; line p0.
#   bounds lo[u, t] .. hi[u, t] times the size of the unit: a number, or the free capacity cap[u] > 0. Flows without a limit: -Inf, Inf.
# Balances: for bus b, t: sum_u B[b, u] (or the series in `varying`) v[u, t] = load[b, t]; B > 0: into the bus. Cycles of the lines: sum_u X[c, u] v[u, t] = 0.
# Levels: e[s, t] = keep[s] e[s, t-1] + wl[t] (sum_u C[s, u] v[u, t] + inflow[s, t]); cyclic, or from first[s]; lo[s, t] .. hi[s, t] times its size.
# Limits: sum_{u, t} G.unit[u] wg[t] v[u, t] + sum_s G.last[s] e[s, T] + sum_k G.cap[k] K[k]  <= or >=  G.bound.
# Cost: sum_t w[t] sum_u mc[u, t] v[u, t] + sum_k cost[k] K[k].
module SectorNetwork
using HDF5, SparseArrays
export Network, read_network, part_of

struct Series; of::Vector{Int}; values::Matrix{Float64}; end      # row of[i] of values, one per object: rows that repeat are kept once
Base.getindex(s::Series, i, t) = s.values[s.of[i], t]
function Series(rows::Vector{Vector{Float64}}); at = Dict{Vector{Float64},Int}(); of = [get!(at, r, length(at) + 1) for r in rows]; v = zeros(length(at), isempty(rows) ? 0 : length(rows[1])); for (r, i) in at; v[i, :] = r; end; return Series(of, v); end
struct Limit; name::String; unit::Dict{Int,Float64}; last::Dict{Int,Float64}; cap::Dict{Int,Float64}; less::Bool; bound::Float64; end
struct Network
    T::Int; w::Vector{Float64}; wg::Vector{Float64}; wl::Vector{Float64}
    bus::Vector{String}; buskind::Vector{String}; load::Matrix{Float64}
    unit::Vector{NamedTuple{(:name, :part, :carrier, :at),Tuple{String,Symbol,String,Int}}}       # part: :generator, :link, :store, :dispatch, :charge, :spill, :line; at: the row of the object in the file
    lo::Series; hi::Series; size::Vector{Float64}; cap::Vector{Int}; mc::Series
    B::SparseMatrixCSC{Float64,Int}; varying::Vector{Tuple{Int,Int,Vector{Float64}}}; X::SparseMatrixCSC{Float64,Int}
    level::Vector{NamedTuple{(:name, :carrier, :bus, :at),Tuple{String,String,Int,Int}}}; C::SparseMatrixCSC{Float64,Int}; keep::Matrix{Float64}; cyclic::BitVector; first::Vector{Float64}; inflow::Matrix{Float64}
    levello::Series; levelhi::Series; levelsize::Vector{Float64}; levelcap::Vector{Int}
    caps::Vector{NamedTuple{(:name, :part, :carrier, :lo, :hi, :cost, :was),Tuple{String,Symbol,String,Float64,Float64,Float64,Float64}}}      # was: the size in the file before the optimum, whose cost the file's objective leaves out
    limits::Vector{Limit}; left::Vector{String}
end

# what is read, what says nothing about the program, and the defaults of what is not handled (an attribute of this list with another value is an error)
const USED = Dict("generators" => ["bus", "carrier", "sign", "efficiency", "marginal_cost", "capital_cost", "p_nom", "p_nom_extendable", "p_nom_min", "p_nom_max", "p_min_pu", "p_max_pu", "e_sum_max"], "links" => ["bus0", "bus1", "bus2", "bus3", "bus4", "carrier", "efficiency", "efficiency2", "efficiency3", "efficiency4", "marginal_cost", "capital_cost", "p_nom", "p_nom_extendable", "p_nom_min", "p_nom_max", "p_min_pu", "p_max_pu", "length"],
    "lines" => ["bus0", "bus1", "carrier", "capital_cost", "s_nom", "s_nom_extendable", "s_nom_min", "s_nom_max", "s_max_pu", "x_pu_eff", "length"], "stores" => ["bus", "carrier", "sign", "marginal_cost", "capital_cost", "e_nom", "e_nom_extendable", "e_nom_min", "e_nom_max", "e_min_pu", "e_max_pu", "e_cyclic", "e_initial", "standing_loss"],
    "storage_units" => ["bus", "carrier", "sign", "marginal_cost", "capital_cost", "p_nom", "p_nom_extendable", "p_nom_min", "p_nom_max", "p_min_pu", "p_max_pu", "max_hours", "efficiency_store", "efficiency_dispatch", "standing_loss", "cyclic_state_of_charge", "state_of_charge_initial", "inflow"], "loads" => ["bus", "carrier", "p_set", "sign"], "buses" => ["carrier"])
const SILENT = ["i", "control", "generator", "location", "country", "unit", "v_nom", "x", "y", "lifetime", "weight", "geometry", "length_original", "reversed", "tags", "under_construction", "underground", "underwater_fraction", "type", "b", "r", "x_reactance", "r_pu_eff", "i_nom", "num_parallel", "build_year", "color", "nice_name", "location_x", "sub_network", "terrain_factor", "v_ang_min", "v_ang_max", "g", "g_pu", "b_pu", "x_pu", "r_pu", "v_mag_pu_set", "v_mag_pu_min", "v_mag_pu_max", "q_set", "carrier_group", "substation_lv", "substation_off", "dc", "project_status", "voltage", "energy to power ratio"]
const RESULTS = ["p", "q", "p0", "p1", "p2", "p3", "p4", "q0", "q1", "e", "p_dispatch", "p_store", "spill", "state_of_charge", "marginal_price", "v_ang", "v_mag_pu", "status", "p_nom_opt", "e_nom_opt", "s_nom_opt", "mu_upper", "mu_lower"]
const PARTS = ["buses", "generators", "links", "lines", "stores", "storage_units", "loads"]
const OTHER = Dict("active" => 1, "committable" => 0, "p_nom_mod" => 0, "e_nom_mod" => 0, "s_nom_mod" => 0, "marginal_cost_quadratic" => 0, "marginal_cost_storage" => 0, "stand_by_cost" => 0, "start_up_cost" => 0, "shut_down_cost" => 0, "spill_cost" => 0, "e_sum_min" => -Inf, "delay" => 0)

"the file, with what it says about objects: `of(part, attribute, default)` a value per object, `series` a row per object where the file has one"
struct File; f::HDF5.File; K::Set{String}; end
File(name) = (f = h5open(name, "r"); File(f, Set(keys(f))))
has(F::File, n) = n in F.K
get_(F::File, n) = read(F.f[n])
names_(F::File, part) = has(F, part * "_i") ? String.(get_(F, part * "_i")) : String[]
function of(F::File, part, a, default); n = part * "_" * a; has(F, n) || return fill(default, length(names_(F, part))); x = get_(F, n); return default isa AbstractString ? String.(x) : default isa Bool ? x .!= 0 : Float64.(x); end
"per object: its own series if the file has one, else its number, the same in every step"
function series(F::File, part, a, default, T)
    x = of(F, part, a, default); R = [fill(v, T) for v in x]; n = part * "_t_" * a; has(F, n) || return R; at = Dict(k => i for (i, k) in enumerate(names_(F, part))); M = get_(F, n)
    size(M, 2) == T || error("$n: not one column per step"); for (r, k) in enumerate(String.(get_(F, n * "_i"))); R[at[k]] = Float64.(M[r, :]); end; return R
end
"a least energy of zero says nothing about what cannot run backwards"
function harmless(F::File, c, x); low = of(F, c, "p_min_pu", 0.0); n = c * "_t_p_min_pu"; if has(F, n); at = Dict(k => i for (i, k) in enumerate(names_(F, c))); M = get_(F, n); for (r, k) in enumerate(String.(get_(F, n * "_i"))); low[at[k]] = minimum(@view M[r, :]); end; end; return all(x[i] == -Inf || x[i] <= 0 <= low[i] for i in eachindex(x)); end
function unknown(F::File)
    bad = String[]
    for k in F.K, c in PARTS
        startswith(k, c * "_") || continue; a = k[length(c)+2:end]; t = startswith(a, "t_"); t && (a = a[3:end]); t && endswith(a, "_i") && continue; (a in USED[c == "storage_units" ? c : c] || a in SILENT || a in RESULTS) && continue
        x = get_(F, k); d = get(OTHER, a, nothing); d !== nothing && eltype(x) <: Number && all(v -> v == d || isnan(v), x) && continue; a == "e_sum_min" && harmless(F, c, x) && continue; eltype(x) <: AbstractFloat && all(isnan, x) && continue; push!(bad, k)
    end
    return sort!(bad)
end

"""
read_network(file; known=true): see the head of this file.
Limits over the whole time: the types of PyPSA that are linear in these variables (primary_energy, operational_limit, transmission_volume_expansion_limit, transmission_expansion_cost_limit, and PyPSA-Eur's co2_atmosphere: the last levels of the stores on a bus whose carrier has emissions); others are an error.
A free capacity that costs nothing and has no ceiling limits nothing, whatever its least size: its unit becomes a flow without that limit, and is listed. If it is a store that returns to its start and loses nothing, its floor limits nothing either (the level can be lifted as a whole) and is left out. A limit on capacities alone that allows no more than their floors leaves no room: these capacities are fixed and the limit is left out. tied: pairs (capacity, partner, factor) that are one capacity, K[a] = factor K[partner], which the file does not say (PyPSA-Eur ties discharger to charger and the two directions of a pipe in the solve); such a capacity is replaced by its partner everywhere, which also takes its cost and its bounds. A generator's energy over the time (e_sum_max) is a level that starts with it and only falls.
A connection of a link that the file names but whose flow is missing in the file's own solution, while the link runs, was not in the program that was solved: it is left out and listed.
"""
function read_network(name; known=true, tied=Tuple{String,String,Float64}[])
    F = File(name); left = String[]; bad = unknown(F); isempty(bad) || (known ? error("attributes this reader does not know: " * join(bad, ", ")) : push!(left, "not known to the reader, left out: " * join(bad, ", ")))
    T = length(get_(F, "snapshots")); wt(k) = has(F, "snapshots_" * k) ? Float64.(get_(F, "snapshots_" * k)) : ones(T); w, wg, wl = wt("objective"), wt("generators"), wt("stores")
    bus = names_(F, "buses"); F_kind = Dict(zip(bus, of(F, "buses", "carrier", ""))); bx = Dict(b => i for (i, b) in enumerate(bus)); load = zeros(length(bus), T); sg = of(F, "loads", "sign", -1.0); for (r, b, s) in zip(series(F, "loads", "p_set", 0.0, T), of(F, "loads", "bus", ""), sg); load[bx[b], :] .-= s .* r; end
    unit = NamedTuple{(:name, :part, :carrier, :at),Tuple{String,Symbol,String,Int}}[]; lo = Vector{Float64}[]; hi = Vector{Float64}[]; size_ = Float64[]; cap = Int[]; mc = Vector{Float64}[]; I, J, V = Int[], Int[], Float64[]; varying = Tuple{Int,Int,Vector{Float64}}[]; caps = eltype(fieldtype(Network, :caps))[]
    level = eltype(fieldtype(Network, :level))[]; CI, CJ, CV = Int[], Int[], Float64[]; keep = Vector{Float64}[]; cyclic = Bool[]; first_ = Float64[]; inflow = Vector{Float64}[]; llo = Vector{Float64}[]; lhi = Vector{Float64}[]; lsize = Float64[]; lcap = Int[]
    tie = Dict(a => (b, x) for (a, b, x) in tied); of_cap = Dict{String,Int}(); more = Dict{String,NTuple{3,Float64}}(); flows = Dict{String,Int}(); todo = Tuple{Symbol,Int,String}[]      # the size of a unit or level that is its partner's
    add!(n, part, c, at, l, h, s, k, m) = (push!(unit, (; name=n, part, carrier=c, at)); push!(lo, l); push!(hi, h); push!(size_, s); push!(cap, k); push!(mc, m); length(unit))
    into!(b, u, x) = x isa Number ? x == 0 || (push!(I, b); push!(J, u); push!(V, x)) : allequal(x) ? into!(b, u, x[1]) : push!(varying, (b, u, x))
    "the size of object i: (number, index of the free capacity), the bounds of its variable per unit of size; nothing: no limit"
    function sized!(part, sym, i, n, c, free, nom, mn, mx, cost, lows=(0.0,))
        free || nom < Inf || (k = "$sym, $c"; flows[k] = get(flows, k, 0) + 1; return nothing); free || return (nom, 0); key = "$sym:$n"; if haskey(tie, n); q, x = tie[n]; m = get(more, q, (0.0, 0.0, Inf)); more[q] = (m[1] + x * cost, max(m[2], mn / x), min(m[3], mx / x)); return (1.0, -1); end
        cost == 0 && mx == Inf && maximum(lows) <= 0 && (k = "$sym, $c"; flows[k] = get(flows, k, 0) + 1; return nothing); push!(caps, (; name=n, part=sym, carrier=c, lo=mn, hi=mx, cost, was=nom)); of_cap[n] = length(caps); return (1.0, length(caps))
    end
    times(l, factor=1.0) = [x == 0 ? 0.0 : x > 0 ? factor * Inf : -factor * Inf for x in l]
    g = "generators"; carrier = of(F, g, "carrier", ""); lo_, hi_, mc_ = series(F, g, "p_min_pu", 0.0, T), series(F, g, "p_max_pu", 1.0, T), series(F, g, "marginal_cost", 0.0, T); bs, sn, fr, nom, mn, mx, co = of(F, g, "bus", ""), of(F, g, "sign", 1.0), of(F, g, "p_nom_extendable", false), of(F, g, "p_nom", 0.0), of(F, g, "p_nom_min", 0.0), of(F, g, "p_nom_max", Inf), of(F, g, "capital_cost", 0.0)
    for (i, n) in enumerate(names_(F, g)); z = sized!(g, :generator, i, n, carrier[i], fr[i], nom[i], mn[i], mx[i], co[i], lo_[i]); u = z === nothing ? add!(n, :generator, carrier[i], i, times(lo_[i]), times(hi_[i]), 1.0, 0, mc_[i]) : add!(n, :generator, carrier[i], i, lo_[i], hi_[i], z..., mc_[i]); z !== nothing && z[2] < 0 && push!(todo, (:unit, u, n)); into!(bx[bs[i]], u, sn[i]); end
    g = "links"; carrier = of(F, g, "carrier", ""); lo_, hi_, mc_ = series(F, g, "p_min_pu", 0.0, T), series(F, g, "p_max_pu", 1.0, T), series(F, g, "marginal_cost", 0.0, T); fr, nom, mn, mx, co = of(F, g, "p_nom_extendable", false), of(F, g, "p_nom", 0.0), of(F, g, "p_nom_min", 0.0), of(F, g, "p_nom_max", Inf), of(F, g, "capital_cost", 0.0)
    ends = [(of(F, g, "bus$p", ""), p == 0 ? nothing : series(F, g, p == 1 ? "efficiency" : "efficiency$p", 1.0, T)) for p in 0:9 if has(F, "links_bus$p")]; ran = has(F, "links_t_p0_i") ? Set(String.(get_(F, "links_t_p0_i"))[vec(maximum(abs, get_(F, "links_t_p0"); dims=2)).>0]) : Set{String}(); rows = [p == 0 || !has(F, "links_t_p$(p)_i") ? nothing : Set(String.(get_(F, "links_t_p$(p)_i"))) for p in 0:9 if has(F, "links_bus$p")]; idle = Dict{String,Int}()
    for (i, n) in enumerate(names_(F, g)); z = sized!(g, :link, i, n, carrier[i], fr[i], nom[i], mn[i], mx[i], co[i], lo_[i]); u = z === nothing ? add!(n, :link, carrier[i], i, times(lo_[i]), times(hi_[i]), 1.0, 0, mc_[i]) : add!(n, :link, carrier[i], i, lo_[i], hi_[i], z..., mc_[i]); z !== nothing && z[2] < 0 && push!(todo, (:unit, u, n))
        for ((b, e), known_) in zip(ends, rows); b[i] == "" && continue; if known_ !== nothing && n in ran && !(n in known_) && any(!=(0), e[i]); k = "$(carrier[i]) to a bus of $(F_kind[b[i]])"; idle[k] = get(idle, k, 0) + 1; continue; end; into!(bx[b[i]], u, e === nothing ? -1.0 : e[i]); end; end
    append!(left, ["$(idle[k]) connections of links, $k: in the file, but not in its solution" for k in sort!(collect(keys(idle)))])
    g = "lines"; carrier = of(F, g, "carrier", ""); mu_ = series(F, g, "s_max_pu", 1.0, T); b0, b1, x_ = of(F, g, "bus0", ""), of(F, g, "bus1", ""), of(F, g, "x_pu_eff", NaN); fr, nom, mn, mx, co = of(F, g, "s_nom_extendable", false), of(F, g, "s_nom", 0.0), of(F, g, "s_nom_min", 0.0), of(F, g, "s_nom_max", Inf), of(F, g, "capital_cost", 0.0); edges = Tuple{Int,Int,Int,Float64}[]
    for (i, n) in enumerate(names_(F, g)); isfinite(x_[i]) && x_[i] > 0 || (push!(left, "line $n, $(b0[i]) to $(b1[i]): reactance $(x_[i]), it can carry nothing"); continue); z = sized!(g, :line, i, n, carrier[i], fr[i], nom[i], mn[i], mx[i], co[i]); z === nothing && error("line $n: free, without cost and ceiling")
        u = add!(n, :line, carrier[i], i, -mu_[i], mu_[i], z..., zeros(T)); into!(bx[b0[i]], u, -1.0); into!(bx[b1[i]], u, 1.0); push!(edges, (u, bx[b0[i]], bx[b1[i]], x_[i])); end
    g = "stores"; carrier = of(F, g, "carrier", ""); lo_, hi_, mc_, ls_ = series(F, g, "e_min_pu", 0.0, T), series(F, g, "e_max_pu", 1.0, T), series(F, g, "marginal_cost", 0.0, T), series(F, g, "standing_loss", 0.0, T); bs, sn, fr, nom, mn, mx, co = of(F, g, "bus", ""), of(F, g, "sign", 1.0), of(F, g, "e_nom_extendable", false), of(F, g, "e_nom", 0.0), of(F, g, "e_nom_min", 0.0), of(F, g, "e_nom_max", Inf), of(F, g, "capital_cost", 0.0); cy, e0 = of(F, g, "e_cyclic", false), of(F, g, "e_initial", 0.0)
    level!(n, c, b, at, l, h, s, k, kp, cyc, f, inf) = (push!(level, (; name=n, carrier=c, bus=b, at)); push!(llo, l); push!(lhi, h); push!(lsize, s); push!(lcap, k); push!(keep, kp); push!(cyclic, cyc); push!(first_, f); push!(inflow, inf); length(level)); holds!(s, u, x) = (push!(CI, s); push!(CJ, u); push!(CV, x))
    for (i, n) in enumerate(names_(F, g)); z = sized!(g, :store, i, n, carrier[i], fr[i], nom[i], mn[i], mx[i], co[i], lo_[i]); b = bx[bs[i]]; kp = (1 .- ls_[i]) .^ wl; s = z === nothing ? level!(n, carrier[i], b, i, (cy[i] && all(==(1), kp) ? fill(-Inf, T) : times(lo_[i])), times(hi_[i]), 1.0, 0, kp, cy[i], e0[i], zeros(T)) : level!(n, carrier[i], b, i, lo_[i], hi_[i], z..., kp, cy[i], e0[i], zeros(T)); z !== nothing && z[2] < 0 && push!(todo, (:level, s, n))
        u = add!(n, :store, carrier[i], i, fill(-Inf, T), fill(Inf, T), 1.0, 0, mc_[i]); into!(b, u, sn[i]); holds!(s, u, -1.0); end
    most_ = of(F, "generators", "e_sum_max", Inf); for (u, x) in collect(enumerate(unit)); x.part == :generator && isfinite(most_[x.at]) || continue; s = level!(x.name * " left", "left of " * x.carrier, 0, x.at, zeros(T), fill(Inf, T), 1.0, 0, ones(T), false, most_[x.at], zeros(T)); holds!(s, u, -1.0); end      # a year's energy of a generator: a level that starts with it
    g = "storage_units"; carrier = of(F, g, "carrier", ""); lo_, hi_, mc_, ls_, inf_ = series(F, g, "p_min_pu", -1.0, T), series(F, g, "p_max_pu", 1.0, T), series(F, g, "marginal_cost", 0.0, T), series(F, g, "standing_loss", 0.0, T), series(F, g, "inflow", 0.0, T); bs, sn, fr, nom, mn, mx, co = of(F, g, "bus", ""), of(F, g, "sign", 1.0), of(F, g, "p_nom_extendable", false), of(F, g, "p_nom", 0.0), of(F, g, "p_nom_min", 0.0), of(F, g, "p_nom_max", Inf), of(F, g, "capital_cost", 0.0); cy, e0, mh, es, ed = of(F, g, "cyclic_state_of_charge", false), of(F, g, "state_of_charge_initial", 0.0), of(F, g, "max_hours", 1.0), of(F, g, "efficiency_store", 1.0), of(F, g, "efficiency_dispatch", 1.0)
    for (i, n) in enumerate(names_(F, g)); z = sized!(g, :unit, i, n, carrier[i], fr[i], nom[i], mn[i], mx[i], co[i]); z === nothing && error("storage unit $n: free, without cost and ceiling"); b = bx[bs[i]]; s = level!(n, carrier[i], b, i, zeros(T), fill(mh[i], T), z..., (1 .- ls_[i]) .^ wl, cy[i], e0[i], inf_[i]); z[2] < 0 && push!(todo, (:level, s, n))
        u = add!(n, :dispatch, carrier[i], i, max.(lo_[i], 0.0), hi_[i], z..., mc_[i]); z[2] < 0 && push!(todo, (:unit, u, n)); into!(b, u, sn[i]); holds!(s, u, -1 / ed[i])
        any(<(0), lo_[i]) && (u = add!(n, :charge, carrier[i], i, zeros(T), max.(-lo_[i], 0.0), z..., zeros(T)); z[2] < 0 && push!(todo, (:unit, u, n)); into!(b, u, -sn[i]); holds!(s, u, es[i])); any(>(0), inf_[i]) && (u = add!(n, :spill, carrier[i], i, zeros(T), inf_[i], 1.0, 0, zeros(T)); holds!(s, u, -1.0)); end
    for (what, i, n) in todo; p, x = tie[n]; k = get(of_cap, p, 0); k > 0 || error("$n is tied to $p, which is no free capacity"); what == :unit ? (size_[i] = x; cap[i] = k) : (lsize[i] = x; lcap[i] = k); end
    for (q, (c_, l_, h_)) in more; k = of_cap[q]; z = caps[k]; caps[k] = merge(z, (; cost=z.cost + c_, lo=max(z.lo, l_), hi=min(z.hi, h_))); end      # what the tied ones cost, and their bounds
    isempty(flows) || append!(left, ["$(flows[k]) capacities of $k: free, without cost and ceiling, or fixed at infinity, so flows without a limit" for k in sort!(collect(keys(flows)))]); isempty(tied) || push!(left, "$(length(tied)) capacities given as tied to a partner")
    X = cycles(edges, length(bus), length(unit)); limits = Limit[]; lens = Dict(s => (has(F, s * "_length") ? of(F, s, "length", 0.0) : Float64[]) for s in ("lines", "links"))
    if has(F, "global_constraints_i"); gc(a, d) = of(F, "global_constraints", a, d); at = Dict(String(c) => i for (i, c) in enumerate(names_(F, "carriers")))
        for (n, ty, ca, se, G) in zip(names_(F, "global_constraints"), gc("type", "primary_energy"), gc("carrier_attribute", "co2_emissions"), gc("sense", "=="), gc("constant", 0.0))
            se in ("<=", ">=") || error("limit $n: sense $se"); U, La, Ca = Dict{Int,Float64}(), Dict{Int,Float64}(), Dict{Int,Float64}(); only_ = strip.(split(ca, ",")); bound = G
            if ty in ("primary_energy", "operational_limit"); em = ty == "primary_energy" ? of(F, "carriers", ca, 0.0) : Float64[]; f(c) = ty == "primary_energy" ? em[at[c]] : c == ca ? 1.0 : 0.0; eff = of(F, "generators", "efficiency", 1.0)
                for (u, x) in enumerate(unit); x.part == :generator && f(x.carrier) != 0 && (U[u] = f(x.carrier) / (ty == "primary_energy" ? eff[x.at] : 1.0)); end; for (s, x) in enumerate(level); f(x.carrier) != 0 && !cyclic[s] && (La[s] = -f(x.carrier); bound -= f(x.carrier) * first_[s]); end
            elseif ty in ("transmission_volume_expansion_limit", "transmission_expansion_cost_limit")
                for u in eachindex(unit); x = unit[u]; (x.part in (:line, :link) && x.carrier in only_) || continue; v = ty == "transmission_volume_expansion_limit" ? lens[x.part == :line ? "lines" : "links"][x.at] : of(F, x.part == :line ? "lines" : "links", "capital_cost", 0.0)[x.at]; cap[u] > 0 ? (Ca[cap[u]] = get(Ca, cap[u], 0.0) + v * size_[u]) : isfinite(lo[u][1]) && isfinite(hi[u][1]) || v == 0 || error("limit $n: $(x.name) has no capacity"); end
            elseif ty == "co2_atmosphere"; em = of(F, "carriers", ca, 0.0); on = of(F, "buses", "carrier", ""); for (s, x) in enumerate(level); any(u -> unit[u].part == :store && unit[u].name == x.name, eachindex(unit)) && x.bus > 0 && get(em, get(at, on[x.bus], 0), 0.0) != 0 && !cyclic[s] && (La[s] = 1.0; first_[s] == 0 || error("limit $n: $(x.name) does not start empty")); end      # PyPSA-Eur: what these stores hold at the end
            else; error("limit $n: type $ty"); end
            push!(limits, Limit(n, U, La, Ca, se == "<=", bound)); end; end
    limits = filter(limits) do l; (isempty(l.cap) || !isempty(l.unit) || !isempty(l.last)) && return true; g = l.less ? 1.0 : -1.0; least = sum(min(g * x * caps[k].lo, x == 0 ? 0.0 : g * x * caps[k].hi) for (k, x) in l.cap); least < g * l.bound - 1e-7abs(l.bound) && return true
        pinned = 0; for (k, x) in l.cap; x == 0 && continue; at_ = g * x > 0 ? caps[k].lo : caps[k].hi; caps[k] = merge(caps[k], (; lo=at_, hi=at_)); pinned += 1; end; push!(left, "limit $(l.name): the least its $pinned capacities can be is all it allows (bound $(l.bound), least $(g * least)); they are fixed there and the limit left out"); return false; end
    s_(R) = Series(R); n = length(unit); close(F.f)
    return Network(T, w, wg, wl, bus, String.(h5open(f -> read(f["buses_carrier"]), name)), load, unit, s_(lo), s_(hi), size_, cap, s_(mc), sparse(I, J, V, length(bus), n), varying, X, level, sparse(CI, CJ, CV, length(level), n), reduce(vcat, permutedims.(keep); init=zeros(0, T)), BitVector(cyclic), first_, reduce(vcat, permutedims.(inflow); init=zeros(0, T)), s_(llo), s_(lhi), lsize, lcap, caps, limits, left)
end
"""
part_of(n, steps; share): the program of some of the steps alone, in the order given, as if they were the whole time. `share`: the part of the year they stand for; what the year has once shrinks with it: the yearly cost of capacities, the first level and the size of levels that do not return to their start (a year's biomass, a year's storage of CO2), the bounds of limits on energy.
"""
function part_of(n::Network, steps; share=sum(n.w[steps]) / 8760)
    cut(s::Series) = Series(s.of, s.values[:, steps]); once = Set(n.levelcap[s] for s in eachindex(n.level) if !n.cyclic[s] && n.levelcap[s] > 0); kept = [n.cyclic[s] || n.levelcap[s] > 0 ? 1.0 : share for s in eachindex(n.level)]
    caps = [k in once ? merge(c, (; lo=c.lo * share, hi=c.hi * share)) : merge(c, (; cost=c.cost * share)) for (k, c) in enumerate(n.caps)]
    limits = [isempty(l.unit) && isempty(l.last) ? l : Limit(l.name, l.unit, l.last, l.cap, l.less, l.bound * share) for l in n.limits]
    return Network(length(steps), n.w[steps], n.wg[steps], n.wl[steps], n.bus, n.buskind, n.load[:, steps], n.unit, cut(n.lo), cut(n.hi), n.size, n.cap, cut(n.mc), n.B, [(b, u, x[steps]) for (b, u, x) in n.varying], n.X, n.level, n.C, n.keep[:, steps], n.cyclic, n.first .* [c ? 1.0 : share for c in n.cyclic], n.inflow[:, steps], cut(n.levello), cut(n.levelhi), n.levelsize .* kept, n.levelcap, caps, limits, vcat(n.left, "only $(length(steps)) of $(n.T) steps, as the whole time; they stand for $(round(share; sigdigits=4)) of a year"))
end
"Kirchhoff's second law: one row per independent cycle, reactances with the sign of the direction"
function cycles(edges, nb, nu)
    up = zeros(Int, nb); via = zeros(Int, nb); sign_ = zeros(nb); deep = fill(-1, nb); near = [Int[] for _ in 1:nb]; for (i, (_, a, b, _)) in enumerate(edges); push!(near[a], i); push!(near[b], i); end; used = falses(length(edges))
    for r in 1:nb; deep[r] >= 0 && continue; deep[r] = 0; q = [r]; while !isempty(q); a = popfirst!(q); for i in near[a]; _, x, y, _ = edges[i]; b = x == a ? y : x; deep[b] >= 0 && continue; deep[b] = deep[a] + 1; up[b] = a; via[b] = i; sign_[b] = x == a ? 1.0 : -1.0; used[i] = true; push!(q, b); end; end; end
    I, J, V = Int[], Int[], Float64[]; c = 0
    for (i, (u, a, b, x)) in enumerate(edges); used[i] && continue; c += 1; push!(I, c); push!(J, u); push!(V, x); p, q = b, a      # back from b to a through the tree
        while p != q; if deep[p] >= deep[q]; (v, _, _, y) = edges[via[p]]; push!(I, c); push!(J, v); push!(V, -sign_[p] * y); p = up[p]; else; (v, _, _, y) = edges[via[q]]; push!(I, c); push!(J, v); push!(V, sign_[q] * y); q = up[q]; end; end; end
    return sparse(I, J, V, c, nu)
end
end
