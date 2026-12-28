# E76 (X29), step 3 (root environment): the problem at fixed capacities for stage_c.jl, from a problem with free ones and what near_optimal.jl made of it.
#   nice -n 19 julia --project=. barrier/scripts/fix_capacities.jl FREE.jls NEAR.jls OUT.jls [beta=4e-5] [per=99645] [unfinished=on] [of=FREE2.jls]
# unfinished=on: NEAR may also be a saved state of near_optimal.jl (state_<name>.jls) whose run has not arrived; its capacities as they are.
# of: NEAR belongs to the problem FREE2, the same system with other time steps; its capacities go over unit by unit (carrier, node, bounds, annual cost, as `key`; both must list the same ones, in any order).
# FREE: extract_series.jl or extract_capacity.jl; NEAR: near_<name>.jls. Capacities, load less renewables, running cost of renewables, pairs: `fixed_problem` (src/longstep.jl). beta x n / per, n the number of coordinates of the
# form without burning at these capacities: constant coldness (per: 40 nodes x 365 steps). The states stay: they are shares of the capacities.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Serialization
const BR = Barrier
key(z) = (z.carrier, z.node, z.lo, z.hi, z.cost)
"the capacities q of the problem f in the order of the units of d"
function other_steps(d, f, q, name)
    caps, old = BR.free_caps(d), BR.free_caps(f); key.(q.caps) == key.(old) || error("the capacities are not those of $name"); at = Dict(key(z) => i for (i, z) in enumerate(old)); length(at) == length(old) == length(caps) && Set(keys(at)) == Set(key.(caps)) || error("$name lists other units")
    for k in (:N, :unode, :ucar, :snode, :scar, :h, :b, :lim, :kcap); getfield(d, k) == getfield(f, k) || error("$name: other $k"); end; new = [at[key(z)] for z in caps]
    println("capacities of $name ($(f.dt) h steps, here $(d.dt)): the same $(length(caps)) units, $(new == eachindex(new) ? "in the same order" : "in another order")"); return merge(q, (; caps, c=q.c[new]))
end
function main(args)
    o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); isempty(setdiff(keys(o), ["beta", "per", "unfinished", "of"])) || error("options $(keys(o))"); free, near, out = filter(z -> !occursin("=", z), args); d = deserialize(free); q = deserialize(near); late = get(o, "unfinished", "off") == "on"; late && !haskey(q, :c) && (k = BR.free_caps(haskey(o, "of") ? deserialize(o["of"]) : d); q = (; caps=k, c=q.x[end-length(k)+1:end], ok=false); println("capacities of a state that has not arrived: $near"))      # the capacities are the last coordinates, in both orders
    q.ok || late || error("$near: the centre was not reached")
    caps = BR.free_caps(d); haskey(o, "of") && (q = other_steps(d, deserialize(o["of"]), q, o["of"])); key.(q.caps) == key.(caps) || error("$near has other capacities than $free"); all(z -> z[2].lo < z[1] < z[2].hi, zip(q.c, caps)) || error("a capacity not strictly inside its bounds")
    p = BR.fixed_problem(d, q.c); R = BR.real_system(p; burn=false); n = BR.ncoord(R.sys.P); length(R.units) + length(R.stores) == count(>(1e-6), p.Acap) + count(>(1e-6), p.ks) || error("units"); beta = parse(Float64, get(o, "beta", "4e-5")) * n / parse(Float64, get(o, "per", "99645")); p = merge(p, (; beta))
    x = BR.from_device(R, p.states[1], 1; inner=0.02); u = BR.slacks(R.sys.P, x); w, i = findmin(u); println("$n coordinates, $(length(u)) limits, beta $beta; start $(p.states[1].label), 2 % inside: smallest distance $w MW ($(R.sys.kind[i]))")
    for c in unique(z.carrier for z in caps); j = findall(z -> z.carrier == c, caps); k = q.c[j]; println("  $c: sum $(round(sum(k) / 1e3; digits=2)) GW, smallest $(round(minimum(k); sigdigits=3)) MW, below 1 MW $(count(<(1), k)), below 10 MW $(count(<(10), k)) of $(length(k))"); end
    for (what, k, cars) in (("unit", p.Acap, p.ucar), ("store", p.ks, p.scar)); z = findall(<=(1e-6), k); isempty(z) || println("  left out, no capacity: ", join(("$(count(==(c), cars[z])) $what $c" for c in unique(cars[z])), ", ")); end
    mkpath(dirname(abspath(out))); serialize(out, p); println(out)
end
main(ARGS)
