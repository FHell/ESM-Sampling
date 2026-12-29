"the free problem of a record of barrier/scripts/capacity_steps.jl, made as that script makes it (to the bit the same constants), and the state it was built from"
function free_problem(s, o=Dict())
    given = Dict(split(z, "="; limit=2) for z in s.args if occursin("=", z)); file(k, v) = String(get(o, k, get(given, k, v))); d = deserialize(file("data", "/p/tmp/hellmann/esm/runs/E68/free_n40_t24.jls")); d = merge(d, (; beta=get(s.law0, :factor, 1.0) .* d.beta)); q = deserialize(file("near", "/p/tmp/hellmann/esm/runs/E68/near_n40_T365_b1.jls"))
    all([(z.carrier, z.node, z.hi) for z in v] == [(z.carrier, z.node, z.hi) for z in s.caps] for v in (BR.free_caps(d), q.caps)) || error("other capacities than the record's"); return d, BR.free_dispatch(d, max.(q.c, 2e-3)), q
end
