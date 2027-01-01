# Load not served in two steps per node and hour (theory/40 §40.6, NEXT_EXPERIMENTS X83): up to `part` of the hour's load at the price c_shed of the file, beyond that at v2. Default of every other script: one price, nothing changes there.
#   julia two_prices.jl IN.jls OUT.jls [part=0.05] [v2=30000] [v1=c_shed of IN]        IN: a problem file of extract_series.jl; then prepare_first.jl, prepare_steps.jl as always; screen_states.jl with problem=OUT
# How: a unit "cut" at every node, capacity `part` of the year's largest load there, `uavail` its share in every step (1 for all other units), running cost v1; the unbounded variable of load not served pays v2.
# The load is free.load, which has everything fixed that depends on the weather taken off already: an error if there is such a thing (cren0).
using Serialization, Printf
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[3:end]); all(in(("part", "v2", "v1")), keys(o)) || error("options"); d = deserialize(a[1]); part = parse(Float64, get(o, "part", "0.05")); v2 = parse(Float64, get(o, "v2", "30000")); v1 = parse(Float64, get(o, "v1", string(d.c_shed)))
    haskey(d, :uavail) && error("has two prices already"); d.free.cren0 == 0 || error("fixed renewables are taken off the load"); 0 < v1 <= v2 || error("prices"); load = d.free.load; (; N, T) = d; minimum(load) > 0 || error("a load of 0"); peak = vec(maximum(load; dims=2)); nu = length(d.unode)
    uavail = [ones(T, nu) permutedims(load ./ peak)]; cap = part .* peak; states = [merge(s, (; omega=cat(s.omega, fill(0.5, size(s.omega, 1), T, N); dims=3))) for s in d.states]
    e = merge(d, (; c_shed=v2, mc=[d.mc; fill(v1, N)], unode=[d.unode; 1:N], ucar=[d.ucar; fill("cut", N)], Acap=[d.Acap; cap], kg=[d.kg; cap], gav=[d.gav; ones(N)], states, uavail)); serialize(a[2], e)
    @printf("%s: up to %.3g of the load at %.0f, beyond at %.0f EUR/MWh; first step at most %.1f MW at a node, %.1f GW together; %d units\n", a[2], part, v1, v2, maximum(cap), sum(cap) / 1e3, nu + N)
end
main(ARGS)
