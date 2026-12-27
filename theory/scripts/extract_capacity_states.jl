# States of two runs with moving capacities as text for check_capacity_curvature.jl: per state "carrier node capacity" lines.   julia extract_capacity_states.jl RUN1.jls RUN2.jls OUTPREFIX STEP ...
using Serialization, Statistics
let l = 0
    for f in ARGS[1:2]
        q = deserialize(f); println(f, " start ", q.start, " size of kap ", size(q.kap), " beta ", q.beta, " r ", q.set.r)
        for s in parse.(Int, ARGS[4:end]); l += 1; open(ARGS[3] * "_$l.txt", "w") do g; for (i, c) in enumerate(q.caps); println(g, c.carrier, " ", c.node, " ", q.kap[i, s]); end; end; end
    end
end
