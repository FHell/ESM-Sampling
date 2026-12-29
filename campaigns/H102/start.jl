# H102: a start of X53's preparation (runs/G5/start1730, made by barrier/gpu/scripts/prepare_first.jl and first_centre.jl) with the settings of the run: k 43, calm 36, eps 0.15, a seed of its own. The first force is from the old settings; steps up to 200 are not judged.   julia start.jl RECORD.jls OUT.jls SEED
using Serialization
s = deserialize(ARGS[1]); s.set.relax == 3 && s.set.stop == 0.1 && s.set.alpha == 0.85 && s.side.check == 25 && s.side.rounds == 60 && s.law0.slow == "100:0.05" || error("another start")
s = merge(s, (; set=merge(s.set, (; k=43.0, calm=36, eps=0.15, seed=parse(Int, ARGS[3]))))); tall(v) = (w = zeros(eltype(v), s.set.calm + s.set.relax, size(v, 2)); w[axes(v, 1), :] .= v; w); s = merge(s, (; its=tall(s.its), ok=tall(s.ok)))      # the record's room for the rounds of a step
mkpath(dirname(ARGS[2])); serialize(ARGS[2], s); println(s.set)
