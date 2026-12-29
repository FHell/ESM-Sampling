# H104: H101's start E68 with another seed.   julia start.jl RECORD.jls OUT.jls SEED
using Serialization
s = deserialize(ARGS[1]); s.set.eps == 0.15 && s.state.step == 0 || error("another start"); s = merge(s, (; set=merge(s.set, (; seed=parse(Int, ARGS[3]))))); mkpath(dirname(ARGS[2])); serialize(ARGS[2], s); println(s.start, " ", s.set)
