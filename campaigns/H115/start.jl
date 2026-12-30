# H115: a start of H108 with another seed.   julia start.jl RECORD.jls OUT.jls SEED
using Serialization
s = deserialize(ARGS[1]); s.state.step == 0 || error("not a start"); s = merge(s, (; set=merge(s.set, (; seed=parse(Int, ARGS[3]))))); mkpath(dirname(ARGS[2])); serialize(ARGS[2], s); println(s.start, " ", s.set)
