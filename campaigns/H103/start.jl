# H103: H101's start with another seed (the starts change seeds: E68 202, big 101).   julia start.jl RECORD.jls OUT.jls SEED
using Serialization
s = deserialize(ARGS[1]); s.set.eps == 0.15 && s.state.step == 0 || error("another start"); s = merge(s, (; set=merge(s.set, (; seed=parse(Int, ARGS[3]))))); mkpath(dirname(ARGS[2])); serialize(ARGS[2], s); println(s.start, " ", s.set)
