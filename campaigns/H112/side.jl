# H112, for side.sbatch: `step RECORD` prints the last step of a record the next one with rounds and M; `keep RECORD OUT` writes its last side check alone, with the capacities it was made at
using Serialization
q = deserialize(ARGS[2]); if ARGS[1] == "step"; (t = q.gpu.share.state; println(q.state.step, " ", t.at + t.every, " ", t.every)); else c = q.checks[end]; c.step == q.state.step && size(c.tens, 2) >= 8 || error("no side check at the last step"); f = ARGS[3]; serialize(f * ".new", (; check=c, kap=q.kap[:, c.step+1], first_=q.gpu.first_, q.start)); mv(f * ".new", f; force=true); end
