# X56: H86's last state of start E68 as the start of runs with other eps, calm 9, relax 3, stop 0.1; one side check every 100 steps.   julia start.jl RECORD OUTDIR
using Serialization, Statistics
s = deserialize(ARGS[1]); println(s.set, "\n", s.side, "\n", s.law0, "\n", s.args); m = s.set.calm + s.set.relax; println("steps ", s.state.step, ", its ", size(s.its), ", v^2 of the last 1000 steps ", mean(abs2, s.vel[:, end-999:end]))
for e in (0.1, 0.15, 0.2); r = merge(s, (; set=merge(s.set, (; eps=e, calm=9, relax=3, stop=0.1)), side=merge(s.side, (; check=100, from=s.state.step + 100)), its=s.its[1:12, :], ok=s.ok[1:12, :])); mkpath(joinpath(ARGS[2], "start$e")); serialize(joinpath(ARGS[2], "start$e", "K_E68.jls"), r); end
