# What a window of rounds after a centre is above rounds 101 to 160, in spreads of the kinds' sums, from two repaired side checks (runs/H112/side). X65.
#   julia --project=. -t 2 theory/scripts/check_side_windows.jl RECORD.jls SIDE_E68.jls SIDE_big.jls
using Serialization, Statistics, Printf
sp=Dict("offwind"=>1.05,"onwind"=>1.75,"solar"=>1.5,"gas"=>.375,"battery"=>1.08,"H2"=>1.03)      # mean of the two runs' spreads per 1 %
q=deserialize(ARGS[1]); car=[c.carrier for c in q.caps]; q=nothing; GC.gc(); println("what a window of rounds is above rounds 101 to 160, in spreads of the sum; E68, big")
for k in unique(car); i=car.==k; print(rpad(k,9)); for (nm,W) in (("31-40",4:4),("41-60",5:6),("61-80",7:8),("81-100",9:10)); print(" | ",nm); for f in ARGS[2:3]; s=deserialize(f); x=s.kap[i]; t=[100*sum(s.check.tens[i,j].*x)/sum(x) for j in 1:16]; @printf(" %+.2f",(mean(t[W])-mean(t[11:16]))*sp[k]); end; end; print(" | the step itself"); for f in ARGS[2:3]; s=deserialize(f); x=s.kap[i]; t=[100*sum((s.check.tens[i,j].-s.check.b[i]).*x)/sum(x) for j in 11:16]; @printf(" %+.2f",-mean(t)*sp[k]); end; println(); end
