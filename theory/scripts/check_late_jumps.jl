# X65: how far windows of ten rounds of the long side checks of H112's first count lie from their last 60 rounds, per kind in spreads of the counted steps: are there late jumps?
#   julia --project=. -t 2 theory/scripts/check_late_jumps.jl RUNS SIDE.jls ...      (RUNS/count/K_{E68,big}.jls)
using Serialization, Statistics, Printf
E=Dict{String,Vector{NamedTuple}}(); kinds=["gas","battery","H2","solar","onwind","offwind"]; A=Dict(k=>Matrix{Float64}(undef,16,0) for k in kinds)
for k in ("E68","big"); q=deserialize("$(ARGS[1])/count/K_$k.jls"); car=[c.carrier for c in q.caps]; s_=Dict(c=>(i=car.==c; std(vec(sum(q.kap[i,512:end]./q.law.w[i];dims=1)))/100) for c in kinds); q=nothing; GC.gc()
 for f in filter(z->startswith(basename(z),k),ARGS[2:end]); s=deserialize(f); c=s.check; for m in kinds; i=car.==m; v=[100*sum(c.tens[i,t].*s.kap[i])/sum(s.kap[i])*s_[m] for t in 1:16]; A[m]=hcat(A[m],v.-mean(v[11:16])); end; end; end
n=size(A["gas"],2); println(n," checks; in spreads of the counted steps")
for m in kinds; M=A[m]; o=M[9:16,:]; @printf("%-8s largest departure of a window of ten from the last 60: windows 4 %.2f | 5-8 %.2f | 9-16 %.2f (rms %.2f) | rounds 81-100: mean %+.2f, scatter %.2f, largest %.2f\n",m,maximum(abs,M[4,:]),maximum(abs,M[5:8,:]),maximum(abs,o),sqrt(mean(abs2,o)),mean(M[9:10,:]),std(vec(mean(M[9:10,:];dims=1))),maximum(abs,mean(M[9:10,:];dims=1))); end
println("gas, all windows from 5 on, largest first: ",round.(sort(vec(abs.(A["gas"][5:16,:]));rev=true)[1:12];digits=2))
