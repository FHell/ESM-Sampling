# What is left of the arrival of the prices after the 33 rounds thrown away: H109's trace of single rounds, a + b rho^i fitted to rounds 18 to 41, in spreads of the kinds' sums of a record. X65.
#   julia --project=. -t 2 theory/scripts/check_round_arrival.jl RECORD.jls
using Serialization, Statistics, LinearAlgebra, Printf
t=deserialize("/p/tmp/hellmann/esm/runs/H109/trace.jls"); q=deserialize(ARGS[1]); car=[c.carrier for c in q.caps]; w=q.law.w; r=q.set.r; f=q.gpu.first_; n=something(findlast(>(0),vec(sum(q.its;dims=1))),1)-1; cap=1 ./(r.*w); K=q.kap[:,2:n+1]; Z=K[:,max(1,n-199):n]; q=nothing; GC.gc(); println("steps in the trace ",[x.step for x in t]," accepted ",[sum(x.ok) for x in t]," shortened ",[count(isfinite,x.part) for x in t])
for k in unique(car); s=car.==k; x=vec(sum(Z[s,:]./w[s];dims=1)); spread=std(x)/100      # shift of the sum in its own spreads per % of the capital cost, b the same for all: Cov(S, b sum kappa/w)/sd(S)
 G=Float64[]; A=zeros(41); for e in t; b=100 .*vec(sum(e.s[s,:].*e.kap[s];dims=1))./sum(cap[s].*e.kap[s]); A.+=(b.-mean(b[34:41]))./length(t); end
 y=A[18:41]; i=collect(18.0:41); best=(Inf,0.,0.,0.); for rho in .80:.005:.99; X=[ones(24) rho.^(i.-37.5)]; c=X\y; e=sum(abs2,y-X*c); e<best[1] && (best=(e,rho,c[1],c[2])); end
 lo=Inf; hi=-Inf; for rho in .80:.005:.99; X=[ones(24) rho.^(i.-37.5)]; c=X\y; e=sum(abs2,y-X*c); e<best[1]*(1+4/21) && (lo=min(lo,c[1]); hi=max(hi,c[1])); end
 @printf("  %-8s by eights 2-9 .. 34-41: %s | factor a round %.3f, end %+.2f %% (range %+.2f to %+.2f) | 1 %% is %.2f spreads (spread of the last %d steps) | left over %+.2f spreads\n",k,join([@sprintf("%+.2f",mean(A[j:j+7])) for j in 2:8:34]," "),best[2],best[3],lo,hi,spread,size(Z,2),-best[3]*spread); end
