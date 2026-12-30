# How many capacities sit at their upper bound, and are they the slow ones (integrated times of log kappa)? 35 §35.1, X66.
#   julia --project=. -t 2 theory/scripts/check_upper_bound_times.jl RECORD.jls ...
using Serialization, Statistics, LinearAlgebra, Printf
tau(x)=(n=length(x);y=x.-mean(x);v=sum(abs2,y)/n;v==0 && return 1.0;t=1.0;for l in 1:n-1;t+=2dot(view(y,1:n-l),view(y,l+1:n))/(n-l)/v;l>=5t&&break;end;max(t,1.0))
for f in ARGS; q=deserialize(f); n=something(findlast(>(0),vec(sum(q.its;dims=1))),1)-1; first=min(200,n÷4); K=q.kap[:,first+2:n+1]; hi=[c.hi for c in q.caps]; D=q.widths[end][2]; car=[c.carrier for c in q.caps]; q=nothing; GC.gc()
 up=vec(mean(K.>hi'' .- D;dims=2)).>0.5; t=n>1000 ? [tau(log.(max.(K[i,:],1e-9))) for i in axes(K,1)] : Float64[]; println(basename(dirname(f)),"/",basename(f),": steps ",n,", capacities ",length(hi),", with a finite bound ",count(isfinite,hi),"; mostly within one width of it: ",count(up)," (",join(["$k $(count(up.&(car.==k)))/$(count(car.==k))" for k in unique(car)],", "),")")
 isempty(t) || @printf("   times: 90 %% all %.0f, near the bound median %.0f 90 %% %.0f, the others median %.0f 90 %% %.0f; of the slowest tenth near the bound: %.2f\n",quantile(t,.9),median(t[up]),quantile(t[up],.9),median(t[.!up]),quantile(t[.!up],.9),mean(up[t.>=quantile(t,.9)])); end
