# Autocorrelation times by width over wall (theory/27 par. 27.17), run: julia --project=. check_wall_times.jl RECORD.jls...
using Serialization, Statistics, Printf
function tau(x); n=length(x); y=x.-mean(x); v=sum(abs2,y)/n; v==0 && return 1.0; t=1.0; for l in 1:n-1; t+=2*sum(@views y[1:n-l].*y[l+1:n])/n/v; l>=5t && break; end; max(t,1.0); end
Q=deserialize.(ARGS); q=Q[1]; car=[c.carrier for c in q.caps]; D=q.widths[end][2]; w=q.law.w; x=D./w; hi=[c.hi for c in q.caps]
T=reduce(hcat,[begin n=size(p.kap,2)-1; [tau(log.(p.kap[i,201:n])) for i in eachindex(x)] end for p in Q]); Z=reduce(hcat,[begin n=size(p.kap,2)-1; [tau(Float64.(p.kap[i,201:n])) for i in eachindex(x)] end for p in Q])
t=vec(mean(T;dims=2)); z=vec(mean(Z;dims=2)); s=quantile(t,.9); @printf("eps %.2f; tau of log kappa: median %.1f, 90%% %.1f, 99%% %.1f; of kappa: %.1f %.1f %.1f\n",q.set.eps,median(t),s,quantile(t,.99),median(z),quantile(z,.9),quantile(z,.99))
for (a,b) in ((0,2),(2,4),(4,8),(8,16),(16,26)); i=findall(u->a<=u<b,x); @printf("  D/w %2d-%2d: n %4d, tau log median %.1f 90%% %.1f, tau kappa median %.1f 90%% %.1f, in the slowest tenth %.2f of them, share of the slowest tenth %.2f; mean kappa/D %.2f\n",a,b,length(i),median(t[i]),quantile(t[i],.9),median(z[i]),quantile(z[i],.9),mean(t[i].>s),count(t[i].>s)/count(t.>s),median([mean(q.kap[j,201:end]) for j in i]./D[i])); end
j=setdiff(eachindex(x),findall(>=(4),x)); @printf("  if those with D/w>4 were as the others: 90%% %.1f, 99%% %.1f\n",quantile(t[j],.9),quantile(t[j],.99))
