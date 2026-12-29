# X60/X61: times by the spread of a capacity over its width, and widths learned from the run itself, sqrt(spread of z / spread of the force) (thick wall; records of capacity_chain.jl), run: julia --project=. check_run_widths.jl RUN1.jls RUN2.jls
using Serialization, Statistics, Printf
function tau(x); n=length(x); y=x.-mean(x); v=sum(abs2,y)/n; v==0 && return 1.0; t=1.0; for l in 1:n-1; t+=2*sum(@views y[1:n-l].*y[l+1:n])/n/v; l>=5t && break; end; max(t,1.0); end
rk(x)=invperm(sortperm(x)); sp(a,b)=cor(rk(a),rk(b))
Q=deserialize.(ARGS); q=Q[1]; car=[c.carrier for c in q.caps]; D=q.widths[end][2]; w=q.law.w; W=max.(w,D./4); place(k)=k.+W.*log.(-expm1.(-k./W)); x=D./w; hi=[c.hi for c in q.caps]
Tl=mean(reduce(hcat,[[tau(log.(p.kap[i,201:end])) for i in eachindex(x)] for p in Q]);dims=2)[:]; Tz=mean(reduce(hcat,[(z=place(p.kap[:,201:end]); [tau(z[i,:]) for i in eachindex(x)]) for p in Q]);dims=2)[:]
sdz=mean(reduce(hcat,[vec(std(place(p.kap[:,201:end]);dims=2)) for p in Q]);dims=2)[:]./D; mk=mean(reduce(hcat,[vec(mean(p.kap[:,201:end];dims=2)) for p in Q]);dims=2)[:]
println("tau of log kappa 90% ",round(quantile(Tl,.9);digits=1),", of z ",round(quantile(Tz,.9);digits=1))
for (a,b) in ((0,2),(2,4),(4,8),(8,24.9),(24.9,26)); i=findall(u->a<=u<b,x); @printf(" D/w %4.1f-%4.1f n %4d: spread of z / D median %.2f 90%% %.2f; tau log median %.1f, tau z median %.1f 90%% %.1f; rank cor tau_z with spread/D %.2f, tau_log %.2f\n",a,b,length(i),median(sdz[i]),quantile(sdz[i],.9),median(Tl[i]),median(Tz[i]),quantile(Tz[i],.9),sp(Tz[i],sdz[i]),sp(Tl[i],sdz[i])); end
for (a,b) in ((0,.7),(.7,1),(1,1.4),(1.4,2),(2,3),(3,99)); i=findall(u->a<=u<b,sdz); isempty(i)||@printf(" spread/D %.1f-%4.1f n %4d: tau log median %.1f 90%% %.1f, tau z median %.1f, share of the slowest tenth (log) %.2f, D/w median %.1f\n",a,b,length(i),median(Tl[i]),quantile(Tl[i],.9),median(Tz[i]),count(Tl[i].>quantile(Tl,.9))/count(Tl.>quantile(Tl,.9)),median(x[i])); end
sd(X)=vec(std(X;dims=2))
new(p,u)=sqrt.(sd(place(p.kap[:,u]))./sd(p.force[:,u]))
A=new(Q[1],201:size(Q[1].kap,2)); B=new(Q[2],201:size(Q[2].kap,2)); C=new(Q[1],201:500); R=sqrt.(A.*B)./D
println("D_run / D: quantiles 1 10 50 90 99: ",round.(quantile(R,[.01,.1,.5,.9,.99]);digits=2),"; two seeds differ rms ",round(sqrt(mean(abs2,log.(A./B)));digits=3),", 300 steps against all ",round(sqrt(mean(abs2,log.(C./A)));digits=3))
rel=(sd(place(Q[1].kap[:,201:end])).+sd(place(Q[2].kap[:,201:end])))./2 ./D; fD=(sd(Q[1].force[:,201:end]).+sd(Q[2].force[:,201:end]))./2 .*D
for (a,b) in ((0,1),(1,1.4),(1.4,2),(2,99)); i=findall(u->a<=u<b,rel); @printf(" spread/D %.1f-%4.1f n %4d: force spread x D median %.2f 90%% %.2f, D_run/D median %.2f, new spread/D median %.2f, D_run x force spread %.2f\n",a,b,length(i),median(fD[i]),quantile(fD[i],.9),median(R[i]),median(rel[i]./R[i]),median(fD[i].*R[i])); end
