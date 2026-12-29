# Hot capacities by width over wall (theory/27 par. 27.17), run: julia --project=. check_wall_heat.jl RECORD.jls...
using Serialization, Statistics, Printf
for f in ARGS
  q=deserialize(f); car=[c.carrier for c in q.caps]; n=size(q.kap,2)-1; while n>1 && all(iszero,@view q.vel[:,n]); n-=1; end
  D=q.widths[end][2]; w=q.law.w; e=q.set.eps; x=e.*D./w; V=q.vel[:,1:n].^2; m=vec(mean(V[:,101:n];dims=2)); hi=vec(maximum(q.kap[:,1:n];dims=2))
  println("== ",basename(f)," n ",n," eps ",e," q ",typeof(q.law.q)," D/w quantiles 10 50 90 99 100: ",round.(quantile(D./w,[.1,.5,.9,.99,1]);digits=1)," cap fields ",keys(q.caps[1]))
  for k in unique(car); i=findall(==(k),car); @printf("  %-8s eps D/w median %.2f 90%% %.2f 99%% %.2f max %.2f, w median %.3g, D median %.3g\n",k,median(x[i]),quantile(x[i],.9),quantile(x[i],.99),maximum(x[i]),median(w[i]),median(D[i])); end
  # near the wall at zero: kappa < w ; else interior
  for (a,b) in ((0,.1),(.1,.3),(.3,1),(1,2),(2,4),(4,8),(8,1e9)); i=findall(z->a<=z<b,x); isempty(i) && continue; nz=[any(<(w[j]/2),@view q.kap[j,101:n]) for j in i]; g=i[nz]
    @printf("  eps D/w %4.1f-%-5.3g: n %5d  v2 %.3f  |v|>4 %.1e ; of these touching zero %4d: v2 %.3f  |v|>4 %.1e\n",a,b,length(i),mean(m[i]),mean(V[i,101:n].>16),length(g),isempty(g) ? NaN : mean(m[g]),isempty(g) ? NaN : mean(V[g,101:n].>16)); end
  for j in partialsortperm(m,1:6;rev=true); @printf("   %-8s v2 %.2f D %.4g w %.3g eps D/w %.2f, largest %.4g\n",car[j],m[j],D[j],w[j],x[j],hi[j]); end
end
