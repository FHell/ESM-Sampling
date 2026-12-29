# Seconds of the way to a new centre against the size of the moves (X60), run: julia --project=. check_way_moves.jl RECORD.jls...
using Serialization, Statistics, Printf
rk(x)=invperm(sortperm(x)); sp(a,b)=cor(rk(a),rk(b))
for f in ARGS
  q=deserialize(f); n=size(q.kap,2)-1; while n>1 && all(iszero,@view q.vel[:,n]); n-=1; end; D=q.widths[end][2]; w=q.law.w; car=[c.carrier for c in q.caps]
  println("== ",basename(f)," drag ",typeof(q.drag)," seconds ",typeof(q.seconds)," ",size(q.seconds)," gpu ",q.gpu isa NamedTuple ? keys(q.gpu) : typeof(q.gpu))
  sec=q.seconds isa AbstractMatrix ? q.seconds[1,:] : [s[1] for s in q.seconds]; m=length(sec); W=max(31,m-n+31):m; off=size(q.kap,2)-m
  K=q.kap; dk=[K[:,s+off].-K[:,s+off-1] for s in W]; rel=[maximum(abs.(d)./max.(K[:,s+off-1],1.0)) for (d,s) in zip(dk,W)]; small=[maximum(log.(max.(K[:,s+off-1],.1)./max.(K[:,s+off],.1))) for s in W]
  up=[maximum(log.(max.(K[:,s+off],.1)./max.(K[:,s+off-1],.1))) for s in W]; big=[maximum(abs,d) for d in dk]; t=sec[W]; st=findall(>(13.3),D./w); hs=[maximum(abs.(d[st])) for d in dk]; l2=[sqrt(sum(abs2,d./D)) for d in dk]
  @printf("  way seconds median %.1f 90%% %.1f max %.1f, share of all the way's time in ways > 20 s: %.2f (%d of %d)\n",median(t),quantile(t,.9),maximum(t),sum(t[t.>20])/sum(t),count(t.>20),length(t))
  @printf("  rank correlation of seconds with: largest move MW %.2f, of the stiff %.2f, norm in widths %.2f, largest fall log %.2f, largest rise log %.2f\n",sp(t,big),sp(t,hs),sp(t,l2),sp(t,small),sp(t,up))
  for j in partialsortperm(t,1:min(6,length(t));rev=true); d=dk[j]; a=argmax(abs.(d)); fa=argmax(log.(max.(K[:,W[j]+off-1],.1)./max.(K[:,W[j]+off],.1))); @printf("   step %d: %.0f s, largest move %s %.0f MW (D/w %.0f), largest fall %s %.0f -> %.2f\n",W[j],t[j],car[a],d[a],D[a]/w[a],car[fa],K[fa,W[j]+off-1],K[fa,W[j]+off]); end
end
