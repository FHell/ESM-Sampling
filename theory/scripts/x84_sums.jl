# X84: mean capacities by kind of the 30 price points from their chains (last 700 steps), predictions 31 (first half), 32 and 34.   julia --project=. -t 1 theory/scripts/x84_sums.jl   from the root of a checkout, about a minute
using Serialization, Statistics, Printf, LinearAlgebra
R="/p/tmp/hellmann/esm/runs/H123"; pts=[parse.(Float64,split(l)) for l in eachline("theory/x84_points.txt") if !startswith(l,"#")]; kinds=["onwind","solar","offwind","gas","battery","H2"]
out="/p/tmp/hellmann/esm/theory/x84_sums.jls"; S=isfile(out) ? deserialize(out) : Dict{Int,Any}(); t0=time()
for p in pts; i=Int(p[1]); haskey(S,i) && continue; time()-t0>95 && break
  f= i==19 ? "$R/19/end.jls" : "$R/$i/run/from.jls"; q=deserialize(f); K=@view q.kap[:,end-699:end]; c=[startswith(x.carrier,"offwind") ? "offwind" : x.carrier for x in q.caps]
  m=zeros(6); e=zeros(6); for (j,k) in enumerate(kinds); s=vec(sum(K[c.==k,:];dims=1)); m[j]=mean(s); b=[mean(s[100a+1:100a+100]) for a in 0:6]; e[j]=std(b)/sqrt(7); end
  S[i]=(;m,e,h=p[2],f=p[3],s=p[4],steps=size(q.kap,2),beta=q.beta); q=nothing; GC.gc(); end
serialize(out,S); println(length(S)," points, GW (error of the mean from 7 blocks)")
if length(S)==30
 for i in 1:30; s=S[i]; @printf("%2d h %.2f f %3.0f s %.2f  ",i,s.h,s.f,s.s); for j in 1:6; @printf("%7.1f(%4.1f)",s.m[j]/1e3,s.e[j]/1e3); end; println(); end
 println("32: hydrogen at 26 over 1: ", S[26].m[6]/S[1].m[6]); println("31: gas capacity f 300 over 60: ", S[25].m[4]/S[22].m[4])
 X(i)=(a=log(S[i].h);b=log(S[i].f/120);c=log(S[i].s);[1,a,b,c,a^2,b^2,c^2,a*b,a*c,b*c]); A=reduce(hcat,[X(i) for i in 1:29])'
 for j in 1:6; y=[log(S[i].m[j]) for i in 1:29]; co=A\y; pr=exp(dot(co,X(30))); @printf("34: %-8s measured %.1f, fit %.1f, %+.1f %%; spread of the fit %.1f %%\n",kinds[j],S[30].m[j]/1e3,pr/1e3,100(pr/S[30].m[j]-1),100*sqrt(sum(abs2,y-A*co)/19)); end
end
