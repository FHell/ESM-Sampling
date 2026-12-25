# Slow directions of the capacities in the two records of H57: julia --project=. campaigns/H57/exchange.jl K_E68_e0.1_s1.jls K_big_e0.1_s1.jls
using Serialization,Statistics,LinearAlgebra,Printf
A,B=deserialize.(ARGS); car=[c.carrier for c in A.caps]; node=[c.node for c in A.caps]; g=findall(==("gas"),car)
for n in (7,17,37,40); i=only(j for j in g if node[j]==n); println("gas $n hi ",round(A.caps[i].hi)); for s in (A,B); println("   ",s.start," GW: ",round.(s.kap[i,1:25:501]./1e3;digits=1),"  sigma ",round(s.widths[end][2][i];digits=3)," mean f*sigma ",round(mean(s.force[i,168:end])*s.widths[end][2][i];digits=2)); end; end
sd(s)=vec(std(s.kap[g,168:end];dims=2)); println("sum gas, spread ",round(std(vec(sum(A.kap[g,168:end];dims=1))))," MW; root of the sum of the squares of the single spreads ",round(norm(sd(A)))," ",round(norm(sd(B))))
Y=hcat(log.(A.kap[:,168:end]),log.(B.kap[:,168:end])); F=hcat(A.force[:,168:end],B.force[:,168:end]); sg=A.widths[end][2]
Z=(Y.-mean(Y;dims=2))./sg; E=eigen(Symmetric(Z*Z'/size(Z,2))); println("spread of the joint record in units of the widths, largest principal ones: ",round.(sqrt.(reverse(E.values)[1:12]);digits=1)); for k in 0:3; v=E.vectors[:,end-k]; o=sortperm(-abs.(v))[1:8]; println("  ",join(("$(car[i]) $(node[i]) $(round(v[i];digits=2))" for i in o),", ")); end
d=(vec(mean(log.(A.kap[:,168:end]);dims=2)).-vec(mean(log.(B.kap[:,168:end]);dims=2)))./sg; o=sortperm(-abs.(d))[1:12]; println("largest differences of the means in widths: ",join(("$(car[i]) $(node[i]) $(round(d[i];digits=1))" for i in o),", "))
