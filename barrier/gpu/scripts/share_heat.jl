using Serialization, Statistics, LinearAlgebra
# X58: does the noise of rounds in a share of the steps heat the sums? The error e of the force's mean part from the side checks (units of the widths), its square per capacity and per kind, the heating expected, eps (1 - p) / (2 gamma p) |e|^2, and the squared velocity along e beside windows of a run with rounds in every step.
#   julia barrier/gpu/scripts/share_heat.jl PILOT.jls CONTROL.jls [steps of the pilot=200]
q,c=deserialize.(ARGS[1:2]); const M=length(ARGS)>2 ? parse(Int,ARGS[3]) : 200; const P=minimum(q.gpu.share.p)
car=[z.carrier for z in q.caps]; w=q.law.w; D=q.widths[end][2]; Q=q.law.q; rho=q.law.rho; n0=size(q.kap,2)-M
# error of the learned force from the side checks: f = r (1-e^-kap/w) beta cost b
g(k)=1 .-exp.(-k./w); cost=[z.cost for z in q.caps]
for K in unique(car)
  i=findall(==(K),car); E=[(k=q.kap[i,x.step+1]; D[i].*q.set.r.*g(q.kap[:,x.step+1])[i].*q.beta.*cost[i].*get(x,:base,x.b)[i]) for x in q.checks if x.step>n0]
  e=mean(E); u=e./norm(e); proj(z,r)=[dot(u,z.vel[i,t]) for t in r]
  a=proj(q,n0+31:size(q.kap,2)); s=[mean(abs2,proj(c,t:t+M-31)) for t in 202:M-30:1330]
  println(rpad(K,8)," n ",length(i)," mean square per unit ",round(mean(abs2,reduce(vcat,E));sigdigits=2)," |mean error|^2 ",round(norm(e)^2;sigdigits=3)," heating expected ",round(q.set.eps/(2*q.set.gamma)*(1-P)/P*norm(e)^2;sigdigits=2)," | v^2 along it: pilot ",round(mean(abs2,a);digits=2),"  H101 windows ",round.(s;digits=2))
end
