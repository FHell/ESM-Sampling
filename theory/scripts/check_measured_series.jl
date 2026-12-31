# X65: what exact rounds add to the price of the centre, as the shift of a kind's sum in its spreads (those of the steps A to B): from every measurement of a run with hold=M, and from every long check.
#   julia --project=. -t 2 theory/scripts/check_measured_series.jl RECORD.jls A:B [SIDE.jls ...]      The held value is built up again with the sampler's own code and compared with the one saved.
using Serialization, Statistics, LinearAlgebra, Printf
include(joinpath(@__DIR__, "..", "..", "barrier", "gpu", "src", "shares.jl")); A,B=parse.(Int,split(ARGS[2],":"))
q=deserialize(ARGS[1]); g=q.gpu.share; st=g.state; D=q.widths[end][2]; w=q.law.w; W=haskey(q.law,:wall) ? q.law.wall : q.law.w; o=q.gpu.first_+1; car=[c.carrier for c in q.caps]; nk=length(D)
x(k)=W.*(k./W.+log.(-expm1.(-k./W)))./D; Q=holding(20,st.always,st.from,nk;slope=st.slope,w=st.w); J=findall(g.ran); kap=q.kap; r=q.set.r
val=Dict{Int,Vector{Float64}}(); held=Dict{Int,Vector{Float64}}(); gg(k)=-expm1.(-k./W); toB(y,k)=y./((D./w).*gg(k))
Js=Set(J); side=Dict{Int,Any}(); for f in ARGS[3:end]; s=deserialize(f); side[s.check.step]=(s.check,occursin("after",f),s.kap); end; off=st.at-J[end]      # step of index j: j + off
rows=Tuple{Int,String,Vector{Float64},Vector{Float64}}[]
for j in 1:size(g.res,2); step=j+off; k=kap[:,j+o]; z=abscissa(Q,k,x(k)); u=D.*r.*gg(k); y0=expected(Q,z); ye=y0
 if j in Js; e=u.*g.res[:,j]; ye=y0.+e; push!(rows,(step,"measured",toB(ye,k),k)); learn!(Q,j,z,ye,e); end
 if haskey(side,step); c,aft,ks=side[step]; k2=kap[:,j+o]; late=vec(mean(c.tens[:,11:16];dims=2)); w4=c.tens[:,4]; yb=toB(ye,k); println("check $step: capacities agree to ",round(maximum(abs,ks.-k2);sigdigits=2)," MW, last measurement ",Q.at+off," | b against late: ",round(cor(c.b,-late);digits=3)); push!(rows,(step,"check, late",yb.-c.b,k)); push!(rows,(step,"check, 31-40",yb.-c.b.+(w4.-late),k)); end; end
println("held value found again to ",round(maximum(abs,Q.h.-st.h);sigdigits=2)); kinds=["gas","battery","H2","solar","onwind","offwind"]
sprd=Dict(k=>(i=car.==k; std(vec(sum(kap[i,A:min(B+1,end)]./w[i];dims=1)))/100) for k in kinds)
for (s,n,b,k) in rows; s>=A || continue; println(@sprintf("%4d %-13s",s,n),join([(i=car.==c; @sprintf("%s %+6.2f",c,100*sum(b[i].*k[i])/sum(k[i])*sprd[c])) for c in kinds]," | "),"  level gas ",@sprintf("%+.2f",(i=car.=="gas"; v=vec(sum(kap[i,A:min(B+1,end)];dims=1)); (sum(k[i])-mean(v))/std(v)))); end
