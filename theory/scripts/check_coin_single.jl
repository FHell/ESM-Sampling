# X58: does the heat of the coin, by the state of a unit as measured, shift the mean of single units (27 par. 27.16, H105)? Records of H104; 1 minute. run: julia --project=. -t 4 check_coin_single.jl
# single units of a kind with the residuals measured (by state), coin p, against the same without: does the kind's mean shift?
using Serialization, Statistics, Printf, Random, LinearAlgebra
R="/p/tmp/hellmann/esm/runs/"; Q=[deserialize(R*"H104/run/share_$s.jls") for s in (505,606)]; q=Q[1]; car=[c.carrier for c in q.caps]; w=q.law.w; D=q.widths[end][2]; rr=q.set.r; ep=q.set.eps; ga=q.set.gamma; o=exp(-ga*ep); nb=24
function data(k); i=findall(==(k),car); X=Float64[]; E=Float64[]; N=Float64[]; for p in Q; sh=p.gpu.share; ran=[j for j in 201:size(sh.res,2) if sh.ran[j] && all(isfinite,@view sh.res[:,j])]; off=size(p.kap,2)-size(sh.res,2)
   for j in ran, a in i; x=p.kap[a,j+off]/w[a]; g=-expm1(-x); push!(X,x); push!(E,D[a]*rr*g*sh.res[a,j]); push!(N,(D[a]*rr*g*p.noise[a,j+off])^2/p.set.relax); end; end; X,E,N,i; end
F(x,a,b,d)=(g=-expm1(-x); d*(g*(-a-2b*x)+(1-g)))        # force on z/w times D/w, law exp(-a x - b x^2) of x = kappa/w
xof(z)=z>0 ? z+log1p(exp(-z)) : log1p(exp(z))
function fit(m,s); xs=range(0.003,60;length=12000); a,b=1/m,0.0; f(a,b)=(l=-a.*xs.-b.*xs.^2; p=exp.(l.-maximum(l)); p./=sum(p); u=sum(p.*xs); (u,sqrt(sum(p.*(xs.-u).^2)))); for _ in 1:60; u,v=f(a,b); h=1e-5; u1,v1=f(a+h,b); u2,v2=f(a,b+h); J=[(u1-u)/h (u2-u)/h; (v1-v)/h (v2-v)/h]; st=J\[m-u,s-v]; st.*=min(1,0.2/maximum(abs,st)); a+=st[1]; b+=st[2]; end; a,b; end
function sim(k,p,a,b,d,edges,bins,mode; M=6000,n=1500,seed=1)
  acc=zeros(3,Threads.nthreads()*4); L=size(acc,2)
  Threads.@threads for c in 1:L; rng=Xoshiro(seed*1000+c); s0=s1=v2=0.0; cnt=0
    for m in 1:M÷L; x=0.5+rand(rng)*2; z=x+log(-expm1(-x)); v=randn(rng); z0,v0=z,v; f=F(x,a,b,d); f0=f; lo=-6.5
      for t in 1:n; xi=randn(rng); co=rand(rng)<p; r1=rand(rng)
        v+=ep/2*f; z+=ep/2*d*v; v=o*v+sqrt(1-o^2)*xi; z+=ep/2*d*v; z<lo && (z=2lo-z; v=-v); x=xof(z); B=bins[clamp(searchsortedfirst(edges,x)-1,1,length(bins))]; e=B[1+floor(Int,r1*length(B))]; mode==2 && (e=mean_[k]*sign(r1-.5)); f=F(x,a,b,d)+(co ? (1/p-1)*e : -e); v+=ep/2*f
        v0+=ep/2*f0; z0+=ep/2*d*v0; v0=o*v0+sqrt(1-o^2)*xi; z0+=ep/2*d*v0; z0<lo && (z0=2lo-z0; v0=-v0); x0=xof(z0); f0=F(x0,a,b,d); v0+=ep/2*f0
        t>200 && (s0+=x0; s1+=x; v2+=v^2-v0^2; cnt+=1); end; end; acc[:,c].=(s0,s1,v2)./cnt; end
  dx=(acc[2,:].-acc[1,:])./mean(acc[1,:]); (100mean(dx),100std(dx)/sqrt(L),mean(acc[3,:]),mean(acc[1,:])); end
mean_=Dict{String,Float64}()
for (k,obs) in (("H2",0.43),("battery",0.05),("gas",0.01)); X,E,N,i=data(k); mean_[k]=sqrt(mean(abs2,E)); ed=quantile(X,range(0,1;length=nb+1)); bins=[E[(X.>=ed[j]).&(X.<=ed[j+1])] for j in 1:nb]
  u=201:1501; m=median(vec(mean(q.kap[i,u];dims=2))./w[i]); s=median(vec(std(q.kap[i,u];dims=2))./w[i]); a,b=fit(m,s); d=median(D[i]./w[i])
  @printf("%-8s D/w %.2f mean %.2f spread %.2f | e^2 %.4f, of it noise of the rounds %.4f | e^2 by x (4 groups) %s | mean e %s\n",k,d,m,s,mean(abs2,E),mean(N),join([@sprintf("%.4f",mean(mean(abs2,bins[j]) for j in g)) for g in (1:3,4:9,10:18,19:24)]," "),join([@sprintf("%+.3f",mean(mean(bins[j]) for j in g)) for g in (1:3,4:9,10:18,19:24)]," "))
  for (p,mo) in ((.1,1),(.1,2),(.2,1)); z=sim(k,p,a,b,d,ed,bins,mo); @printf("     p %.1f %-28s: mean shifts %+.3f ± %.3f %% (seen %+.2f at 0.1), v2 %+.4f\n",p,mo==1 ? "residuals by state" : "same size everywhere",z[1],z[2],obs,z[3]); end; end
