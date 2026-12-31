# How much shortage does perfect foresight hide? (theory/38 §38.13) The one-place, one-store example of check_consistent_weeks.jl, exact by transfer matrices: the same capacities and weather, dispatched knowing the whole year,
# knowing the week that begins, or knowing the day only (the future then enters by its expected value function, by season). Days with shortage and energy not served per year. julia -t 1 check_foresight_shortage.jl   (seconds)
using Random, Statistics, Printf, LinearAlgebra
const B=0.6; const c=1.0; const V=25.0
nrm(v)=v./sum(v); season(w)=cos(2pi*(w-2)/52)
function week(rng,w) m=2.5season(w)+1.3randn(rng); [m+0.8randn(rng) for _ in 1:7]; end
function kernel(d,k,E,P,G) # weight of going from level i to level j in a day; times "short"; times energy not served
  h=E/(G-1); Z=zeros(G,G); S=zeros(G,G); U=zeros(G,G)
  for i in 1:G, j in 1:G; u=(j-i)*h; abs(u)>P+1e-9 && continue; x=d+u+0.06*max(u,0); y=x<=0 ? 0.0 : x<=k ? c*x : c*k+V*(x-k); w=exp(-B*y); Z[i,j]=w; x>k && (S[i,j]=w; U[i,j]=w*(x-k)); end; (Z,S,U); end
function sums(a,Ks,b) # days short and energy not served in a stretch with weights a at its start and b at its end, and the law of the level at its end
  A=[nrm(a)]; for K in Ks; push!(A,nrm(K[1]'*A[end])); end; e=nrm(A[end].*b); s=0.0; u=0.0
  for n in length(Ks):-1:1; Z,S,U=Ks[n]; z=dot(A[n],Z*b); s+=dot(A[n],S*b)/z; u+=dot(A[n],U*b)/z; b=nrm(Z*b); end; s,u,e; end
function sight(D,dem,m) # D[n]: the kernels of stretch n, m stretches a year; only the running stretch is known
  Y=length(D)÷m; o=zeros(size(D[1][1][1],1)); lb=[copy(o) for _ in 1:m]                                       # lb[n]: expected log value at the start of stretch n of the year
  for _ in 1:3, n in m:-1:1; b=exp.(lb[mod1(n+1,m)]); t=copy(o); for y in 1:Y; v=b; for K in reverse(D[(y-1)*m+n]); v=K[1]*v; end; t.+=log.(max.(v,1e-280)); end; t./=Y; lb[n]=t.-maximum(t); end
  f=nrm(o.+1); r=zeros(Y,2); for y in 1:Y, n in 1:m; Ks=D[(y-1)*m+n]; b=exp.(lb[mod1(n+1,m)]); v=b; for K in reverse(Ks); v=K[1]*v; end; s,u,f=sums(f./max.(v,1e-280),Ks,b); r[y,1]+=s; r[y,2]+=u; end; r; end
function test(name,E,P,k;G=41,years=60,seed=1)
  rng=MersenneTwister(seed); K=[[kernel(d,k,E,P,G) for d in week(rng,mod1(n,52))] for n in 1:52years]; N=length(K); o=nrm(ones(G)); b=Vector{Vector{Float64}}(undef,N+1); b[N+1]=o
  for n in N:-1:1; v=b[n+1]; for Q in reverse(K[n]); v=nrm(Q[1]*v); end; b[n]=v; end
  a=o; full=zeros(years,2); for n in 1:N; s,u,_=sums(a,K[n],b[n+1]); for Q in K[n]; a=nrm(Q[1]'*a); end; y=(n-1)÷52+1; full[y,1]+=s; full[y,2]+=u; end
  wk=sight(K,0,52); dy=sight([[Q] for w in K for Q in w],0,364); R=2:years-1; q(x,i)=mean(x[R,i]); top(x)=sort(x[R,2];rev=true)[1:3]./(length(R)*q(x,2))
  @printf("%-32s knows the year: %5.2f days, %6.2f energy | the week: %5.2f, %6.2f (%.1f x) | the day: %5.2f, %6.2f (%.1f x) | paired error of the ratios' energy %.2f %.2f | share of the three worst years %.2f %.2f %.2f\n",name,q(full,1),q(full,2),q(wk,1),q(wk,2),q(wk,2)/q(full,2),q(dy,1),q(dy,2),q(dy,2)/q(full,2),std(wk[R,2].-full[R,2])/sqrt(length(R))/q(full,2),std(dy[R,2].-full[R,2])/sqrt(length(R))/q(full,2),sum(top(full)),sum(top(wk)),sum(top(dy))); end
test("store of 2 days, like a battery",4.0,2.0,5.0); test("store of 2 weeks",28.0,2.0,4.5); test("store of 5 weeks, seasonal",100.0,3.0,4.5;G=81,years=40)
