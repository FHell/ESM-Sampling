# Single weeks instead of whole years, storage at both ends (theory/38 §38.11, Lemma 146). One place, one store, one backup; days as steps; exact by transfer matrices on a grid of levels. julia -t 1 check_consistent_weeks.jl   (about half a minute)
# Income of the backup (V-c) P(short) per year: whole sequence of weeks (the truth) against weeks alone with five treatments of the ends.
using Random, Statistics, Printf, LinearAlgebra
const B=0.6; const c=1.0; const V=25.0; 
function kernel(d,k,E,P,G) # weight of going from level i to level j in one day; and the same times "short"
  h=E/(G-1); Z=zeros(G,G); S=zeros(G,G)
  for i in 1:G, j in 1:G; u=(j-i)*h; abs(u)>P+1e-9 && continue; x=d+u+0.06*max(u,0); y=x<=0 ? 0.0 : x<=k ? c*x : c*k+V*(x-k); w=exp(-B*y); Z[i,j]=w; S[i,j]=x>k ? w*B*(V-c) : 0.0; end; Z,S; end
season(w)=cos(2pi*(w-2)/52)
function week(rng,w) m=2.5season(w)+1.3randn(rng); [m+0.8randn(rng) for _ in 1:7]; end                         # demand less wind and sun; independent weeks, given the season
nrm(v)=v./sum(v)
fwd(a,Zs)=(for Z in Zs; a=nrm(Z'*a); end; a); bwd(b,Zs)=(for Z in reverse(Zs); b=nrm(Z*b); end; b)
function income(a,Ks,b) # of one week with weights a at its start and b at its end
  A=[a]; for (Z,_) in Ks; push!(A,nrm(Z'*A[end])); end; t=0.0; for n in length(Ks):-1:1; Z,S=Ks[n]; t+=dot(A[n],S*b)/dot(A[n],Z*b); b=nrm(Z*b); end; t; end
function ends(a,Ks,b); f=a; for (Z,_) in Ks; f=nrm(Z'*f); end; g=b; for (Z,_) in reverse(Ks); g=nrm(Z*g); end; nrm(a.*g),nrm(f.*b); end
function test(name,E,P,k;G=41,years=60,seed=1)
  rng=MersenneTwister(seed); N=52years; K=[[kernel(d,k,E,P,G) for d in week(rng,mod1(n,52))] for n in 1:N]; o=nrm(ones(G)); a=Vector{Vector{Float64}}(undef,N+1); b=similar(a); a[1]=o; b[N+1]=o
  for n in 1:N; a[n+1]=fwd(a[n],first.(K[n])); end; for n in N:-1:1; b[n]=bwd(b[n+1],first.(K[n])); end
  R=53:N-52; Y=length(R)/52; full=[income(a[n],K[n],b[n+1]) for n in R]; truth=sum(full)/Y
  L=range(0,E,G); av(v,n)=[v[m] for m in mod1(n,52):52:N+1 if 52<m<=N-52]                                       # all years' weights at the same point of the season
  other(n,j)=mod1(n+52j-53,length(R))+52
  mix=[(17,31),(5,44),(23,9),(38,12),(50,27),(11,53)]; per(f)=(v=[f(n) for n in R]; [sum(v[52(y-1)+1:52y]) for y in 1:length(R)÷52]); dif=per(n->mean(income(a[other(n,i)],K[n],b[other(n,j)+1]) for (i,j) in mix)).-[sum(full[52(y-1)+1:52y]) for y in 1:length(R)÷52]; cons=truth+mean(dif); se=std(dif)/sqrt(length(dif))                                          # weights at the ends from other years' pasts and futures
  p=[(x=nrm(mean(av(a,n).|>nrm)); x) for n in 1:52]; q=[nrm(mean(nrm.(av(b,n)))) for n in 1:52]
  lin(v)=(l=log.(max.(v,1e-300)); m=nrm(v); t=[sum(m.*(L.-dot(m,L)).*l)/max(sum(m.*(L.-dot(m,L)).^2),1e-12)][1]; exp.(t.*(L.-L[end])))
  price=sum(income(nrm(lin(p[mod1(n,52)])),K[n],nrm(lin(q[mod1(n+1,52)]))) for n in R)/Y                       # one fixed price of stored energy per week of the year
  D=[nrm(mean(nrm(a[m].*b[m]) for m in n:52:N+1 if 52<m<=N-52)) for n in 1:52]; dr(v)=(u=rand(rng); findfirst(>=(u),cumsum(v)./sum(v)))
  e(i)=(v=zeros(G); v[i]=1.0; v); lev=0.0; for n in R; t=0.0; for _ in 1:10; i=dr(D[mod1(n,52)]); j=dr(D[mod1(n+1,52)]); f=fwd(e(i),first.(K[n])); f[j]<1e-12 && (j=argmax(f)); t+=income(e(i),K[n],e(j)); end; lev+=t/10; end; lev/=Y   # levels at both ends drawn from their distribution, not knowing the week
  buf(m)=sum(income(fwd(nrm(lin(p[mod1(n-m,52)])),vcat([first.(K[l]) for l in other(n-m,17):other(n-m,17)+m-1]...)),K[n],bwd(nrm(lin(q[mod1(n+1+m,52)])),vcat([first.(K[l]) for l in other(n+1,31):other(n+1,31)+m-1]...))) for n in R if other(n-m,17)+m<=N && other(n+1,31)+m<=N)/Y
  @printf("%-34s truth %6.2f | consistent %6.2f (+-%.2f) | fixed prices %6.2f | levels drawn %6.2f | fixed prices + 1, 3 weeks of margin %6.2f %6.2f\n",name,truth,cons,se,price,lev,buf(1),buf(3)); end
test("store of 2 days, like a battery",2.0*2,2.0,5.0); test("store of 2 weeks",28.0,2.0,4.5); test("store of 5 weeks, seasonal",100.0,3.0,4.5;G=81,years=40)
