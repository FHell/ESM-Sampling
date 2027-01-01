# A simple model of weather years as chains of weeks (theory/38 §38.10, §38.11 A; NEXT_EXPERIMENTS X82 g1): fit, draw plain years and years with an expensive event, exact weights. Included by fit_weather.jl and draw_weather.jl.
# A week: demand, onshore, offshore, solar at all nodes and 168 hours, in GW at the law's mean capacities; less its season (three harmonics) it is U z + rest. U: first the price patterns of the energy model, then principal components of what is left.
# z = phi .* z_before + e, e ~ sum_k pi_k(week of the year) N(mu_k, S_k), the part k drawn anew every week. The rest comes from a real week of the same season, near in z. Demand's irregularity (the network's own 2013 less the modelled 2013) comes from a week of 2013 at most three weeks away; 17 December to 7 January (weeks 51, 52, 1: the holidays) keep their own and are lent to no other week.
using HDF5, Serialization, Statistics, LinearAlgebra, Random, Printf, Dates
const VARS=("load","onwind","offwind","solar"); const NW=52; const H=168
harm(w)=reduce(hcat,[[ones(length(w))];[f.(2pi*m*w/NW) for m in 1:3 for f in (sin,cos)]])
"first hour of week w of year y in the files (365 days a year, no 29 February), the weekday that of 2013's week w; y counted from 1 of the years ys"
function first_hour(ys,y,w); doy=7(w-1); d=Date(2013,1,1)+Day(doy); e=Date(ys[y],month(d),day(d)); s=mod(dayofweek(d)-dayofweek(e)+3,7)-3; k=(y-1)*365+doy+s; k<0 && (k+=7); k+7>365length(ys) && (k-=7); 24k+1; end
"the weeks of a file in GW: components x weeks (year by year); w: GW per unit of every component"
function read_weeks(file,caps,cbar)
  h5open(file) do h; ys=Int.(read(attributes(h)["years"])); W=NW*length(ys); X=Matrix{Float32}[]; scale=Float32[]; names=Tuple{String,Int}[]
    for v in VARS; a=read(h["weather/$v/data"]); nd=Int.(read(h["weather/$v/nodes"])).+1; n=length(nd); a=reshape(a,n,:); g=v=="load" ? fill(1f-3,n) : Float32[sum(cbar[i] for i in eachindex(caps) if String(caps[i].carrier)==v && caps[i].node==m;init=0.0)/1e3 for m in nd]
      Z=Matrix{Float32}(undef,n*H,W); for y in eachindex(ys), w in 1:NW; o=first_hour(ys,y,w); Z[:,(y-1)*NW+w]=vec(@view(a[:,o:o+H-1]).*g); end; push!(X,Z); append!(scale,repeat(g,H)); append!(names,repeat([(v,m) for m in nd],H)); end
    (; X=reduce(vcat,X), ys, scale, names); end; end
"price patterns: the dearest weeks of recorded dispatches (recs: (year, prices hours x nodes)), each week of a weather year once, at most `each` of a year; what a week costs at their prices, one row of factors per component"
function patterns(recs,names,most;each=2)
  c=sort([(sum(@view P[H*(w-1)+1:H*w,:]),y,w,r) for (r,(y,P)) in enumerate(recs) for w in 1:NW];rev=true); pick=Tuple{String,Int,Int}[]; for (_,y,w,r) in c; length(pick)<most && !any(p->p[1]==y && p[2]==w,pick) && count(p->p[1]==y,pick)<each && push!(pick,(y,w,r)); end
  G=zeros(length(names),length(pick)); cnt=Dict{Tuple{String,Int},Int}(); for (i,nm) in enumerate(names); t=cnt[nm]=get(cnt,nm,0)+1; for (j,(_,w,r)) in enumerate(pick); G[i,j]=(nm[1]=="load" ? 1 : -1)*recs[r][2][H*(w-1)+t,nm[2]]; end; end; G,pick; end
gauss(z,L,mu)=(x=L\(z.-mu); -0.5*sum(abs2,x)-sum(log,diag(L))-0.5length(z)*log(2pi))
"mixture with shares by season; shrink: how far the covariances go to the diagonal"
function fit_parts(E,woy,K;shrink=0.2,iters=60,width=4.0,rng=MersenneTwister(1))
  d,W=size(E); near=[exp(-0.5*(min(mod(a-b,NW),mod(b-a,NW))/width)^2) for a in 1:NW, b in 1:NW]; q=zeros(K,W); for i in 1:W; q[mod1(1+floor(Int,mod(woy[i]+NW/2K,NW)/(NW/K)),K),i]=1; end; q=0.8q.+0.2rand(rng,K,W); q./=sum(q;dims=1); mu=zeros(d,K); L=[LowerTriangular(zeros(d,d)) for _ in 1:K]; pi_=zeros(K,NW); ll=0.0
  for _ in 1:iters
    for k in 1:K; n=sum(q[k,:]); mu[:,k]=E*q[k,:]/n; A=(E.-mu[:,k]).*sqrt.(q[k,:])'; S=A*A'/n; S=(1-shrink)*S+shrink*Diagonal(diag(S)); L[k]=cholesky(Symmetric(S)).L; end
    by=zeros(K,NW); for i in 1:W; by[:,woy[i]].+=q[:,i]; end; pi_=by*near; pi_./=sum(pi_;dims=1); ll=0.0
    lg=zeros(K,W); for k in 1:K; X=L[k]\(E.-mu[:,k]); lg[k,:]=-0.5*vec(sum(abs2,X;dims=1)).-sum(log,diag(L[k])).-0.5d*log(2pi); end
    for i in 1:W; v=lg[:,i].+log.(pi_[:,woy[i]]); m=maximum(v); p=exp.(v.-m); ll+=m+log(sum(p)); q[:,i]=p./sum(p); end; end
  (; mu,L,pi_,q,ll=ll/W); end
loglik(f,E,woy)=mean(begin v=[gauss(E[:,i],f.L[k],f.mu[:,k])+log(f.pi_[k,woy[i]]) for k in axes(f.mu,2)]; m=maximum(v); m+log(sum(exp.(v.-m))) end for i in axes(E,2))
# ---- drawing. A year starts from z = 0, AHEAD weeks before its first; so z_w = sum_i phi^i .* e_{w-i}. The score of pattern j in week w: s_jw(z) = base[j,:].h(w) + S[j,:].z_w.
# Years with an event: the density is the model's times F(year) = (1/J) sum_j sum_w exp(lambda_j s_jw) / N_j, N_j = E sum_w exp(lambda_j s_jw), in closed form (`events`), lambda_j = strength over the spread of score j in a winter week; drawn exactly: (j,w), then every e with its parts and means shifted.
# Newer fits (fit_weather_2.jl) may have: Phi (memory as a full matrix in place of phi), a slow part (the state is [fast; slow], z = fast + B slow; mu, L, Phi are those of the state), ahead, and patterns of whole years (SY: slopes d x NW x patterns, baseY): their event is (J + k, 1, lambda), their score, a sum over the year, stands in column 1 of row J + k.
ahead(f)=hasproperty(f,:ahead) ? f.ahead : 6; wk(w)=mod1(w,NW)
half(w)=wk(w) in 11:43 ? 2 : 1; slow_amp(w)=max(cospi(2(wk(w)-1)/NW),0.0)            # the memory is fitted for winter (weeks 44 to 10) and the rest apart; the slow part lives in winter
fwd(f,x,w)=hasproperty(f,:Phi) ? @view(f.Phi[:,:,half(w)])*x : f.phi.*x; back(f,a,w)=hasproperty(f,:Phi) ? @view(f.Phi[:,:,half(w)])'*a : f.phi.*a      # into week w from the week before
total(f,x,w)=hasproperty(f,:B) ? x[1:size(f.B,1)].+slow_amp(w).*(f.B*x[size(f.B,1)+1:end]) : x; onstate(f,a,w)=hasproperty(f,:B) ? [a;slow_amp(w).*(f.B'*a)] : a; years_of(f)=hasproperty(f,:SY) ? size(f.SY,3) : 0
"slopes of the e of weeks 1-ahead to NW that an event tilts by: lam (memory')^(w-i) a, summed over the weeks w of the event"
function slopes(f,j,w,lam); J=size(f.S,1); A=ahead(f); T=zeros(size(f.mu,1),NW+A); v=zeros(size(f.mu,1)); for i in (j>J ? NW : w):-1:1-A; v=back(f,v,i+1); j>J ? (i>0 && (v.+=lam.*onstate(f,f.SY[:,i,j-J],i))) : (i==w && (v.+=lam.*onstate(f,f.S[j,:],i))); T[:,i+A]=v; end; T; end
lsum(v)=(m=maximum(v); m+log(sum(exp.(v.-m))))
"log E exp(t.e) of the week w's e, and the log shares of its parts under that tilt"
tilt(f,w,t)=(v=[log(f.pi_[k,wk(w)])+dot(t,@view f.mu[:,k])+0.5sum(abs2,f.L[k]'*t) for k in axes(f.mu,2)]; m=lsum(v); (m,v.-m))
score_base(f)=f.base*harm(1:NW)'                                                                                # patterns x weeks
year_scores(f,Z)=[f.baseY[k]+sum(@view(f.SY[:,:,k]).*Z) for k in 1:years_of(f)]
spreads(f)=(I=in.(f.woy,Ref([1:9;46:52])); [[std(vec(f.S[j,:]'*f.z[:,I])) for j in axes(f.S,1)];[std(sum(@view(f.SY[:,:,k]).*@view(f.z[:,(y-1)*NW+1:y*NW])) for y in 1:size(f.z,2)÷NW) for k in 1:years_of(f)]])
"lambda per pattern, log chance of the event (j,w), log constants so that F = sum exp(lambda_j s_jw + c_j) has the mean 1"
function events(f,strength); lam=strength./spreads(f); B=score_base(f); Jw=size(B,1); J=length(lam); t=[j>Jw && w>1 ? -Inf : (T=slopes(f,j,w,lam[j]); (j>Jw ? lam[j]*f.baseY[j-Jw] : lam[j]*B[j,w])+sum(tilt(f,i,@view(T[:,i+ahead(f)]))[1] for i in 1-ahead(f):(j>Jw ? NW : w))) for j in 1:J, w in 1:NW]; c=[-lsum(t[j,:])-log(J) for j in 1:J]; (; lam,logp=t.+c,c); end
logF(ev,s)=lsum(vec(ev.lam.*s.+ev.c))
pickof(rng,lp)=(u=rand(rng); c=0.0; for i in eachindex(lp); c+=exp(lp[i]); u<=c && return i; end; lastindex(lp))
"z of one year (components x weeks); event: nothing or (j, w, lambda)"
function draw_z(rng,f,event=nothing)
  d=size(f.mu,1); z=zeros(d); Z=zeros(size(f.z,1),NW); T=event===nothing ? nothing : slopes(f,event...); last_=event===nothing ? -99 : event[1]>size(f.S,1) ? NW : event[2]; for w in 1-ahead(f):NW
    t=w>last_ ? nothing : T[:,w+ahead(f)]; k=pickof(rng,t===nothing ? log.(f.pi_[:,wk(w)]) : tilt(f,w,t)[2]); L=f.L[k]; e=f.mu[:,k].+L*randn(rng,d); t===nothing || (e.+=L*(L'*t)); z=fwd(f,z,w).+e; w>0 && (Z[:,w]=total(f,z,w)); end; Z; end
"the model's mean of z, week by week; n years whose mean over the years is that"
mean_z(f)=(x=zeros(size(f.mu,1)); M=zeros(size(f.z,1),NW); for w in 1-ahead(f):NW; x=fwd(f,x,w).+f.mu*f.pi_[:,wk(w)]; w>0 && (M[:,w]=total(f,x,w)); end; M)
balanced(rng,f,n)=(Z=[draw_z(rng,f) for _ in 1:n]; D=mean_z(f).-sum(Z)./n; [z.+D for z in Z])
scores(f,Z)=(s=score_base(f).+f.S*Z; years_of(f)>0 ? vcat(s,hcat(year_scores(f,Z),fill(-Inf,years_of(f),NW-1))) : s)
"years: n of them, a share a0 plain, the others with one event each; the weights are exact and at most 1/a0"
function draw_years(rng,f,n,a0,strength)
  e=events(f,strength); p=round(Int,a0*n); a=p/n; Z=Matrix{Float64}[]; ev=Any[]; W=zeros(n); for i in 1:n; x=i<=p ? nothing : (c=CartesianIndices(e.logp)[pickof(rng,vec(e.logp))]; (c[1],c[2],e.lam[c[1]])); z=draw_z(rng,f,x); W[i]=1/(a+(1-a)*exp(logF(e,scores(f,z)))); push!(Z,z); push!(ev,x); end; Z,ev,W; end
"the weather of a year from its z, in the units of the files: components x weeks; the weeks whose rest was taken"
function weather_of(rng,f,Z,lo,hi,map=hasproperty(f,:map) ? f.map : nothing)
  X=Matrix{Float32}(undef,length(f.scale),NW); src=zeros(Int,NW); for w in 1:NW; c=[i for i in eachindex(f.woy) if min(mod(f.woy[i]-w,NW),mod(w-f.woy[i],NW))<=3]; v=[-sum(abs2,Z[1:10,w].-f.z[1:10,i]) for i in c]; r=c[pickof(rng,v.-lsum(v))]; src[w]=r
    x=f.C*Float32.(vec(harm([w])))+f.U*Float32.(Z[:,w].*f.sd)+@view(f.rest[:,r]); X[:,w]=clamp.(ifelse.(f.scale.>0,x./f.scale,0f0),lo[:,w],hi[:,w]); map===nothing || correct!(@view(X[:,w]),map,w); end; X,src; end
"the limits of the weather, by component and week: sun 0 and the most the season has seen within three weeks, demand at least 0; wind is left uncut here, `correct!` brings it into its range"
function limits_of(f)
  hi=zeros(Float32,length(f.scale),NW); for w in 1:NW; I=findall(==(w),f.woy); X=(f.C*Float32.(vec(harm([w])))).+f.U*Float32.(f.z[:,I].*f.sd).+@view(f.rest[:,I]); hi[:,w]=maximum(X;dims=2); end; top=similar(hi); for w in 1:NW; top[:,w]=maximum(hi[:,wk.(w-3:w+3)];dims=2)./max.(f.scale,1f-12); end
  low=zeros(Float32,size(hi)); for i in eachindex(f.scale); v=f.names[i][1]; v=="load" && (top[i,:].=Inf32); v in ("onwind","offwind") && (top[i,:].=Inf32; low[i,:].=-Inf32); f.scale[i]>0 || (top[i,:].=0f0; low[i,:].=0f0); v=="solar" && (top[i,:].=ifelse.(top[i,:].<1f-4,0f0,top[i,:])); end; low,top; end
# ---- correction towards the real weeks, per node and season (13 of four weeks): the distribution over the hours of wind and of modelled demand becomes the real one (quantiles, linear between them, nothing beyond the real extremes), then that of the region's total wind and total demand, all nodes by the same factor; the sun's mean at every hour of the week, by a factor; last the region's demand less wind and sun at the law's mean capacities, by a factor of the demand of that hour (without it the hours of cold, calm and high demand fall together more often than they do).
seas(w)=min(13,1+(w-1)÷4); near_weeks(s)=wk.(4s-5:4s+2); const QS=sort(vcat(0:0.01:1,[0.0003,0.001,0.003,0.997,0.999,0.9997]))
mapped(v,a,b)=(k=clamp(searchsortedlast(a,v),1,length(a)-1); d=a[k+1]-a[k]; d>0 ? b[k]+(b[k+1]-b[k])*clamp((v-a[k])/d,0f0,1f0) : b[k])
function correct!(x,m,w); s=seas(w); for (g,I) in enumerate(m.groups); a=@view m.from[:,g,s]; b=@view m.to[:,g,s]; for i in I; x[i]=mapped(x[i],a,b); end; end; for (n,i) in enumerate(m.sun); x[i]=min(x[i]*m.fac[n,s],1f0); end
  for r in m.regions; region!(x,r,s); end; haskey(m,:net) && net!(x,m.net,s); x; end
function region!(x,r,s); G=zeros(Float32,H); for (n,i) in enumerate(r.all); G[r.hour[n]]+=x[i]*r.gw[n]; end; c=[mapped(v,@view(r.from[:,s]),@view(r.to[:,s])) for v in G]; for (n,i) in enumerate(r.all); h=r.hour[n]; x[i]=min(r.top,x[i]*c[h]/max(G[h],1f-3)); end; x; end
function net_of(x,e); G=zeros(Float32,H); L=zeros(Float32,H); for i in eachindex(x); v=x[i]*e.gw[i]; h=e.hour[i]; if e.load[i]; L[h]+=v; G[h]+=v; else; G[h]-=v; end; end; G,L; end
function net!(x,e,s); G,L=net_of(x,e); c=[1+(mapped(G[h],@view(e.from[:,s]),@view(e.to[:,s]))-G[h])/L[h] for h in 1:H]; for i in eachindex(x); e.load[i] && (x[i]*=c[e.hour[i]]); end; x; end
"the correction from `years` plain years of the model against the real weeks"
function calibrate(f,lo,hi;years=40,rng=MersenneTwister(99))
  n=length(f.scale); nm=[v[1] for v in f.names]; kinds=[v for v in unique(f.names) if v[1]!="solar"]; at=Dict(v=>i for (i,v) in enumerate(kinds)); groups=[Int[] for _ in kinds]; sun=Int[]; for i in 1:n; nm[i]=="solar" ? push!(sun,i) : push!(groups[at[f.names[i]]],i); end
  R=(f.C*Float32.(harm(f.woy)').+f.U*Float32.(f.z.*f.sd).+f.rest)./max.(f.scale,1f-12); R[f.scale.<=0,:].=0; hasproperty(f,:Phi) && (R.=max.(R,0f0)); M=reduce(hcat,[weather_of(rng,f,z,lo,hi,nothing)[1] for z in (hasproperty(f,:Phi) ? balanced(rng,f,years) : [draw_z(rng,f) for _ in 1:years])]); mw=repeat(1:NW,years); A=[findall(in(near_weeks(s)),mw) for s in 1:13]; B=[findall(in(near_weeks(s)),f.woy) for s in 1:13]
  from=zeros(Float32,length(QS),length(groups),13); to=similar(from); fac=ones(Float32,length(sun),13); Threads.@threads for s in 1:13; for (g,I) in enumerate(groups); from[:,g,s]=quantile(vec(M[I,A[s]]),QS); to[:,g,s]=quantile(vec(R[I,B[s]]),QS); end; a=vec(mean(M[sun,A[s]];dims=2)); b=vec(mean(R[sun,B[s]];dims=2)); fac[:,s]=ifelse.(a.>1f-5,b./max.(a,1f-5),1f0); end
  m=(; groups,sun,from,to,fac,regions=NamedTuple[]); for (i,w) in enumerate(mw); correct!(@view(M[:,i]),m,w); end
  for (vs,top) in ((("onwind","offwind"),1f0),(("load",),Inf32)); all_=findall(in(vs),nm); hour=zeros(Int,n); for v in vs; I=findall(==(v),nm); hour[I]=repeat(1:H;inner=length(I)÷H); end; h=hour[all_]; gw=f.scale[all_]; tot(X)=(G=zeros(Float32,H,size(X,2)); for j in axes(X,2), (k,i) in enumerate(all_); G[h[k],j]+=X[i,j]*gw[k]; end; G); GM=tot(M); GR=tot(R)
    push!(m.regions,(; all=all_,hour=h,gw,top,from=reduce(hcat,[Float32.(quantile(vec(GM[:,A[s]]),QS)) for s in 1:13]),to=reduce(hcat,[Float32.(quantile(vec(GR[:,B[s]]),QS)) for s in 1:13]))); end
  hour=zeros(Int,n); for v in VARS; I=findall(==(v),nm); hour[I]=repeat(1:H;inner=length(I)÷H); end; e=(; hour,gw=f.scale,load=nm.=="load");
  M2=reduce(hcat,[(x=weather_of(rng,f,z,lo,hi,m)[1]; reduce(hcat,[net_of(@view(x[:,w]),e)[1] for w in 1:NW])) for z in (hasproperty(f,:Phi) ? balanced(rng,f,years) : [draw_z(rng,f) for _ in 1:years])]); NR=reduce(hcat,[net_of(@view(R[:,i]),e)[1] for i in axes(R,2)])
  (; m...,net=(; e...,from=reduce(hcat,[Float32.(quantile(vec(M2[:,A[s]]),QS)) for s in 1:13]),to=reduce(hcat,[Float32.(quantile(vec(NR[:,B[s]]),QS)) for s in 1:13]))); end
