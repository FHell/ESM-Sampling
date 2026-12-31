# Synthetic weather years as a file that the model reads like model40_power.h5 (theory/38 §38.11 A, NEXT_EXPERIMENTS X82 g1).
#   julia --project=. -t 1 theory/scripts/draw_weather.jl FIT.jls TEMPLATE.h5 OUT.h5 plain=30 events=30 strength=3 [seed=1]        (strength in spreads of a pattern's score in winter weeks)
# OUT.h5: everything of TEMPLATE but the weather, whose years are 5001, 5002, ...: first the plain ones, then those with an event. Beside it OUT.jls: weights (exact; mean of a quantity over the model's years = mean of weight x quantity over ALL these years, or over any part with the same share of plain ones), events (pattern, week, strength), sources of the rests and of the irregularity.
include("weather_model.jl"); o=Dict(split(a,"=")[1]=>parse(Float64,split(a,"=")[2]) for a in ARGS[4:end]); np,ne=Int(o["plain"]),Int(o["events"]); n=np+ne; seed=Int(get(o,"seed",1)); f=deserialize(ARGS[1]); rng=MersenneTwister(seed); isfile(ARGS[3]) && error("$(ARGS[3]) is there")
E=events(f,o["strength"]); a0=np/n; lo,hi=limits_of(f)
W=zeros(n); ev=Any[]; src=zeros(Int,NW,n); isrc=zeros(Int,NW,n); cum=cumsum([0;[count(x->x[1]==v,f.names)÷H for v in VARS]]); cnt=diff(cum); out=[zeros(Float32,c,8760,n) for c in cnt]; pos=[findall(x->x[1]==v,f.names) for v in VARS]; peak=zeros(n)
for y in 1:n
  e=y<=np ? nothing : (c=CartesianIndices(E.logp)[pickof(rng,vec(E.logp))]; (c[1],c[2],E.lam[c[1]])); z=draw_z(rng,f,e); W[y]=1/(a0+(1-a0)*exp(logF(E,scores(f,z)))); push!(ev,e); X,src[:,y]=weather_of(rng,f,z,lo,hi)
  for w in 1:NW; r=w in (1,51,52) ? w : rand(rng,[k for k in w-3:w+3 if 1<k<51]); isrc[w,y]=r; T=H*(w-1)+1:H*w; for k in 1:4; out[k][:,T,y]=reshape(X[pos[k],w],cnt[k],H); end; out[1][:,T,y]=max.(out[1][:,T,y].+f.irr[:,H*(r-1)+1:H*r],0f0); end
  for k in 1:4; out[k][:,8737:8760,y]=out[k][:,8737-H:8760-H,y]; end; peak[y]=maximum(sum(out[1][:,:,y];dims=1))/1e3; end
h5open(ARGS[2]) do t; h5open(ARGS[3],"w") do g
  for k in keys(t); k=="weather" || HDF5.copy_object(t,k,g,k); end; for (k,v) in enumerate(VARS); g["weather/$v/data",chunk=(cnt[k],8760,1),deflate=3]=out[k]; HDF5.copy_object(t["weather/$v"],"nodes",g["weather/$v"],"nodes"); end
  for a in keys(attributes(t)); a=="years" || (attributes(g)[a]=read(attributes(t)[a])); end; attributes(g)["years"]=collect(5001:5000+n); end; end
serialize(replace(ARGS[3],r"\.h5$"=>".jls"),(; years=5001:5000+n,weights=W,events=ev,rest_from=src,irregularity_from=isrc,seed,E.lam,patterns=f.pick,plain=np,fit=ARGS[1]))
@printf("%d plain, %d with an event; mean weight %.2f, plain %.2f, with event %.2f, largest %.2f; highest demand %.0f to %.0f GW; file %.0f MB\n",np,ne,mean(W),mean(W[1:np]),ne>0 ? mean(W[np+1:end]) : NaN,maximum(W),extrema(peak)...,filesize(ARGS[3])/1e6); ne>0 && println("events: weeks ",join(sort([e[2] for e in ev if e!==nothing])," "),"; patterns ",join([count(e->e!==nothing && e[1]==j,ev) for j in axes(f.S,1)]," "))
