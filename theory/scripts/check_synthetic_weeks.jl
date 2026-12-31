# Does the weather model make scarce weeks like the real ones? (theory/38 §38.8, NEXT_EXPERIMENTS X82) Fit to all years of the file, daily steps; synthetic years drawn; largest mean over 1, 3, 7, 14, 30 days of demand less wind and solar over the region (no grid, no storage).
#   julia --project=. -t 4 theory/scripts/check_synthetic_weeks.jl MODEL.h5 FROM LISTS RECORD.jls...      (capacities: mean over the steps after FROM of all records; LISTS lists of as many years as the file has)
using ESMSampling, Serialization, Statistics, Printf, Random
const S=ESMSampling
t0=time(); sys=S.load_system(ARGS[1]); E=S.build_energy_model(sys); from=parse(Int,ARGS[2]); lists=parse(Int,ARGS[3])
R=[deserialize(f) for f in ARGS[4:end]]; k=mean(vec(mean(q.kap[:,from+1:end];dims=2)) for q in R); caps=R[1].caps
bus(c)=Int(hasproperty(c,:node) ? c.node : c.bus)
levels=[(10,24),(sys.N,24)]; W=S.fit_weather_model(MersenneTwister(7920),E,levels;K=4)
@printf("%d nodes, %d years, fitted in %.0f s\n",sys.N,length(sys.years),time()-t0)
# capacity on the nodes of every field, GW; numbering of the nodes in the records found by the carriers' nodes
ind=Dict(s.name=>s.B.support for s in W.specs); println("fields: ",[(s.name,length(s.B.support)) for s in W.specs])
wt=map(W.specs) do s; n=length(s.B.support); string(s.name)=="load" && return fill(-1e-3,n)
  b=[bus(c) for c in caps if string(c.carrier)==string(s.name)]; off=minimum(minimum.(values(ind)))-minimum(bus(c) for c in caps)
  w=[1e-3*sum(k[i] for (i,c) in enumerate(caps) if string(c.carrier)==string(s.name) && bus(c)+off==v;init=0.0) for v in s.B.support]
  @printf("%s: %.1f GW placed of %.1f\n",s.name,sum(w),1e-3*sum(k[i] for (i,c) in enumerate(caps) if string(c.carrier)==string(s.name);init=0.0)); w; end
residual(X)=-sum(f->vec(wt[f]'*(string(W.specs[f].name)=="load" ? max.(X[f],0) : clamp.(X[f],0,1))),eachindex(wt))
const D=[1,3,7,14,30]
worst(r)=[(s=[0;cumsum(r)]; maximum((s[t+l]-s[t])/l for t in 1:length(r)+1-l)) for l in D]
real=reduce(hcat,[worst(residual(S.weather_nodes(W,1,W.data[2][y]))) for y in eachindex(sys.years)])
Y=length(sys.years); rng=MersenneTwister(1); syn=zeros(length(D),Y*lists); mr=[mean(residual(S.weather_nodes(W,1,W.data[2][y]))) for y in 1:Y]; ms=zeros(Y*lists)
for i in 1:Y*lists; m,z,w=S.sample_weather(rng,W,1); r=residual(S.weather_nodes(W,1,S.weather_at_level(W,1,m,z,w))); syn[:,i]=worst(r); ms[i]=mean(r); end
@printf("mean of the year: real %.0f (spread %.1f), synthetic %.0f (%.1f) GW   [%.0f s]\n",mean(mr),std(mr),mean(ms),std(ms),time()-t0)
println("days | median year: real, synthetic | spread over the years: real, synthetic | worst of $Y years: real; synthetic lists: median, lowest, highest | lists with a worst above the real one")
for (j,l) in enumerate(D); g=[maximum(syn[j,(a-1)*Y+1:a*Y]) for a in 1:lists]
  @printf("%3d | %4.0f %4.0f | %4.1f %4.1f | %4.0f ; %4.0f %4.0f %4.0f | %d of %d\n",l,median(real[j,:]),median(syn[j,:]),std(real[j,:]),std(syn[j,:]),maximum(real[j,:]),median(g),minimum(g),maximum(g),count(>(maximum(real[j,:])),g),lists); end
o=sortperm(real[3,:];rev=true); println("real years by the worst 7 days: ",join([@sprintf("%d %.0f",sys.years[y],real[3,y]) for y in o],", "))
