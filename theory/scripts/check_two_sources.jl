# Two data files for the same year: demand, and demand less wind and solar, hour by hour over the region and per node (NEXT_EXPERIMENTS X82). Looks for a difference of the data, does not rank years.
#   julia --project=. -t 1 theory/scripts/check_two_sources.jl STATES.jls YEAR A.h5 B.h5 ...
using HDF5, Serialization, Statistics, Printf
q=deserialize(ARGS[1]); yr=parse(Int,ARGS[2]); caps=q.caps; k=[mean(s.c[i] for s in q.states) for i in eachindex(caps)]; bus(c)=Int(hasproperty(c,:node) ? c.node : c.bus); lo=minimum(bus.(caps))
for f in ARGS[3:end]; h5open(f) do h; ys=read(attributes(h)["years"]); y=findfirst(==(yr),ys); D=read(h["weather/load/data"])[:,:,y]; R=copy(D); W=zeros(8760)
  for c in ("onwind","solar","offwind"); n=Int.(read(h["weather/$c/nodes"])); a=read(h["weather/$c/data"])[:,:,y]; for (j,v) in enumerate(n); w=sum(k[i] for (i,x) in enumerate(caps) if String(x.carrier)==c && bus(x)-lo==v-minimum(Int.(read(h["weather/load/nodes"])));init=0.0); R[v-minimum(Int.(read(h["weather/load/nodes"])))+1,:].-=w.*a[j,:]; end; end
  d=vec(sum(D;dims=1))./1e3; r=vec(sum(R;dims=1))./1e3; s=sort(r;rev=true); sd=sort(d;rev=true); pk=vec(maximum(D;dims=2))./vec(mean(D;dims=2)); nd=sort(vec(sum(max.(R,0);dims=1))./1e3;rev=true)
  @printf("%s %d: demand mean %.0f, highest hour %.0f, 100th %.0f, 1000th %.0f GW | less wind and solar: highest hour %.0f, 10th %.0f, 100th %.0f, 500th %.0f, 1000th %.0f | peak over mean of the nodes: median %.2f, highest %.2f\n",basename(f),yr,mean(d),sd[1],sd[100],sd[1000],s[1],s[10],s[100],s[500],s[1000],median(pk),maximum(pk)); end; end
