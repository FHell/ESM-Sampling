# Hourly prices per node from the last centre of recorded chains with the network's 2013 (theory/38 §38.10, NEXT_EXPERIMENTS X82 g1), until the screening writes them for all years.
#   julia --project=. -t 1 theory/scripts/prices_from_records.jl OUT.jls FIXED.jls K1.jls K2.jls ...        (seconds a file)
# OUT: (; price: hours x nodes x records, EUR/MWh of one MWh more demand, gas: capital cost share earned per week x records, caps, c: capacities x records). As `prices` of barrier/gpu/scripts/screen_states.jl: the limits of a renewable's output add up to the price plus the cost of dumping.
using Serialization, Statistics, Printf
out,fix=ARGS[1:2]; D=deserialize(fix); st=D.steps; T,mx=D.dims.T,D.dims.mx; P=Array{Float32,3}[]; C=Vector{Float64}[]; caps=nothing; dump=5.0
for f in ARGS[3:end]
  q=deserialize(f); global caps=q.caps; car=[String(c.carrier) for c in caps]; nodes=sort(unique(c.node for c in caps)); s=q.state; o=s.p; off=maximum(abs(s.p[i]*s.u[i]-1) for i in eachindex(s.p)); println("distance times price off 1 by at most ",round(off;sigdigits=2)); Y=reshape(@view(o[1:mx*T]),mx,T); p=fill(NaN,T,length(nodes))
  for k in eachindex(st.part_cap); j=st.part_cap[k]; car[j] in ("onwind","solar","offwind") || continue; i=findfirst(==(caps[j].node),nodes); v=vec(sum(@view(Y[st.part_row[st.part_p[k]:st.part_p[k+1]-1],:]);dims=1))./q.beta; if isnan(p[1,i]) p[:,i]=v; else maximum(abs,p[:,i].-v)<1e-6 || error("two prices at a node"); end; end
  any(isnan,p) && error("a node without a price"); push!(P,reshape(Float32.(p.-dump),T,:,1)); push!(C,copy(s.kap)); d=vec(mean(p.-dump;dims=2)); top=sortperm([sum(d[168(w-1)+1:min(168w,T)]) for w in 1:52];rev=true)[1:5]
  @printf("%s: mean price %.1f, highest %.0f EUR/MWh, hours over 200 %d, over 1000 %d; dearest weeks %s; kap %.3g to %.3g\n",basename(dirname(f))*"/"*basename(f),mean(d),maximum(d),count(>(200),d),count(>(1000),d),join(top," "),extrema(s.kap)...); end
serialize(out,(; price=cat(P...;dims=3), caps, kap=reduce(hcat,C)))
