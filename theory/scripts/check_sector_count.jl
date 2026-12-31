# theory/38 §38.4: variables per node and hour, free capacities, networks and yearly limits of a PyPSA network file, counted by carrier.
#   julia --project=. -t 2 theory/scripts/check_sector_count.jl NETWORK.nc      (seconds)
using HDF5, Printf
f=h5open(ARGS[1],"r"); K=keys(f); g(n)=n in K ? read(f[n]) : nothing; cnt(x)=(d=Dict{String,Int}(); for v in x; d[v]=get(d,v,0)+1; end; sort(collect(d);by=last,rev=true))
sz=Dict{String,Int}(); for c in ("buses","generators","links","lines","stores","storage_units","loads"); i=g(c*"_i"); sz[c]=i===nothing ? 0 : length(i); end; println(sz," snapshots ",length(g("snapshots")===nothing ? g("snapshots_snapshot") : g("snapshots")))
bc=g("buses_carrier"); bi=g("buses_i"); println("buses by carrier: ",join(["$k $v" for (k,v) in cnt(bc)]," | "))
for c in ("generators","links","stores","storage_units"); k=g(c*"_carrier"); k===nothing || println(c,": ",join(["$a $b" for (a,b) in cnt(k)]," | ")[1:min(end,1500)]); end
B=Dict(zip(bi,bc)); el(x)=get(B,x,"")=="AC"||get(B,x,"")=="DC"; n=count(==("AC"),bc)
ext(c,a)=(v=g(c*"_"*a); v===nothing ? 0 : count(!=(0),v)); println("free capacities: generators ",ext("generators","p_nom_extendable")," links ",ext("links","p_nom_extendable")," stores ",ext("stores","e_nom_extendable")," lines ",ext("lines","s_nom_extendable")," units ",ext("storage_units","p_nom_extendable"))
println("yearly limits: ",g("global_constraints_i")); tot=sz["generators"]+sz["links"]+sz["lines"]+sz["stores"]+2sz["storage_units"]; println("AC nodes $n; variables per hour, whole: $tot = ",round(tot/n;digits=1)," per node; balances per node ",round(sz["buses"]/n;digits=1))
ge=count(el,g("generators_bus")); su=sz["storage_units"]; ln=sz["lines"]; lb0=g("links_bus0"); lb1=g("links_bus1"); dc=count(j->el(lb0[j])&&el(lb1[j]),eachindex(lb0)); println("electric layer: generators at AC $ge, storage units $su, lines $ln, links AC-AC $dc; stores/loads elsewhere")
nd(b)=(m=match(r"^([A-Z]{2}\d* \d+)",b); m===nothing ? b : m[1]); inter=[(get(B,lb0[j],""),g("links_carrier")[j]) for j in 1:0]; lc=g("links_carrier"); println("links between different nodes, by carrier: ",join(["$a $b" for (a,b) in cnt([lc[j] for j in eachindex(lb0) if nd(lb0[j])!=nd(lb1[j]) && match(r"^[A-Z]{2}\d* \d+",lb0[j])!==nothing && match(r"^[A-Z]{2}\d* \d+",lb1[j])!==nothing])]," | "))
