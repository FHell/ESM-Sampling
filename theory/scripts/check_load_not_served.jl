# How often and how deeply is load not served at 3 000 EUR/MWh? (theory/40 §40.6)
#   collect: julia --project=. -t 1 theory/scripts/check_load_not_served.jl collect WEATHER.h5 PRICES_DIR OUT.jls STATE YEAR YEAR ...       hourly load not served and load, whole region and largest share of a node
using HDF5, Serialization, Statistics, Printf
if ARGS[1]=="collect"
    file,dir,out,st=ARGS[2],ARGS[3],ARGS[4],ARGS[5]; Y=ARGS[6:end]; L=h5open(file) do h; ys=string.(Int.(read(attributes(h)["years"]))); nd=Int.(read(h["weather/load/nodes"])).+1; a=h["weather/load/data"]; X=zeros(Float32,40,8760,length(Y)); for (k,y) in enumerate(Y); X[nd,:,k]=a[:,:,findfirst(==(y),ys)]; end; X; end
    R=NamedTuple[]; for (k,y) in enumerate(Y); f="$dir/$(y)_$st.jls"; isfile(f) || (println("missing $f"); continue); p=deserialize(f); s=max.(p.shed.-0.2f0,0f0); l=permutedims(@view L[:,:,k]); push!(R,(; year=y,state=st,shed=vec(sum(s;dims=2)),load=vec(sum(l;dims=2)),node=vec(maximum(s./max.(l,1f0);dims=2)))); end
    serialize(out,R); println(out," ",length(R)," years, load mean ",round(mean(mean(r.load) for r in R)/1e3;digits=1)," GW")
end
#   evaluate: julia --project=. -t 1 theory/scripts/check_load_not_served.jl evaluate OUT.jls [OUT.jls ...]
# Share: load not served over load of the whole region. Per year and state the highest hour, 6 h and 24 h mean; years with more than a limit; hours per year; then firm capacity G added (every hour's shortage less G: storage would help further, the grid might hinder): how much is needed so that the limit is passed once in 100 years, and the hours per year that the last of it is used
if ARGS[1]=="evaluate"
    A=reduce(vcat,[deserialize(f) for f in ARGS[2:end]]); ns=length(ARGS)-1; n=length(A); run_(x,h)=(c=cumsum([0.0;x]); maximum(c[h+1:end].-c[1:end-h])/h); X=[r.shed./r.load for r in A]; old=[r.year<"2001" for r in A]
    @printf("%d years x %d states. Energy not served: %.1f GWh a year, %.5f %% of the load; hours a year with more than 0.1 %% of the load not served: %.1f, more than 5 %%: %.2f\n",n÷ns,ns,mean(sum(r.shed) for r in A)/1e3,100sum(sum(r.shed) for r in A)/sum(sum(r.load) for r in A),mean(count(>(0.001),x) for x in X),mean(count(>(0.05),x) for x in X))
    for h in (1,6,24); m=[run_(x,h) for x in X]; f(t,J)=100mean(m[J].>t); @printf("  highest %2d h mean: years with more than 0.1 %% %.0f %%, 1 %% %.0f %%, 5 %% %.1f %% (before 2001 %.1f, since %.1f), 10 %% %.1f %%; largest %.0f %%\n",h,f(0.001,:),f(0.01,:),f(0.05,:),f(0.05,old),f(0.05,.!old),f(0.1,:),100maximum(m)); end
    nd=[maximum(r.node) for r in A]; @printf("  highest share at a single node in an hour: years with more than 5 %% %.0f %%, more than half %.0f %%\n",100mean(nd.>0.05),100mean(nd.>0.5)); y5=sort(unique(r.year for (r,x) in zip(A,X) if maximum(x)>0.05)); println("  years that pass 5 % in an hour in some state (share of states, highest share): ",join([@sprintf("%s (%.0f %%, %.0f %%)",y,100mean(maximum(x)>0.05 for (r,x) in zip(A,X) if r.year==y),100maximum(maximum(x) for (r,x) in zip(A,X) if r.year==y)) for y in y5]," "))
    K,c,V=43.9,120.0,3000.0; println("  G added, GW | years with more than 5 % in an hour, % | hours a year above 5 % | hours a year with any shortage (0.1 %) | price that would pay for the last GW: on all shortage, on that above 5 % alone (EUR/MWh)")
    for G in (0,5,10,15,20,25,30,40,50); Z=[max.(r.shed.-1e3G,0) for r in A]; p=100mean(maximum(z./r.load)>0.05 for (z,r) in zip(Z,A)); h5=mean(count(>(0.05),z./r.load) for (z,r) in zip(Z,A)); h0=mean(count(>(0.001),z./r.load) for (z,r) in zip(Z,A)); @printf("   %3d  %5.1f  %6.2f  %6.2f   %s  %s\n",G,p,h5,h0,h0>0 ? @sprintf("%.0f",c+1e3K/h0) : "-",h5>0 ? @sprintf("%.0f",c+max(1e3K-(V-c)*max(h0-h5,0),0)/h5) : "-"); end
end
#   select: julia --project=. -t 1 theory/scripts/check_load_not_served.jl select LIST.txt OUT.jls [OUT.jls ...]
# The years that two prices can change (X83), in the order to run them; a year is run at all states at once. region: more than 5 % of the region's load missing in some hour and state; node: only at single nodes (three first: those with the largest share; the others only if these use the second step); check: the two that come closest from below
if ARGS[1]=="select"
    A=reduce(vcat,[deserialize(f) for f in ARGS[3:end]]); Y=sort(unique(r.year for r in A)); g(y)=[r for r in A if r.year==y]; R=[maximum(maximum(r.shed./r.load) for r in g(y)) for y in Y]; N=[maximum(maximum(r.node) for r in g(y)) for y in Y]
    a=sort(findall(>(0.05),R);by=j->-R[j]); b=sort([j for j in eachindex(Y) if R[j]<=0.05 && N[j]>0.05];by=j->-N[j]); c=sort([j for j in eachindex(Y) if N[j]<=0.05];by=j->-N[j])[1:2]
    open(ARGS[2],"w") do io; for (J,l) in ((a,"region"),(b,"node"),(c,"check")), (i,j) in enumerate(J); println(io,Y[j]," ",l=="node" && i>3 ? "node-later" : l,@sprintf(" region %.1f %% node %.0f %%",100R[j],100N[j])); end; end
    println(length(Y)," years: region ",length(a),", single nodes only ",length(b),"; years with more than 0.1 % of the region's load missing in some hour: ",join([y for (y,r) in zip(Y,R) if r>0.001]," "))
end
