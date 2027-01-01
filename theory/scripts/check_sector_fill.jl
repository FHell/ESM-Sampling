# theory/43: what one time step of an all-sector PyPSA network costs to factor, against its electricity part alone.
#   julia --project=. -t 1 theory/scripts/check_sector_fill.jl NETWORK.nc      (seconds)
# Unknowns of a step: one price per bus, one voltage angle per AC bus. Two buses are coupled if a link or line touches both (links have up to five buses).
# Counted: entries of the Cholesky factor with the fill-reducing order of CHOLMOD, and its operations (sum of squared column counts). Values are random, only the pattern counts.
using HDF5, SparseArrays, LinearAlgebra, Printf, Random
f=h5open(ARGS[1],"r"); g(n)=read(f[n]); bi=g("buses_i"); bc=g("buses_carrier"); ix=Dict(b=>i for (i,b) in enumerate(bi)); nb=length(bi)
lb=[g("links_bus$p") for p in 0:4]; ports=[[get(ix,lb[p][j],0) for p in 1:5] for j in eachindex(lb[1])]; lc=g("links_carrier")
l0=[ix[b] for b in g("lines_bus0")]; l1=[ix[b] for b in g("lines_bus1")]; ac=findall(==("AC"),bc); na=length(ac); ang=Dict(b=>nb+i for (i,b) in enumerate(ac))
function count_fill(keep;drop=Int[],name="")
    R=Int[];J=Int[];add(s)=for a in s, b in s; push!(R,a);push!(J,b); end
    for p in ports; s=unique(filter(b->b>0&&keep[b]&&!(b in drop),p)); length(s)>1&&add(s); end
    for e in eachindex(l0); add([l0[e],l1[e],ang[l0[e]],ang[l1[e]]]); end
    use=[b for b in 1:nb if keep[b]&&!(b in drop)]; for b in use; push!(R,b);push!(J,b); end; for b in ac; add([b,ang[b]]); end
    S=sparse(R,J,ones(length(R)),nb+na,nb+na); u=vcat(use,nb .+(1:na)); S=S[u,u]; n=size(S,1); S.nzval.=1; S=S+sparse(1.0I,n,n)*(10+maximum(sum(S;dims=1)))
    F=cholesky(Symmetric(S)); c=diff(sparse(F.L).colptr); @printf("%-46s unknowns %5d = %5.1f per node | factor %7d = %6.1f per node | operations %8.2e = %7.0f per node | widest column %d\n",name,n,n/na,sum(c),sum(c)/na,sum(abs2,c),sum(abs2,c)/na,maximum(c)); sum(c)
end
el=[b=="AC" for b in bc]; all_=trues(nb); single=[i for i in 1:nb if count(==(bc[i]),bc)==1]
a=count_fill(el;name="electricity: AC buses, lines, DC links"); count_fill(all_;name="all sectors"); count_fill(all_;drop=single,name="all sectors, CO2 air, oil, methanol by price")
for net in ("H2 pipeline","gas pipeline","CO2 pipeline"); k=[j for j in eachindex(lc) if startswith(lc[j],net)]; println(net,": pairs of nodes joined ",length(unique([minmax(ports[j][1],ports[j][2]) for j in k]))); end; println("lines: pairs ",length(unique(minmax.(l0,l1))))
st=g("stores_bus"); loc=count(b->!(ix[b] in single),st); println("stores and units with a level: ",length(st)+length(g("storage_units_i"))," = ",round((length(st)+length(g("storage_units_i")))/na;digits=1)," per node")
