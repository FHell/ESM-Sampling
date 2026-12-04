# Half-year contrast / level of stored hydro and PHS (net class, tier B), in TWh, per chain.
# Conversion (docs/valley.md §4.1): coefficient C = U_tᵀ X U_s; net space column 1/√S, time depth 0 contrast
# (m1-m2)/sqrt(1/na+1/nb), time mean column 1/√T.  Summed over the support: K = C_t0·sqrt(1/na+1/nb)·√S, L = C_mean·√S/√T.
using HDF5, Statistics, Printf
const RUNS = [
 ("H24L5","/p/projects/coen/esm/archive/H24/H24-t40_6h_traj-3661065_5/opmix"),
 ("H23L2","/p/projects/coen/esm/archive/H23/H23-t40_24h_traj-3659492_2/opmix"),
 ("H23L1","/p/projects/coen/esm/archive/H23/H23-t40_24h_ctrl-3659492_1/opmix"),
 ("H15L3","/p/projects/coen/esm/archive/H15/H15-t40_6h-3312122_3/opmix")]
function load(d)
  meta=Dict{String,Any}(); h5open(joinpath(d,"meta.h5")) do f
    for k in keys(f); meta[k]=read(f[k]); end
    for (k,v) in attrs(f); meta[k]=v; end
  end
  segs=sort(filter(s->startswith(s,"seg_")&&endswith(s,".h5"),readdir(d)))
  haskey(meta,"class_offB") || return nothing
  fields=meta["fields"]; T=Int(meta["T"])
  want=Dict{Tuple{String,Int,String},Int}()   # (field, tdepth, level) -> class
  for c in eachindex(meta["class_field"])
    meta["class_slevel"][c]=="net" && meta["class_tdepth"][c] in (-1,0) && (want[(fields[meta["class_field"][c]],meta["class_tdepth"][c],"net")]=c)
  end
  bs=Int[]; rows=Dict(k=>Vector{Matrix{Float64}}() for k in keys(want))
  for s in segs
    h5open(joinpath(d,s)) do f
      haskey(f,"bsweep") && haskey(f,"coefB") || return
      append!(bs,read(f["bsweep"])); X=f["coefB"]
      for (k,c) in want
        o=meta["class_offB"][c]+1; push!(rows[k],Float64.(X[o:o,:,:][1,:,:]))   # chains × n
      end
    end
  end
  return (meta=meta,T=T,bs=bs,rows=Dict(k=>hcat(v...) for (k,v) in rows),fields=fields)
end
function series(R,field,supp)
  T=R.T; n1=T÷2; n2=T-n1  # first half has floor(T/2) steps
  sc=sqrt(1/n1+1/n2)
  K=R.rows[(field,0,"net")].*sc.*sqrt(supp)/1e6
  L=R.rows[(field,-1,"net")].*sqrt(supp)/sqrt(T)/1e6
  return K,L
end
linfit(x,y)=(xm=mean(x);ym=mean(y);b=sum((x.-xm).*(y.-ym))/sum((x.-xm).^2);b)
function report(name,R,field,supp,io)
  K,L=series(R,field,supp)
  for (lab,Y) in (("$field contrast K (TWh, H1-H2)",K),("$field level L (TWh)",L))
    C=size(Y,1); bs=R.bs; tot=bs[end]
    println(io,"\n== $name  $lab   records=$(length(bs)) step≈$(length(bs)>1 ? bs[2]-bs[1] : 0) last=$(bs[end])")
    pts=[bs[1];1000;2000;4000;6000;tot]; pts=unique(pts)
    @printf(io,"%-6s","chain"); foreach(p->@printf(io,"%9s", p==bs[1] ? "first" : string(p)),pts); @printf(io,"%12s%12s\n","slope0-2000","slope0-6000")
    sl2=Float64[];sl6=Float64[]
    for c in 1:C
      @printf(io,"%-6s","$c"*(c<=C÷2 ? "A" : "B"))
      for p in pts
        w=p==bs[1] ? findall(==(bs[1]),bs) : findall(s->abs(s-p)<=100,bs)   # first record, else window mean ±100 sweeps
        @printf(io,"%9.3f",mean(Y[c,w]))
      end
      i2=findall(s->s<=2000,bs); i6=findall(s->s<=6000,bs)
      b2=linfit(bs[i2],Y[c,i2]); b6=linfit(bs[i6],Y[c,i6]); push!(sl2,b2); push!(sl6,b6)
      @printf(io,"%12.3e%12.3e\n",b2,b6)
    end
    A=1:C÷2; B=C÷2+1:C
    for (nm,sl) in (("0-2000",sl2),("0-6000",sl6))
      @printf(io,"mean slope %s  A: %.3e  B: %.3e TWh/sweep\n",nm,mean(sl[A]),mean(sl[B]))
    end
    # A-B gap at the end of 6000 sweeps: window 5000-6000, within-chain sd detrended
    w=findall(s->5000<s<=6000,bs)
    if length(w)>3
      m=[mean(Y[c,w]) for c in 1:C]
      sd=[ (x=bs[w]; y=Y[c,w]; b=linfit(x,y); std(y.-b.*(x.-mean(x)))) for c in 1:C]
      @printf(io,"window 5000-6000 means: %s  sd: %s\n",join([@sprintf("%.3f",x) for x in m]," "),join([@sprintf("%.3f",x) for x in sd]," "))
      @printf(io,"A-B gap = %.3f TWh = %.2f within-chain sd (mean sd %.3f)\n",mean(m[A])-mean(m[B]),(mean(m[A])-mean(m[B]))/mean(sd),mean(sd))
    end
    if tot>6000
      w=findall(s->s>tot-0.1*tot,bs); m=[mean(Y[c,w]) for c in 1:C]; sd=[std(Y[c,w]) for c in 1:C]
      @printf(io,"last 10%%: means %s sd %s  A-B %.3f\n",join([@sprintf("%.3f",x) for x in m]," "),join([@sprintf("%.3f",x) for x in sd]," "),mean(m[A])-mean(m[B]))
    end
  end
end
open(joinpath(@__DIR__,"readout.txt"),"w") do io
  for (name,d) in RUNS
    R=load(d)
    if R===nothing; println(io,"\n#### $name: no class_offB (no tier B) in meta"); continue; end
    println(io,"\n#### $name T=$(R.T) dt=$(get(R.meta,"dt_hours","?")) nB=$(length(R.bs))")
    sup=Dict(zip(R.meta["fields"],R.meta["field_support"]))
    report(name,R,"stored_hydro",sup["stored_hydro"],io); report(name,R,"stored_PHS",sup["stored_PHS"],io)
  end
end
println(read(joinpath(@__DIR__,"readout.txt"),String))

# --- relaxation to plateau: time to cover 1-1/e of the distance (±100-sweep smoothing), late slope
open(joinpath(@__DIR__,"relax.txt"),"w") do io
  for (name,d) in RUNS[[1,2,3]]
    R=load(d); K,_=series(R,"stored_hydro",16); bs=R.bs; tot=bs[end]
    pl=[mean(K[c,findall(s->s>tot-1000,bs)]) for c in 1:4]
    println(io,"$name plateau(last 1000 sweeps) = ",round.(pl,digits=3))
    for c in 1:4
      st=mean(K[c,findall(s->s<=bs[1]+30,bs)]); dist=pl[c]-st
      sm(p)=mean(K[c,findall(s->abs(s-p)<=100,bs)])
      t63=nothing; for p in 100:50:tot-100; if (sm(p)-st)/dist>=1-exp(-1); t63=p;break; end; end
      i=findall(s->3000<=s<=6000,bs); b=linfit(bs[i],K[c,i])
      @printf(io,"  chain %d%s start %.2f dist %.2f TWh  t(63%%)=%s sweeps  slope3000-6000=%.2e TWh/sweep\n",c,c<=2 ? "A" : "B",st,dist,t63,b)
    end
  end
end
println(read(joinpath(@__DIR__,"relax.txt"),String))
