using HDF5, Statistics, Printf
const A="/p/projects/coen/esm/archive"
runs=[("H21","H21/H21-rep76_24h-3658849_2"),("traj","H24/H24-traj76-3661063_1"),("sparse","H24/H24-sparse76-3661063_2"),("both","H24/H24-both76-3661063_3")]
function load(d)
  h5open("$A/$d/out.h5") do f
    nm=String.(read(f["replicas/carriers"])); qn=String.(read(f["quantity_names"]))
    ch=sort(parse.(Int,filter(k->tryparse(Int,k)!==nothing,keys(f["replicas"]))))
    (; nm, qn, st=[String(read(f["chains/$c/start"])) for c in ch], K=[read(f["replicas/$c/ktot"]) for c in ch], Q=[read(f["chains/$c/Q"]) for c in ch], spc=Int(read(f["replicas/record_every"])))
  end
end
D=Dict(n=>load(d) for (n,d) in runs)
io=open("results/h24_solar/blocks.txt","w"); both(args...)=(println(io,args...);println(args...))
# 1. blocks of 300 steps (30 records), per chain
for car in ("solar","onwind","gas","battery")
  both("\n=== k_$car total (GW-ish units as in ktot), mean per 300-step block; chains: low,high,low,high order of the file; row = chain mean of A(low)/B(high)")
  for (n,_) in runs
    R=D[n]; i=findfirst(==(car),R.nm); w=300÷R.spc; nb=size(R.K[1],2)÷w
    both(n," starts=",join(R.st,","))
    for c in eachindex(R.K)
      both("  c$c ",join([@sprintf("%8.4g",mean(R.K[c][i,(b-1)*w+1:b*w])) for b in 1:nb]," "))
    end
    both("  mean",join([@sprintf("%8.4g",mean(R.K[c][i,(b-1)*w+1:b*w] |> mean for c in eachindex(R.K))) for b in 1:nb]," "))
  end
end
# H21 own halves of production
R=D["H21"]; nw=1500÷R.spc
for car in ("solar","onwind","gas")
  global i=findfirst(==(car),R.nm)
  f(rng)=mean(mean(R.K[c][i,rng]) for c in eachindex(R.K))
  both("\nH21 $car production first 1500 steps: ",f(nw+1:nw+150)," last 1500: ",f(nw+151:nw+300))
end
# 2. SE
both("\n=== rule (d) SE variants (production = first 1500 steps after warm-up 1500)")
function prodstats(R,i;nbrec)
  nw=1500÷R.spc; ms=Float64[]; vs=Float64[]
  for c in eachindex(R.K)
    x=R.K[c][i,nw+1:nw+150]; n=nbrec; nb=150÷n
    bm=[mean(x[(b-1)*n+1:b*n]) for b in 1:nb]
    push!(ms,mean(x)); push!(vs,var(bm)/nb)
  end
  (ms,vs)
end
for car in ("solar","gas","onwind")
  global i
  both("--- $car"); i=findfirst(==(car),D["H21"].nm)
  for arm in ("traj","sparse","both")
    out=String[]
    for nbrec in (15,30,75)
      ma,va=prodstats(D[arm],i;nbrec); mb,vb=prodstats(D["H21"],i;nbrec)
      d=mean(ma)-mean(mb); se=sqrt(sum(va)/16+sum(vb)/16)
      push!(out,@sprintf("blk%d: %.2f",nbrec,abs(d)/se))
    end
    ma,_=prodstats(D[arm],i;nbrec=15); mb,_=prodstats(D["H21"],i;nbrec=15)
    sec=sqrt(var(ma)/4+var(mb)/4); d=mean(ma)-mean(mb)
    # low/high-start-balanced: chains are ordered low,high? use start labels
    both(@sprintf("%-7s diff %+.4g (%.2f%%)  |d|/SE: %s  between-chain(sd/2 each): %.2f   chain means arm %s base %s",arm,d,100*d/mean(mb),join(out," "),abs(d)/sec,string(round.(ma,sigdigits=5)),string(round.(mb,sigdigits=5))))
  end
end
# 3. other Q quantities: production-window means (first 1500 steps) and warm-up end mean
both("\n=== other Q quantities, mean over chains: warm-up(all 1500), production first 1500 (H21: also last 1500)")
for q in ("capex","opex","total","shed_MWh","penalty","H2_soc_mean","price_mean","price_loadweighted","line_loading_mean","co2_t","k_gas","k_solar")
  s=@sprintf("%-18s",q)
  for (n,_) in runs
    R=D[n]; j=findfirst(==(q),R.qn); nw=1500÷R.spc
    g(r)=mean(mean(R.Q[c][j,r]) for c in eachindex(R.Q))
    s*=@sprintf(" | %s %.4g %.4g",n,g(1:nw),g(nw+1:nw+150))
    n=="H21" && (s*=@sprintf(" (last %.4g)",g(nw+151:nw+300)))
  end
  both(s)
end
close(io)
