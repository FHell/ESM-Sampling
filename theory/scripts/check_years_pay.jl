# Which years pay for gas? (NEXT_EXPERIMENTS X82, screening H119) Incomes of the centre by kind, week and year, less the centre's constant surplus of S units per capacity and hour (theory/34 §34.16; gas 1.01 at 40 nodes).
#   julia --project=. -t 1 theory/scripts/check_years_pay.jl SCREEN.jls S
using Serialization, Statistics, Printf
q=deserialize(ARGS[1]); S=parse(Float64,ARGS[2]); P=q.passes[end].years
"--layout" in ARGS && (for n in propertynames(P[1]); x=getproperty(P[1],n); println(n," ",x isa AbstractArray ? (eltype(x),size(x)) : x); end; exit())
# worst 7 days of demand less wind and solar, GW, 40 nodes, the same capacities (check_synthetic_weeks.jl, 16:04)
W=Dict(2022=>169,2007=>168,2017=>165,2010=>163,2003=>163,2006=>162,2001=>161,2009=>160,2013=>160,2004=>159,2015=>157,2002=>156,2012=>156,2016=>154,2008=>153,2019=>150,2021=>150,2011=>147,2005=>146,2014=>145,2018=>144,2020=>144)
rk(v)=(o=sortperm(v); r=zeros(length(v)); r[o]=1:length(v); [mean(r[v.==x]) for x in v])
g=findfirst(==("gas"),q.kinds); I=findall(c->c.carrier=="gas",q.caps); c=q.passes[end].c; Kk=sum(q.caps[i].cost*c[i] for i in I); y=1:22; names_=parse.(Int,q.names)
A=reduce(hcat,[P[i].income[g,:] for i in y]); hours=[fill(168,52);24]                      # weeks x years
u=[P[i].beta for i in y]; unit=length(I)./u                                                # one unit per capacity and hour
@printf("%d gas units, capital cost %.3g; one unit per capacity and hour over the year is %.3f of it\n",length(I),Kk,mean(unit)*8760/Kk)
per=[A[w,i]/(unit[i]*hours[w]) for w in 1:53, i in y]; s=sort(vec(per[1:52,:])); @printf("units per capacity and hour by week: least %.2f, tenth %.2f, half %.2f, 0.9 %.2f, most %.1f\n",s[1],s[end÷10],s[end÷2],s[9end÷10],s[end])
for (name,B) in (("raw",A),("less the surplus",A.-S.*hours.*unit'))
  t=vec(sum(B;dims=1)); o=sortperm(t;rev=true); w=[W[n] for n in names_]
  @printf("\n%s: mean over the years %.3f of the capital cost; five highest years %.2f; ten dearest of %d weeks %.2f; rank correlation with the worst 7 days %.2f\n",name,mean(t)/Kk,sum(t[o[1:5]])/sum(t),length(B),sum(sort(vec(B);rev=true)[1:10])/sum(t),cor(rk(t),rk(float.(w))))
  println(join([@sprintf("%d %.3f (week %d %.0f %%)",names_[i],t[i]/Kk,argmax(B[:,i]),100maximum(B[:,i])/t[i]) for i in o],"  ")); end
