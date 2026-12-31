# Is the centre's surplus of a week a function of the centre's income of that week? d = a + b m per unit and hour, fitted on the measurements 80, 130, ..., 480, used on those after 480; error of the sum over the year in % of the capital cost (theory/34 §34.16). julia check_surplus_curve.jl RECORD...
using Serialization, Printf, Statistics
Q=map(deserialize,ARGS); kinds=Q[1].gpu.income.kinds; car=[c.carrier for c in Q[1].caps]
for (n,c) in enumerate(kinds); J=car.==c; N=count(J); hrs=[fill(168.0,52);24.0]; B=[Tuple{Float64,Float64}[] for _ in 1:9]; E=zeros(length(Q),3); D=zeros(length(Q),3); ab=Float64[]
  for (j,q) in enumerate(Q); I=q.gpu.income; o=q.gpu.first_+1; w=mean((q.set.r.*q.law.w)[J]); F=findall(s->80<=s<=480 && s%50==30,I.step); T=findall(>(480),I.step)
    m(i)=I.centre[n,:,i]./(N.*hrs); d(i)=(I.centre[n,:,i].-I.rounds[n,:,i])./(N.*hrs); for i in [F;T]; x=m(i); y=d(i); for k in 1:52; push!(B[clamp(floor(Int,2log10(max(x[k],1e-9))+3),1,9)],(x[k],y[k])); end; end
    X=reduce(vcat,m.(F)); Y=reduce(vcat,d.(F)); W=repeat(hrs,length(F))./(1 .+X); mx=sum(W.*X)/sum(W); my=sum(W.*Y)/sum(W); b=sum(W.*(X.-mx).*(Y.-my))/sum(W.*(X.-mx).^2); a=my-b*mx; append!(ab,(a,b)); at(i)=I.step[i]+1-q.gpu.first_
    pc(v,i)=100w*sum(v.*hrs)*N/sum(q.kap[J,I.step[i]-q.gpu.first_+1]); fix=mean(d.(F)); for (z,g) in enumerate((i->fill(0.0,53),i->fix,i->a.+b.*m(i))); e=[pc(d(i).-g(i),i) for i in T]; E[j,z]=mean(e); D[j,z]=std(e); end; end
  println(c," | a, b per run ",join([@sprintf("%.2f",x) for x in ab]," ")," | % of capital cost, mean over the 4 runs (sd within a run): surplus itself ",join([@sprintf("%+.1f (%.1f)",mean(E[:,z]),mean(D[:,z])) for z in 1:3]," | ")," = nothing, constant by week, curve; runs with the curve ",join([@sprintf("%+.1f",x) for x in E[:,3]]," "))
  println("    income of the centre: surplus mean (sd): ",join([@sprintf("%.2g: %.2f (%.2f) x%d",mean(first.(b)),mean(last.(b)),std(last.(b)),length(b)) for b in B if length(b)>5],"; ")); end
