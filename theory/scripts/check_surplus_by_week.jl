# What the centre pays too much, by week: surplus per unit and hour (theory/34 §34.16). julia check_surplus_by_week.jl CARRIERS.jls SIDECHECK.jls
using Serialization, Printf, Statistics
f=deserialize(ARGS[2]); car=deserialize(ARGS[1]); I=f.check.income
println("surplus of the centre's income over the rounds, per unit and hour (one hour alone: 1 to 1.16 per limit)")
for (n,c) in enumerate(I.kinds); d=(I.centre[n,:].-I.rounds[n,:]); N=count(==(c),car); u=d[1:52]./(168N); r=I.rounds[n,1:52]./(168N); w=argmax(r)
 @printf("%-8s units %5d | surplus: mean %.3f, over the weeks %.3f to %.3f, sd %.3f, dearest week %d %.3f | rounds: mean %.3f, %.4f to %.1f\n",c,N,mean(u),extrema(u)...,std(u),w,u[w],mean(r),extrema(r)...); end
