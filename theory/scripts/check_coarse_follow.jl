# X71, H115: does the difference hourly less mixed year follow the capacities? Slope of its changes on the moves of z (widths), single capacities and sums of a kind; stiffness of the sums from the records.
#   julia --project=. -t 2 theory/scripts/check_coarse_follow.jl SAVE_OF_check_coarse.jls K_big.jls [K_E68.jls]      (1 min; the states must come from the first record)
using Serialization, Statistics, Printf, LinearAlgebra
k=deserialize(ARGS[1]); q=deserialize(ARGS[2]); car=[z.carrier for z in k.caps]; car==[z.carrier for z in q.caps] || error("caps")
D=q.widths[end][2]; W=q.law.wall; zz(x)=(W.*log.(expm1.(x./W))); nd=size(k.G1[1],2)
at=k.STEPS; Z=[zz(k.kap[:,i])./D for i in eachindex(at)]; println("same states: ", k.kap==q.kap[:,k.STEPS], ", same widths: ", k.D≈D); days=falses(nd); for w in (4,7,8,9,35); days[(w-1)*7+1:w*7].=true; end
full=[vec(sum(g;dims=2)) for g in k.G1]
for f in (3,4); B=[vec(sum((k.G1[i].-k.Gc[f][i])[:,.!days];dims=2)) for i in eachindex(at)]
 pairs=[(i,i+1) for i in 1:length(at)-1]; dB=reduce(vcat,[B[b].-B[a] for (a,b) in pairs]); dZ=reduce(vcat,[Z[b].-Z[a] for (a,b) in pairs]); dF=reduce(vcat,[full[b].-full[a] for (a,b) in pairs])
 kc=repeat(car,length(pairs)); lin(x,y)=(s=dot(x,y)/dot(x,x); r=y.-s.*x; (s,sqrt(sum(abs2,r)/(length(x)-1)/dot(x,x)),cor(x,y)))
 @printf("%d h: single capacities, all: slope of the coarse part on z %+.4f +- %.4f (corr %.2f); of the whole centre's price sums %+.3f +- %.3f; rms dz %.2f\n",f,lin(dZ,dB)...,lin(dZ,dF)[1:2]...,sqrt(mean(abs2,dZ)))
 for c in unique(car); i=kc.==c; j=car.==c; n=sqrt(count(j)); m=lin(dZ[i],dB[i]); s=[(sum(Z[b][j].-Z[a][j])/n,sum(B[b][j].-B[a][j])/n) for (a,b) in pairs]; t=lin(first.(s),last.(s)); @printf("   %-8s single %+.4f +- %.4f | along the sum (5 changes) %+.3f +- %.3f, corr %+.2f, rms change %.2f for a move of %.2f\n",c,m[1],m[2],t...,sqrt(mean(abs2,last.(s))),sqrt(mean(abs2,first.(s)))); end; end

println("heat put in by holding the difference for 20 steps (Prop. 133, factor 1/2 = 1/(2 gamma M eps)), from the pairs of states 20 steps apart, 3 h and 4 h: mean over the capacities; into the sums")
for f in (3,4); B=[vec(sum((k.G1[i].-k.Gc[f][i])[:,.!days];dims=2)) for i in eachindex(at)]; P=[(i,j) for i in eachindex(at) for j in i+1:length(at) if at[j]-at[i]==20]; q1=[-mean((B[b].-B[a]).*(Z[b].-Z[a]))/2 for (a,b) in P]
 println("$f h, $(length(P)) pairs: ", @sprintf("%+.4f; ",mean(q1)), join([(j=car.==c; x=[-sum((B[b].-B[a])[j])*sum((Z[b].-Z[a])[j])/count(j)/2 for (a,b) in P]; @sprintf("%s %+.3f (%s)",c,mean(x),join([@sprintf("%+.3f",y) for y in x]," "))) for c in unique(car)],", ")); end
println("stiffness of the sums, 1 / variance of the sum of z in widths, steps 201 on, both runs; mean square for single ones")
for n in ARGS[2:end]; p=deserialize(n); d=p.widths[end][2]; z=p.law.wall.*log.(expm1.(p.kap[:,202:end]./p.law.wall))./d; println(n,": ",join([(j=car.==c; @sprintf("%s %.2f (single %.2f)",c,1/var(vec(sum(z[j,:];dims=1))./sqrt(count(j))),1/mean(var(z[j,:];dims=2)))) for c in unique(car)],", ")); end
