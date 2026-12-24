# X27 (E72): how fast runs of stage_c.jl arrive: the total cost and slow sums against long runs, in standard deviations of the long runs (their rounds from 301 on).
#   nice -n 19 julia --project=. barrier/scripts/arrival.jl LONG_A.jls,LONG_B.jls,... -- RUN.jls ...
using Serialization, Statistics, Printf
i=findfirst(==("--"),ARGS); L=ARGS[1:i-1]; N=ARGS[i+1:end]; dat=map(L) do f; s=deserialize(f); j=findfirst(==("op"),s.names); s.X[j,302:end]; end
al=reduce(vcat,dat); mu,sd=mean(al),std(al); @printf("long runs: op %.8g, sd %.3g; runs %s (sd)\n",mu,sd,join(round.((mean.(dat).-mu)./sd;digits=2)," "))
for f in N; s=deserialize(f); j=findfirst(==("op"),s.names); z=(s.X[j,:].-mu)./sd; ac=[q[1] for q in s.gauss.tests]; out=findfirst(x->abs(x)<2,z); st=something(findlast(x->abs(x)>=2,z),0)
 w=[abs(mean(z[k:min(end,k+9)])) for k in 1:length(z)-9]; @printf("%s\n   accepted first 20 %.2f, all %.2f; op at start %.1f sd; first inside 2 sd after round %s, last outside round %d; mean of 10 rounds inside 2 sd from round %s; z at 0,10,20,30,40,60,80,100,120,150: %s\n",basename(f),mean(ac[1:20]),mean(ac),z[1],out===nothing ? "never" : string(out-1),st-1,string(something(findfirst(<(2),w),0)-1),join([@sprintf("%.1f",z[min(end,k+1)]) for k in (0,10,20,30,40,60,80,100,120,150)]," "))
 hasproperty(s.gauss,:centre) && println("   ",s.gauss.centre); s.gauss.cg===nothing || println("   iterations per round ",mean(s.gauss.cg.its)); end
println("other sums, (value - mean) / sd at round 0, 20, 50, 100, 150:"); KS=["Khyd","Kphs","Kh2","Kbat","Lhyd","Lphs","Lh2","Lbat","exph","expnet","gas_TWh","dump_TWh"]; S1=deserialize.(L)
for f in N; s=deserialize(f); println("  ",basename(f),": ",join([(j=findfirst(==(k),s.names); jl=findfirst(==(k),S1[1].names); v=reduce(vcat,[q.X[jl,302:end] for q in S1]); k*" "*join([@sprintf("%.1f",(s.X[j,r+1]-mean(v))/std(v)) for r in (0,20,50,100,150)],"/")) for k in KS if k in s.names],", ")); end
