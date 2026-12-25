# Do refused rounds come in a row?   julia --project=. barrier/scripts/refusals.jl RECORD.jls ...   (records of stage_c.jl round=gauss; no option)
# The record keeps no acceptance per round; after a refusal the series that no level shift touches stay equal (rows of X equal in 2 to 30 % of the rounds; majority). Check: rate and longest run are those of run.log.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl")); using Serialization, Statistics
for p in ARGS; s=deserialize(p); X=s.X; n=size(X,2); W=[abs.(diff(X[i,:])).<=1e-7*(std(X[i,:])+1e-300) for i in axes(X,1)]; sh=mean.(W); good=[i for i in axes(X,1) if std(X[i,:])>0 && 0.02<sh[i]<0.3]
 isempty(good) && (println(basename(dirname(p))," none; shares ",round.(quantile(sh,[0,.5,.9,1]);digits=3)); continue); m=median(sh[good]); r=vec(mean(reduce(hcat,W[good]);dims=2)).>0.5
 q=mean(r); L=Int[]; c=0; for x in r; x ? (c+=1) : (c>0&&push!(L,c); c=0); end; c>0&&push!(L,c); a=r[2:end]; b=r[1:end-1]; e=[count(==(i),L) for i in 1:4]; f=length(r); ex=[f*(1-q)^2*q^i for i in 1:4]
 println(basename(dirname(p))," rows ",length(good)," rounds ",f," refused ",round(q;digits=3),"; after a refusal ",round(mean(a[b]);digits=3)," +- ",round(sqrt(q*(1-q)/count(b));digits=3),"; runs of 1..4: ",e," (independent: ",round.(ex;digits=1),"), 5+ ",count(>=(5),L),", longest ",maximum(L)); end
