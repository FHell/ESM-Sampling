# The slowest linear direction of a grid of one step from its kept states (time-lagged covariance of gas, dump and links), in MW per unit.
#   nice -n 19 julia --project=. -t 2 barrier/scripts/slow_mode.jl N SEED DIR/snapshot_<name of the run> [LAG in kept states, 10 passes each]
include(joinpath(@__DIR__, "..", "src", "Barrier.jl")); const BR=Barrier
using LinearAlgebra, Statistics, Printf, SparseArrays, Serialization, Random
include(joinpath(@__DIR__, "systems.jl"))
N,seed=parse(Int,ARGS[1]),parse(Int,ARGS[2]); f=ARGS[3]; lag=parse(Int,get(ARGS,4,"3"))
sys=make("grid:$N",seed); n=BR.ncoord(sys.P); G=BR.grid_data(N;seed)
X=[Float64.(reshape(reinterpret(Float32,read("$f.$s.states.f32")),n,:)) for s in "AB"]
Q(k)=(v=sys.q[k]; M=zeros(length(v),n); for (r,a) in enumerate(v), (i,w) in zip(a.i,a.v); M[r,i]+=w; end; M)
gas,dump=Q(:gas),Q(:dump); fl=Q(:flow); lk=Q(:linkflow); con=Float64[]
B=vcat(gas,dump,lk); B0=[a.c for a in vcat(sys.q[:gas],sys.q[:dump],sys.q[:linkflow])]
Y=[B*x .+ B0 for x in X]; m=mean(hcat(Y...);dims=2); Z=[y.-m for y in Y]; A=hcat(Z...); sc=std(A;dims=2)[:]; keep=findall(sc.>1); Z=[z[keep,:]./sc[keep] for z in Z]
C0=sum(z*z' for z in Z)/sum(size(z,2) for z in Z); Ct=sum(z[:,1:end-lag]*z[:,1+lag:end]' for z in Z)/sum(size(z,2)-lag for z in Z); Ct=(Ct+Ct')/2
E=eigen(Symmetric(C0)); g=findall(E.values.>0.02); W=E.vectors[:,g]./sqrt.(E.values[g])'; T=eigen(Symmetric(W'*Ct*W)); println("lag $(10lag) passes, top eigenvalues ", round.(T.values[end:-1:end-7];digits=3), "  -> tau of the mode, passes ", round.(-20lag ./log.(max.(T.values[end:-1:end-3],1e-3));digits=0))
v=W*T.vectors[:,end]; mode=[v'*z for z in Z]; crr=(C0*v)/sqrt(v'*C0*v)       # correlation of each quantity with the mode
full=zeros(size(B,1)); full[keep].=crr.*sc[keep]                                                    # MW per sd of the mode
nm=vcat(["gas $i" for i in 1:N],["dump $i" for i in 1:N],["link $(a)-$(b)" for (a,b) in G.links]); o=sortperm(abs.(full);rev=true)
println("MW per sd of the mode, largest: "); for i in o[1:16]; q=match(r"\d+",nm[i]).match; p=G.pos[parse(Int,q)]; @printf("  %-12s at (%d,%d) %+8.0f MW  corr %+.2f\n",nm[i],p...,full[i],full[i]/sc[i]); end
@printf("sum over gas %+.0f, dump %+.0f; number of units with |corr|>0.5: %d gas %d dump\n",sum(full[1:N]),sum(full[N+1:2N]),count(i->sc[i]>1&&abs(full[i])/sc[i]>.5,1:N),count(i->sc[i]>1&&abs(full[i])/sc[i]>.5,N+1:2N))
F=hcat([fl*x for x in X]...); lim=G.lim; mm=hcat(mode...)[:]; cf=[cor(F[l,:],mm) for l in axes(F,1)]; at=[mean(lim[l].-abs.(F[l,:]) .< 0.05lim[l]) for l in axes(F,1)]
o=sortperm(abs.(cf).*vec(std(F;dims=2));rev=true); println("lines that move with it (MW per sd, share of time within 5 % of the limit):"); for l in o[1:10]; a,b=G.lines[l]; @printf("  %d-%d (%d,%d)-(%d,%d) %+6.0f MW of %.0f, at limit %.2f, mean %.0f\n",a,b,G.pos[a]...,G.pos[b]...,cf[l]*std(F[l,:]),lim[l],at[l],mean(F[l,:])); end
println("lines within 5 % of the limit more than half of the time: ",count(>(0.5),at)," of ",length(at)); println("nodes with gas between 1 % and 99 % on average: ",count(i->0.01<mean((gas*X[1])[i,:])/G.gas[i]<0.99,1:N),"; nodes with dump over 5 MW: ",count(i->mean((dump*X[1].+B0[N+1:2N])[i,:])>5,1:N))
