# Does the capacity solver need fewer steps at large sizes if it cools down (H82)? From products distance x price = M0 at the start, one step at a time towards M = max(1, sigma x their mean), in place of 1 from the first step on.
# Without cooling, daily steps, factors 3.97, 20.9, 127: 55, 146, 549 steps at 40, 256, 1 730 nodes.
#   julia --project=. -t 32 barrier/scripts/cool.jl DATA FACTOR M0,sigma ...   (M0 = 1: no cooling)
include(joinpath(@__DIR__, "..", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf; const BR=Barrier; BLAS.set_num_threads(1)
function run(F, M0, sigma)
    V=BR.Joint(F;tiny=true,zones=1,split=true,project=true,rel=1e-2,tol=0.0); P=F.P; pl=V.pl; m=BR.nlimit(P); x=F.x0[pl.S.perm]; s=(P.A*F.x0.+P.a0)[pl.lperm]; p=M0 ./ s; t=time(); M=float(M0); info=Ref{Any}(nothing)
    for step in 1:700
        r=BR.weighted_centre(V,fill(M,m),x,s,p;tol=M<=1 ? 0.1 : 1e-9, dual=0.01, most=1, show=(k,q)->(info[]=(q.ap,q.ad,q.dual,copy(q.s),copy(q.p),copy(q.x)))); ap,ad,dual,s,p,x=info[]; g=dot(s,p)/m
        (step%20==0||r.ok) && (@printf("  %d: M %.3g ap %.2f ad %.2f cost %.4g gap %.3g dual %.0e its %d; p u: %.1e %.1e\n",step,M,ap,ad,BR.total_cost(F,x[invperm(pl.S.perm)]),g,dual,V.its[end],extrema(s.*p)...);flush(stdout))
        if r.ok && M<=1; @printf("M0 %.0e sigma %g: %d steps, %d iterations, %.0f s, cost %.8g\n",M0,sigma,step,sum(V.its),time()-t,BR.total_cost(F,x[invperm(pl.S.perm)])); return; end
        dual<0.05 && (M=max(1.0,sigma*g))
    end
    println("M0 $M0 sigma $sigma: 700 steps are not enough")
end
F=BR.free_system(deserialize(ARGS[1]);start=0.5,factor=parse(Float64,ARGS[2])); for a in ARGS[3:end]; run(F,parse.(Float64,split(a,","))...); end
