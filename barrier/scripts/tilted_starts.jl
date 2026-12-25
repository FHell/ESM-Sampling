# Far-apart starts in the cold: 100 Gaussian rounds out of the centre of a tilted cost (`centre_start` side, tilt; `tilted` in src/gauss.jl), acceptance and three contrasts on the way back.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/tilted_starts.jl [CONFIG.toml] DATA.jls K "((store, gas), ...)"          both sides of every pair of factors, (0,0): the plain centre
include(joinpath(@__DIR__, "..", "src", "Barrier.jl")); using Printf, Serialization, Statistics; const BR=Barrier
import LinearAlgebra; LinearAlgebra.BLAS.set_num_threads(1)
endswith(ARGS[1],".toml") && popfirst!(ARGS)
d=deserialize(ARGS[1]); k=parse(Float64,ARGS[2]); R=BR.real_system(d;burn=false); sys=R.sys; P=BR.weigh(sys,"zero"); dirs=BR.LocalPlan(sys,P;reach=BR.parse_reach("99")); PM=BR.PairMoves(dirs.pl,sys.lines)
nm=[q.first for q in sys.obs]; obs(x)=[BR.dense(q.second,length(x))'*x+q.second.c for q in sys.obs]; pick=[findfirst(==(z),nm) for z in ("Khyd","Kphs","exph")]
for (st,ga) in eval(Meta.parse(ARGS[3])), side in (st==0&&ga==0 ? (0,) : (-1,1))
    q=BR.centre_start(R,3;side,tilt=(st,ga),e=0.35,own=true); C=BR.Chain(dirs,q.x;k,seed=5,shifts=BR.level_shifts(sys)); G=BR.Gauss(C;alpha=0.85,lines=reduce(vcat,PM.groups),walls=true,thin=0.0,kw=50.0,sys,cg=(;tol=0.03,region=4)); a=Int[]; o=[obs(q.x)[pick]]
    for r in 1:100; BR.step!(G); push!(a,G.last.ok); r in (20,100)&&push!(o,obs(BR.coordinates(C))[pick]); end
    @printf("store %.2f gas %.3f side %2d: accepted 1-10 %.2f, 11-20 %.2f, 21-50 %.2f, 51-100 %.2f | Khyd Kphs exph: start %s, 20 %s, 100 %s\n",st,ga,side,mean(a[1:10]),mean(a[11:20]),mean(a[21:50]),mean(a[51:100]),(join(round.(z;digits=2)," ") for z in o)...); flush(stdout)
end
