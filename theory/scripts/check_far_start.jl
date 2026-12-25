# Far-apart starts by a mild tilt (theory/29 §29.11): the centre of cost - side * sum_j theta_j g_j / beta, theta = C^-1 (D sd) with the covariance C of the contrasts g in a long run,
# optionally + eps of the gas price on the top cut. Distances from the long run's mean in its spreads at rounds 0, 10, 50, 100, for the contrasts and for the price contrasts; share accepted.
#   BARRIER=<checkout>/barrier nice -n 19 julia --project=. -t 4 theory/scripts/check_far_start.jl "((D, eps, side), ...)"        about 2 minutes per triple; reads the states of campaign H51 (40 nodes x 24 h, 4 beta)
f0=joinpath(get(ENV,"BARRIER",joinpath(@__DIR__,"..","..","barrier")),"scripts","scores_c.jl"); src=read(f0,String); cut=findfirst("let a = copy(ARGS)",src)[1]; include_string(Main,src[1:cut-1],f0); using LinearAlgebra; BLAS.set_num_threads(1)
DATA[]="/p/projects/coen/esm/campaigns/H51/data"; P=problem("n40_t24","net"); d,R=P.d,P.R; sys=R.sys; n=ncoordinates(P); ng=length(P.gas); node=d.unode[R.units[P.gas]]
ob(z)=(q=sys.obs[findfirst(p->p.first==z,sys.obs)].second; (BR.dense(q,n),q.c))
gascut(c)=(g=zeros(n); (A,D)=d.cuts[c]; for i in P.gas; u=d.unode[R.units[i]]; s=u in A ? 1.0 : u in D ? -1.0 : 0.0; s==0&&continue; for t in 1:d.T; g[R.idx.unit[i,t]]+=s*d.dt/1e6; end; end; (g,0.0))
F=[ob("Khyd"),ob("Kphs"),gascut(2),gascut(3),gascut(4),gascut(12)]; GG=reduce(hcat,first.(F)); C0=last.(F); 
RUNS="/p/tmp/hellmann/esm/runs/H51"; fs=[joinpath(RUNS,a,b) for a in readdir(RUNS) if occursin("n40_t24",a) for b in readdir(joinpath(RUNS,a)) if endswith(b,".states.f32")]
G0=reduce(vcat,[(Float64.(reshape(reinterpret(Float32,read(f)),n,:))'*GG).+C0' for f in fs]); st=(;mu=vec(mean(G0;dims=1)),C=cov(G0))
PC=(2,3,4,11,12,13); ix=[(findall(in(d.cuts[c][1]),node),findall(in(d.cuts[c][2]),node)) for c in PC]; pr(v)=[mean(v[ng.+a,:])-mean(v[ng.+b,:]) for (a,b) in ix]
dir=joinpath(@__DIR__,"..","..","results","barrier","e54"); V=reduce(hcat,[deserialize(joinpath(dir,f)) for f in readdir(dir) if startswith(f,"H51-n40_t24")&&!endswith(f,".tmp")]); W=reduce(hcat,[pr(V[:,i:i]) for i in axes(V,2)]); pm,ps=vec(mean(W;dims=2)),vec(std(W;dims=2))
gs=sqrt.(diag(st.C)); disp_(x)=(o=zeros(size(V,1)); scores!(o,P,x,Buf()); (((GG'*x.+C0).-st.mu)./gs,(pr(reshape(o,:,1)).-pm)./ps)); fm(z)=join((@sprintf("%+5.1f",a) for a in z)," ")
W0=BR.weigh(sys,"zero"); dirs=BR.LocalPlan(sys,W0;reach=BR.parse_reach("99")); PM=BR.PairMoves(dirs.pl,sys.lines); first_=Set(d.cuts[2][1])
println("order: Khyd Kphs gas2 gas3 gas4 gas12 | price cuts ",PC)
for (D,eps,sg) in eval(Meta.parse(ARGS[1]))
    c=copy(W0.c); D==0||(c.-=GG*(st.C\(D*sg.*gs))./W0.beta); eps==0||for i in P.gas,t in 1:d.T; g=R.units[i]; c[R.idx.unit[i,t]]+=sg*eps*d.dt*d.mc[g]*(d.unode[g] in first_ ? 1 : -1); end
    s2=BR.straight(sys); Q=BR.weigh(s2,"zero"); Q=BR.Polytope(Q.A,Q.a0,c,Q.b,Q.beta); C=BR.Chain(BR.LocalPlan(s2,Q),BR.from_device(R,d.states[1],3;inner=0.02);k=1); Z=BR.Centring(C,s2;region=4,rel=1e-3,lag=5)
    tc=@elapsed r=BR.volumetric(Z,copy(C.x);e=0.35,passes=8); x=r.x[invperm(Z.C.pl.S.perm)]
    C=BR.Chain(dirs,x;k=32,seed=5,shifts=BR.level_shifts(sys)); G=BR.Gauss(C;alpha=0.85,lines=reduce(vcat,PM.groups),walls=true,thin=0.0,kw=50.0,sys,cg=(;tol=0.03,region=4)); a=Int[]; o=[(0,disp_(x))]
    tr=@elapsed for i in 1:100; BR.step!(G); push!(a,G.last.ok); i in (10,50,100)&&push!(o,(i,disp_(BR.coordinates(C)))); end
    @printf("D %g eps %g side %+d: centre %.0f s, 100 rounds %.0f s, accepted 1-10 %.2f, 1-50 %.2f, 51-100 %.2f\n",D,eps,sg,tc,tr,mean(a[1:10]),mean(a[1:50]),mean(a[51:100])); for (i,(g,p)) in o; @printf("    round %3d: %s | %s\n",i,fm(g),fm(p)); end; flush(stdout)
end
