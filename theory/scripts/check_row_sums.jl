# theory/31 par. 31.22, NEXT_EXPERIMENTS X42: the levels' chain of each block eliminated with the block row sums carried along, so that the small own energies of the stores are never added to the large energies of a stiff step.
# One round at a saved state solved with the factors as built and with these; same system, same start, same stop. The new factors replace the old ones in memory only (every block becomes a ring; least=48: only the blocks that are rings as built, enough at 1 730 nodes and much faster).
#   julia --project=. -t 8 theory/scripts/check_row_sums.jl PROBLEM.jls RECORD.jls [zones=16] [split=0|1] [soft=0|1] [seed=2] [most=700] [least=1] [built=1: 0 leaves the old factors out] [draw=1: with the accept test] [STATE.jls ...: kept rounds]
#   (40 nodes: 3 h 2 min, hourly 3 min per round; 1 730 nodes daily: 3 min to load, 2 min per round, with least=48 half a minute)
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
opt(k, v) = (z = filter(startswith(k * "="), ARGS); isempty(z) ? v : parse(typeof(v), split(z[1], "=")[2]))
struct SumRing; b::Int; T::Int; rounds::Vector{Vector{NTuple{3,Int}}}; last::Int; U::Array{Float64,3}; X::Array{Float64,3}; Y::Array{Float64,3}; low::Vector{Float64}; end
function chol_scaled!(H)      # H = s (R'R) s, returns U = R s^-1.. upper with U'U = H
    b=size(H,1); s=[sqrt(H[i,i]) for i in 1:b]; for j in 1:b,i in 1:b; H[i,j]/=s[i]*s[j]; end; d=copy(H); _,info=LAPACK.potrf!('U',H); more=1e-14; while info!=0; H.=d; for i in 1:b; H[i,i]+=more; end; _,info=LAPACK.potrf!('U',H); more*=100; end; low=minimum(i->H[i,i]^2,1:b); for j in 1:b,i in 1:j; H[i,j]*=s[j]; end; for j in 1:b,i in j+1:b; H[i,j]=0.0; end; return low
end
function sumring(F,lam)
    b,T=size(F,1),size(F,3); Kc=copy(F); g=zeros(b,b,T); for t in 1:T,i in 1:b; g[i,i,t]=lam[i,t]; end; U=zeros(b,b,T); X=zeros(b,b,T); Y=zeros(b,b,T); low=ones(T); ring=collect(1:T); rounds=Vector{NTuple{3,Int}}[]
    W=zeros(b,b); while length(ring)>1
        n=length(ring); gone=[(ring[i],ring[i-1],ring[mod1(i+1,n)]) for i in 2:2:n]; push!(rounds,gone)
        for (p,l,r) in gone
            Up,Xp,Yp=view(U,:,:,p),view(X,:,:,p),view(Y,:,:,p); Kl,Kp,gp=view(Kc,:,:,l),view(Kc,:,:,p),view(g,:,:,p)
            for j in 1:b,i in 1:j; h=gp[i,j]+gp[j,i]+Kp[i,j]+Kp[j,i]+Kl[j,i]+Kl[i,j]; Up[i,j]=Up[j,i]=h/2; end; low[p]=chol_scaled!(Up)
            Xp.=Kl'; Yp.=Kp; W.=gp; for Q in (Xp,Yp,W); BLAS.trsm!('L','U','T','N',1.0,Up,Q); end
            mul!(Kl,Xp',Yp); mul!(view(g,:,:,l),Xp',W,1.0,1.0); mul!(view(g,:,:,r),Yp',W,1.0,1.0)
        end
        ring=ring[1:2:n]
    end
    k=ring[1]; gk=view(g,:,:,k); d=[gk[i,i] for i in 1:b]; for j in 1:b,i in 1:j-1; v=d[i]<d[j] ? gk[j,i] : gk[i,j]; gk[i,j]=gk[j,i]=v; end; low[k]=chol_scaled!(gk); U[:,:,k].=gk; return SumRing(b,T,rounds,k,U,X,Y,low)
end
function solve_sum!(v,A::SumRing)
    c(t)=view(v,:,t); for gone in A.rounds,(p,l,r) in gone; BLAS.trsv!('U','T','N',view(A.U,:,:,p),c(p)); BLAS.gemv!('T',1.0,view(A.X,:,:,p),c(p),1.0,c(l)); BLAS.gemv!('T',1.0,view(A.Y,:,:,p),c(p),1.0,c(r)); end
    BLAS.trsv!('U','T','N',view(A.U,:,:,A.last),c(A.last)); BLAS.trsv!('U','N','N',view(A.U,:,:,A.last),c(A.last))
    for gone in Iterators.reverse(A.rounds),(p,l,r) in gone; BLAS.gemv!('N',1.0,view(A.X,:,:,p),c(l),1.0,c(p)); BLAS.gemv!('N',1.0,view(A.Y,:,:,p),c(r),1.0,c(p)); BLAS.trsv!('U','N','N',view(A.U,:,:,p),c(p)); end; return v
end

# the solver's call for its rings, with ours in their place where there are any
const NEWR = IdDict{Any,SumRing}()
let src = read(joinpath(@__DIR__, "..", "..", "barrier", "src", "cg.jl"), String), h = "function solve!(As::Vector{DenseRing}, nt)"
    i = findfirst(h, src)[1]; f = src[i:findnext("\nend\n", src, i)[end]]; Core.eval(BR, Meta.parse(replace(f, "function solve!(As" => "function solve0!(As"))); Core.eval(BR, :(const OTHER = Ref{Any}(nothing)))
    Core.eval(BR, :(function solve!(As::Vector{DenseRing}, nt); f = OTHER[]; isempty(As) && return; f === nothing && return solve0!(As, nt); run_free((i, _) -> Base.invokelatest(f, As[i]), min(nt, length(As)), length(As)); end))
end
function sums!(S, C, lp)
    K = S.P; ns, T = length(K.stores), lp.T; RG = [G for G in K.regions if G.ring !== nothing]; FR = [zeros(G.tree.b, G.tree.b, T) for G in RG]; nt = min(C.ntask, max(1, fld(8 * 10^9, 8 * lp.mx * ns))); Zs = [zeros(lp.mx, ns) for _ in 1:nt]
    BR.run_chunks(nt, T) do t, z; Z = BR.answers!(Zs[z], K.V[z], K, C, t); X = isempty(K.tiny) ? nothing : K.tiny[t]
        for (G, F) in zip(RG, FR); I = G.o+1:G.o+G.tree.b; ZI = view(Z, :, I); Ft = view(F, :, :, t); mul!(Ft, ZI', ZI); X === nothing || (XI = X.X[:, I]; Ft .+= XI'XI); isempty(S.walls) || for i in 1:G.tree.b; Ft[i, i] += S.walls[K.stores[G.o+i], t]; end; end
    end
    empty!(NEWR); lam = [(a = BR.limit_at(lp, q, t); C.r[a]^2 / C.q[a] + C.r[a+1]^2 / C.q[a+1]) for q in K.stores, t in 1:T]; o = sortperm([G.tree.b for G in RG]; rev=true); As = Vector{SumRing}(undef, length(o))
    BR.run_free(min(C.ntask, length(o)), length(o)) do i, _; G = RG[o[i]]; As[i] = sumring(FR[o[i]], lam[G.o+1:G.o+G.tree.b, :]); end; for i in eachindex(o); NEWR[RG[o[i]].ring.v] = As[i]; end
    top = [maximum(F[i, i, t] for F in FR for i in axes(F, 1)) for t in 1:T]; low = minimum(mean(lam; dims=2)); @printf("largest energy of a store's step %.1e (median over the steps %.1e), smallest own energy of a level %.1e; times 1.1e-16 over it %.1e\n", maximum(top), median(top), low, maximum(top) * eps() / 2 / low); return S
end
function main()
    t0 = time(); d, s = deserialize(ARGS[1]), deserialize(ARGS[2]); g = s.gauss; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); x = similar(s.x); x[lp.pl.S.perm] .= s.x
    C = BR.Chain(lp, x; k=s.k, seed=opt("seed", 2), ntask=Threads.nthreads(), shifts=BR.level_shifts(sys)); kw = (; g.cg.tol, region=g.cg.chosen.blocks, zones=opt("zones", 16), tiny=true, soft=opt("soft", 0) == 1, split=opt("split", 0) == 1)
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin=get(g, :thin, 0.0), kw=get(g, :kw, 50.0), cg=kw); G.z .= g.z; ref = copy(g.cg.ref); kap = (1 + G.alpha) / (1 - G.alpha); @printf("ready %.0f s, %d coordinates, %d steps\n", time() - t0, length(x), lp.T); flush(stdout)
    states = filter(a -> endswith(a, ".jls"), ARGS[3:end]); home = (; x=copy(C.x), u=copy(C.u), z=copy(G.z), round=C.round, r=copy(C.r), t=copy(G.t))
    for f in (isempty(states) ? [""] : states), new in (opt("built", 1) == 1 ? (false, true) : (true,))
        b = f == "" ? home : deserialize(f); C.x .= b.x; C.u .= b.u; G.z .= b.z; C.round = b.round; C.r .= b.r; G.t .= b.t; G.done = 1; C.round += 1; C.pass = 1; BR.refresh!(C); foreach(i -> BR.shift!(C, i), eachindex(C.shifts)); BR.auxiliaries!(G)
        S = BR.CG(C, G.W, sys; kw..., dense=new ? opt("least", 1) : 48); S.ref .= ref; S.most = opt("most", 700); G.cg = S; BR.wall_energies!(S, C, G.W, G.S.k); lost = BR.setup!(S.P, C, S.walls); BR.OTHER[] = nothing; new && (sums!(S, C, lp); BR.OTHER[] = A -> haskey(NEWR, A.v) ? solve_sum!(A.v, NEWR[A.v]) : BR.solve0!([A], 1))
        f0 = S.fails; t1 = time(); opt("draw", 1) == 1 ? BR.draw_cg!(G, lost) : (BR.right_side!(G); BR.solve!(S, C, G.W, G.S.k, kap))
        @printf("%s %-9s %4d iterations, %s%s, %.0f s\n", basename(f), new ? "row sums:" : "as built:", S.its, S.fails == f0 ? "finished" : "NOT FINISHED", opt("draw", 1) == 1 ? @sprintf(", log factor %.3g, accepted %s", G.last.fix, G.last.ok) : "", time() - t1); flush(stdout)
    end
end
main()
