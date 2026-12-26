# theory/31 par. 31.22: the coarse chain of the solver (one vector per label and step: a group and a zone) with row sums too. Its vectors have weights Z_t; its energy is sum |Z_t c_t - Z_(t+1) c_(t+1)|^2_(F_t) + |Z_t c_t|^2_(Lam_t).
# Couplings K_t = Z_t'F_t Z_(t+1), row sums g_t = Z_t'(Lam_t Z_t + F_t (Z_t - Z_(t+1)) + F_(t-1) (Z_t - Z_(t-1))): small only if the weights do not change across a stiff step. So they are made equal there.
# One kept round, 40 nodes, solved with the groups and the coarse chain as built or with row sums.
#   julia --project=. -t 8 theory/scripts/check_coarse_sums.jl PROBLEM RECORD STATE... seed=424 [cases=gc,ge: two letters each; g/r: groups of the solver as built, or with row sums; c/s/e/k/h/1: coarse chain, see `coarse_sums!`] [soft=1] [zones=16]      (hourly: 1 min to load, 30 s per case)
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
opt(k, v) = (z = filter(startswith(k * "="), ARGS); isempty(z) ? v : parse(typeof(v), split(z[1], "=")[2]))
const BAD=Ref(0); struct SumRing; b::Int; T::Int; rounds::Vector{Vector{NTuple{3,Int}}}; last::Int; U::Array{Float64,3}; X::Array{Float64,3}; Y::Array{Float64,3}; low::Vector{Float64}; end
function chol_scaled!(H)      # H = s (R'R) s, returns U = R s^-1.. upper with U'U = H
    b=size(H,1); s=[(H[i,i]>0 || (BAD[]+=1); sqrt(max(abs(H[i,i]),1e-300))) for i in 1:b]; for j in 1:b,i in 1:b; H[i,j]/=s[i]*s[j]; end; d=copy(H); _,info=LAPACK.potrf!('U',H); more=1e-14; while info!=0; H.=d; for i in 1:b; H[i,i]+=more; end; _,info=LAPACK.potrf!('U',H); more*=100; end; low=minimum(i->H[i,i]^2,1:b); for j in 1:b,i in 1:j; H[i,j]*=s[j]; end; for j in 1:b,i in j+1:b; H[i,j]=0.0; end; return low
end
sumring(F,lam::Matrix)=(g=zeros(size(F)); for t in axes(lam,2),i in axes(lam,1); g[i,i,t]=lam[i,t]; end; sumring(F,g))
function sumring(F,g::Array{Float64,3})
    b,T=size(F,1),size(F,3); Kc=copy(F); U=zeros(b,b,T); X=zeros(b,b,T); Y=zeros(b,b,T); low=ones(T); ring=collect(1:T); rounds=Vector{NTuple{3,Int}}[]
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
const NEWR = IdDict{Any,Any}()
let src = read(joinpath(@__DIR__, "..", "..", "barrier", "src", "cg.jl"), String), h = "function solve!(As::Vector{DenseRing}, nt)"
    i = findfirst(h, src)[1]; f = src[i:findnext("\nend\n", src, i)[end]]; Core.eval(BR, Meta.parse(replace(f, "function solve!(As" => "function solve0!(As"))); Core.eval(BR, :(const OTHER = Ref{Any}(nothing)))
    Core.eval(BR, :(function solve!(As::Vector{DenseRing}, nt); f = OTHER[]; isempty(As) && return; f === nothing && return solve0!(As, nt); run_free((i, _) -> Base.invokelatest(f, As[i]), min(nt, length(As)), length(As)); end))
end

"energies F_t of all stores' level changes, walls included, and own energies; order K.stores"
function energies_of(S, C, lp)
    K = S.P; ns, T = length(K.stores), lp.T; F = zeros(ns, ns, T); Zs = [zeros(lp.mx, ns) for _ in 1:C.ntask]
    BR.run_chunks(C.ntask, T) do t, z; local Z = BR.answers!(Zs[z], K.V[z], K, C, t); local X = isempty(K.tiny) ? nothing : K.tiny[t]; local Ft = view(F, :, :, t); mul!(Ft, Z', Z); X === nothing || (Ft .+= X.X' * X.X); isempty(S.walls) || for i in 1:ns; Ft[i, i] += S.walls[K.stores[i], t]; end; end
    return F, [(a = BR.limit_at(lp, q, t); C.r[a]^2 / C.q[a] + C.r[a+1]^2 / C.q[a+1]) for q in K.stores, t in 1:T]
end
"""
The coarse chain made anew from F and lam. kind: 's' the solver's weights; 'e' the same, but equal at both ends of every stiff step (the smallest of a run of such steps; again until no step is stiff between
unequal weights); 'k' constant over the year: 1 / (mean of the root of F_ii + Lam_i)^2, largest of a label 1; 'h' constant: mean of 1 / (F_ii(t) + F_ii(t-1) + Lam_i(t)); '1' all 1.
"""
function coarse_sums!(S, C, F, lam, kind)
    B = S.P.coarse; Z = B.Z; r = B.r; ns, T = size(Z); lab = B.zone; nx(t) = mod1(t + 1, T); pr(t) = mod1(t - 1, T); lists = [findall(==(j), lab) for j in 1:r]
    Zm(t) = (M = zeros(ns, r); for q in 1:ns; M[q, lab[q]] = Z[q, t]; end; M); en(t, u, j) = (J = lists[j]; e = 0.0; for q in J, p in J; e += Z[q, u] * F[q, p, t] * Z[p, u]; end; e)
    if kind in ('k', 'h', '1')
        for q in 1:ns; Z[q, :] .= kind == '1' ? 1.0 : kind == 'k' ? 1 / mean(sqrt(F[q, q, t] + lam[q, t]) for t in 1:T)^2 : mean(1 / (F[q, q, t] + F[q, q, pr(t)] + lam[q, t]) for t in 1:T); end; for J in lists; w = maximum(Z[J, 1]); Z[J, :] ./= w; end
    elseif kind == 'e'
        stiff = zeros(Bool, T); for pass in 1:30
            own = [sum(lam[q, t] * Z[q, t]^2 for q in lists[j], t in 1:T) / T for j in 1:r]; old = copy(stiff)
            BR.run_chunks(C.ntask, T) do t, _; stiff[t] = stiff[t] || any(j -> max(en(t, t, j), en(t, nx(t), j)) * eps() / 2 > 0.01 * own[j], 1:r); end
            pass > 1 && stiff == old && (@printf("   %d passes\n", pass); break); t = findfirst(!, stiff); t === nothing && error("all steps stiff"); done = 0; runs = 0
            while done < T; u = nx(t); if stiff[u]; I = [u]; while stiff[I[end]]; push!(I, nx(I[end])); end; runs = max(runs, length(I)); for q in 1:ns; w = minimum(@view Z[q, I]); Z[q, I] .= w; end; for J in lists; w = maximum(Z[J, I[1]]); Z[J, I] ./= w; end; done += length(I); t = I[end]; else; done += 1; t = u; end; end
            @printf("   stiff steps %d of %d, longest run of equal weights %d levels, softest label %.1e\n", count(stiff), T, runs, minimum(own)); flush(stdout)
        end
    end
    Kc = zeros(r, r, T); g = zeros(r, r, T)
    BR.run_chunks(C.ntask, T) do t, _; local A = Zm(t); local U = Zm(nx(t)); local V = Zm(pr(t)); Kc[:, :, t] .= A' * (view(F, :, :, t) * U); g[:, :, t] .= A' * (lam[:, t] .* A) .+ A' * (view(F, :, :, t) * (A .- U)) .+ A' * (view(F, :, :, pr(t)) * (A .- V)); end
    A = sumring(Kc, g); NEWR[B.ring.v] = A; return A
end
function main()
    t0 = time(); d, s = deserialize(ARGS[1]), deserialize(ARGS[2]); g = s.gauss; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); x = similar(s.x); x[lp.pl.S.perm] .= s.x
    C = BR.Chain(lp, x; k=s.k, seed=opt("seed", 424), ntask=Threads.nthreads(), shifts=BR.level_shifts(sys)); kw = (; g.cg.tol, region=g.cg.chosen.blocks, zones=opt("zones", 16), tiny=true, soft=opt("soft", 1) == 1, split=true, wide=1, anew=5)
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin=get(g, :thin, 0.0), kw=get(g, :kw, 50.0), cg=kw); ref = copy(g.cg.ref); @printf("ready %.0f s\n", time() - t0); flush(stdout)
    for f in filter(a -> endswith(a, ".jls"), ARGS[3:end]), case in split((z = filter(startswith("cases="), ARGS); isempty(z) ? "gc,ge" : z[1][7:end]), ",")
        b = deserialize(f); C.x .= b.x; C.u .= b.u; G.z .= b.z; C.round = b.round; C.r .= b.r; G.t .= b.t; G.done = 1; C.round += 1; C.pass = 1; BR.refresh!(C); foreach(i -> BR.shift!(C, i), eachindex(C.shifts)); BR.auxiliaries!(G)
        S = BR.CG(C, G.W, sys; kw..., dense=case[1] == 'r' ? 1 : 48); S.ref .= ref; S.most = opt("most", 400); G.cg = S; BR.wall_energies!(S, C, G.W, G.S.k); lost = BR.setup!(S.P, C, S.walls); empty!(NEWR); BAD[] = 0; F, lam = energies_of(S, C, lp)
        case[1] == 'r' && (RG = S.P.regions; o = sortperm([G.tree.b for G in RG]; rev=true); As = Vector{SumRing}(undef, length(o)); BR.run_free(C.ntask, length(o)) do i, _; I = RG[o[i]].o+1:RG[o[i]].o+RG[o[i]].tree.b; As[i] = sumring(F[I, I, :], lam[I, :]); end; for i in eachindex(o); NEWR[RG[o[i]].ring.v] = As[i]; end)
        case[2] == 'c' || coarse_sums!(S, C, F, lam, case[2]); BR.OTHER[] = A -> haskey(NEWR, A.v) ? solve_sum!(A.v, NEWR[A.v]) : BR.solve0!([A], 1); f0 = S.fails; t1 = time(); BR.draw_cg!(G, lost)
        @printf("%s: groups %s, coarse chain %s (%d labels; %d negative diagonals): %4d iterations, %s, log factor %.3g, accepted %s, %.0f s\n", basename(f), case[1] == 'r' ? "row sums" : "as built", (c="as built", s="row sums", e="row sums, equal weights", k="row sums, constant weights", h="row sums, constant weights (mean of the solver's)", var"1"="row sums, weights 1")[Symbol(case[2])], S.P.coarse.r, BAD[], S.its, S.fails == f0 ? "finished" : "NOT FINISHED", G.last.fix, G.last.ok, time() - t1); flush(stdout)
    end
end
main()
