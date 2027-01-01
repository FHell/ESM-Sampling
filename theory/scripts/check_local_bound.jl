# theory/44 §44.5, Theorem 170: the largest eigenvalue of the covariance of the flows (or levels) does not grow with the size, and stays below the bound from local data.
#   julia --startup-file=no theory/scripts/check_local_bound.jl      (under a minute)
# Flows f_e in [-1,1] on a ring or a torus, density exp(-sum_i V(div f at i)), V(r)=-log of (unit in [0,g] + shedding at price L - dump, flat): convex, slope in [0,L] (L = beta * price * F).
# Ring: exact by transfer matrices. Torus and stores: Gibbs on a grid of values, covariance from a long run.
using LinearAlgebra, Random, Printf, Statistics
V(r,L,g)=(z=range(0,g;length=41); -log(sum(exp(-L*max(0.0,r-x)) for x in z)/41))          # r = what the node has to deliver, from unit x, shedding, or too much: dump
function ring(N,L,g;M=81,d=0.4g)            # flows around a ring of N nodes: node i delivers f_i - f_{i-1} + d
    x=range(-1,1;length=M); K=[exp(-V(b-a+d,L,g)) for a in x,b in x]; K./=opnorm(K); P=[Matrix(1.0I,M,M)]; for _ in 1:N; push!(P,P[end]*K); end; Z=tr(P[N+1]); X=Diagonal(x)
    m=tr(X*P[N+1])/Z; c=[tr(X*P[s+1]*X*P[N-s+1])/Z-m^2 for s in 0:N-1]; maximum(real(sum(c[s+1]*cis(2pi*q*s/N) for s in 0:N-1)) for q in 0:N÷2),c[1]
end
function torus(n,L,g;sweeps=6000,M=41,d=0.4g,rng=Xoshiro(1))     # n x n, two flows per node
    x=collect(range(-1,1;length=M)); tab=range(-5,6;length=2201); Vt=[V(r,L,g) for r in tab]; v(r)=Vt[clamp(round(Int,(r+5)*200)+1,1,2201)]; h=zeros(n,n); w=zeros(n,n); r=fill(d,n,n); p=zeros(M); md(i)=mod1(i,n); acc=zeros(4n); k=0; S=0.0im; best=zeros(3); sm=zeros(3); va=0.0
    for s in 1:sweeps
        for i in 1:n,j in 1:n,o in 1:2
            A=o==1 ? h : w; i2,j2=o==1 ? (md(i+1),j) : (i,md(j+1)); f=A[i,j]; a=r[i,j]-f; b=r[i2,j2]+f; t=0.0
            for m in 1:M; t+=exp(-v(a+x[m])-v(b-x[m])); p[m]=t; end; u=rand(rng)*t; f=x[searchsortedfirst(p,u)]; A[i,j]=f; r[i,j]=a+f; r[i2,j2]=b-f
        end
        s>sweeps÷6||continue; k+=1; va+=mean(abs2,h)
        sm[1]+=sum(h)^2/n^2; e=[cis(2pi*i/n) for i in 1:n]; sm[2]+=abs2(sum(h.*e))/n^2; sm[3]+=abs2(sum(h.*transpose(e)))/n^2     # mean flow around, along and across waves
    end; maximum(sm)/k,va/k
end
function store(T,E,L;sweeps=20000,M=41,rng=Xoshiro(2))      # levels in [0,E], change at most 1 a step, price L outside, random demand; cyclic
    d=0.5 .+0.5 .*sin.(2pi.*(1:T)./24); x=fill(E/2,T); dx=E/(M-1)/4; S=zeros(T÷2+1); k=0; sm=zeros(T)
    for s in 1:sweeps
        for t in 1:T; a=x[mod1(t-1,T)]; b=x[mod1(t+1,T)]; lo=max(0,a-1,b-1); hi=min(E,a+1,b+1); z=range(lo,hi;length=M); q=cumsum([exp(-L*max(0,c-a+d[t]-0.6)-L*max(0,b-c+d[mod1(t+1,T)]-0.6)) for c in z]); x[t]=z[searchsortedfirst(q,rand(rng)*q[end])]; end
        s>sweeps÷5||continue; k+=1; sm.+=x; for q in 0:min(4,T÷2); S[q+1]+=abs2(sum(x[t]*cis(2pi*q*t/T) for t in 1:T))/T; end
    end; m=sm./k; maximum(S[q+1]/k-abs2(sum(m[t]*cis(2pi*q*t/T) for t in 1:T))/T for q in 0:min(4,T÷2))
end
bound(L)=(2/pi)^2*exp(2L)
println("ring, largest eigenvalue of Cov(f) (F=1) at N = 8, 32, 128, 512 | bound (2F/pi)^2 exp(2L)"); for L in (1.0,3.0,10.0,30.0),g in (0.5,); @printf("  L %4.0f: %s | %.1e\n",L,join([@sprintf("%7.2f",ring(N,L,g)[1]) for N in (8,32,128,512)]),bound(L)); end
println("torus n x n, waves of the lowest frequencies, n = 4, 8, 16"); for L in (1.0,3.0,10.0); @printf("  L %4.0f: %s | %.1e\n",L,join([@sprintf("%7.2f",torus(n,L,0.5;sweeps=n==16 ? 3000 : 8000)[1]) for n in (4,8,16)]),bound(L)); end
println("one store, E = 4 steps of full power, cyclic, T = 24, 96, 384: largest of the five slowest waves"); for L in (1.0,3.0); @printf("  L %4.0f: %s\n",L,join([@sprintf("%7.1f",store(T,4.0,L;sweeps=T==384 ? 8000 : 20000)) for T in (24,96,384)])); end
