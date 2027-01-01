# theory/43 §43.4: does the freedom of totals and places depend on how finely the map is cut? One-dimensional map, two kinds (a,b), a dear filler for what is missing.
#   julia --startup-file=no theory/scripts/check_law_of_places.jl      (half a minute)
# Cost: F(k) = sum_i K_a(x_i) k_ai + h k_ai^2/(2 dx) + G/2 max(0, D - sum y_a k_ai)^2. Cells of width dx = 1/m.
# Law 1 (today's): density exp(-bk F) on k>=0, bk = 2m/W, the same slack W at every cut. Sampled by slice steps in log k.
# Law 2 (preferences): k minimises F + sum xi_a(x_i) k_ai, xi Gaussian with size sig and correlation length len on the map, independent for a and b. Exact by one root.
using Random, Statistics, LinearAlgebra, Printf
const G=40.0; const D=1.0; const h=0.25; const y=(1.0,0.8); Ka(x)=0.50+0.10*sin(5x); Kb(x)=0.40+0.08*cos(7x)
cost(k,K,dx)=sum(K.*k)+h*sum(abs2,k)/(2dx)
function flat(m,W,n,rng)
    dx=1/m; x=((1:m).-0.5).*dx; K=hcat(Ka.(x),Kb.(x)); k=fill(dx*0.6,m,2); bk=2m/W; E=sum(y[1].*k[:,1])+sum(y[2].*k[:,2]); S=zeros(n,2); P=zeros(n,2); c=zeros(n); mid=findall(t->0.4<t<0.6,x); q=findfirst(>(0.5),x)
    for it in 1:n+n÷5
        for a in 1:2, i in 1:m
            e0=E-y[a]*k[i,a]; U(z)=(v=exp(z); z-bk*(K[i,a]*v+h*v^2/(2dx)+G/2*max(0,D-e0-y[a]*v)^2)); z=log(k[i,a]); u=U(z)+log(rand(rng)); l=z-2rand(rng); r=l+2
            while U(l)>u; l-=2; end; while U(r)>u; r+=2; end
            while true; zn=l+(r-l)*rand(rng); if U(zn)>u; k[i,a]=exp(zn); break; elseif zn<z; l=zn; else; r=zn; end; end; E=e0+y[a]*k[i,a]
        end
        it>n÷5&&(j=it-n÷5; S[j,:]=[sum(k[:,1]) sum(k[:,2])]; P[j,1]=sum(k[mid,1]); P[j,2]=k[q,1]; c[j]=cost(k,K,dx)+G/2*max(0,D-E)^2)
    end; S,P,c
end
function best(K,dx,xi)     # E solves E = sum y k(lambda), lambda=G (D-E)
    lo,hi=0.0,G*D; k(l)=max.(0,(l.*[y[1] y[2]].-K.-xi)./h).*dx
    for _ in 1:60; l=(lo+hi)/2; kk=k(l); e=y[1]*sum(kk[:,1])+y[2]*sum(kk[:,2]); G*(D-e)>l ? (lo=l) : (hi=l); end; kk=k((lo+hi)/2); kk,cost(kk,K,dx)+G/2*max(0,D-y[1]*sum(kk[:,1])-y[2]*sum(kk[:,2]))^2
end
function pref(m,sig,len,n,rng)
    dx=1/m; x=((1:m).-0.5).*dx; K=hcat(Ka.(x),Kb.(x)); f=128; xf=((1:f).-0.5)./f; L=cholesky(Symmetric([sig^2*exp(-(s-t)^2/(2len^2)) for s in xf,t in xf]+1e-9I)).L; r=f÷m
    S=zeros(n,2); P=zeros(n,2); c=zeros(n); mid=findall(t->0.4<t<0.6,x); q=findfirst(>(0.5),x); b0=best(K,dx,zeros(m,2))[2]
    for j in 1:n; z=L*randn(rng,f,2); xi=[mean(z[(i-1)*r+1:i*r,a]) for i in 1:m,a in 1:2]; k,cc=best(K,dx,xi); S[j,:]=sum(k;dims=1); P[j,1]=sum(k[mid,1]); P[j,2]=k[q,1]*m; c[j]=cc-b0; end; S,P,c,b0
end
rs(v)=100std(v)/mean(v); W=0.05
println("law 1, slack W=$W of a cost of about 0.6: relative spread of the total of a, bound 1/sqrt(m), total of b, a in the middle fifth, one cell")
for m in (8,32,128); S,P,c=flat(m,W,m==128 ? 6000 : 20000,Xoshiro(1)); @printf("  m %3d: %5.1f %% (bound %4.1f) | %5.1f %% | %5.1f %% | %5.1f %% | mean cost %.4f\n",m,rs(S[:,1]),100/sqrt(m),rs(S[:,2]),rs(P[:,1]),rs(P[:,2]),mean(c)); end
println("law 2, hidden costs of size 0.06, correlated over 0.15 of the map: the same")
for m in (8,32,128); S,P,c,b0=pref(m,0.06,0.15,4000,Xoshiro(2)); @printf("  m %3d: %5.1f %%             | %5.1f %% | %5.1f %% | %5.1f %% | cost above the optimum, mean %.4f of %.4f\n",m,rs(S[:,1]),rs(S[:,2]),rs(P[:,1]),rs(P[:,2]),mean(c),b0); end
