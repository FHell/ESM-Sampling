# theory/44 §44.6, Corollary 174: voltage law at a price q (beta * price * limit) for the sum of the flows around every mesh; q = Inf: kept exactly (flows from angles). Does crowding grow?
#   julia --startup-file=no theory/scripts/check_voltage_price.jl L Q SWEEPS N [N ...]      (one line; 100000 sweeps at N = 32 take half a minute; several side by side)
# n x n torus, flows f in [-1,1], equal lines; a node: demand d, unit in [0,g], shedding at price L, dump. Largest mean square of the slowest waves of the flows, per flow (two halves of the run).
using Random, Printf
V(r,L,g)=(z=range(0,g;length=41); -log(sum(exp(-L*max(0.0,r-x)) for x in z)/41)); const TAB=range(-5,6;length=2201)
function run(n,L,q;g=0.5,d=0.2,sweeps=8000,rng=Xoshiro(3))
    vt=[V(r,L,g) for r in TAB]; v(r)=(s=(r+5)*200; i=clamp(floor(Int,s),0,2199); vt[i+1]+(s-i)*(vt[i+2]-vt[i+1])); md(i)=mod1(i,n); h=zeros(n,n); w=zeros(n,n); r=fill(d,n,n); c=zeros(n,n); hard=isinf(q); pen(a)=hard ? 0.0 : q*abs(a)   # h[i,j]: (i,j)->(i+1,j); w: ->(i,j+1); c: around the mesh with corner (i,j)
    e=[cis(2pi*i/n) for i in 1:n]; half=zeros(2); S=zeros(5,2); K=zeros(Int,2); st=[0.6,0.5,0.5]; A=zeros(3); B=zeros(3); loc=zeros(Int,0)
    for s in 1:sweeps
        for _ in 1:n*n, kind in (hard ? (2,) : (1,1,2,3))
            i=rand(rng,1:n); j=rand(rng,1:n); t=st[kind]*(2rand(rng)-1); B[kind]+=1; im=md(i-1); jm=md(j-1); ip=md(i+1); jp=md(j+1)
            if kind==1           # one flow
                if rand(rng,Bool); abs(h[i,j]+t)>1 && continue; D=v(r[i,j]+t)-v(r[i,j])+v(r[ip,j]-t)-v(r[ip,j])+pen(c[i,j]+t)-pen(c[i,j])+pen(c[i,jm]-t)-pen(c[i,jm]); rand(rng)<exp(-D)||continue; h[i,j]+=t; r[i,j]+=t; r[ip,j]-=t; c[i,j]+=t; c[i,jm]-=t
                else abs(w[i,j]+t)>1 && continue; D=v(r[i,j]+t)-v(r[i,j])+v(r[i,jp]-t)-v(r[i,jp])+pen(c[i,j]-t)-pen(c[i,j])+pen(c[im,j]+t)-pen(c[im,j]); rand(rng)<exp(-D)||continue; w[i,j]+=t; r[i,j]+=t; r[i,jp]-=t; c[i,j]-=t; c[im,j]+=t; end
            elseif kind==2       # the angle of one node: its four flows; no mesh changes
                (abs(h[i,j]+t)>1||abs(w[i,j]+t)>1||abs(h[im,j]-t)>1||abs(w[i,jm]-t)>1) && continue
                D=v(r[i,j]+4t)-v(r[i,j])+v(r[ip,j]-t)-v(r[ip,j])+v(r[im,j]-t)-v(r[im,j])+v(r[i,jp]-t)-v(r[i,jp])+v(r[i,jm]-t)-v(r[i,jm]); rand(rng)<exp(-D)||continue
                h[i,j]+=t; w[i,j]+=t; h[im,j]-=t; w[i,jm]-=t; r[i,j]+=4t; r[ip,j]-=t; r[im,j]-=t; r[i,jp]-=t; r[i,jm]-=t
            else                 # a mesh current: four flows, no node changes
                (abs(h[i,j]+t)>1||abs(w[ip,j]+t)>1||abs(h[i,jp]-t)>1||abs(w[i,j]-t)>1) && continue
                D=pen(c[i,j]+4t)-pen(c[i,j])+pen(c[ip,j]-t)-pen(c[ip,j])+pen(c[im,j]-t)-pen(c[im,j])+pen(c[i,jp]-t)-pen(c[i,jp])+pen(c[i,jm]-t)-pen(c[i,jm]); rand(rng)<exp(-D)||continue
                h[i,j]+=t; w[ip,j]+=t; h[i,jp]-=t; w[i,j]-=t; c[i,j]+=4t; c[ip,j]-=t; c[im,j]-=t; c[i,jp]-=t; c[i,jm]-=t
            end; A[kind]+=1
        end
        if !hard; for M in (h,w); lo,hi=extrema(M); M.+=-1-lo+rand(rng)*(2-(hi-lo)); end; end      # a flow around the whole torus: changes no node and no mesh
        s<=sweeps÷6 && (s%50==0 && for k in 1:3; B[k]>0 && (st[k]*=clamp(A[k]/B[k]/0.4,0.7,1.4); st[k]=min(st[k],2.0)); A[k]=B[k]=0; end; continue); p=s<=sweeps*7÷12 ? 1 : 2; K[p]+=1
        a1=0im; a2=0im; b1=0im; b2=0im; for j in 1:n,i in 1:n; a1+=h[i,j]*e[i]; a2+=h[i,j]*e[j]; b1+=w[i,j]*e[j]; b2+=w[i,j]*e[i]; end
        S[1,p]+=(abs2(a1)+abs2(b1))/2n^2; S[2,p]+=(abs2(a2)+abs2(b2))/2n^2; S[3,p]+=(sum(h)^2+sum(w)^2)/2n^2; S[4,p]+=(sum(abs2,h)+sum(abs2,w))/2n^2; S[5,p]+=sum(abs,c)/n^2
    end; S./K'
end
L,q,sw=parse.(Float64,ARGS[1:3]); run(4,1.0,1.0;sweeps=60)      # printed: waves, per flow, two halves | mean square of a flow | mean lack of a mesh
@printf("L %3.0f q %4.0f: %s\n",L,q,join([(x=run(n,L,q;sweeps=round(Int,sw)); m=max.(x[1,:],x[2,:],x[3,:]); @sprintf("n %2d  %.2f %.2f | %.2f | %.2f",n,m...,sum(x[4,:])/2,sum(x[5,:])/2)) for n in parse.(Int,ARGS[4:end])],"    "))
