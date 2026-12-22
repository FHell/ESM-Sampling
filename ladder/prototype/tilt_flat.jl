# Slots p_j in [0,1], sum fixed, density exp(-beta c.p). Dyadic windows: half 1 +E, half 2 -E. Charts: additive, slack (E36 :X), tilt (common logit shift).
using Random, Statistics, Printf
sg(z)=1/(1+exp(-z)); lgt(p)=log(p)-log1p(-p)
function shift(z,E,S)            # a with sum sg(z+a) = S+E
    lo,hi=-60.0,60.0; a=0.0; t=S+E
    for _ in 1:80
        s=0.0;w=0.0; @inbounds @simd for i in eachindex(z); u=sg(z[i]+a); s+=u; w+=u*(1-u); end
        d=s-t; abs(d)<1e-11*length(z) && break
        d>0 ? (hi=a) : (lo=a); an=a-d/w; a = lo<an<hi ? an : (lo+hi)/2
    end; a
end
lw(z,a)=(s=0.0;w=0.0; for x in z; u=sg(x+a); v=u*(1-u); s+=log(v); w+=v; end; s-log(w))
function draw(rng,g,lo,hi)       # shrinkage slice on a bounded interval, from 0
    y=g(0.0)-randexp(rng); for _ in 1:200; E=lo+(hi-lo)*rand(rng); g(E)>=y && return E; E<0 ? (lo=E) : (hi=E); end; 0.0
end
function window!(rng,p,I1,I2,c,b,kind)
    p1=p[I1];p2=p[I2];m=length(p1); S1=sum(p1);S2=sum(p2)
    if kind==:add
        lo=-m*min(minimum(p1),1-maximum(p2)); hi=m*min(minimum(p2),1-maximum(p1)); k=b*(sum(c[I1])-sum(c[I2]))/m
        E=draw(rng,E->-k*E,lo,hi); p[I1].=p1.+E/m; p[I2].=p2.-E/m
    elseif kind==:slack          # both halves use up slack in proportion; orientation E>0 or E<0 have different charts: pick one, region E> -(room back)
        up=rand(rng,Bool); (q,r,I,J)= up ? (p1,p2,I1,I2) : (p2,p1,I2,I1)
        F=1 .-q; M1=sum(F); M2=sum(r); hi=min(M1,M2); lo=-min(minimum(q./F)*M1, minimum((1 .-r)./r)*M2)
        k1=sum(c[I].*F)/M1; k2=sum(c[J].*r)/M2
        E=draw(rng,E->(m-1)*(log1p(-E/M1)+log1p(-E/M2))-b*E*(k1-k2),lo,hi); p[I].=q.+F.*E/M1; p[J].=r.-r.*E/M2
    else
        z1=lgt.(p1);z2=lgt.(p2);c1=c[I1];c2=c[I2]
        f(E)=(a=shift(z1,E,S1);d=shift(z2,-E,S2); lw(z1,a)+lw(z2,d)-b*(sum(c1.*sg.(z1.+a))+sum(c2.*sg.(z2.+d))))
        lo=-min(S1,m-S2); hi=min(m-S1,S2); e=1e-9*(hi-lo)
        E=draw(rng,f,lo+e,hi-e); a=shift(z1,E,S1);d=shift(z2,-E,S2); p[I1].=sg.(z1.+a);p[I2].=sg.(z2.+d)
    end; abs(E)
end
function sweep!(rng,p,c,b,kinds)
    T=length(p); L=Int(log2(T)); dE=0.0
    for l in 1:L; o=rand(rng,0:T-1); w=2^l
        for s in 0:w:T-1; ix=[mod1(o+s+i,T) for i in 1:w]
            kind = l==1 ? :add : kinds; kind===:none && continue
            e=window!(rng,p,ix[1:w÷2],ix[w÷2+1:w],c,b,kind); l==L && (dE=e)
        end; end; dE
end
function iat(x;c=5); n=length(x);x=x.-mean(x);v=sum(abs2,x)/n;t=1.0; for M in 1:n÷3; t+=2*sum(@view(x[1:n-M]).*@view(x[1+M:n]))/n/v; M>=c*t && return t; end; Inf; end
for (nm,b) in (("flat",0.0),("seasonal cost beta=3",3.0),("beta=30",30.0)), T in (16,64,256,1024), k in (:none,:add,:slack,:tilt)
    T==1024 && k==:tilt && b>3 && continue
    rng=Xoshiro(1); n= T>=1024 ? 1500 : 4000; c=[cos(2pi*j/T)+0.3*randn(rng) for j in 1:T]
    p=fill(0.3,T).+0.1.*(rand(rng,T).-0.5); p.+=0.3-mean(p); X=Float64[];D=Float64[]
    q=[j<=T÷2 for j in 1:T]
    t=@elapsed for i in 1:n; d=sweep!(rng,p,c,b,k); i>n÷10 && (push!(X,sum(p[q]));push!(D,d)); end
    @printf("%-21s T=%4d %-6s mean %8.3f sd %6.3f  iat %8.1f sweeps  top-level |E|/sqrt(T) %.3f  %.2e s/sweep\n",nm,T,k,mean(X),std(X),iat(X),mean(D)/sqrt(T),t/n)
end
