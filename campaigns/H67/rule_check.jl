# H67, before the run: how often faultless pairs of chains (stationary, 219 independent capacities, of these 40 gas units, 3000 steps) pass points 2 to 4 of the rule.   julia -t 4 rule_check.jl
using Statistics, Random, Printf
function tau(x); n=length(x); y=x.-mean(x); v=sum(abs2,y)/n; t=1.0; for l in 1:n-1; t+=2*sum(y[i]*y[i+l] for i in 1:n-l)/n/v; l>=5t && break; end; max(t,1.0); end
ar(r,n,T)=(a=(T-1)/(T+1); s=sqrt(1-a^2); x=randn(r); [x=a*x+s*randn(r) for _ in 1:n])
bm(x,k)=(l=length(x)÷k; m=[mean(@view x[(j-1)*l+1:j*l]) for j in 1:k]; std(m)/sqrt(k))
kinds=(("time 25",(r,n)->ar(r,n,25)),("time 40",(r,n)->ar(r,n,40)),("time 60",(r,n)->ar(r,n,60)),("times 10 to 60, spread evenly",(r,n)->ar(r,n,exp(log(10)+rand(r)*log(6)))),("half on 10, half on 80",(r,n)->ar(r,n,10).+ar(r,n,80)))
for (name,g) in kinds
    m=400; rms,big,q90,grow,win,sm=(zeros(m) for _ in 1:6)
    Threads.@threads for i in 1:m; r=Xoshiro(i); X=[g(r,3000) for _ in 1:219]; Y=[g(r,3000) for _ in 1:219]; z=[(mean(x)-mean(y))/hypot(bm(x,10),bm(y,10)) for (x,y) in zip(X,Y)]; t=tau.(X); u=t; h=[tau(x[1:1500]) for x in X]
        rms[i]=sqrt(mean(abs2,z)); big[i]=maximum(abs,z); q90[i]=quantile(t[1:40],0.9); grow[i]=median(t)/median(h); win[i]=mean(median(tau(x[901+900(j-1):900+900j]) for x in X[1:40]) for j in 1:2)/median(tau(x[1:900]) for x in X[1:40])
        s=[sum(X[k:6:end]) for k in 1:6]; old=[sum(g(r,900) for _ in k:6:219) for k in 1:6]; sm[i]=maximum(abs(mean(a)-mean(b))/hypot(bm(a,10),std(b)*sqrt(tau(b)/900)) for (a,b) in zip(s,old)); end
    p(x,l)=100mean(x.<=l); @printf("%-30s rms: 95 %% %.2f, passes %.0f %% | largest: 95 %% %.1f, passes 5: %.0f %% | gas 90 %% quantile: 95 %% %.0f, passes %.0f %% | growth: 95 %% %.2f, passes %.0f %% | sums, largest of six: 95 %% %.1f, passes 3: %.0f %% | windows of 900, one run on another: 95 %% %.2f, passes %.0f %% | 2 to 4 together %.0f %%\n",name,quantile(rms,.95),p(rms,1.25),quantile(big,.95),p(big,5),quantile(q90,.95),p(q90,100),quantile(grow,.95),p(grow,1.25),quantile(sm,.95),p(sm,3),quantile(win,.95),p(win,1.3),100mean((rms.<=1.25).&(big.<=5).&(q90.<=100).&(grow.<=1.25).&(sm.<=3).&(win.<=1.3)))
    @printf("%-30s loosened (1.3, 6, 120, 1.35, 5, 1.35): %.0f %% %.0f %% %.0f %% %.0f %% %.0f %% %.0f %%, together %.0f %%\n","",p(rms,1.3),p(big,6),p(q90,120),p(grow,1.35),p(sm,5),p(win,1.35),100mean((rms.<=1.3).&(big.<=6).&(q90.<=120).&(grow.<=1.35).&(sm.<=5).&(win.<=1.35)))
end
