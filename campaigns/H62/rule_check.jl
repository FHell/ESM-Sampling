# H62: how often would chains that do mix miss the rule (synthetic AR(1) chains of known correlation time, 219 pairs, 900 steps), and the two starts judged by batch means and in spreads. Arguments: the two records K_*.jls
using Serialization, Statistics, Random, Printf, LinearAlgebra
function tau(x); n=length(x); y=x.-mean(x); v=sum(abs2,y)/n; t=1.0; for l in 1:n-1; t+=2*sum(y[i]*y[i+l] for i in 1:n-l)/n/v; l>=5t && break; end; max(t,1.0); end
st(x)=(t=tau(x);(mean(x),std(x)*sqrt(t/length(x)),t))
# what the rule says of stationary chains with a known time: one time (AR 1), or half the variance on a time 4 times longer
rng=Xoshiro(1); ar(n,T)=(a=(T-1)/(T+1); x=randn(rng); [x=a*x+sqrt(1-a^2)*randn(rng) for _ in 1:n])
for (name,g) in (("one time 25",n->ar(n,25)),("one time 40",n->ar(n,40)),("half on 10, half on 40",n->ar(n,10).+ar(n,40)),("half on 10, half on 80",n->ar(n,10).+ar(n,80)))
 c=Int[]; big=Float64[]; gr=Float64[]; for _ in 1:30; z=Float64[]; t1=Float64[]; t2=Float64[]; for i in 1:219; x=g(900); y=g(900); a=st(x); b=st(y); push!(z,abs(a[1]-b[1])/hypot(a[2],b[2])); i<=40 && (push!(t2,a[3]); push!(t1,tau(x[1:450]))); end; push!(c,count(>(3),z)); push!(big,maximum(z)); push!(gr,median(t2)/median(t1)); end
 @printf("%-24s beyond 3: mean %.1f, 90 %% %.0f; more than 3 in %.0f %% of cases; beyond 4.5 in %.0f %%; growth of the median time (40 units) %.2f, 90 %% %.2f\n",name,mean(c),quantile(c,.9),100mean(c.>3),100mean(big.>4.5),mean(gr),quantile(gr,.9)); end
R=[deserialize(p) for p in ARGS]; car=[q.carrier for q in R[1].caps]; w=102:1001
# errors from the ends: tau by batch means over 6 blocks of 150 steps
bm(x,k)=(m=[mean(x[(j-1)*(length(x)÷k)+1:j*(length(x)÷k)]) for j in 1:k]; std(m)/sqrt(k)); 
for k in (4,6,9); e=[hypot(bm(R[1].kap[i,w],k),bm(R[2].kap[i,w],k)) for i in eachindex(car)]; z=[(mean(R[1].kap[i,w])-mean(R[2].kap[i,w])) for i in eachindex(car)]./e; nu=2k-2; println("batches $k: rms z $(round(sqrt(mean(abs2,z));digits=2)) (Student t with $nu: $(round(sqrt(nu/(nu-2));digits=2))), beyond 3: $(count(>(3),abs.(z)))"); end
sd=[(std(R[1].kap[i,w])+std(R[2].kap[i,w]))/2 for i in eachindex(car)]; d=[(mean(R[1].kap[i,w])-mean(R[2].kap[i,w])) for i in eachindex(car)]./sd; for c in unique(car); i=car.==c; @printf("%-8s difference of the means in spreads: rms %.2f, largest %.2f; from halves of one run %.2f %.2f\n",c,sqrt(mean(abs2,d[i])),maximum(abs,d[i]),(sqrt(mean(abs2,[(mean(r.kap[j,102:551])-mean(r.kap[j,552:1001]))/sd[j] for j in findall(i)])) for r in R)...); end
# half and half of one run, and the first step's distance
z0=[abs(R[1].kap[i,1]-R[2].kap[i,1])/sd[i] for i in eachindex(car)]; println("distance at step 0 in spreads: rms ",round(sqrt(mean(abs2,z0));digits=2)); Rk=[cor([R[1].kap[i,1]-R[2].kap[i,1] for i in findall(car.==c)]./sd[car.==c],d[car.==c]) for c in unique(car)]; println("correlation over the capacities of a kind, start distance with distance of means: ",collect(zip(unique(car),round.(Rk;digits=2))))
