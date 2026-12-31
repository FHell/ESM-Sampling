# How much does each weather year matter? (theory/38 §38.9, NEXT_EXPERIMENTS X82) From the centres of all years at a few states of the 40-node runs (H119, H120): incomes, S_y, J_y, driving weeks.
#   julia --project=. -t 1 theory/scripts/check_year_influence.jl STATES.jls [weeks]        (seconds; states without all years are left out)
# phi_y = -r (value_y - mean over the years) less its mean over the states; S_y its standard deviation; J_y(f) = Cov(f, phi_y): the shift of f per unit of weight moved to year y, to first order.
# RECORDS=a.jls,b.jls (records of runs, steps after FROM=480): phi_y also as mean price difference times the recorded capacities, over all their states.
using Serialization, Statistics, Printf
q=deserialize(ARGS[1]); r=1.0353e-5; beta=0.0038112; V=1.01; P=q.passes[1].cells; Y=String.(q.names); ref=String(q.against); kinds=String.(q.kinds)
full=[s for s in eachindex(q.states) if all(haskey(P,(y,s)) for y in Y)]; hasref=[s for s in full if haskey(P,(ref,s))]; println(length(full)," states with all ",length(Y)," years, ",length(hasref)," with ",ref)
caps=q.caps; I=[findall(c->String(c.carrier)==k,caps) for k in kinds]; K=[c.cost for c in caps]; X=reduce(hcat,[q.states[s].c for s in full]); tot=reduce(hcat,[[sum(X[i,j] for i in I[a]) for a in eachindex(kinds)] for j in axes(X,2)])
rk(v)=(o=sortperm(v); z=zeros(length(v)); z[o]=1:length(v); [mean(z[v.==x]) for x in v]); rho(a,b)=cor(rk(a),rk(b)); hours=[fill(168.0,52);24.0]
inc(y,s)=P[(y,s)].income; A=[inc(y,s) for y in Y, s in full]; Kk=[mean(sum(K[i]*X[i,j] for i in I[a]) for j in axes(X,2)) for a in eachindex(kinds)]
g=findfirst(==("gas"),kinds); fl=V*length(I[g])/beta*8760
m(y,a)=mean(sum(A[y,s][a,:]) for s in axes(A,2)); T=[m(y,a)-(a==g ? fl : 0) for y in eachindex(Y), a in eachindex(kinds)]
println("income over capital cost, mean over states and years (gas less the surplus): ",join([@sprintf("%s %.2f",kinds[a],mean(T[:,a])/Kk[a]) for a in eachindex(kinds)],"  "))
R=[mean(P[(y,s)].earn[a] for y in Y, s in hasref)/mean(P[(ref,s)].earn[a] for s in hasref) for a in eachindex(kinds)]; println("R, mean year over ",ref,": ",join([@sprintf("%s %.2f",kinds[a],R[a]) for a in eachindex(kinds)],"  "))
half(js)=[mean(sum(A[y,s][g,:]) for s in js)-fl for y in eachindex(Y)]; h1=half(1:size(A,2)÷2); h2=half(size(A,2)÷2+1:size(A,2)); t=T[:,g]; o=sortperm(t;rev=true)
wk=reduce(hcat,[mean(A[y,s][g,:] for s in axes(A,2)).-fl/8760 .*hours for y in eachindex(Y)]); sw=sort(vec(wk);rev=true)
@printf("gas: five highest years %.2f (halves %.2f %.2f), rank correlation of the halves %.2f; ten dearest weeks %.2f, twenty %.2f of the income\n",sum(t[o[1:5]])/sum(t),sum(sort(h1;rev=true)[1:5])/sum(h1),sum(sort(h2;rev=true)[1:5])/sum(h2),rho(h1,h2),sum(sw[1:10])/sum(sw),sum(sw[1:20])/sum(sw))
# influence
val=[P[(y,s)].value for y in Y, s in full]; phi=-r.*(val.-mean(val;dims=1)); phi=phi.-mean(phi;dims=2); S=vec(std(phi;dims=2)); n=size(phi,2)
lk=log.(X); dl=lk.-mean(lk;dims=2); D=reduce(hcat,[mean(r.*X[:,j].*P[(y,s)].s for (j,s) in enumerate(full)) for y in Y]); D=D.-mean(D;dims=2); lin=D'*dl; SL=vec(std(lin;dims=2))
Dk=reduce(hcat,[mean(r*beta.*vec(sum(A[y,s];dims=2)) for s in axes(A,2)) for y in eachindex(Y)]); Dk=Dk.-mean(Dk;dims=2); ltot=log.(tot); dt=ltot.-mean(ltot;dims=2); SK=vec(std(Dk'*dt;dims=2))
@printf("S: linear from single capacities against values: rank correlation %.2f, size %.2f; from sums of the kinds: %.2f, %.2f; halves of the states: %.2f\n",rho(S,SL),mean(SL./S),rho(S,SK),mean(SK./S),rho(vec(std(phi[:,1:n÷2];dims=2)),vec(std(phi[:,n÷2+1:end];dims=2))))
J(f)=[sum((f.-mean(f)).*phi[y,:])/(n-1) for y in eachindex(Y)]; cap=vec(sum(K.*X;dims=1)); Jg=J(tot[g,:]); Jc=J(cap); sdJ(f,y)=std((f.-mean(f)).*phi[y,:])/sqrt(n)
println("year | gas income, share | S | shift if the year got all the weight, in GW: ",join(kinds," "),", capital cost bn | error of gas"); oS=sortperm(S;rev=true)
for y in oS; @printf("%s | %.3f | %5.1f | %s | %6.1f | %.0f\n",Y[y],t[y]/sum(t),S[y],join([@sprintf("%6.1f",J(tot[a,:])[y]/1e3) for a in eachindex(kinds)]," "),Jc[y]/1e9,sdJ(tot[g,:],y)/1e3); end
low=sortperm(t)[1:10]; println("prediction 8: of the five largest S among the ten lowest gas incomes: ",count(in(low),oS[1:5]),"   ",join(Y[oS[1:5]]," "))
@printf("error bar for the choice of years, sqrt(sum J^2)/Y, against the spread in the law: %s; capital cost %.2f of %.2f bn\n",join([@sprintf("%s %.1f of %.1f GW",kinds[a],sqrt(sum(abs2,J(tot[a,:])))/length(Y)/1e3,std(tot[a,:])/1e3) for a in eachindex(kinds)],", "),sqrt(sum(abs2,Jc))/length(Y)/1e9,std(cap)/1e9)
if "weeks" in ARGS; E=[(sqrt(var(vec((r*beta.*mean(A[y,s][:,w] for s in axes(A,2)).-(a->a==g ? r*V*length(I[g])*hours[w] : 0.0).(eachindex(kinds)))'*dt))),y,w) for y in eachindex(Y), w in 1:52]; e=sort(vec(E);rev=true)
  println("weeks whose loss would change the law most (S of the week, from sums of the kinds): ",join([@sprintf("%s week %d %.2f",Y[y],w,x) for (x,y,w) in e[1:15]],", ")); end
if haskey(ENV,"RECORDS"); G=reduce(hcat,[mean(r.*P[(y,s)].s for s in full) for y in Y]); G=G.-mean(G;dims=2); fr=parse(Int,get(ENV,"FROM","480")); Q=[Float64.(deserialize(f).kap[:,fr+1:end]) for f in split(ENV["RECORDS"],",")]
  F=[G'*k for k in Q]; ctr=mean(reduce(hcat,F);dims=2); Sr=[std(f[y,:]) for y in eachindex(Y), f in F]; Z=reduce(hcat,F).-ctr; SR=vec(std(Z;dims=2)); kk=reduce(hcat,Q); w1=[cor(reduce(hcat,F[[1,3]])[y,:].*0 .+1,1:size(reduce(hcat,F[[1,3]]),2)) for y in 1:0]
  sa=vec(std(reduce(hcat,F[1:2:end]);dims=2)); sb=vec(std(reduce(hcat,F[2:2:end]);dims=2)); @printf("S from the records (%d states of %d runs): rank correlation with S from values %.2f, size %.2f; odd against even runs %.2f\n",size(Z,2),length(Q),rho(S,SR),mean(SR./S),rho(sa,sb))
  Tt=reduce(hcat,[vec(sum(kk[I[a],:];dims=1)) for a in eachindex(kinds)])'; C=vec(sum(K.*kk;dims=1)); jf(f,y)=mean((f.-mean(f)).*Z[y,:]); e=[jf((k=Q[j]; vec(sum(k[I[g],:];dims=1))),1)*0 for j in 1:0]
  println("year | S | shift per unit weight, in spreads of the sum: ",join(kinds," "),", capital cost"); for y in sortperm(SR;rev=true); println(Y[y]," | ",@sprintf("%.2f",SR[y])," | ",join([@sprintf("%5.2f",jf(Tt[a,:],y)/std(Tt[a,:])) for a in eachindex(kinds)]," "),@sprintf(" | %5.2f",jf(C,y)/std(C))); end
  o5=sortperm(SR;rev=true)[1:5]; println("prediction 8 with these S: ",count(in(low),o5),"  ",join(Y[o5]," ")); @printf("error bar for the choice of years in spreads of the law: %s, capital cost %.2f\n",join([@sprintf("%s %.2f",kinds[a],sqrt(sum(abs2,[jf(Tt[a,:],y)/std(Tt[a,:]) for y in eachindex(Y)]))/length(Y)) for a in eachindex(kinds)],", "),sqrt(sum(abs2,[jf(C,y)/std(C) for y in eachindex(Y)]))/length(Y)); end
