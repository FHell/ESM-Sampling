# Few years kept out of many synthetic ones (theory/38 §38.8): error of the mean income of a backup capacity when Y of N years are kept, with weights one over the chance of being kept. python3 -I check_kept_years.py   (15 s)
# score = income times exp(q normal); chances half equal, half by the score (step 3 of §38.8). coins: every year decides for itself; comb: years laid end to end, lengths = chances, one tooth per unit length; the order is random or by the score.
import random, math
random.seed(1); N=500; REP=300
def incomes(kind):
    if kind=="event": return [(math.exp(random.gauss(0,0.5)) if random.random()<1/16. else 0.01) for _ in range(N)]
    return [math.exp(random.gauss(0,kind)) for _ in range(N)]
def chances(S,Y):
    m=sum(S)/N; S=[0.5*s+0.5*m for s in S]; c=Y/sum(S)
    for _ in range(50):
        p=[min(1.,c*s) for s in S]; t=sum(p)
        if abs(t-Y)<1e-6*Y: break
        c*=Y/t
    return p
def comb(p,o):
    u=random.random(); a=0.; keep=[]
    for i in o:
        b=a+p[i]
        if math.floor(b-u)>math.floor(a-u): keep.append(i)
        a=b
    return keep
def est(R,p,keep): return sum(R[i]/p[i] for i in keep)/N/(sum(R)/N)-1
print("error of the mean, %%%s| by chance | score exact: coins, comb random, comb by score | wrong by 1.6: the same three | wrong by 2.7"%(" "*12))
for kind in (0.5,1.0,1.5,"event"):
    for Y in (10,30):
        E=[0.]*10
        for _ in range(REP):
            R=incomes(kind); r=list(range(N)); random.shuffle(r); E[0]+=est(R,[Y/float(N)]*N,comb([Y/float(N)]*N,r))**2
            for j,q in enumerate((0,0.47,1.0)):
                s=[x*math.exp(random.gauss(0,q)) for x in R]; p=chances(s,Y)
                E[3*j+1]+=est(R,p,[i for i in range(N) if random.random()<p[i]])**2; E[3*j+2]+=est(R,p,comb(p,r))**2; E[3*j+3]+=est(R,p,comb(p,sorted(r,key=lambda i:s[i])))**2
        print("%-16s Y=%2d | %s"%("log-spread %s"%kind if kind!="event" else "one in 16 earns",Y," | ".join("%3.0f"%(100*math.sqrt(e/REP)) for e in E)))
