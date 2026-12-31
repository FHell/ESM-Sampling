# Few years kept out of many synthetic ones (theory/38 §38.8): error of the mean income of a backup capacity when Y of N years are kept by chance, or by a score, with weights one over the chance of being kept. python3 -I check_kept_years.py   (about half a minute)
# "one draw per year": every year decides for itself (number kept varies); "comb": years laid end to end in random order, lengths = chances, one tooth per unit length (number kept is Y).
# score = income times exp(q normal), and a floor of 5 % of the mean score.
import random, math
random.seed(1); N=500; REP=400
def incomes(kind):
    if kind=="event": return [(math.exp(random.gauss(0,0.5)) if random.random()<1/16. else 0.01) for _ in range(N)]
    return [math.exp(random.gauss(0,kind)) for _ in range(N)]
def chances(S,Y):
    m=sum(S)/N; S=[s+0.05*m for s in S]; c=Y/sum(S)
    for _ in range(50):
        p=[min(1.,c*s) for s in S]; t=sum(p)
        if abs(t-Y)<1e-6*Y: break
        c*=Y/t
    return p
def comb(p):
    o=list(range(N)); random.shuffle(o); u=random.random(); a=0.; keep=[]
    for i in o:
        b=a+p[i]
        if math.floor(b-u)>math.floor(a-u): keep.append(i)
        a=b
    return keep
def est(R,p,keep): return sum(R[i]/p[i] for i in keep)/N/(sum(R)/N)-1
print("income of the years    Y | error of the mean, %, comb: by chance | score exact | wrong by 1.6 | by 2.7 || one draw per year, score exact")
for kind in (0.5,1.0,1.5,"event"):
    for Y in (10,30):
        E=[0.]*5
        for _ in range(REP):
            R=incomes(kind)
            for j,q in enumerate((None,0,0.47,1.0)):
                p=[Y/float(N)]*N if q is None else chances([r*math.exp(random.gauss(0,q)) for r in R],Y)
                E[j]+=est(R,p,comb(p))**2
                if q==0: E[4]+=est(R,p,[i for i in range(N) if random.random()<p[i]])**2
        print("%-20s %3d | %s"%("log-spread %s"%kind if kind!="event" else "one in 16 earns",Y," | ".join("%5.0f"%(100*math.sqrt(e/REP)) for e in E)))
