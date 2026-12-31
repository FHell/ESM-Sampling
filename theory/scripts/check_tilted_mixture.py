# Drawing expensive weeks directly (theory/38 §38.10, Lemma 144): a Gaussian mixture tilted by e^(lambda S), S linear, is a mixture again. Mean income of a backup that only the rare dear weeks pay, by plain draws and by draws from a tilted part, exact weights. python3 -I check_tilted_mixture.py  (seconds)
import math,random
random.seed(2)
P=[.6,.3,.1]; M=[(-1.,0.),(0.,1.),(1.5,-.5)]; V=[(1.,.5),(.7,1.),(.8,.8)]      # weights, means, standard deviations of two coordinates (independent within a part)
a=(1.,.6)                                                                    # price pattern: score S = a.z
def Lam(l): return [p*math.exp(l*(a[0]*m[0]+a[1]*m[1])+l*l/2*((a[0]*v[0])**2+(a[1]*v[1])**2)) for p,m,v in zip(P,M,V)]
def draw(w,l):
    u=random.random()*sum(w); k=0
    while u>w[k]: u-=w[k]; k+=1
    return [random.gauss(M[k][i]+l*a[i]*V[k][i]**2,V[k][i]) for i in (0,1)]
S=lambda z:a[0]*z[0]+a[1]*z[1]
rent=lambda z:max(0.,S(z)+.3*math.sin(3*z[0])-2.3)                             # the true income: not the score, only near it
N=2000000; big=sum(rent(draw(P,0)) for _ in range(N))/N; share=sum(rent(draw(P,0))>0 for _ in range(200000))/2e5
print("weeks with income: %.2f %%; mean income %.5f"%(100*share,big))
def run(n,l,al):
    L=sum(Lam(l)); w=Lam(l); t=0.
    for i in range(n):
        z=draw(w,l) if random.random()<al else draw(P,0); t+=rent(z)/((1-al)+al*math.exp(l*S(z))/L)
    return t/n
for n in (30,100,300):
    r=[]
    for l,al in ((0,0),(1.,.5),(2.,.5)):
        x=[run(n,l,al) for _ in range(1500)]; m=sum(x)/1500; r.append((100*math.sqrt(sum((y-big)**2 for y in x)/1500)/big,100*(m/big-1)))
    print("%3d weeks: error %.0f %% by plain draws; %.0f %% with half of them tilted by 1; %.0f %% by 2   (bias %.0f %.0f %.0f %%)"%(n,r[0][0],r[1][0],r[2][0],r[0][1],r[1][1],r[2][1]))
