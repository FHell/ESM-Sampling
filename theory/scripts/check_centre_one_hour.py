# One hour alone: price of the limit x <= 1 under the density exp(-y x), exact, at the plain centre and with the leverages as weights (theory/34 §34.16, Lemma 138). python3 -I
import math
def exact(y): return 1.0 if abs(y)<1e-9 else y/(math.exp(y)-1) if y<600 else 0.0
def bis(f):
    a,b=1e-12,1-1e-12
    for _ in range(200):
        m=(a+b)/2
        if f(m)>0: a=m
        else: b=m
    return (a+b)/2
def plain(y): x=bis(lambda x:-y+1/x-1/(1-x)); return 1/(1-x)
def lev(y):
    s=lambda x:(1/(1-x)**2)/(1/x**2+1/(1-x)**2)
    x=bis(lambda x:-y+(1-s(x))/x-s(x)/(1-x)); return s(x)/(1-x)
print("     y    exact    plain  less exact    leverage  less exact")
for y in (-100,-30,-10,-5,-2,-1,0,1,2,5,10,30,100): e,p,l=exact(y),plain(y),lev(y); print("%6g %8.4f %8.4f %8.4f %11.4f %8.4f"%(y,e,p,p-e,l,l-e))
D=[(plain(y/50)-exact(y/50),y/50) for y in range(0,5001)]; print("surplus for y in 0..100: %.4f at %.2f to %.4f at %.2f"%(min(D)+max(D)))
L=[(abs(lev(y/50)-exact(y/50)),y/50) for y in range(0,5001,5)]; print("leverage weights, largest error %.4f at %.2f"%max(L))
