# Two periods, n sites of one technology, siting free: what the condition "additions >= 0" does to the totals (theory/39, section 2.1a). python3 -I check_path_slack.py   (seconds)
# Site capacities given the totals are uniform on their simplex. Without the walls the totals have the entropy (n-1)(log D1 + log D2), with them (n-1)(log D1 + log(D2-D1)).
# Rent: v per GW up to the need N_p, falling linearly to 0 over a width h around it. Units: GW, nats.
import math
n=40; c=4.7                       # onshore wind at 40 nodes: beta_k * 119 000 EUR/MW/a * 1 GW
def F(D,N,h=30.,v=2*c):           # convex: minus the rent collected; slope -v below N-h/2, 0 above N+h/2, so -c at N
    x=min(max(D,N-h/2),N+h/2); a=N-h/2
    return -v*min(D,a)-v*(x-a)+v*(x-a)**2/(2*h)
def means(N1,N2,walls,m=600,top=400.):
    g=[(i+.5)*top/m for i in range(m)]; f1=[c*x+F(x,N1)-(n-1)*math.log(x) for x in g]; f2=[c*x+F(x,N2)-(0 if walls else (n-1)*math.log(x)) for x in g]
    b1=min(f1); b2=min(f2); z=s1=s2=0.; L=[(n-1)*math.log((k+1e-9)*top/m) for k in range(m)] if walls else None; base=max(L) if walls else 0
    e1=[math.exp(-(a-b1)) for a in f1]
    for i in range(m):
        if e1[i]<1e-14: continue
        for j in range(i+1 if walls else 0,m):
            w=e1[i]*math.exp(-(f2[j]-b2)+((L[j-i]-base) if walls else 0)); z+=w; s1+=w*g[i]; s2+=w*g[j]
    return s1/z,s2/z
print("need in GW, first and second period: mean totals without the condition | with it")
for N1,N2 in ((100,250),(100,200),(100,150),(100,120),(100,100)): a=means(N1,N2,False); b=means(N1,N2,True); print("%3d %3d: %4.0f %4.0f | %4.0f %4.0f"%(N1,N2,a[0],a[1],b[0],b[1]))
