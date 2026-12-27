"""31 §31.29 (e): is the hypothesis of Prop. 69 itself true with small constants on polygons with unequal mean rooms?  E sum_a p_a^2 <= A E(Lu)^2 + B E Gamma(u), flat law, p_a = n_a.q/u_a, q = tau grad u, M = sum n n'/(mean room x room).
Trial functions: polynomials and logarithms of rooms (+ products); gives the smallest B for given A over these functions: a LOWER bound of the true B. Also an upper bound of the gap.
Usage: check_polygon.py few | fan K | search WALLS SECONDS SEED | both K      (fan, both: every 7th / 4th line of the list from K on; both: also the worst state of the formula "size" of check_formula.py)"""
import numpy as np, scipy.linalg as sl, sys, time
def polygon(n, b):                      # n x + b >= 0; vertices in order
    V = []
    for i in range(len(b)):
        for j in range(i):
            D = n[[i, j]]
            if abs(np.linalg.det(D)) > 1e-12:
                x = np.linalg.solve(D, -b[[i, j]])
                if (n @ x + b > -1e-9 * (1 + abs(b))).all(): V.append(x)
    if len(V) < 3: return V
    V = np.array(V); c = V.mean(0); V = V[np.argsort(np.arctan2(*(V - c).T))]; keep = [i for i in range(len(V)) if np.linalg.norm(V[i] - V[i - 1]) > 1e-9]; return V[keep]
def quad(n, b, m=26, g=4):
    V = polygon(n, b); t, w = np.polynomial.legendre.leggauss(m); t = (t + 1) / 2; w = w / 2
    P = []; W = []; cen = V.mean(0)
    f = t**g; fw = g * t**(g - 1) * w                                                                    # 1 - r, graded to the wall
    s1 = t**g / 2; s = np.r_[s1, 1 - s1]; s_ = np.r_[s1, 1 - s1]; sw = np.r_[g * t**(g - 1) * w / 2] ; sw = np.r_[sw, sw]
    for i in range(len(V)):
        v0, v1 = V[i - 1], V[i]; ar = abs(np.linalg.det(np.array([v0 - cen, v1 - cen])))
        for fi, wi in zip(f, fw): e = v0 + np.outer(s, v1 - v0); P.append(cen + (1 - fi) * (e - cen)); W.append(ar * (1 - fi) * wi * sw)
    P = np.vstack(P); W = np.concatenate(W); return P, W / W.sum(), V
def basis(n, x, u, mean, deg, eps):      # values not needed except for the variance: f, grad, Hessian
    F = []; dF = []; H = []
    P = [np.ones(len(x))]
    c = x.T @ W0 ; Sg = np.sqrt(((x - c)**2).T @ W0); y = (x - c) / Sg
    pw = [np.ones_like(y), y]; 
    for k in range(2, deg + 1): pw.append(((2 * k - 1) / k) * (y / 2.5) * pw[-1] - (k - 1) / k * pw[-2])
    d1 = [np.zeros_like(y), np.ones_like(y)]; d2 = [np.zeros_like(y), np.zeros_like(y)]
    pw[1] = y / 2.5; d1[1] = np.full_like(y, 1 / 2.5)
    pw = pw[:2]
    for k in range(2, deg + 1):
        a, e = (2 * k - 1) / k, (k - 1) / k
        pw.append(a * (y / 2.5) * pw[-1] - e * pw[-2]); d2.append(a * (2 / 2.5 * d1[-1] + (y / 2.5) * d2[-1]) - e * d2[-2]); d1.append(a * (pw[-2] / 2.5 + (y / 2.5) * d1[-1]) - e * d1[-2])
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            if i + j == 0: continue
            F.append(pw[i][:, 0] * pw[j][:, 1]); g = np.stack([d1[i][:, 0] * pw[j][:, 1] / Sg[0], pw[i][:, 0] * d1[j][:, 1] / Sg[1]], 1); dF.append(g)
            h = np.empty((len(x), 2, 2)); h[:, 0, 0] = d2[i][:, 0] * pw[j][:, 1] / Sg[0]**2; h[:, 1, 1] = pw[i][:, 0] * d2[j][:, 1] / Sg[1]**2; h[:, 0, 1] = h[:, 1, 0] = d1[i][:, 0] * d1[j][:, 1] / Sg[0] / Sg[1]; H.append(h)
    L = []
    for a in range(len(mean)):
        r = u[:, a] / mean[a]; na = n[a] / mean[a]
        for e in eps: L.append((np.log(r + e), np.outer(1 / (r + e), na), -np.einsum('i,j,k->ijk', 1 / (r + e)**2, na, na)))
    for f, g, h in L: F.append(f); dF.append(g); H.append(h)
    for i in range(len(L)):
        for j in range(i + 1):
            f, g, h = L[i]; f2, g2, h2 = L[j]; F.append(f * f2); dF.append(g * f2[:, None] + g2 * f[:, None]); gg = np.einsum('ij,ik->ijk', g, g2); H.append(h * f2[:, None, None] + h2 * f[:, None, None] + gg + gg.transpose(0, 2, 1))
    return np.array(F), np.array(dF), np.array(H)
def constants(n, b, As, deg=8, eps=(1e-1, 1e-2, 1e-3), m=22):
    global W0
    x, W0, V = quad(n, b, m); u = np.maximum(x @ n.T + b, 1e-300); mean = W0 @ u; act = u.min(0) < 1e-6 * mean
    M = np.einsum('ia,aj,ak->ijk', 1 / (mean * u), n, n); tau = np.linalg.inv(M); dM = -np.einsum('ia,aj,ak,al->ijkl', 1 / (mean * u**2), n, n, n)      # last index: derivative
    dtau = -np.einsum('iab,ibcl,icd->iadl', tau, dM, tau); divt = np.einsum('iadd->ia', dtau.transpose(0, 2, 1, 3))
    F, dF, H = basis(n, x, u, mean, deg, eps); q = np.einsum('ijk,fik->fij', tau, dF); Lu = np.einsum('ijk,fijk->fi', tau, H) + np.einsum('ij,fij->fi', divt, dF)
    p = np.einsum('fij,aj->fia', q, n) / u[None]; s = np.sqrt(W0); F0 = F - (F @ W0)[:, None]
    X = (Lu * s); Lm = X @ X.T; Ga = np.einsum('fij,gij,i->fg', q, dF, W0, optimize=True); Pm = np.einsum('fia,gia,i->fg', p, p, W0, optimize=True); Va = (F0 * W0) @ F0.T
    d = 1 / np.sqrt(np.diag(Ga)); Lm, Ga, Pm, Va = [d[:, None] * Q * d for Q in (Lm, Ga, Pm, Va)]
    w, Y = np.linalg.eigh(Ga + Lm); k = w > 1e-10 * w[-1]; Y = Y[:, k] / np.sqrt(w[k]); Lm, Ga, Pm, Va = [Y.T @ Q @ Y for Q in (Lm, Ga, Pm, Va)]
    out = [sl.eigh(Pm, Lm + 1e-12 * np.eye(len(Ga)), eigvals_only=True)[-1]]      # first: A with B = 0
    for A in As: out.append(sl.eigh(Pm - A * Lm, Ga + 1e-12 * np.eye(len(Ga)), eigvals_only=True)[-1])
    gap = 1 / sl.eigh(Va, Ga, eigvals_only=True)[-1]; return np.array(out), gap, mean, act, V
def fan():
    sq=np.array([[1.,0],[-1,0],[0,1],[0,-1]]); b0=np.array([0,1.,0,1]); L=[]
    for m in (0,1,2,4,8):
        for tilt in (1e-5,1e-2): e=tilt*np.arange(1,m+1)/max(m,1)*np.where(np.arange(m)%2,1,-1); L.append(('%d more walls on y = 0, tilts up to %g'%(m,tilt),np.vstack([sq,np.c_[e,np.ones(m)]]),np.r_[b0,-e*.5]))
    for N in (6,12,24,48): a=np.arange(N)*2*np.pi/N; L.append(('%d sides'%N,np.stack([np.cos(a),np.sin(a)],1),np.ones(N)))
    for nm,n,b in L[int(sys.argv[2])::7]:
        r=[]
        for mq,deg,eps in ((26,6,(1e-1,1e-2,1e-3)),(34,6,(1e-1,1e-2,1e-3)),(34,8,(1e-1,3e-2,1e-2,1e-3,1e-4))):
            if len(n)>14: eps=(1e-1,) if len(n)>30 else (1e-1,1e-2)
            if len(n)>14 and deg>6: continue
            o,g,mean,act,V=constants(n,b,(16,),m=mq if len(n)<14 else 14,deg=deg,eps=eps); r.append((o[0],o[1],g))
        print('%-45s A at B = 0: %s | B at A = 16: %s | gap at most %.3f'%(nm,' '.join('%.2f'%q[0] for q in r),' '.join('%.1f'%q[1] for q in r),r[-1][2]),flush=True)
def search():
    m,T,seed=int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); rng=np.random.default_rng(seed); t0=time.time()
    def make(z):                            # box [0,1]^2 (any two pairs of parallel walls are one, affinely) + m limits with any direction, offsets so that they leave part of the box
        n=[[1.,0],[-1,0],[0,1],[0,-1]]; b=[0,1.,0,1]
        for i in range(m):
            a=z[3*i]; v=np.array([np.cos(a),np.sin(a)]); v=v*np.exp(z[3*i+1]*np.array([1,-1])); v/=np.linalg.norm(v); c=np.array([[0,0],[0,1],[1,0],[1,1]])@v; lo,hi=c.min(),c.max(); s=1/(1+np.exp(-z[3*i+2])); n.append(v); b.append(-(lo+s*(hi-lo)))
        return np.array(n),np.array(b)
    def ev(z,mq=20,deg=5):
        if abs(z[1::3]).max()>4 or abs(z[2::3]).max()>7: return -1,None
        try:
            n,b=make(z); V=polygon(n,b)
            if len(V)<3: return -1,None
            ar=0.5*abs(sum(V[i-1][0]*V[i][1]-V[i-1][1]*V[i][0] for i in range(len(V))))
            if ar<1e-9: return -1,None
            o,g,mean,act,V=constants(n,b,(16,),m=mq,deg=deg); return o[0],(o,g,mean,act)
        except np.linalg.LinAlgError: return -1,None
    best=(-1,None); k=0
    while time.time()-t0<T:
        z=np.concatenate([[rng.uniform(0,2*np.pi),rng.normal()*1.5,rng.normal()*2.5] for _ in range(m)]); g=ev(z)[0]; q=1.; k+=1
        for _ in range(40):
            y=z+q*rng.normal(size=len(z))*(rng.random(len(z))<.6); h=ev(y)[0]
            if h>g: z,g=y,h; q=min(2,1.3*q)
            else: q=max(.02,.9*q)
            if time.time()-t0>T: break
        if g>best[0]: best=(g,z)
    z=best[1]; n,b=make(z); r=[ev(z,mq,deg) for mq,deg in ((20,5),(28,5),(32,9))]
    print('m',m,'seed',seed,'starts',k,'A at B=0:',[round(float(q[0]),3) for q in r],'gap at most',[round(float(q[1][1]),4) for q in r],'\n  limits (direction | offset | mean room | touches)\n','\n'.join('   %s %9.5f %9.5f %s'%(n[i],b[i],r[-1][1][2][i],r[-1][1][3][i]) for i in range(len(b))),flush=True)
def both():
    sys.path.insert(0, __file__.rsplit('/', 1)[0]); import check_formula as cf; cf.PAR.update(K2=.3, m=1.)
    sq=np.array([[1.,0],[-1,0],[0,1],[0,-1]]); b0=np.array([0,1.,0,1]); c=np.cos; s=np.sin
    def cut(v,o): return np.vstack([sq,v]),np.r_[b0,o]
    L=[('square',sq,b0),('cut at .3',*cut([[1.,1]],[-.3])),('cut at .01',*cut([[1.,1]],[-.01]))]
    for e,o in ((.1,.03),(.01,.003),(.01,.0003),(.001,.0003)): L.append(('almost parallel, tilt %g, offset %g'%(e,o),*cut([[e,1.]],[-o])))
    L.append(('fail',np.array([[0,-.019743],[.019747,-.019747],[5.298987,0],[-.039641,.039641]]),np.array([.00015883,.003978,2.0769,2.9995])))
    a=np.arange(12)*np.pi/6; L.append(('12 sides',np.stack([c(a),s(a)],1),np.ones(12)))
    rng=np.random.default_rng(0)
    for nm,n,b in L[int(sys.argv[2])::4]:
        o,g,mean,act,V=constants(n,b,(16,),m=28,deg=6); N=n/mean[:,None]; bb=b/mean; best=(-9e9,)
        def val(x):
            u=N@x+bb
            if u.min()<=1e-7: return -9e9
            try: Z,G=cf.Zmat('size',u,cf.graded(u,N,np.arange(len(u))),np.arange(len(u)),lambda v:1/v,16,.003); return sl.eigh(Z,G,eigvals_only=True)[-1]
            except (np.linalg.LinAlgError,ValueError): return -9e9
        x,W,_=quad(n,b,10); v=np.array([val(q) for q in x]); i=np.argsort(v)[::-1][:6]; res=[]
        for j in i:
            z,h=x[j],v[j]; q=.3
            for _ in range(400):
                y=z+q*np.linalg.inv(np.linalg.cholesky((N.T/(N@z+bb)**2)@N)).T@rng.normal(size=2); hh=val(y)
                if hh>h: z,h=y,hh; q=min(1,1.3*q)
                else: q=max(.01,.95*q)
            res.append((h,z))
        h,z=max(res,key=lambda q:q[0]); print('%-38s inequality: A %.2f, gap %.3f | formula: worst %.2f at rooms/mean %s'%(nm,o[0],g,h,N@z+bb),flush=True)
def few():
    sq = np.array([[1., 0], [-1, 0], [0, 1], [0, -1]])
    for nm, n, b in (('square', sq, np.array([0., 1, 0, 1])), ('triangle', np.array([[1., 0], [0, 1], [-1, -1]]), np.array([0., 0, 1])), ('square cut at .1', np.vstack([sq, [1., 1]]), np.array([0, 1., 0, 1, -.1]))):
        for m in (16, 24): o, g, mean, act, V = constants(n, b, (4, 16, 64), m=m); print(nm, 'nodes', m, 'A at B = 0, then B at A = 4, 16, 64:', o.round(2), 'gap at most %.3f' % g, flush=True)
if __name__ == '__main__':
    np.set_printoptions(precision=4, linewidth=200); {'few': few, 'fan': fan, 'search': search, 'both': both}[sys.argv[1]]()
