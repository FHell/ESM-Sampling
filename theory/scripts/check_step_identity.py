"""theory/31 par. 31.19: one step of several stores as a polygon of changes (P1 finite elements).  python -W ignore -I check_step_identity.py identity|store|strip|future|year|hardy NAMES [cost]|fine NAME   (each a few seconds)
identity: E[S(v,v) + |Dv|^2] = S_prev(w,w) + E psi^2 for v = w + grad u, -L u = w.grad ln b - mean + psi, density b(x+d) on the polygon of d.
hardy: K = sup sum_a E (n_a.grad u)^2/s_a^2 / E (L u)^2 and c_p = sup Var h / E grad h G^-1 grad h, beside 4 Theta."""
import sys, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl, scipy.linalg as la
from scipy.spatial import Delaunay
def poly(name):  # corners, counterclockwise
    reg = lambda m: np.array([[np.cos(2*np.pi*(i+.5)/m), np.sin(2*np.pi*(i+.5)/m)] for i in range(m)])
    if name == "square": return np.array([[-1,-1],[1,-1],[1,1],[-1,1.]])
    if name == "rect": return np.array([[-3,-1],[3,-1],[3,1],[-3,1.]])
    if name == "cut": return np.array([[-1,-1],[1,-1],[1,0],[0,1],[-1,1.]])
    if name.startswith("gon"): return reg(int(name[3:]))
    if name.startswith("bent"):  # upper side bent by 180 - angle
        t = np.deg2rad(180 - float(name[4:])) ; return np.array([[-1,-1],[1,-1],[1,1-np.tan(t)],[0,1],[-1,1.]])
def walls(V):
    e = np.roll(V, -1, 0) - V; n = np.c_[e[:,1], -e[:,0]] / np.linalg.norm(e, axis=1)[:,None]; return n, (n*V).sum(1)   # n.x <= c
def mesh(V, h):  # points on the sides, triangular lattice inside
    P = [];
    for a, b in zip(V, np.roll(V, -1, 0)): k = max(1, int(np.ceil(np.linalg.norm(b-a)/h))); P += [a+(b-a)*i/k for i in range(k)]
    n, c = walls(V); lo, hi = V.min(0), V.max(0); r = h*np.sqrt(3)/2; G = np.array([[lo[0]+h*(i+.5*(j%2)), lo[1]+r*j] for j in range(int((hi[1]-lo[1])/r)+2) for i in range(int((hi[0]-lo[0])/h)+2)])
    G = G[((c-G@n.T).min(1) > .45*h)]; P = np.vstack([P, G]); T = Delaunay(P).simplices; p = P[T]; ar = .5*np.abs((p[:,1,0]-p[:,0,0])*(p[:,2,1]-p[:,0,1])-(p[:,2,0]-p[:,0,0])*(p[:,1,1]-p[:,0,1])); return P, T[ar > 1e-9*h*h]
B7 = np.array([[1/3]*3]+[np.roll([.059715871789770,.470142064105115,.470142064105115],i) for i in range(3)]+[np.roll([.797426985353087,.101286507323456,.101286507323456],i) for i in range(3)]); W7 = np.r_[.225,[.132394152788506]*3,[.125939180544827]*3]
def fem(P, T, lnf):  # areas, gradients of the hats, quadrature points and weights with the density (sum 1)
    p = P[T]; J = np.stack([p[:,1]-p[:,0], p[:,2]-p[:,0]], 2); det = np.linalg.det(J); Ji = np.linalg.inv(J); g = np.stack([-Ji[:,0]-Ji[:,1], Ji[:,0], Ji[:,1]], 1); q = np.einsum("ka,tad->tkd", B7, p); w = np.abs(det)[:,None]/2*W7*np.exp(lnf(q)); return g, q, w/w.sum()
def forms(P, T, g, w, A=None):  # mass, stiffness with the metric A(t,k,2,2)
    N = len(P); I = np.repeat(T, 3, 1).ravel(); Jx = np.tile(T, (1,3)).ravel(); M = sp.csr_matrix((np.einsum("tk,ka,kb->tab", w, B7, B7).ravel(), (I, Jx)), (N, N))
    m = w.sum(1)[:,None,None]*np.eye(2) if A is None else np.einsum("tk,tkij->tij", w, A); return M, sp.csr_matrix((np.einsum("tai,tij,tbj->tab", g, m, g).ravel(), (I, Jx)), (N, N))
def identity(name, h, level):
    V = poly(name); x = np.array([.3, -.2]); w0 = np.array([.8, -.5]); Q = np.array([[1.3,.4],[.4,.7]]); a4 = .3
    lnb = lambda y: -.5*np.einsum("...i,ij,...j", y, Q, y) + .4*y[...,0] - a4*(y[...,0]-y[...,1])**4/12; dlnb = lambda y: -y@Q + np.array([.4,0]) - (a4*(y[...,0]-y[...,1])**3/3)[...,None]*np.array([1,-1.]); S = lambda y: Q + (a4*(y[...,0]-y[...,1])**2)[...,None,None]*np.array([[1,-1],[-1,1.]])
    P, T = mesh(V, h); g, q, w = fem(P, T, lambda d: lnb(x+d)); M, K = forms(P, T, g, w); psi = lambda d: np.sin(2*d[...,0]+d[...,1]) + d[...,1]**2
    r0 = dlnb(x+q)@w0; e0 = (w*r0).sum(); ps = psi(q); ps = ps-(w*ps).sum(); chi = r0-e0+ps; rhs = np.zeros(len(P)); np.add.at(rhs, T, np.einsum("tk,tk,ka->ta", w, chi, B7)); N = len(P); one = np.asarray(M.sum(0)).ravel()
    u = sl.spsolve(sp.bmat([[K, one[:,None]], [one[None,:], None]]).tocsc(), np.r_[rhs, 0])[:N]; gu = np.einsum("tai,ta->ti", g, u[T])
    # second derivatives: gradient recovered at the nodes (weighted mean), normal part removed at the sides, then differentiated
    ta = w.sum(1); G = np.zeros((N,2)); s = np.zeros(N); np.add.at(G, T, (gu*ta[:,None])[:,None,:].repeat(3,1)); np.add.at(s, T, ta[:,None].repeat(3,1)); G /= s[:,None]; n, c = walls(V); on = np.abs(c-P@n.T) < 1e-9
    for a in range(len(n)): G[on[:,a]] -= (G[on[:,a]]@n[a])[:,None]*n[a]
    G[on.sum(1) > 1] = 0; H = np.einsum("tai,taj->tij", g, G[T]); v = w0+np.einsum("ka,tai->tki", B7, G[T]); left = np.einsum("tk,tki,tkij,tkj->", w, v, S(x+q), v) + (ta*(H**2).sum((1,2))).sum(); Sprev = np.einsum("tk,i,tkij,j->", w, w0, S(x+q), w0) - (w*(r0-e0)**2).sum(); return left, Sprev+(w*ps**2).sum()
def hardy(name, h, cost=np.zeros(2), lnf=None):   # K over all fields that are tangential at the walls (they contain the gradients of Neumann solutions): nodes carry the field, so n.v vanishes linearly at its wall
    V = poly(name) if isinstance(name, str) else name; P, T = mesh(V, h); g, q, w = fem(P, T, lnf or (lambda d: -d@cost)); n, c = walls(V); s = c-np.einsum("tki,ai->tka", q, n); A = np.einsum("tka,ai,aj->tkij", 1/s**2, n, n); M, KI = forms(P, T, g, w, np.linalg.inv(A)); _, K = forms(P, T, g, w); N = len(P)
    I = np.repeat(T, 3, 1).ravel(); J = np.tile(T, (1,3)).ravel(); F = sp.bmat([[sp.csr_matrix((np.einsum("tk,tk,ka,kb->tab", w, A[:,:,i,j], B7, B7).ravel(), (I, J)), (N, N)) for j in range(2)] for i in range(2)]).tocsr(); D = sp.block_diag([K, K]).tocsr()
    on = np.abs(c-P@n.T) < 1e-9; k = on.sum(1); r, cc, vv = [], [], []; m = 0
    for i in range(N):
        if k[i] == 0: r += [i, i+N]; cc += [m, m+1]; vv += [1, 1]; m += 2
        elif k[i] == 1: a = n[np.argmax(on[i])]; r += [i, i+N]; cc += [m, m]; vv += [-a[1], a[0]]; m += 1
    R = sp.csr_matrix((vv, (r, cc)), (2*N, m)); F, D = (R.T@F@R).tocsc(), (R.T@D@R).tocsc(); K_ = sl.eigsh(F, k=1, M=D, Minv=sl.LinearOperator((m, m), matvec=sl.splu(D).solve), which="LA", tol=1e-4, return_eigenvectors=False)[0]
    e = sl.eigsh(KI.tocsc(), k=2, M=M.tocsc(), sigma=-1e-3, which="LM", tol=1e-6, return_eigenvectors=False); return 1/np.sort(e)[1], K_, 4*np.linalg.eigvalsh((n@n.T)**2)[-1], N
def store(E, T, n, price):   # one store, step by step: E[tau'^2 + S_t tau^2] beside S_{t-1} = -(ln b_{t-1})'' ; power 1, n cells per unit, prices[t] per unit of change
    N = round(E*n); h = 1/n; x = (np.arange(N)+.5)*h; b = np.ones(N); Sg = np.zeros(N); worst = 0
    for t in range(T-1, -1, -1):
        c = price[t]; k = np.arange(-n, n+1); new = np.zeros(N); out = np.zeros(N); lb = np.log(b); sl_ = np.gradient(lb, h)
        for i in range(N):
            lo, hi = max(0, i-n), min(N-1, i+n); y = np.arange(lo, hi+1); wt = np.ones(len(y)); wt[0] = .5 if lo == i-n else 1; wt[-1] = .5 if hi == i+n else 1; f = b[y]*np.exp(-c*(y-i)*h)*wt; new[i] = f.sum()*h
        b_ = new/new.max(); true = -np.gradient(np.gradient(np.log(b_), h), h)
        for i in range(N):
            lo, hi = i*h+h/2-1, i*h+h/2+1; L, R_ = max(lo, 0), min(hi, E); z = np.linspace(L, R_, 801); fz = np.exp(np.interp(z, x, lb)+(-c)*(z-x[i])); fz = fz*np.where(z < x[0], np.exp((z-x[0])*sl_[0]), 1)*np.where(z > x[-1], np.exp((z-x[-1])*sl_[-1]), 1); dz = z[1]-z[0]
            tr = lambda g: np.r_[0, np.cumsum((g[1:]+g[:-1])/2)*dz]; F = tr(fz); Zt = F[-1]; l_, r_ = float(lo > 0), float(hi < E); dlog = (r_*fz[-1]-l_*fz[0])/Zt+c   # d/dx ln Z with the cost of the change
            # continuity: d_x (f/Z) + d_y (f tau / Z) = 0, tau = 1 at a moving wall, 0 at a level wall
            tau = (l_*fz[0]-c*F+F*dlog)/fz; dt = np.gradient(tau, dz); g = dt**2+np.interp(z, x, Sg)*tau**2; out[i] = tr(g*fz)[-1]/Zt
        m = slice(3, N-3); err = np.abs(out-true)[m]; far = np.minimum.reduce([np.abs(x[m]-w) for w in (1, E-1, 0, E)]) > 3*h; worst = max(worst, (err[far]/(1+true[m][far])).max()); b = b_; Sg = true   # with the smeared point masses at the kinks of ln b (where a window starts to be cut)
    return worst, out[m].min(), out[m].max()
if __name__ == "__main__":
    t0 = time.time()
    if sys.argv[1] == "identity":
        for name in ("square","cut","gon6","bent170"):
            for h in (.05,.025,.0125): l, r = identity(name, h, False); print("%-8s h %.3f  left %.5f right %.5f  difference %.1e" % (name, h, l, r, l/r-1))
    elif sys.argv[1] == "store":
        rng = np.random.default_rng(1)
        for E, T, pr in ((2.5, 4, "flat"), (2.5, 4, "noise"), (5, 8, "flat"), (5, 8, "noise")): price = np.zeros(T) if pr == "flat" else rng.normal(size=T); print("E %.1f T %d %-5s " % (E, T, pr), " | ".join("n %d: largest relative difference %.1e, S %.3f to %.3f" % (n, *store(E, T, n, price)) for n in (20, 40)), flush=True)
    elif sys.argv[1] == "year":   # Theta of one store over T steps: walls of the changes (both ways) and of the levels (both ways, weight p); metric: AR(1), variance of a step 1/3, of a level E^2/12
        for E in (3, 10, 30):
            for T in (200, 1000):
                f = np.sqrt(max(0, 1-4/E**2)); t = np.arange(T+1); C = E**2/12*f**np.abs(t[:,None]-t[None,:]); A = np.vstack([np.eye(T+1)[1:]-np.eye(T+1)[:-1], np.eye(T+1)]); Q = A@C@A.T; d = np.diag(Q); Q = Q**2/d[:,None]/d[None,:]; r = [];
                for p in (1.0, min(1, 4/E**2)): g = np.sqrt(np.r_[np.ones(T), np.full(T+1, p)]); r.append(2*np.linalg.eigvalsh(g[:,None]*Q*g[None,:])[-1])
                print("E %3d T %4d  Theta: every level %.1f | weight 4/E^2 %.2f | changes alone %.2f" % (E, T, *r, 2*np.linalg.eigvalsh(Q[:T,:T])[-1]), flush=True)
    elif sys.argv[1] == "fine": r = hardy(sys.argv[2], .0125); print("%s h 0.0125  c_p %.2f | K %.2f | nodes %d" % (sys.argv[2], r[0], r[1], r[3]))
    elif sys.argv[1] == "strip":
        for L in (4, 8, 16):
            V = np.array([[-L,-1],[L,-1],[L,0],[0,1],[-L,0.]]); R = [hardy(V, h) for h in (.2,.1,.05)]; print("strip L %2d  c_p %s | K %s | 4 Theta %.1f | nodes %d" % (L, " ".join("%.2f" % r[0] for r in R), " ".join("%.2f" % r[1] for r in R), R[0][2], R[-1][3]), flush=True)
    elif sys.argv[1] == "future":
        W = {"Gauss 0.2": lambda d: -((d-[.3,-.2])**2).sum(-1)/.08, "Gauss 0.15": lambda d: -((d-[.3,-.2])**2).sum(-1)/.045, "flat": lambda d: 0*d[...,0], "Gauss 3": lambda d: -(d**2).sum(-1)/18, "Gauss 1": lambda d: -(d**2).sum(-1)/2, "Gauss 0.3": lambda d: -((d-[.3,-.2])**2).sum(-1)/.18, "e^5y1": lambda d: 5*d[...,0], "e^-5(y1+y2)": lambda d: -5*d.sum(-1), "corner at (-1,-1)": lambda d: np.log(1.1+d[...,0])+np.log(1.1+d[...,1]), "corner exact": lambda d: np.log(1+1e-9+d[...,0])+np.log(1+1e-9+d[...,1])}
        for k, f in W.items(): R = [hardy("cut", h, lnf=f) for h in (.1,.05,.025)]; print("cut, future %-18s c_p %s | K %s" % (k, " ".join("%.2f" % r[0] for r in R), " ".join("%.2f" % r[1] for r in R)), flush=True)
    else:
        for name in sys.argv[2].split(","):
            for cost in ([0,0],) if len(sys.argv) < 4 else ([5,0],[-5,-5],[20,0],[-20,-20]):
                R = [hardy(name, h, np.array(cost, float)) for h in (.1,.05,.025)]; print("%-8s cost %-10s c_p %s | K %s | 4 Theta %.1f | nodes %d" % (name, cost, " ".join("%.2f" % r[0] for r in R), " ".join("%.2f" % r[1] for r in R), R[0][2], R[-1][3]), flush=True)
    print("%.0f s" % (time.time()-t0))
