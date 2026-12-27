"""Reverse rule with losses (31 §31.43): two resources never rise together, also when links lose or convert.

Equivalent statement for limits of box form: f(x,y) = volume of the flows |u_e|<=1 with injection x at i, y at j
and 0 at the other nodes; claim f(x,y) <= f(x,-y) for x,y >= 0. Volumes are exact (segment or polygon).
A link takes c*u from one node and brings c*g*u to another, c and g random over several orders of magnitude.

  check_losses.py net NODES LIMITS SEED SECONDS [lossless]    3 or 4 nodes, NODES+1 or NODES+2 limits;
        limits on all links except i-j ones for 4 nodes, and on ground at nodes other than i,j
  check_losses.py parts M1 M2 SEED SECONDS    two parts in parallel between i and j, each a symmetric polygon
        |a x - b y| <= c with a,b >= 0: claim area(K1 & (p+K2)) >= area(K1 & (p'+K2)), p=(x,y), p'=(x,-y)
"""
import sys, time
import numpy as np

def polygon(A, C, O):
    """area of {q: |A q - O| <= C}; A (N,m,2), C and O (N,m)"""
    N, m, _ = A.shape; P = []; ok = []
    for a in range(m):
        for b in range(a+1, m):
            D = A[:,a,0]*A[:,b,1]-A[:,a,1]*A[:,b,0]; bad = np.abs(D) < 1e-12; D = np.where(bad, 1, D)
            for sa in (-1, 1):
                for sb in (-1, 1):
                    ra = O[:,a]+sa*C[:,a]; rb = O[:,b]+sb*C[:,b]
                    q = np.stack([(ra*A[:,b,1]-rb*A[:,a,1])/D, (A[:,a,0]*rb-A[:,b,0]*ra)/D], 1)
                    ok.append((np.abs(np.einsum('nmk,nk->nm', A, q)-O) <= C*(1+1e-9)+1e-10).all(1) & ~bad); P.append(q)
    P = np.stack(P, 1); ok = np.stack(ok, 1); c = ok.sum(1)
    cen = (P*ok[:,:,None]).sum(1)/np.maximum(c, 1)[:,None]; Q = np.where(ok[:,:,None], P-cen[:,None], 0)
    o = np.argsort(np.where(ok, np.arctan2(Q[:,:,1], Q[:,:,0]), 9), 1)
    Q = np.take_along_axis(Q, o[:,:,None], 1); k = np.take_along_axis(ok, o, 1)
    Q = np.where(k[:,:,None], Q, Q[:,:1]); R = np.roll(Q, -1, 1)
    return np.where(c > 2, .5*np.abs((Q[:,:,0]*R[:,:,1]-Q[:,:,1]*R[:,:,0]).sum(1)), 0)

def volume(U, K):
    """volume of {t: |U + K t| <= 1}, kernel K of one or two dimensions"""
    if K.shape[2] == 2: return polygon(K, np.ones(U.shape), -U)
    d = K[:,:,0]; d = np.where(np.abs(d) < 1e-13, 1e-13, d); a = (-1-U)/d; b = (1-U)/d
    return np.maximum(np.maximum(a, b).min(1)-np.minimum(a, b).max(1), 0)

def network(rng, N, n, M, lossless):
    if n == 3: T = [(0,1),(0,2),(1,2),(2,-1)]; typ = rng.integers(0, 4, (N, M))
    else:      # i and j each tied to both inner nodes; the rest free
        T = [(0,2),(0,3),(1,2),(1,3),(2,3),(2,-1),(3,-1)]
        typ = np.stack([np.full(N, m) if m < 4 else rng.integers(4, 7, N) if m == 4 else rng.integers(0, 7, N) for m in range(M)], 1)
    c = np.exp(rng.uniform(.1, 2.)*rng.normal(size=(N, M))); g = np.ones((N, M)) if lossless else np.exp(rng.uniform(.1, 2.)*rng.normal(size=(N, M)))
    Z = np.zeros((N, n, M))
    for t, (p, q) in enumerate(T):
        k = typ == t; Z[:,p][k] = c[k]
        if q >= 0: Z[:,q][k] = -(c*g)[k]
    return Z

def main(a):
    mode, n, M, seed, secs = a[0], int(a[1]), int(a[2]), int(a[3]), float(a[4]); lossless = len(a) > 5
    rng = np.random.default_rng(seed); t = time.time(); cnt = 0; worst = -1; ex = None
    while time.time()-t < secs:
        if mode == 'net':
            N = 60000 if M == n+1 else 5000; Z = network(rng, N, n, M, lossless); G = np.einsum('nam,nbm->nab', Z, Z)
            ok = np.linalg.cond(G) < 1e8; Z = Z[ok]; G = np.linalg.inv(G[ok]); N = len(Z)
            K = np.swapaxes(np.linalg.svd(Z)[2][:,n:], 1, 2)
            u = rng.uniform(-1, 1, (N, M))*rng.choice([1, .5], (N, 1)); C = Z[:,2:]      # a point inside, inner nodes balanced
            u = u-np.einsum('nam,nab,nb->nm', C, np.linalg.inv(np.einsum('nam,nbm->nab', C, C)), np.einsum('nam,nm->na', C, u))
            u /= np.maximum(np.abs(u).max(1), 1)[:,None]*1.001
            xi = np.abs(np.einsum('nam,nm->na', Z, u)); xi[:,2:] = 0; xj = xi.copy(); xj[:,1] *= -1
            f, g = [volume(np.einsum('nam,nab,nb->nm', Z, G, w), K) for w in (xi, xj)]
        else:
            N = 4000; A = []; C = []
            for m in (n, M):
                B = np.zeros((N, m, 2)); B[:,0] = [1, 0]; B[:,1] = [0, 1]; th = rng.uniform(0, np.pi/2, (N, m-2))
                B[:,2:,0] = np.cos(th); B[:,2:,1] = -np.sin(th); A.append(B); C.append(np.exp(rng.uniform(.1, 1.5)*rng.normal(size=(N, m))))
            p = np.exp(rng.uniform(.1, 1.5)*rng.normal(size=(N, 2))); z = np.zeros((N, n)); Z = np.concatenate(A, 1); xi = p
            g, f = [polygon(Z, np.concatenate(C, 1), np.concatenate([z, np.einsum('nmk,nk->nm', A[1], w)], 1)) for w in (p, p*[1, -1])]
        m = np.maximum(f, g); r = np.where(m > 1e-6, (f-g)/np.where(m > 0, m, 1), -1); cnt += N; i = np.argmax(r)
        if r[i] > worst: worst = r[i]; ex = (Z[i].round(4).tolist(), xi[i].tolist(), f[i], g[i])
    print(*a, ":", cnt, "cases, largest violation relative to the larger value: %.1e" % worst)
    if worst > 1e-7: print("  ", ex)

main(sys.argv[1:])
