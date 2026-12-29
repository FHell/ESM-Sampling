"""27 par. 27.16: rounds in some of the capacity steps only (X58): coin or fixed schedule? One direction, everything linear, exact second moments (no sampling).
Force -(a + b) z; a is known in every step (price sums at the centre), b is the part of what the rounds add that the prediction misses. Coin: b z / p with probability p. Schedule: n b z in every n-th step. Drawn: n b z in one step of every n, its place drawn anew.
Printed: variance of z and of v over the right ones, worst over the phase for the schedule.
  check_rounds_schedule.py [eps=0.15] [gam=0.5]        seconds"""
import sys
import numpy as np
o = dict(a.split('=') for a in sys.argv[1:]); eps, gam = float(o.get('eps', .15)), float(o.get('gam', .5)); O = np.exp(-gam*eps)
def maps(k):                                   # force -k z in this step: the two half kicks around it belong to the same force
    K, H = np.array([[1, 0], [-eps*k, 1.]]), np.array([[1, eps/2], [0, 1.]]); R = np.diag([1, O]); return H@R@H@K, H@np.array([0, np.sqrt(1-O*O)])      # kick eps F(z), then drift, thermostat, drift
def half(k, S): h = np.array([[1, 0], [-eps/2*k, 1.]]); return h@S@h.T      # v is read between the two half kicks
def coin(a, b, p):
    A0, n0 = maps(a); A1, n1 = maps(a+b/p); L = (1-p)*np.kron(A0, A0)+p*np.kron(A1, A1)
    if max(abs(np.linalg.eigvals(L))) >= 1: return np.inf, np.inf
    S = np.linalg.solve(np.eye(4)-L, np.outer(n0, n0).ravel()).reshape(2, 2); V = (1-p)*half(a, S)+p*half(a+b/p, S); return S[0, 0]*(a+b), V[1, 1]
def every(a, b, n):
    M = [maps(a+n*b)]+[maps(a)]*(n-1); P, N = np.eye(2), np.zeros((2, 2))
    for A, g in M: P, N = A@P, A@N@A.T+np.outer(g, g)
    if max(abs(np.linalg.eigvals(P))) >= 1: return np.inf, np.inf
    S = np.linalg.solve(np.eye(4)-np.kron(P, P), N.ravel()).reshape(2, 2); Z, W = [], []
    for i, (A, g) in enumerate(M): Z.append(S[0, 0]*(a+b)); W.append(half(a+(n*b if i == 0 else 0), S)[1, 1]); S = A@S@A.T+np.outer(g, g)
    return max(Z, key=lambda x: abs(x-1)), np.mean(W)
def drawn(a, b, n):                            # one step of every block of n, its place drawn anew
    L, N, W = np.zeros((4, 4)), np.zeros(4), []
    def run(S, i):                              # second moments through a block with the rounds at place i
        t = 0
        for j in range(n): kk = a+(n*b if j == i else 0); A, g = maps(kk); t += half(kk, S)[1, 1]; S = A@S@A.T+np.outer(g, g)
        return S, t/n
    for i in range(n):
        N += run(np.zeros((2, 2)), i)[0].ravel()/n
        for c in range(4): U = np.zeros(4); U[c] = 1; L[:,c] += (run(U.reshape(2, 2), i)[0].ravel()-run(np.zeros((2, 2)), i)[0].ravel())/n
    if max(abs(np.linalg.eigvals(L))) >= 1: return np.inf, np.inf
    S = np.linalg.solve(np.eye(4)-L, N).reshape(2, 2); return S[0, 0]*(a+b), np.mean([run(S, i)[1] for i in range(n)])
print("w2 = a + b, share b / (a + b); e2 = b^2 / (a + b), the mean square of what is missed. Variance of z / right one, of v")
for w2 in (1., 4., 9., 18., 25.):
    for sh in (.05, .1, .2, .4):
        b = sh*w2; a = w2-b; f = lambda t: f"{t[0]:5.2f} {t[1]:5.2f}"; print(f"  w2 {w2:4.0f}, share {sh:.2f}, e2 {b*b/w2:5.2f} | coin 1/10 {f(coin(a, b, .1))} 1/5 {f(coin(a, b, .2))} 1/3 {f(coin(a, b, 1/3))} | every 10th {f(every(a, b, 10))} 5th {f(every(a, b, 5))} 3rd {f(every(a, b, 3))} | drawn, 1 of 10 {f(drawn(a, b, 10))} of 5 {f(drawn(a, b, 5))} of 3 {f(drawn(a, b, 3))}")
