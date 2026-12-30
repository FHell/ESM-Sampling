# X62 (a), NEXT_EXPERIMENTS. check_sum_heat.py RECDIR name1 name2 ...   squared velocity along the sum of z of every kind with its error by blocks, beside the heat expected of the coin, eps/(2 gamma) (1-p)/p E[(u.e)^2], e the residual of the steps with rounds; records of extract_steps.jl; seconds
import numpy as np, sys
root, names = sys.argv[1], sys.argv[2:]; p, gam, eps = .2, .5, .1; tab = {}
for name in names:
    g_ = lambda n: np.fromfile(f"{root}/{name}/{n}"); D, w = g_('D'), g_('wall'); n = len(D); kap, v, F, s = [g_(x).reshape(-1, n) for x in ('kap', 'vel', 'force', 's')]; ran = g_('ran') > 0; r, beta, rho = g_('rb'); K = g_('K'); m = len(ran); car = np.array(open(f"{root}/{name}/car").read().split('\n'))
    kap, v, F = kap[-m:], v[-m:], F[-m:]; g = -np.expm1(-kap/w); dF = F-(g*r*(s-beta*K)+(1-g)/w); quiet = ~ran; quiet[:301] = False; loud = ran.copy(); loud[:301] = False; print(name, 'force found again, steps without rounds: %.1e' % np.abs(D*dF)[quiet].max(), 'steps with rounds', loud.sum())
    for k in dict.fromkeys(car):
        u = D*(car == k); u /= np.linalg.norm(u); x = (v[201:]@u)**2; b = lambda L: x[:len(x)//L*L].reshape(-1, L).mean(1); err = max(b(L).std(ddof=1)/np.sqrt(len(b(L))) for L in (25, 50, 100)); e = (D*dF)[loud]@u*p/(1-p); tab.setdefault(k, []).append((x.mean(), err, eps/(2*gam)*(1-p)/p*(e**2).mean()))
for k, t in tab.items(): t = np.array(t); print('%-8s' % k, 'along the sum', t[:, 0].round(2), 'mean %.2f +- %.2f' % (t[:, 0].mean(), np.sqrt((t[:, 1]**2).sum())/len(t)), '| expected of the coin: 1 + %.3f' % t[:, 2].mean())
