# 34 §34.3. check_held_correction.py all|kick|hold EVERY OUTDIR      one arm, 40 s; results c2_<how>_<every>.npy
"the correction kicked (coin 1/p) against held until the next measurement; 400 capacities in 4 kinds, half at a wall; what the learned part misses: a common shift of a kind, a slope, noise of the rounds"
import numpy as np, time, sys
how, every = sys.argv[1], int(sys.argv[2]); rng = np.random.default_rng(5); d, nc, n, eps, gam = 400, 48, 5000, .15, .5; o = np.exp(-gam*eps); kind = np.repeat(np.arange(4), 100); U = np.stack([(kind == c)/10. for c in range(4)], 1); amp = np.array([.4, .25, .1, .4]); wall = np.arange(d) % 2 == 0; B = rng.standard_normal((d, d))*.05/np.sqrt(d); own = rng.standard_normal(d)*.05
true = lambda z: np.where(wall, 4/(1+np.exp(np.minimum(4*z, 60)))-.7, -z)
miss = lambda z: own+z@B+(U*amp).sum(1)
z = np.abs(rng.standard_normal((nc, d))); v = rng.standard_normal((nc, d)); held = np.zeros((nc, d)); S, V, m = [], [], 0; f = true(z)
for t in range(n):
    v = v+eps/2*f; z = z+eps/2*v; v = o*v+np.sqrt(1-o*o)*rng.standard_normal((nc, d)); z = z+eps/2*v; f = true(z)-miss(z); e = None
    if how == 'all': f = true(z)+.03*rng.standard_normal((nc, d))
    elif how == 'kick': coin = rng.random(nc) < 1/every; f = f+coin[:,None]*every*(miss(z)+.03*rng.standard_normal((nc, d)))
    else:
        if t % every == 0: held = miss(z)+.03*rng.standard_normal((nc, d))
        f = f+held
    v = v+eps/2*f
    if t > 800: S.append(z@U); V.append(((v@U)**2).mean(0)); m += (v**2).mean()
S = np.array(S); np.save(f"{sys.argv[3]}/c2_{how}_{every}.npy", np.stack([S.mean((0, 1)), S.var((0, 1)), np.array(V).mean(0), np.full(4, m/len(V)), S.mean(0).std(0)/np.sqrt(nc)]))
