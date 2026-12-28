"""32: what a weather year costs. 40 nodes, daily means, the 22 historical years of data/processed/model.h5, one linear program per year (HiGHS, interior point), no sampling.
  check_weather_cost.py best YEAR OUTDIR               capacities free: cheapest system for this year alone, its total cost and capacities
  check_weather_cost.py fixed YEAR OUTDIR CAPS.npy NAME   dispatch at fixed capacities: cost, prices (duals)
  check_weather_cost.py caps OUTDIR                    writes the references: mean of the best capacities (mean.npy) and those of the year with the lowest total cost (mild.npy)
  check_weather_cost.py score OUTDIR                   spread over the years, simple indicators, lower bounds from the prices of other years
Model: gas, nuclear, wind, sun, run of river; pumped storage, reservoirs with constant inflow, batteries, hydrogen (levels cyclic); lines with voltage law, lossy links; load not served 3 000 EUR/MWh. Curtailment and spilling are free."""
import sys, os, time
import numpy as np, scipy.sparse as sp, h5py
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); h = h5py.File(os.path.join(ROOT, 'data/processed/model.h5'), 'r'); dt, T, VOLL, BIG = 24.0, 365, 3000.0, 1e6      # MW; costs in million EUR
dec = lambda a: np.array([x.decode() if isinstance(x, bytes) else x for x in a[:]]); G, S, L = [{k: v[:] for k, v in h[g].items()} for g in ('generators', 'storage', 'network')]; gc, sc = dec(h['generators/carrier']), dec(h['storage/carrier']); N = 40; years = list(h.attrs['years'])
gb, sb, l0, l1, k0, k1 = [a.astype(int) for a in (G['bus'], S['bus'], L['line_bus0'], L['line_bus1'], L['link_bus0'], L['link_bus1'])]
fg, fs = G['invest'] > .5, S['invest'] > .5; ng, ns = len(gc), len(sc); K = np.where(fg, G['capex'], 0), np.where(fs, S['capex'], 0); capcost = np.r_[G['capex'][fg], S['capex'][fs]]/1e6; caphi = np.r_[G['kbar'][fg], S['kbar'][fs]]
def weather(y):      # load (N, T), availability of all generators (ng, T)
    i = years.index(y); day = lambda k: h[f'weather/{k}/data'][i].reshape(T, 24, -1).mean(1).T; load = np.maximum(day('load'), 0); a = np.repeat(G['avail'][:,None], T, 1).astype(float)
    for k in ('onwind', 'offwind', 'solar'):
        w = np.where(gc == k)[0]; assert (h[f'weather/{k}/nodes'][:] == gb[w]).all(), k; a[w] = np.clip(day(k), 0, 1)
    return load, a
def program(y, caps):
    """columns per step: g(ng) shed(N) in(ns) out(ns) level(ns) flow(l) angle(N) link+ link-; then the capacities if caps is None. min c x, A x = b (equalities), A2 x <= 0 (only free capacities), lo <= x <= up"""
    load, a = weather(y); kg, ks = G['k'].copy().astype(float), S['k'].copy().astype(float)
    if caps is not None: kg[fg] = caps[:fg.sum()]; ks[fs] = caps[fg.sum():]
    nl, nk = len(l0), len(k0); n = ng+N+3*ns+nl+N+2*nk; o = np.cumsum([0, ng, N, ns, ns, ns, nl, N, nk, nk]); I = sp.identity(T, format='csr'); C1 = lambda r, v, m: sp.coo_matrix((v, (r, range(len(r)))), (N, m)); one = np.ones
    link_eta = L['link_eta']; bal = sp.hstack([C1(gb, one(ng), ng), sp.identity(N), C1(sb, -one(ns), ns), C1(sb, one(ns), ns), sp.coo_matrix((N, ns)), C1(l1, one(nl), nl)-C1(l0, one(nl), nl), sp.coo_matrix((N, N)), C1(k1, link_eta, nk)-C1(k0, one(nk), nk), C1(k0, link_eta, nk)-C1(k1, one(nk), nk)])
    kvl = sp.lil_matrix((nl, n)); inc = (sp.coo_matrix((L['line_b'], (range(nl), l0)), (nl, N))-sp.coo_matrix((L['line_b'], (range(nl), l1)), (nl, N))); kvl = sp.hstack([sp.coo_matrix((nl, o[5])), sp.identity(nl), -inc, sp.coo_matrix((nl, 2*nk))])
    ein, eout = S['eta_in'].astype(float), np.maximum(S['eta_out'].astype(float), 1e-9); now = sp.hstack([sp.coo_matrix((ns, o[2])), sp.diags(-dt*ein), sp.diags(dt/eout), -sp.identity(ns), sp.coo_matrix((ns, n-o[5]))]); prev = sp.hstack([sp.coo_matrix((ns, o[4])), sp.identity(ns), sp.coo_matrix((ns, n-o[5]))])      # level(t-1) + dt (eta in - out / eta + inflow) - level(t) >= 0: spilling is free
    back = sp.csr_matrix((np.ones(T), (range(T), [(t-1) % T for t in range(T)])), (T, T)); A = sp.vstack([sp.kron(I, bal), sp.kron(I, kvl), sp.kron(I, now)+sp.kron(back, prev)]).tocsc()
    rlo = np.r_[load.T.ravel(), np.zeros(T*nl), np.tile(-dt*S['inflow']*ks, T)]; rup = np.r_[load.T.ravel(), np.zeros(T*nl), np.full(T*ns, np.inf)]; hyd = sc == 'hydro'
    c = np.tile(np.r_[G['mc'], np.full(N, VOLL), S['mc'], S['mc'], np.zeros(ns+nl+N+2*nk)], T)*dt/1e6; up = np.empty((T, n)); lo = np.zeros((T, n)); up[:,:ng] = (a*kg[:,None]).T; up[:,o[1]:o[2]] = load.T; up[:,o[2]:o[3]] = np.where(hyd, 0, ks); up[:,o[3]:o[4]] = ks; up[:,o[4]:o[5]] = ks*S['hours']; up[:,o[5]:o[6]] = L['line_s']; lo[:,o[5]:o[6]] = -L['line_s']; up[:,o[6]:o[7]] = BIG; lo[:,o[6]:o[7]] = -BIG; up[:,o[7]:] = np.r_[L['link_cap'], L['link_cap']]; up[:,o[6]] = lo[:,o[6]] = 0
    if caps is not None: return c, A, rlo, rup, lo.ravel(), up.ravel(), a, load
    # free capacities: columns at the end, g <= a k, in, out <= k, level <= hours k (inflow only at fixed stores)
    nf, mf = fg.sum(), fs.sum(); fi, si = np.where(fg)[0], np.where(fs)[0]; rows = []; at = lambda off: (np.arange(T)[:,None]*n+off[None]).ravel()
    for off, cap, f in ((fi, np.arange(nf), a[fi].T), (o[2]+si, nf+np.arange(mf), np.ones((T, mf))), (o[3]+si, nf+np.arange(mf), np.ones((T, mf))), (o[4]+si, nf+np.arange(mf), np.tile(S['hours'][si], (T, 1)))):
        m = T*len(off); rows.append(sp.csr_matrix((np.ones(m), (range(m), at(off))), (m, n*T+nf+mf))-sp.csr_matrix((f.ravel(), (range(m), n*T+np.tile(cap, T))), (m, n*T+nf+mf))); up.ravel()[at(off)] = np.inf
    B = sp.vstack([sp.hstack([A, sp.csc_matrix((A.shape[0], nf+mf))])]+rows).tocsc(); q = B.shape[0]-A.shape[0]
    return np.r_[c, capcost], B, np.r_[rlo, np.full(q, -np.inf)], np.r_[rup, np.zeros(q)], np.r_[lo.ravel(), np.zeros(nf+mf)], np.r_[up.ravel(), caphi], a, load
def solve(p, threads=2):
    import highspy; c, A, rl, ru, lo, up = p[:6]; M = highspy.HighsLp(); M.num_col_, M.num_row_ = A.shape[1], A.shape[0]; M.col_cost_, M.col_lower_, M.col_upper_, M.row_lower_, M.row_upper_ = c, lo, up, rl, ru; M.a_matrix_.format_ = highspy.MatrixFormat.kColwise; M.a_matrix_.start_, M.a_matrix_.index_, M.a_matrix_.value_ = A.indptr, A.indices, A.data
    H = highspy.Highs(); [H.setOptionValue(*z) for z in (('output_flag', False), ('solver', 'ipm'), ('run_crossover', 'off'), ('threads', threads), ('ipm_optimality_tolerance', 1e-6))]; H.passModel(M); t = time.time(); H.run(); s = H.getSolution(); return H.modelStatusToString(H.getModelStatus()), np.array(s.col_value), np.array(s.row_dual), H.getInfo().objective_function_value, time.time()-t
def bound(yd, p):      # lower bound of the program p from any prices yd: sum over rows and boxes; valid whatever yd is
    c, A, rl, ru, lo, up = p[:6]; yd = np.where(np.isinf(ru), np.maximum(yd, 0), yd); d = c-A.T@yd; return float(yd@rl+np.where(d > 0, d*lo, d*up).sum())
if __name__ == '__main__':
    mode = sys.argv[1]
    if mode in ('best', 'fixed'):
        y, out = int(sys.argv[2]), sys.argv[3]; os.makedirs(out, exist_ok=True); caps = np.load(sys.argv[4]) if mode == 'fixed' else None; p = program(y, caps); st, x, yd, obj, sec = solve(p); n = (len(p[0])-(0 if caps is not None else len(capcost)))//T; X = x[:n*T].reshape(T, n); shed = X[:,ng:ng+N].sum()*dt/1e6; gas = X[:,np.where(gc == 'gas')[0]].sum()*dt/1e6
        k = x[n*T:] if caps is None else caps; print(f"{mode} {y} {st} {sec:.0f} s: cost {obj:.1f} million EUR, of it capital {(capcost@k if caps is None else 0):.1f}; gas {gas:.1f} TWh, not served {shed:.4f} TWh; bound from its own prices {bound(yd, p):.1f}", flush=True)
        np.savez(f"{out}/{'best' if caps is None else sys.argv[5]}_{y}.npz", cost=obj, caps=k, prices=yd, shed=shed, gas=gas, status=st, served=X[:,ng:ng+N].sum(1), load=p[7], avail=p[6])
    if mode == 'caps':
        out = sys.argv[2]; R = {y: np.load(f'{out}/best_{y}.npz') for y in years}; C = np.array([float(R[y]['cost']) for y in years]); X = np.array([R[y]['caps'] for y in years]); np.save(f'{out}/mean.npy', X.mean(0)); np.save(f'{out}/mild.npy', X[C.argmin()]); np.save(f'{out}/hard.npy', X[C.argmax()]); names = np.r_[gc[fg], sc[fs]]
        print('mildest', years[C.argmin()], 'hardest', years[C.argmax()], {str(k): [round(float(v[names == k].sum()/1e3), 1) for v in (X.mean(0), X[C.argmin()], X[C.argmax()])] for k in np.unique(names)}, 'GW: mean, mild, hard')
    if mode == 'score':
        out = sys.argv[2]; refs = [r for r in ('mean', 'mild', 'hard') if os.path.exists(f'{out}/{r}_{years[-1]}.npz')]; C = np.array([float(np.load(f'{out}/best_{y}.npz')['cost']) for y in years]); rank = lambda a: np.argsort(np.argsort(a)); cc = lambda a, b: np.corrcoef(a, b)[0, 1]; Y = range(len(years)); Q = {}
        print(f"total cost, system for the year alone: mean {C.mean()/1e3:.2f}, sd {C.std(ddof=1)/1e3:.2f} billion EUR ({100*C.std(ddof=1)/C.mean():.1f} %), lowest {years[C.argmin()]}, highest {years[C.argmax()]}")
        for r in refs:
            Z = [np.load(f'{out}/{r}_{y}.npz') for y in years]; q = Q[r] = np.array([float(z['cost']) for z in Z]); shed = np.array([float(z['shed']) for z in Z])*VOLL; k = Z[0]['caps']; kg = G['k'].astype(float).copy(); kg[fg] = k[:fg.sum()]; ren = np.isin(gc, ('onwind', 'offwind', 'solar', 'ror'))
            rl = np.array([(z['load'].sum(0)-(z['avail'][ren]*kg[ren][:,None]).sum(0))/1e3 for z in Z]); worst = lambda m: np.array([np.convolve(np.r_[a, a[:m-1]], np.ones(m)/m, 'valid').max() for a in rl])
            print(f"\nreference {r}: dispatch cost mean {q.mean()/1e3:.2f}, sd {q.std(ddof=1)/1e3:.2f} billion EUR ({100*q.std(ddof=1)/q.mean():.1f} %); of it load not served: mean {shed.mean()/1e3:.2f}, most {shed.max()/1e3:.2f} ({years[shed.argmax()]}), share of the variance with the rest {cc(shed, q)**2:.2f}; most expensive {[years[i] for i in np.argsort(-q)[:4]]}, cheapest {[years[i] for i in np.argsort(q)[:3]]}")
            print(f"  correlation with the total cost {cc(q, C):.2f} (ranks {cc(rank(q), rank(C)):.2f})"); ind = {'mean residual load': rl.mean(1), 'mean of its positive part': np.maximum(rl, 0).mean(1), 'worst day': worst(1), 'worst 10 days': worst(10), 'worst 30 days': worst(30)}
            for n, v in ind.items(): print(f"  indicator {n:26s} correlation {cc(v, q):+.2f}, ranks {cc(rank(v), rank(q)):+.2f}; error left {100*np.sqrt(1-cc(v, q)**2):.0f} % of the sd")
            P = [program(y, k) for y in years]; W = np.array([[bound(Z[i]['prices'], P[j]) for j in Y] for i in Y]); own = np.diag(W)/q; W0 = W.copy(); np.fill_diagonal(W0, -np.inf); best = W0.max(0); np.fill_diagonal(W0, np.nan); mid = np.nanmean(W0, 0)
            print(f"  prices of the year itself reach {own.min():.4f} to {own.max():.4f} of the cost. Best of the other 21: median {np.median(best/q):.3f}, lowest {(best/q).min():.3f}, correlation {cc(best, q):.2f}, ranks {cc(rank(best), rank(q)):.2f}; mean of the 21 bounds: correlation {cc(mid, q):.2f}, ranks {cc(rank(mid), rank(q)):.2f}"); assert (W <= q[None]*(1+1e-3)).all(), 'a bound above the cost'
            for m in (3, 7, 14): rng = np.random.default_rng(1); a = [(lambda s, j: np.c_[W[np.ix_(s, j)].max(0), q[j]])(s := rng.choice(22, m, replace=False), np.setdiff1d(Y, s)) for _ in range(40)]; print(f"    with the prices of {m} years: correlation on the rest {np.mean([cc(*x.T) for x in a]):.2f}, median bound {np.mean([np.median(x[:,0]/x[:,1]) for x in a]):.3f}")
            for lam in (.5, 1, 2): w = np.exp(lam*(q-q.mean())/q.std()); w /= w.sum(); print(f"    weights e^({lam} score in sd): mean cost up by {(w@q-q.mean())/q.std():.2f} sd, worth {1/(w**2).sum():.1f} of 22 years, largest weight {w.max():.2f}")
        for a in refs:
            for b in refs:
                if a < b: print(f"references {a} and {b}: correlation {cc(Q[a], Q[b]):.2f}, ranks {cc(rank(Q[a]), rank(Q[b])):.2f}")
