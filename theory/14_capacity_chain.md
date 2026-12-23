# 14. The capacity chain: does the Langevin step mix?

2026-12-23. The project owner asked whether the capacity dynamics of the present sampler, a Langevin step, can be studied mathematically for its mixing.
Status: yes. Theorem 12 combines a known theorem with two lines of proof; Prop. 12 is an exact calculation for quadratic costs. Read by nobody else. Checks: `scripts/check_langevin.py` (3 s). The project's own analysis of the step is [../docs/replica_adaptation.md](../docs/replica_adaptation.md); where they overlap, they agree.

**In short.**
- The step is a known scheme: **capacities and dispatch move along one and the same cost, at two temperatures**. Molecular dynamics calls it temperature-accelerated dynamics, and there is a convergence theorem.
- **With a relaxed dispatch the capacity chain is the easy half.** For a convex cost its relaxation time is the square of the widest valley over the square of the step, up to a factor $\log N$. The number of time steps $T$ does not enter.
- That number, applied to the solar capacity that moves between two nodes at 40 nodes, gives about 2 000 steps. Campaign H28 measured 1 930.
- **The danger is the dispatch that lags behind.** What decides is how it follows a capacity step. If it is held, the relevant stiffness is that of 12 §12.4, larger by orders of magnitude.

## 14.1 What the step is
Let $U(k,v)=K(k)+C(k,v)$, capital plus operating cost. With $r=\beta_k/\beta_v$ the drift of the capacities is $-\beta_k\partial_kK-r\beta_v\partial_kC=-\beta_k\,\partial_kU$. So
$$dk=-\eta\,\beta_k\,\partial_kU\,dt+\sqrt{2\eta}\,dB,\qquad v:\ \text{any sampler of }e^{-\beta_vU(k,\cdot)} .$$
Both follow $U$, the dispatch at $1/\beta_v$, the capacities at $1/\beta_k=1000/\beta_v$. For infinitely fast dispatch the capacities see the free energy and sample $\rho_K\propto e^{-\beta_k(K+F)}$, as intended.

**Known** (Stoltz, Vanden-Eijnden 2018): for a smooth cost on a compact domain and a dispatch that is fast enough, the pair converges exponentially, at a rate as close as one likes to that of the ideal capacity chain (Theorem 2), and the error of the stationary law is linear in the ratio of the two speeds (Theorem 3).
*What is missing for us:* "fast enough" is not quantified, and it contains the factor $\beta_v/\beta_k-1\approx1000$; our cost has kinks; steps are discrete; the weather moves too.

## 14.2 The ideal chain
**Theorem 12.** Let $\rho_K\propto e^{-\beta_kG}$ with $G$ convex on a box in $d$ dimensions, and let the capacities diffuse with a constant metric $P$ and exact scores. Then, with a universal constant $C$ (for $d=1$ read $\log d$ as 1),
$$\lambda_{\max}(P^{-1}\mathrm{Cov}\,k)\ \le\ t_{\rm rel}\ \le\ C\log d\ \lambda_{\max}(P^{-1}\mathrm{Cov}\,k).$$

*Proof.* The Dirichlet form is $\mathbb E\langle P\nabla f,\nabla f\rangle$. Below: linear $f$. Above: Klartag 2023 (Theorem 1.2) gives $\mathrm{Var}f\le C\log d\;\mathbb E|\nabla f|^2$ for log-concave laws with covariance 1. Transform linearly: $\mathrm{Var}f\le C\log d\;\mathbb E\langle\mathrm{Cov}\,\nabla f,\nabla f\rangle\le C\log d\,\lambda_{\max}(P^{-1}\mathrm{Cov})\,\mathbb E\langle P\nabla f,\nabla f\rangle$. $\square$

- **When is $G$ convex?** With the physical reference measure and fixed impedances (04 §4.5; 13 §13.7), for any average over weather years. Not with the utilisation measure. With following impedances only if the cost happens to be convex.
- **No $T$.** $G$ is in euros per year; finer steps leave it as it is.
- *The step as built* works in $w=\log(k+\kappa)$, that is with $P(k)=\mathrm{diag}(k_i+\kappa_i)^2$. The lower bound holds for every $f$: $t_{\rm rel}\ge\mathrm{Var}f/\mathbb E\langle P\nabla f,\nabla f\rangle$. For the upper one use $P(k)\succeq\mathrm{diag}(\kappa_i^2)$, which is pessimistic for large units.
- *The best metric is the covariance itself.* Then $t_{\rm rel}\le C\log d$. A step that knows the flat directions relaxes in logarithmic time.

**Comparison with a measurement.** At 40 nodes the slowest contrast is a block of solar capacity that sits at one of two nodes and has to cross $L=3.5$ to $4.5$ in $w$ with steps of $\sqrt{2\eta}\approx0.04$ (E43). Free diffusion over a flat stretch relaxes in $L^2/(\pi^2\eta)$ steps: **1 550 to 2 560, for $L=4$ 2 030. Measured: 1 930, interval 650 to 5 570** (E45, H28). Not fitted, but the interval is wide. So this valley is simply long; there is no sign of a barrier.

## 14.3 The lag of the dispatch, exactly
Quadratic cost $\frac12(ak^2+2bkv+dv^2)$. $S=a-b^2/d$ is the stiffness the capacity should feel, with relaxed dispatch; $a$ is the stiffness with the dispatch held. After a capacity step $\delta$ let the dispatch follow by $W\delta$, and put
$$A=a+bW,\qquad\varepsilon=\frac{\text{rate of the capacity at stiffness }A}{\text{rate of the dispatch}} .$$

**Proposition 12.** The stationary variance of the capacity is
$$\frac{\mathrm{Var}\,k}{\text{ideal}}=1+\frac{\varepsilon}{1+\varepsilon}\cdot\frac{(S-A)+r\,(a-S)}{A}.$$
*Proof.* Lyapunov equation of the pair $(k,\,v-Wk)$. $\square$ (Checked on 2 000 random cases, error $5\cdot10^{-12}$.)

| the dispatch | $A$ | effect of a finite speed |
|---|---|---|
| is held | $a\gg S$ | the spread **shrinks**, by up to the factor $S/a$, and $\varepsilon$ counts the large stiffness $a$ |
| follows exactly, $W=-b/d$ | $S$ | widens by $r\,\varepsilon\,(a-S)/S$: a factor $r=10^{-3}$ smaller |
| follows too far, so that the score does not react at first | $0$ | widens by the capacity's rate at $S$ over the dispatch's rate; this is the "stale score" of replica_adaptation.md §1.2 |

- With several dispatch coordinates and $W=0$, to first order: $-\eta\beta_k(1-r)\,|D^{-1}B|^2/\text{rate}$. $|D^{-1}B|^2$ is the sum of the squared responses of all steps to one MW.
- How large $a/S$ is: with hard limits the ratio of 12 §12.4, $10^4$ to $10^5$ for a base unit there. Limits are not quadratic, so that is an indication only.
- **So following is not a refinement but the condition for the scheme to work with a few sweeps per step.** The weights are those of 12 §12.4: scarce steps follow fully, idle ones not at all.

**Limits make the lag one-sided.** Take a gas unit at a price gap of 100 €/MWh, violations priced at 3 000, output held. After a step *down*, all scarce steps violate the limit, and the score is 30 times the capital cost; after a step *up* it is 0 instead of 1. The mean over both signs is +13 to +14 capital costs for steps of 30 MW or more, before any sweep. The error does not average out: it is a push towards more capacity.
- E32 found such an offset for gas (+0.5 to +1 after repair), there caused by the steps of the renewables. The mechanism, a one-sided price, is the same. Whether the unit's own step contributes in later runs is not known.
- Today dispatchable units follow with *fixed output*, that is $W=0$.

## 14.4 Noise
**Proposition 13.** If the score has noise with summed autocovariance $\Sigma$, the temperature of the capacities is raised by the factor $1+\frac\eta2r^2\Sigma$ (small steps). The project knows this (replica_adaptation.md §1.2); checked here to $5\cdot10^{-3}$.

**Any response gives an unbiased score.** For every field $W(v)$ that respects the limits
$$\partial_k\log Z=\mathbb E_\pi\big[-\beta_v(\partial_kC+W\cdot\partial_vC)+\mathrm{div}_vW\big].$$
So one may choose the $W$ with the least noise. Today the extra output meets a balance whose partners do not move, and is priced at 3 000 or at $-5$ €/MWh; the true price appears only on average over many sweeps. Along the response, unit up and partner down, the score is the price difference itself in every scarce step.
- Estimate for a gas unit with 18 scarce steps: standard deviation 1.26 times the mean for one state with the output held, close to 0 along the response.
- The same field $W$ removes the lag (§14.3) and the noise. It is the direction of 10, Theorem 11.

## 14.5 What follows
1. **Mixing of the capacities is a question of the widest flat direction, not of $T$.** What helps is a step that is long along the valleys: pairs of nodes at fixed total (`langevin_pair_eta`), or the empirical covariance as metric. The pair step has a bias at large steps (E43); an accept test needs $F$, which is not available, so the step size stays limited by the stiff directions.
2. **Total cost of a sample:** (relaxation time of the capacities in steps) × (sweeps per step) × $O(TN)$. The first factor has no $T$ and at best a $\log N$; the second is bounded if the dispatch follows and its relaxation is.
3. The scores along the response are the most promising change that the theory suggests. Not built; worked out and checked on small examples and recorded states in [15](15_lag_theorem.md) §15.4.

## 14.6 Open
1. ~~A version of the convergence theorem with explicit constants for a convex cost with kinks.~~ Done: [15](15_lag_theorem.md), Theorem 13.
2. How the widest valley grows with $N$ in the metric of the step.
3. The discretisation error per capacity: Chen, Cheng, Niles-Weed, Weare 2024 (in the literature folder) bound it per coordinate when interactions are sparse. Capacities interact through prices, which is not sparse.
4. Moving weather: a third speed.
