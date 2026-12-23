# 15. How many sweeps per capacity step, and the score along the response

2026-12-23. Two open points of [14](14_capacity_chain.md): a convergence theorem with constants for the capacity step on top of a dispatch that never quite relaxes, and the score computed along the dispatch's own response.
Status: Theorem 13 and Prop. 14 proved here; read by nobody else. Checks: `scripts/check_lag_theorem.py` (34 cases, 35 s), `scripts/check_response_score.py` (2 s, reads four recorded 40-node states).

**In short.**
- **Theorem 13.** The capacities forget their start as fast as the ideal chain does. What remains is an error made of three measurable factors: how far one capacity step throws the dispatch off, how much of that the sweeps remove, and how strongly the score fluctuates. It holds for discrete steps, kinks and any dispatch sampler with a known rate.
- The bound gives a **number of sweeps per relaxation time of the capacities** in which neither the step size nor the temperature ratio appears.
- **Prop. 14.** Averaging the score over a line that the sampler draws from anyway keeps it unbiased and never makes it noisier. The normaliser of an exact line draw already contains it.
- At 40 nodes the score in use for a gas unit has, from one state, a noise of 2.3 times the unit's capital cost. Averaged over the unit's own line: 0.01 for the median unit, 0.07 at the 90 % quantile. *Gas is hardly ever scarce in these states*; near the optimum the gain will be smaller.
- With the exact response there is no error at all, however few the sweeps.

## 15.1 The scheme
Capacities $k\in\mathbb R^d$ in coordinates in which the metric of the step is the identity, reflected at a box. $V=\beta_kG$ ($G$ capital plus free energy), $r=\beta_k/\beta_v$. The dispatch is written in coordinates $u$ that the following map keeps when $k$ moves; $\pi_k$ is its law at fixed $k$. One step:
$$k'=k-\eta\,(\nabla V(k)+r\,s(k,u))+\sqrt{2\eta}\,\xi,\qquad\text{then } n \text{ sweeps of } u \text{ at } k' .$$
$s$ is the error of the sampled score, $\mathbb E_{\pi_k}s=0$.

**Assumptions**
1. $m\le\nabla^2V\le L$ with $m>0$, and $\eta L\le1$.
2. The $n$ sweeps shrink the relative entropy to $\pi_{k'}$ by a factor $q<1$. (Theorem 1 provides this, for smooth costs. For hard limits it is **not** available: Theorem 7 contracts the variance over a round, and no such contraction of the entropy exists; Theorems 8 and 11 contract the entropy only inside a round. See §15.6.)
3. $s$ is sub-Gaussian under every $\pi_k$: $\log\mathbb E\,e^{\langle x,s\rangle}\le\sigma^2|x|^2/2$. And $\eta r^2|s|^2\le\frac12$.
4. The range of $u$ does not depend on $k$.

**Quantities of the run**
- $J=\mathbb E[\log\pi_k(u)-\log\pi_{k'}(u)]$, the *jump*: how much less probable the followed dispatch is after the capacity step. It is what the following map is responsible for.
- $H$: relative entropy of the dispatch to $\pi_k$, averaged over $k$, when the score is taken. $B$: root mean square of $b(k)=\mathbb E[s\mid k]$, the systematic error of the score.
- $F$: bound on the Frobenius norm of $\mathrm{Cov}(s\mid k)$. $S=\mathbb E|s|^2$.

## 15.2 The theorem
**Theorem 13.** Let $\rho$ be the stationary law of the ideal chain (same step, exact scores). Then after $N$ steps, with suprema over the run,
$$\text{(i)}\ \ H\le q^NH_0+\frac q{1-q}\Big(J+\frac{\eta r^2S}4\Big),\qquad\text{(ii)}\ \ B\le\sigma\sqrt{2H},$$
$$\text{(iii)}\ \ \sqrt m\,W_2(k_N,\rho)\le(1-\eta m)^N\sqrt m\,W_2(k_0,\rho)+\frac{rB}{\sqrt m}+0.85\,\eta r^2F .$$
$1/\sqrt m$ bounds the thermal width of a capacity, so (iii) measures the error in widths.

*Proof.*
(i) Let $P$ be the law of $(k,k',u)$ in a step and $\hat K(k'|k)$ the ideal step. Compare $P$ with $R=\mu(k)\hat K(k'|k)\,\pi_{k'}(u)$. By the chain rule the entropy of $u$ given $k'$ is at most
$$\mathrm{KL}(P|R)=\underbrace{\mathbb E\log\tfrac{\mu(u|k)}{\pi_k(u)}}_{H}+\underbrace{\mathbb E\log\tfrac{\pi_k(u)}{\pi_{k'}(u)}}_{J}+\underbrace{\mathbb E\log\tfrac{K(k'|k,u)}{\hat K(k'|k)}}_{\le\ |\eta rs|^2/4\eta}.$$
Reflection only lowers the last term. The sweeps multiply by $q$. Iterate.
(ii) Gibbs' variational formula: $\langle x,b\rangle\le\mathrm{KL}(\mu(\cdot|k)|\pi_k)+\sigma^2|x|^2/2$ for all $x$; optimise over $x$, average over $k$.
(iii) Couple $k_N$ and the ideal chain optimally, afresh in every step, and draw $u$ given $k_N$ only. The drift contracts distances by $1-\eta m$; the systematic error adds at most $\eta rB$. What remains is centred noise $X=\eta r(s-b)$ added to the Gaussian. Its distance to the bare Gaussian is second order: by Talagrand's inequality and $e^x\le1+x+0.72x^2$ for $x\le1$,
$$W_2^2\le4\eta\,\mathrm{KL}\le4\eta\,\big(\mathbb E\,e^{\langle X,X'\rangle/2\eta}-1\big)\le0.72\,\eta^3r^4F^2=:\delta^2 .$$
This displacement has mean zero given both chains, so it adds in squares: $W_{N+1}^2\le((1-\eta m)W_N+\eta rB)^2+\delta^2$. Hence $W_N\le(1-\eta m)^NW_0+rB/m+\delta/\sqrt{\eta m}$. $\square$

**Remarks**
- *Size of the jump.* Let $s'=-\partial_k\log\pi_k(u)$ be the score that belongs to the following map, with constant $\sigma'$. For a relaxed dispatch $J\le\frac12\sigma'^2\,\mathbb E|k'-k|^2$, about $\eta\sigma'^2$ per capacity. Better following lowers $J$, a better score lowers $\sigma$. **These are two separate levers.**
- *No $N$ or $T$ appears by itself.* $J$ and the squared error both add up over the capacities.
- *Not strongly convex.* In continuous time the same argument works with entropies, and a log-Sobolev constant of $\rho_K$ replaces $m$; for a convex cost on a box one exists. Only sketched.
- *Not covered:* moving weather; several optima (13); the discretisation error of the ideal chain itself.

## 15.3 What it says about sweeps
Let the sweeps relax the dispatch in $\tau$ sweeps, $q=e^{-n/\tau}$, so $q/(1-q)\le\tau/n$. For an error of $\epsilon$ widths it is enough that
$$n\ \ge\ \frac{2\tau J}{\epsilon^2}\cdot\frac{r^2\sigma^2}m .$$
For a quadratic cost with stiffness $S_0$ when relaxed and $a$ when held (14 §14.3), $r\sigma^2/m=(a-S_0)/S_0=:R_s$ and $J\approx\eta m R_f/r$, $R_f$ the same ratio for the following map. The number of sweeps in one relaxation time $1/(\eta m)$ of the capacities is then
$$\boxed{\ \frac n{\eta m}\ \ge\ \frac{2\,\tau\,R_s\,R_f}{\epsilon^2}\ }$$
- **Step size and temperature ratio cancel.** Smaller steps with fewer sweeps each cost the same. What counts are the two ratios.
- Left out in the box: the term $\eta r^2S/4$ of (i), which adds $r^2R_s/4$ to $R_f$. It is tiny, but not zero for exact following with the held score.
- The lower limit is one sweep per step and $\eta L\le1$.
- **The bound is pessimistic.** For quadratic costs the true error is of second order (Prop. 12). It is a guarantee and a ranking of the levers, not a design number.

**Check** (one unit, load, priced violations, on a grid; $r=0.1$ and $0.01$; steps from 0.3 to 3 MW; $q=0.5$ to $0.01$). All inequalities hold in all 34 cases (in 10 of them the condition on the step in assumption 1 or 3 fails). The measured distance is mostly 10 to 100 times below (iii) with the measured $B$, and 70 to several thousand times below everything put together: $m$ is the smallest curvature, and (ii) is a worst case. At $r=0.1$, steps of 1 MW, $q=0.5$:

| dispatch follows | score | jump $J$ | distance in widths |
|---|---|---|---|
| held | held | 0.48 | 0.11 |
| 80 % | held | 0.029 | 0.018 |
| exactly | held | 0 | 0.003 |
| held | along the response | 0.80 | $<10^{-12}$ |
| exactly | along the response | 0 | $<10^{-12}$ |

## 15.4 The score along the response
Take a direction $d$ in the dispatch, say "gas unit up, partner down". Fix everything off the line; $Z_d(k)$ is the integral of $e^{-\beta_vC}$ along the line within its limits.

**Proposition 14.** Let $s_d=\partial_k\log Z_d(k)$.
(a) If $d$ moves every hard limit that contains $k$, then $\mathbb E\,s_d=\partial_k\log Z(k)$. The same for every mixture of such directions whose weights do not depend on the state. For a capacity that bounds many steps: one line per step, and the sum.
(b) $\mathrm{Var}\,s_d\le\mathrm{Var}\,s$ for every unbiased score $s$ that lets the dispatch react along $d$ only. The same with a block of coordinates for the line; the larger the block, the smaller the variance. For the whole dispatch it is 0.
(c) If the dispatch follows by keeping its quantile on the line, its score $s'$ is $-(s_d-\mathbb E s_d)$: jump and noise shrink together.

*Proof.* (a) $Z=\int Z_d\,dx_\perp$; differentiate. If a limit contains $k$ but is not moved by $d$, the range of $x_\perp$ depends on $k$ and its share is missing; hence the condition. (b) Along the line the divergence theorem gives $\mathbb E[s\mid\text{line}]=s_d$, so $s_d$ is a conditional mean of $s$ (Rao–Blackwell). (c) In the coordinates ($x_\perp$, quantile), $\pi_k=Z_d(x_\perp,k)/Z(k)$. $\square$

**What it is in practice**
- *A unit with a limit, $p\le k$:* $s_d$ is the density of the line's law at $p=k$, and 0 if the line ends somewhere else. For a price difference $\lambda$ (per MW, times $\beta_v\Delta t$) and a line of length $\ell$: $\lambda/(1-e^{-\lambda\ell})$. An exact line draw computes the normaliser anyway.
- *Wind, solar, stores:* average the price of the node's balance over the line of the gas unit there. With $f$ the density on that line,
$$\mathbb E[\text{price}\mid\text{line}]=c_{\rm gas}+\frac{f(k)-f(0)}{\beta_v\Delta t}:$$
the cost of the price-setting unit, plus a scarcity rent, minus an idle rent. The score in use sees 3 000 or $-5$ instead.
- *Steps add up:* lines within one step do not interact between steps, so the yearly score is the sum. Cost $O(TN)$ for a fixed number of local lines per unit.

**Why the score in use is noisy.** It moves the output with the capacity in *every* step the unit runs, and each of them contributes $\pm$ the penalty of the balance. The value of the capacity comes only from the few steps at the limit.

**Example** (one node, unit and dearer partner, by quadrature; all means agree):

| situation | sd, score in use | own line (balance reacts) | with the partner (partner reacts) |
|---|---|---|---|
| unit not needed in full | 0.34–0.54 | 0 | $<10^{-4}$ |
| unit full, partner sets the price (mean 0.029) | 0.63 | 0.11 | $<10^{-4}$ |
| everything full, load unserved (mean 2.8) | 0.0005 | 0 | *unbounded* |

- **No single direction is good everywhere.** In the last row the partner has no room; the line is short, $1/\ell$ is large and its variance diverges logarithmically. The balance is the right partner there.
- Choosing the better line *per step*, not per state, reduces the variance of the year in this example 660-fold; the own line alone 54-fold.
- The choice must not look at the current state, or (a) fails. Take it from earlier steps of another replica, or freeze it after warm-up.

**On the 40-node model** (four chains of H31, 40 gas units, a year; in units of the capital cost of 43 900 €/MW a):

| | median unit | 90 % quantile |
|---|---|---|
| mean of the score | 0.008 | 0.05 |
| noise of the score in use, one state | **2.3** | 2.6 |
| own line, spread between the chains | **0.01** | 0.07 |

- The first noise is exact, given the lines. The second rests on four chains.
- In these runs the capacities are fixed and gas is almost never scarce. At an optimum the mean is 1 and comes from a few scarce steps; there the own line keeps noise from the neighbours (last table: 0.11 against a mean of 0.029 per step). The factor will be smaller; how much smaller is not known.
- *Consequence for the temperature* (Prop. 13): with the default step ($\varepsilon=0.02$) a noise of 2.3 raises the capacity temperature of a 6 GW unit by a factor of 1.6, for one replica and one state per step. The project's noise ceiling prevents this by shortening the step. A quieter score lifts the ceiling.

## 15.5 What follows
1. **The score first, then following.** The score along the own line changes no move and has a deterministic test: equal mean of both scores on the line (here to $10^{-13}$). It can be computed beside the present one in any run and compared before it is used.
2. Then a partner per unit and step: a gas unit of the same price region with room.
3. Then following along the same lines: after a capacity step the unit keeps its quantile. It needs the lines only where the unit is near its limit.

## 15.6 Open
1. The gain near an optimum, where units are scarce: needs states from a run with moving capacities.
2. $\sigma$ in the theorem is a worst-case constant, larger than the standard deviation when the score comes from rare events.
3. Several units sharing a partner: following one capacity after the other is covered (the jumps add), all at once is not worked out.
4. Weather that moves as well.
5. **The link to the dispatch theorems.** Theorem 13 needs a contraction of the relative entropy, Theorem 7 gives one of the variance. An entropy version of Theorem 7 does not exist, for any $b,k>0$: a round enlarges a tiny distance $\epsilon$ to a limit by a bounded random factor only, so a start at distance $\epsilon$ keeps the share $1-O(1/\log\frac1\epsilon)$ of its entropy ([reviews/01](reviews/01_proof_check.md), problem 4). Left: Theorem 13 with the $\chi^2$ distance, where the jump has to be bounded in that distance too, or with a contraction only for laws of bounded density. Until then there is no single theorem for capacities and dispatch with hard limits.
6. With hard limits assumption 4 excludes following at fixed output: a unit at its limit has no state left when $k$ falls. Fixed utilisation or fixed quantile are fine.
