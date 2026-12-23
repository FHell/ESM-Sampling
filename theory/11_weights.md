# 11. Is the factor at the limits needed, and with which weight?

2026-12-23. The project owner asked: *how certain are we that the new density is needed?* Also: a flaw in the recommendation of [10](10_beyond_lines.md) §10.5 and its repair, and a prediction for the test E51 ([../docs/barrier_test.md](../docs/barrier_test.md)), **written before any result of E51 was known here**.
Status: proved on paper where marked, read by nobody else. The numbers of §11.2 and §11.4 are closed formulas evaluated once, without a script in the repository; §11.5 is a computation on sampled states.

**In short.**
- **Not shown to be needed.** The factor $\prod_au_a^b$ is what makes the proof work (08, Theorem 7). Nothing shows that the dispatch is slow without it.
- **$b=2$ on every limit is wrong for stores.** Level limits repeat at every step; together they pin the seasonal level, the more the finer the time steps.
- **Repair:** a weight $b_a$ per limit. Theorem 7 holds unchanged for any positive weights (§11.3), **the count of line draws (Theorem 8) does not**: it grows with one over the smallest weight. The recommendation $2/T$ on level limits **failed in E51** (§11.4, Outcome).
- **Evidence from the 40-node run (§11.5):** for the seasonal contrasts, gas, dump and cost the present density leaves the rounds at most a few times slower than $b=2$. Only the mean level of the hydro stores would be slow, and for that a plain extra draw exists.
- **E51 has run the new method with $b=0$:** on one node it needs no more passes at 4 096 steps than at 64, once each store's level is shifted as a whole and its energy exchanged between random pairs of steps (§11.4, Outcome).

## 11.1 The evidence

*For needing it:* only that the rate $1+k/b$ has no counterpart at $b=0$ (known bound $1+16mk$, useless), and that some linear programs are slow for line draws at $b=0$ (08, Theorem 9), for larger blocks too (10, Theorem 10).
*Against:*
- That counterexample is dense and cannot be laid out on a planar grid times time with a bad bound (10, Prop. 7).
- The slowness at 76 nodes has other explanations: missing exchanges within a step (07), the wrong follower across steps (09). At 40 nodes the present density mixes.
- At 40 nodes the deciding number is small for every observable but the hydro level (§11.5).
- Rounds and tree levels (10 §10.3) leave the target exactly invariant at $b=0$ too; $k>0$ is enough. Only the proved rate is missing.

*A guess, not a result:* about 3 in 4 that $b=0$ also scales with the new method, if a plain draw along the shift of a whole store level is kept (`:slevel` does this).

## 11.2 Level limits repeat

Take a store whose path over the year is short against its size $E$, so that the level can shift as a whole. With $U\in(0,1)$ the position of the path, all $T$ pairs of level limits have distances $UE$ and $(1-U)E$, and the shift has the density $[U(1-U)]^{bT}$, a Beta law with standard deviation $\frac1{2\sqrt{2bT+3}}$:

| $T$ | $b=0$ | $b=2$ on every step | total weight 2 ($b_a=2/T$) |
|---|---|---|---|
| 64 | 0.289 | 0.031 | 0.189 |
| 365 | 0.289 | 0.013 | 0.189 |
| 2 920 | 0.289 | 0.005 | 0.189 |

So with one $b$ for all limits the ensemble depends on the time resolution and closes the flat seasonal valleys. This is the extreme case; a store that fills and empties in the year is pinned less. For the hydro stores at 40 nodes see §11.5.

The other side of the same coin: at $b=0$, $\mathrm{Var}f/\mathbb E\nabla f^\top G^{-1}\nabla f=1.40\,T$ for the shift (512 at $T=365$), so rounds alone need of the order of $1.4\,kT$ steps for it. A plain line draw along the shift needs one.

## 11.3 One weight per limit

$$\pi(x)\propto e^{-\beta c\cdot x}\prod_au_a(x)^{b_a},\qquad r_a\sim\mathrm{Gamma}(k_a,\ \text{rate }u_a(x)),\qquad k_a=\kappa\,b_a .$$

**Corollary (of Theorem 7).** For any weights $b_a>0$ a round with an exact step 2 has norm at most $\frac\kappa{1+\kappa}$ on functions of mean zero: it relaxes in at most $1+\kappa$ rounds.

*Proof.* As for Theorem 7. The scores $k_a/u_a-r_a$ are independent with variance $k_a/u_a^2$, so by Bessel and the projection argument $\mathrm{Var}(g|x)\ge\nabla f^\top\big(\sum_ak_a\frac{a_aa_a^\top}{u_a^2}\big)^{-1}\nabla f=\frac1\kappa\nabla f^\top G_b^{-1}\nabla f$ with $G_b=\sum_ab_a\frac{a_aa_a^\top}{u_a^2}$. The Hessian of $-\log\pi$ is $G_b$, so $\mathrm{Var}f\le\mathbb E\nabla f^\top G_b^{-1}\nabla f\le\kappa\,\mathbb E\mathrm{Var}(g|x)$ (Brascamp and Lieb). $\square$

*Check* (`scripts/check_barrier.py`, part 1b): 16 small polytopes, 2 and 3 limits, weights 0.5 to 3, $\kappa=1,2$: largest eigenvalue 84 to 100 % of $\frac\kappa{1+\kappa}$, no violation. Two cases lie at the bound; there the coarser of the two grids exceeds it by 1 %, the finer one does not.

**Not with Theorem 8.** That theorem needs $k_a=\kappa b_a\ge C\log(m/\delta)$ at every limit, so $\kappa\ge C\log(m/\delta)/\min_ab_a$: with $2/T$ on level limits the proved count of draws is a factor $T$ larger. The loss is real for this algorithm: $T$ copies of one limit with weight $2/T$ and a parameter $k$ each act like one limit with weight 2 and parameter $kT$, and relax in $1+kT/2$ rounds. (Found by the review, [reviews/01](reviews/01_proof_check.md).)

*Not covered:* how good one pass of step 2 is where a single level limit with a small exponent $b_a(1+\kappa)$ matters, an empty or full store. The Gaussian directions are poor there.

## 11.4 Prediction for E51 ($b=2$ on all limits)

One pressed limit, exact round, integrated autocorrelation time in rounds; the last column is the factor by which a distance that is far too small grows per round:

| $b$ | $k$ | $u$ | $\log u$ | any function | growth |
|---|---|---|---|---|---|
| 0 | 2 / 4 / 8 | 3.0 / 5.0 / 9.0 | 7.3 / 13.9 / 27.0 | no bound here | $e^{0.50}$ / $e^{0.25}$ / $e^{0.12}$ |
| 1 | 2 / 4 / 8 | 2.3 / 3.7 / 6.3 | 3.5 / 6.1 / 11.3 | 5 / 9 / 17 | $e^{0.83}$ / $e^{0.45}$ / $e^{0.24}$ |
| 2 | 2 / 4 / 8 | 2.0 / 3.0 / 5.0 | 2.6 / 4.1 / 7.3 | 3 / 5 / 9 | $e^{1.08}$ / $e^{0.62}$ / $e^{0.34}$ |

1. One pass per round is enough; a second shortens the time per round by less than 15 %. The best $k$ is 2 to 4, not 8.
2. At $k=8$ with one pass: cost, gas, dump 4 to 7; slowest observable ($\log u$ of a tight limit) 7 to 12, at every size. Growth $R\le1.5$ for $T=64$ to 4 096 and $N=16$ to 1 024. Least certain: $N=1\,024$ with many lines at their limits.
3. At $b=0$, $k=8$, same algorithm: distances about 9, $\log u$ about 27, no growth in $N$ for one step; growth with $T$ exactly where a store is stiff, gone with a plain draw along the shift.
4. Arrival from far starts is not covered by Theorem 7. Starts must lie strictly inside; a distance 1 000 times too small needs about 20 rounds at $k=8$, 11 at $k=4$.

**Outcome** (E51, stages A and B, 2026-12-23; [../docs/barrier_test.md](../docs/barrier_test.md) §5; the prediction above is unchanged).
- *Item 2 holds for $b=2$ on every limit:* at $k=8$ cost 6 to 8, slowest observable 10 to 13 (predicted 7 to 12), $R\le1.3$ in $T$ and in $N$, also at $N=1\,024$.
- *Item 1:* smaller $k$ is better, as said. Whether a second pass pays was not evaluated at the larger sizes.
- *Item 3 is half wrong.* For one step the growth in $N$ stays small (46 to 87 passes, $R$ 1.9 ± 1.3), and the seasonal store grows without the draw along the shift (at least 11-fold) and not with it. **But the short store still grew with that draw**, from 67 to 329 passes: where gas sets the price at many equal steps, its energy has to be moved between distant steps, and neither the rounds nor the shift do that. $T$ random pairs of steps per round do ($R$ 1.2 at $k=2$). Conjecture A of the handover now contains them.
- *The recommendation of §11.2 is refuted:* $2/T$ on level limits is slow (τ up to 700, $R$ 22 for the short store). On such limits a weight has to be zero rather than small.

**Objections to the plan of E51** (sent before any result; (b) is adopted, (a) is prepared in the code and waits for the owner, `docs/barrier_test.md` §4). (a) No arm with $b=0$: the new method at $b=2$ is compared with the old one at $b=0$, so a pass cannot say which of the two helped. Use $\beta=\frac13\cdot2\cdot10^{-4}$ there for the same expected excess cost. The arrival identity then contains the density at the limit, $u_a(x^*)\rho_a(0)$, in place of $b\,\mathbb E\,1/u_a$. (b) The weight should be an array over the limits from the start; record the spread of the mean level of every long store at $b_a=2$ and at $2/T$.

**Line draw** of $e^{-st}\prod_a(u_a+t\,d_a)^{q_a}$: log-concave, so exact by rejection, with the mode from damped Newton steps, a constant envelope around it and exponential tails from the tangents where the log density has dropped by about 1. With one accept test instead: a Gaussian at the mode with the curvature there, widened by about 10 %, as an independence step. That is exact only if mode and curvature do not depend on the present point, so Newton must run to convergence.
**Order of elimination** for a year: inside a step first (shed or dump, units, charge, discharge and spill at their node; then angles by nested dissection; links last), then store levels by bisection in time with two cuts first, as counted in `scripts/count_factor.py`. Alternate up and down the tree.

## 11.5 The number from the existing 40-node run

$c(f)=\mathrm{Var}f\,/\,\mathbb E\nabla f^\top G^{-1}\nabla f$ at $b=0$: how much an observable spreads, against the room its limits leave (08 §8.5). A linear $f$ relaxes in about $k\,c(f)$ rounds; a factor $b$ on every limit forces $c\le1/b$. Variances from the last 2 000 sweeps of H31's 40-node run, $G$ of the whole year at its four last states (85 000 coordinates, 157 000 limits; `scripts/check_needed.py`, 3 s).

| observable | spread | room $(\mathbb E\nabla f^\top G^{-1}\nabla f)^{1/2}$ | $c(f)$ |
|---|---|---|---|
| hydro, first against second half-year | 0.138 TWh | 0.084 | 2.7 |
| pumped stores, the same | 0.023 TWh | 0.018 | 1.7 |
| pumped stores, mean level | 0.023 TWh | 0.013 | 2.9 |
| gas | 0.043 TWh | 0.046 | 0.9 |
| dump | 0.18 TWh | 0.14 | 1.7 |
| cost | 5.9 MEUR | 5.9 | 1.0 |
| **hydro, mean level** | 0.76 TWh | 0.081 | **88** |

- **For six of seven observables the present density is harmless:** at $k=8$ about 7 to 24 rounds, against at most 5 with $b=2$.
- **The exception is the one of §11.2,** the shift of whole store levels. There rounds alone would need some 700, but the present sampler has a draw for it and relaxes it in about one sweep.
- **The same number shows the price of $b=2$ on every level limit:** the spread of the mean hydro level would be at most about $0.081/\sqrt2=0.06$ TWh instead of 0.76, if the distances to the limits stayed as they are (they change with the density, so this is an estimate).

*What it does not show.* Seven linear observables at one size. Other functions can have a larger $c$, and $c$ may grow with the network: 76 nodes cannot be used, its run has not arrived. Gas, dump and cost have an autocorrelation time of about 200 sweeps, so their variances are good to some 20 %.
*Checks:* error of the solve below $10^{-4}$; storage powers against the recorded ones to 1.7 MW; the demand implied by the data is the same in all four chains to 2.3 MW. The battery capacities are not in the snapshot and are fitted, one number per node, to the recorded injections; without batteries all values are the same to 2 %.

## 11.6 Open
1. $b=0$ against $b=2$ with the same method (E51, objection a). **Decision of the project owner pending.**
2. $c(f)$ at a larger network, once a run there has arrived.
3. The rate of a pass with small exponents at level limits (§11.3).
