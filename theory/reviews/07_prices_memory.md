# Review 7: memory of the stores, prices from the solve, inexact solves, the kink

2026-12-24, by a referee without part in the work. Notes 22, 23, 24 as of commit 930ebbd. Theorem 16 was refereed in [06](06_gaussian_rounds.md) and is not repeated.

## Verdicts

| result | verdict | decisive point |
|---|---|---|
| Theorem 21, year closed | **correct**, one sentence missing in (i) | convexity of the feasible sets is used and not said (problem 4) |
| Theorem 21, year open with free ends | **correct after repair** | $\alpha_L$ and $c_{2L}$ are not defined at the ends; as written, step (i) fails there (problem 3) |
| Constant $16m_{2L}$ with unbounded shed and dump | **correct** as $16(m_{2L}+1)$ | one more limit, moved to infinity |
| "$\alpha_L$ is the largest derivative of the mean" | **correct** for a single store | needs a kernel in $e_{t+1}-(1-\lambda)e_t$; then also $\alpha_L\le1$ |
| `check_memory.py` and the table of §24.2 | **false** | normalisation by rows changes the law; impossible values (problem 1) |
| "One store forgets in 2 to 8 times its size" | **false** as a rule | at a flat price the memory grows like $E^2$ (problem 2) |
| Prop. 20 (1), (3), (4) | **correct** | (3) up to the terms in $\hat Z$, as stated |
| Prop. 20 (2) | **correct**; the missing exchange can be proved | proof below, except where limits coincide (problem 7) |
| Gap exactly $n/\beta$ | **correct** for exact derivatives | between *mean cost* and *value of the prices*; the excess over the optimum is only $\le n/\beta$ |
| Clipping of prices | **harmless in the test, not in general** | biased where limits coincide (problem 6) |
| $4/\sqrt{Jr}$ | **correct**; the $2/(Jr)$ it is compared with is **too small by 2** | two definitions of $\tau$ (problem 5) |
| Tables of §23.2, §23.3 | **follow from the logs** | "invisible from $k=16$ on" does not |
| Prop. 19 | **correct** | also with $\alpha>0$, shifts between the rounds, and $f$ from conjugate gradients |
| Prop. 18 | **correct** | also with walls redrawn and the other $t$ kept |
| §22.9 | table fine, **extrapolation not supported** | growth in $T$ left out of the summary (problem 8) |
| §22.10 | rounds: true in my runs, **not in the note's own table**; iterations: **false** beyond $q=100$ | problem 9 |

## Problems, most serious first

**1. The memory table is wrong: an error in the script.** `run` divides every *row* of the product by its largest entry. For the first factor (row = left end) that cancels. For the second factor `B` the row is the *middle* level $e_t$, so the law of $e_t$ is multiplied by an arbitrary function of $e_t$.
*How to see it without the code:* for one store $2\alpha_L\le2$ always. Raise both ends by $\delta$ and shift the path along; the walls then lie $\delta$ too low, which can only lower the path. So $\partial_xm+\partial_ym\le1$, both $\ge0$. The table has 2.7, 2.8, 3.3, 3.6.
*Repair:* `M /= M.max()`. Corrected $2\alpha_L$ (160 levels, all 96 starting times; the script tries every fourth only):

| $E$ | prices | $L=E$ | $2E$ | $4E$ | $8E$ |
|---|---|---|---|---|---|
| 4 | flat | **0.77** | 0.29 | 0.04 | 0.00 |
| | 6 up, 6 down, force 1 | 1.10 | **0.33** | 0.03 | 0.00 |
| | the same, force 5 | 1.78 | **0.43** | 0.00 | 0.00 |
| | random blocks, force 3 | 1.73 | **0.68** | 0.05 | 0.00 |
| 12 | flat | 1.00 | **0.90** | 0.48 | 0.10 |
| | 6 up, 6 down, force 1 | 1.00 | **0.92** | 0.52 | 0.12 |
| | the same, force 5 | 1.00 | 1.00 | 0.99 | **0.84** |
| | random blocks, force 3 | 1.58 | 1.15 | **0.24** | 0.01 |

Good to about 0.03 (0.1 for force 5 at $L=E=4$). The theorem therefore covers *more* than the note says, also the "exception".

**2. What the note concludes from the table.**
- *"2 to 8 times its size"* comes from two sizes. At a flat price the level diffuses: $2\alpha_L\le\frac12$ needs $L=0.31\,E^2$ (computed for $E=8$ to 32: $L=20$ to 320, that is 2.5 to 10 times $E$, rising). *Repair:* "about $0.3E^2$ steps at a flat price".
- *"Nothing decides it"* (6 up, 6 down): finite, but long and growing with the force. $E=12$, $2\alpha_L$ at $L=96,192,384,768$: 0.82, 0.36, 0.06, 0.00 at force 5; 1.00, 0.97, 0.68, 0.23 at force 10. Force is proportional to $\beta$. So the *memory* does depend on the temperature, strongly here; "nor (given the memory) on the temperature" is right only with its bracket.
- *"Irregular prices do that quickly":* true at $E=12$ from $4E$ on, false at $E=4$ (0.68 against 0.29 flat).

**3. Open year: the ends.** With free $e_0$ and $e_T$ the end levels have *one* neighbour in $B$, and the first and last window of $B$ have one free end and length $L$. Neither is in the definitions. This matters: store of 4 steps, $T=2L$, full force upwards before $t=L$ and flat after, $L=8$, force 10: $\|P_AP_B\|=0.0140$, but $2\alpha_L=0.0055$.
*Repair:* let $\alpha_L$ include the law of a free end given the one level $L$ steps away, and $c_{2L}$ the windows of $L$ steps with one free end. Then the proof runs unchanged. If the ends are given, or the year is closed, nothing is needed.

**4. Theorem 21, what to add.** None of this changes the result.
- *(i), sets that are not products.* The coupling moves two neighbouring levels of $A$ at once, from one feasible pair to another; the mixed pairs may be infeasible. So "Lipschitz constant in the $i$-th level" must mean $|f(a)-f(a')|\le\sum\ell_i|a_i-a_i'|$ for *all* feasible $a,a'$. On convex sets with interior this follows from the constants in single levels (stairs with small steps along the segment). The same argument gives $W\le\alpha_L(|\delta_1|+|\delta_2|)$ when both ends move. One sentence.
- *Only $\theta=\|P_AP_B\|$ is used in (ii) and (iii).* State the theorem as $c_*\le\frac{2c_{2L}}{1-\theta}$, with $\theta\le2\alpha_L$ as one way to bound it. In 60 small closed years $\theta$ was at most 0.90 of $2\alpha_L$ and often far below: 0.19 against 1.05, 0.35 against 1.50. So there is a bound also where $2\alpha_L>1$. $\theta$ is the largest correlation between functions of the levels in $A$ and in $B$; canonical correlations of recorded states bound it from below.
- *§24.4, item 1.* The regression of $e_{t+L}$ on $e_t$ is an average with one end; it can be small where $\alpha_L$ is 1. It can show which stores are *not* covered, not which are.
- *"No $T$" for the rounds.* With Gamma variables, fixed $k$ and an exact second step: yes. With the Gaussian second step $k\ge c_0\log(mBR/\delta)$ and $J\approx k$, so $\log T$ enters; $\log B$ is of order $TN$ for a cold start. Say "relaxation time, up to $\log T$, from a warm start".
- *Several stores:* "In short" speaks of expected levels. That is right for one store only; for several it is the Wasserstein distance of their joint law, in one common norm.
- *"The first bound for the present density with stores without $T$":* Theorem 15 (21) is one, for a single store. Write "for a grid".
- *Not covered:* the form without burning (§22.8). Its density is not log-concave, so neither $16m$ nor the monotone law is available. With charge and release as separate variables all is well.
- *§24.3:* one frozen line of nodes does not separate: the balance of a frozen node contains the angles on both sides. Two adjacent lines do.

**5. The gain of momentum is understated by two.** `tau` in the script is the integrated autocorrelation time, $2\int C$. For momentum that is $4/\sqrt{Jr}$ (critical damping, $C=(1+\omega t)e^{-\omega t}$): right. For the Langevin step it is $4/(Jr)$; $2/(Jr)$ is the e-folding time. So $r=10^{-3}$, $J=1$: 130 against **4 000**, not 2 000.
*Why the table seemed to agree:* batches of 600 rounds are too short for these chains. In a linear model with known answer the same estimator gives 532 and 284 for the two Langevin rows (note: > 550 and 297), where 4 444 and 444 are true. The momentum rows are not affected (200, 124, 72 against 195, 133, 71).
*Two more things from that model:*
- The heating by a noisy score is a factor $1+\frac14r\sqrt{Jr}\,\mathrm{Var}(s)/H$ (checked). The sentence in §23.4 reads as if one divided by $\sqrt{Jr}$, which is far too much.
- A score that is late by $\tau_d$ rounds widens the variance by $1/(1-\frac12\sqrt{Jr}\,\tau_d)$: 1.09, 1.20, 1.38 by formula and 1.11, 1.22, 1.34 seen at $\tau_d=3,6,10$. This is of *first* order: $Jr\tau_d^2=0.1$ already costs 20 %. The step itself adds about $\sqrt{Jr}$ (6 % at $J=1$, $r=3\cdot10^{-3}$); two half kicks around the move should remove that.

**6. Clipping.** In the model of §23.4 (sampled, clip at 20 marginal prices): no bias where the two limits are more than 20 MW apart. Where they coincide the clipped price is off by *half* a marginal price: +0.47 on one side, −0.56 on the other. Over a smooth load curve the two cancel: the capacity shifts by 0.3 MW of 10 000, against a spread of 761. So the test is right. But 5 marginal prices shift it by 5 MW, 2 by 23, and nothing cancels if a limit sits beside another one in many steps (a plateau, two limits of equal size).
*Repair:* record the part cut off, $\sum(\lambda-\mathrm{clip}\lambda)$, per capacity. If its mean is not small against the capital cost, raise the clip or take a line estimate for these limits.

**7. Prop. 20 (2) and (3).**
- *The exchange can be proved.* $Z_\rho(\kappa)$ is log-concave in $\kappa$ (Prékopa; $\log\big(e^{-k(1-t)^2/2}(1-e^{-2kt})^j\big)$ is concave). Let $D_h=\frac1h\log\frac{Z_\rho(\kappa+h)}{Z_\rho(\kappa)}$, $s_\rho=\partial_\kappa\log Z_\rho$, $\rho$ distributed as in the round at $\kappa$, so that $\mathbb Ee^{hD_h}=\frac{Z(\kappa+h)}{Z(\kappa)}$. As $h\downarrow0$, $D_h$ rises to $s_\rho$ and by Jensen $\mathbb ED_h\le\frac1h\log\frac{Z(\kappa+h)}{Z(\kappa)}$. As $h\uparrow0$, $D_h$ falls to $s_\rho$ and the inequality turns round. By monotone convergence $\mathbb Es_\rho=\partial_\kappa\log Z$, if $\log Z$ is differentiable at $\kappa$ and $D_{\pm h_0}$ is integrable for one $h_0$. The latter I only sketched: it should hold when no more than $n$ limits meet at a corner.
- *Where it fails:* two limits that coincide exactly in all variables. Then $\mathbb E|\lambda_a|=\infty$, and $\log Z$ has a kink there. In the row "two limits coincide" of §23.2 a dump keeps the mean finite, but the variance diverges logarithmically, so the "±" there are too small.
- *$e$ is not as small as the refusals.* On an interval (direct sampling, $e$ by quadrature) mean price plus $e$ gives the exact derivative in all 12 cases, and $e$ is 2 to 5 times $1-\hat Z$ in units of one over the width: 0.17 to 0.23 at $k=8$, 0.007 to 0.011 at 16, below 0.001 at 24. "Invisible from $k=16$ to 24 on" contradicts the table: at $k=16$ the first row is ten errors low (0.3 %). Write "from 24 on".
- *Inexact solves.* "Need not be more accurate than the noise" is wrong for the *mean*. The error of $\hat x$ is a function of $\rho$ with a mean of its own, which does not average out: with a residual $r$, $\sum\lambda_aa_a=c+r$. *Repair:* the error must be small against the accuracy wanted of the average; check with a tighter solve every hundredth round.
- *The lower bound of §23.3* holds up to noise and up to $e$. To make it a bound, set negative prices to 0 and put the missing balance on the shed and dump limits, whose prices are positive.

**8. §22.9: more than the tables show.**
- "20 to 35 iterations suffice at 256 toy nodes, growing slowly with the grid" (In short) is for 16 and 64 steps. At 128 steps it is 33 to 39 for $10^{-4}$, 49 to 60 for $10^{-6}$. The growth in $T$ (more than twice from 16 to 128, no levelling seen) belongs into that sentence.
- *"Must level off at about 130"* uses the largest $K_t$ of runs of at most 128 steps (18, 59, 73 at 16, 64, 128 steps with stores of 5 or 20; 112 once). The bound has the maximum over all steps, so it rises with every worse step. It is a bound for these runs, not for $T=10^4$.
- *"Like a logarithm":* 15, 23, 29, 40 from 64 to 4 096 nodes; $N^{1/4}$ fits as well, and the last value is for 8 steps and smaller stores, so too low.
- *"50 to 100" at $N=T=10^4$* (§22.1) takes the growth in $N$ at 8 to 16 steps and leaves out the growth in $T$, the factor 2 to the real grid and the colder $\beta$ of §22.10. With these it is rather one to several hundred. No run has both sizes large.
- The states are 4 to 30 rounds after the centre, the medians over 4 to 15 rounds. Say so.

**9. §22.10.**
- *Rounds.* The table has 7, 4, **28** for the cost and 0.77 accepted at $q=100$. A factor 4 to 7 is not "errors a third". But my own runs support the sentence (same script, 16 nodes × 48, stores of 12 steps, $\alpha=0.8$, 1 500 rounds): cost 4 and 14 at $q=1$, 6 and 4 at $q=100$, accepted 0.90 to 0.98; the slowest 21 to 28 at both. So the row looks like a bad run (many refusals). *Repair:* several seeds per row.
- *Iterations.* "20 to 30 more per decade" holds up to $q=100$; the next decade costs 68 and 106. The author's later log with 128 steps gives 137 / 196 at $q=10$ against 39 / 60 at $q=1$: 100 to 140 more in *one* decade. $K_t$ grows like $q$ to $q^2$ in the 90 % quantile. So the present cheap matrix is not enough for colder runs; that is the message, not a slope.
- *"The excess cost is $n/\beta$":* at most $n/\beta$; 0.94 and 0.88 of it in §23.3.
- *"This fits the runs"* (§24.1): those runs contain the shift, the theorem does not. Drop it.

**10. Small.** §22.5: "13 to 47 rounds" should be 15 to 47 (slowest entry per row). §22.8: "costs nothing in the accept test" — each wall is one more limit that can refuse; little, not nothing. `check_memory.py`: "over all times" is every fourth.

## What I checked and found right

- **Theorem 21.** *(i)* levels of $A$ independent given $B$: the in-step variables integrate out, the levels are a Markov chain, closed or open; also for $T=2L$, where both neighbours are the same level. Spectral step: $|\langle f,Q^nf\rangle|\le\|f\|_1(2\alpha_L)^{2n}\sum\ell_iD_i$ ($D_i$ the size of level $i$) puts the spectral measure of $f$ into $[0,(2\alpha_L)^2]$; such $f$ form a closed subspace and Lipschitz functions are dense on a bounded set. $\|P_AP_B\|^2=\|Q\|$. *(ii)* the identity for two projections, on mean 0. *(iii)* no limit and no cost touches two windows, so $G$ is block diagonal once the levels in $A$ are held; supremum over fewer directions; tensorisation. *Computed:* 60 closed years of $4L$ steps on 12 levels, forces 0 to 6: no violation; both ends together never above 1.
- **Unbounded coordinates.** Cut with $\sum(\text{shed}+\text{dump})\le R$. The extra term only enlarges $G$, so it lowers $\nabla f^\top G^{-1}\nabla f$, and it vanishes as $R\to\infty$: $16(m+1)$. No lines may remain; true with one reference angle per island.
- **One store.** The kernel is log-concave in $e_{t+1}-(1-\lambda)e_t$, so the law of $e_t$ rises with both ends and $W$ is the difference of the means. It stays true for one store in a whole grid, and fails if a limit couples the two levels in another way.
- **Prop. 20.** All signs. (3) in the 12 cases: variance below the bound at $k\ge16$, above it at $k=4$ (up to twice), as "up to such terms" allows. (4): translation, dilation, weak duality; the numbers of §23.3 (0.2 and 0.35 % from $n/\beta$; 7 and 15 times). The derivatives must exist, so no limit twice.
- **Tables of §23.2** against the logs: every entry of the network table, the 30 comparisons, 4.6 and 6.4 and their explanation. Exact values reproduced; $k=16$ (plain) and $k=24$ ($\alpha=0.8$) agree within the errors with a quarter of the chains, except "two limits coincide" at $k=16$ (2.90 ± 0.03), whose error is not reliable (problem 7). Chain at $J=1$: 9 997 ± 16, spread 751.
- **Prop. 19.** Joint law, involution, exponent and sign, mean and covariance for $r=0$. $f$ may use everything that is a function of $\rho$ and $v$: preconditioner, zero start, a stopping rule on the residual; the script does that. *Computed:* triangle, $k=6$, $\alpha=0.6$, $f$ wrong on purpose (2 % and an offset): four moments right to $2\cdot10^{-4}$, 66 % accepted.
- **Shifts between the rounds.** At stationarity $x\sim\pi$ and $t\sim g$ are independent, so a move of $x$ that keeps $\pi$ may keep $t$. Both scripts keep $t$, not $\rho$. Keeping $\rho$ would be wrong.
- **Prop. 18.** The layer formula, the law of $s$, both conditionals, the tilt with rates $a\mp b_0$. *Walls redrawn, others reflected:* the wall is drawn from $x$ and fresh noise, so the other $t$ stay independent of $(x,\text{wall})$; the wall's own $t$ is fresh; after the round both are dropped. What is kept must be $t$, not $\rho$: worth one word in the note. Moves between rounds must keep $\pi$ *with* the kink, and walls must not survive them; the note says so. Three runs of the script agree with quadrature.

## What I did not check

- The bound $16m$ of Gu et al. for laws that are not uniform: taken from 08 (a Cheeger argument with the cross-ratio gives this size; I did not write it out).
- Whether $\alpha_L$ is small for several stores together. At one node with exchange among stores I expect the split to be remembered long, as the note says.
- The integrability in problem 7 in full; any bound for $e$ on a network.
- §22.10 at $q=1\,000$ and the claim that round-off is the cause; the exact settings of the author's runs there ($E$ and $\alpha$ are not in the note).
- The 4 096-node runs; E61; anything on the real system; momentum with several capacities.
- My $\tau$ values are single runs of 1 200 rounds after burn-in, good to a third at best.

Scripts (scratch files, deleted 2026-12-25): `referee7/` (`mem1.py` to `mem4.py`, `check_memory_fixed.py`, `thm21.py`, `prop20.py`, `clip.py`, `tau.py`, `p19.py`), one core, a minute at most each.
