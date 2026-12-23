# Review 4: can sampling be feasible where optimisation is not?

2026-12-24. **[P]** proved here, checked by nobody else; **[T]** published theorem; **[M]** measured here on small models; **[G]** guess.

## Answer

1. The claim is right for a whole-year dispatch (proof below), but not the relevant statement: nobody needs that dispatch.
2. **There is a loophole, but it is not "sampling beats optimising".** The law of the capacities can be approximated without ever forming a global fine state, from many small models (2 to 14 times today's size) that meet only in the capacities.
3. **Best idea, the zoom expansion:** a coarse model of the whole system, plus one correction per region and week in which only that block is fine. The error is an explicit sum of covariances between blocks, damped by $\beta_k/\beta=10^{-3}$ in the capacity law. **[P]** In small tests, errors of 30 to 100 % in the value of gas and storage fell mostly below 10 %, with one clear failure; the space-time combination is untested. **[M]**
4. **Noise is free in a law, not in an optimum.** A capacity process driven by one random block at a time has *exactly* the intended law. **[T]**
5. The same expansion also gives a near-optimal *design* with the same gap. The exact optimum stays out of reach. Honest wording: "the capacities of a system whose linear program cannot be solved can be sampled, and roughly optimised, from small models, if distant blocks interact weakly."

## The verdict on the claim

**Proposition 1 [P].** Let $C$ be convex on a convex set in $\mathbb R^n$, with minimiser $x^*$ and integrable $e^{-\beta C}$. Then $\mathbb E\,C-C(x^*)\le n/\beta$. So a sampler with total variation error $\delta$ returns a dispatch with gap at most $an/\beta$, with probability at least $1-\delta-1/a$.
*Proof.* The flux of $(x-x^*)e^{-\beta C}$ through the boundary is outward, so $n-\beta\,\mathbb E[\nabla C\cdot(x-x^*)]\ge0$; convexity bounds $C-C(x^*)$ by $\nabla C\cdot(x-x^*)$. Then Markov's inequality. $\square$

- **Right:** sampling a global dispatch *is* solving it to the gap $n/\beta$. The known case of sampling being faster is non-convex ([Ma et al.](https://arxiv.org/abs/1811.08413), abstract).
- **The same holds for the capacities:** on average a sample $K$ is a design within $d/\beta_k$ of the best: at most 5.5 billion EUR a year for the 219 capacities at 40 nodes.
- **Why it is not the wall.** (a) $n/\beta$ is one fixed amount per confined coordinate, so it can be met block by block. What fails at the largest sizes is, I believe but did not measure, high accuracy on the coupled whole. (b) Only $d$ numbers are wanted, and they tolerate errors in the cost of order $1/\beta_k=25$ million EUR.
- **It hits my ideas A and B, not the present sampler,** whose passes are local.

## Ideas

| idea | delivers | global solve? | proved | could it optimise? |
|---|---|---|---|---|
| **1. Zoom expansion** | law of the capacities, aggregates | never | error identity; bound for a chain of weeks | yes, to the same gap |
| **2. Capacity process with noisy scores** | exact law, given exact draws in the blocks | never | [T], hypotheses below | only at cost $1/\epsilon^2$ |
| 3. Both, with random clusters of blocks | exact law of the *full* model | never, but large clusters with small probability | if the cluster terms are summable | yes |
| 4. State = capacities + weekly levels of long stores; each week drawn afresh | law of capacities and seasonal pattern | no | given exact weekly draws; lag as in Theorem 13 | yes |
| 5. Local perfect sampling: one node and week of the infinite system | exact local marginals | no | only for discrete spins with strong spatial mixing ([Anand, Jerrum](https://arxiv.org/abs/2106.15992), abstract) | no |
| 6. Two-sided bounds instead of samples | certified interval for the free energy | no | relaxing gives lower bounds | yes |

## Best idea: the zoom expansion

**Construction.** Cut space-time into $M$ blocks (region × week). $F_S(K)$ is the free energy of the model that is fine in the blocks $S$ and coarse elsewhere: a region is one node, a day is one step. Then
$$F\approx F^{(1)}=F_\varnothing+\sum_{b=1}^M\big(F_{\{b\}}-F_\varnothing\big),\qquad \rho^{(1)}(K)\propto e^{-\beta_k[\text{capital}(K)+F^{(1)}(K)]} .$$
Quantum chemistry treats large molecules this way. Adding pairs, triples and so on gives $F$ exactly.

**Theorem 2 [P].** Let the coarse model leave out limits, $C=C_0+\sum_bH_b$, with $H_b\ge0$ the priced limits it ignores in block $b$. Then
$$\beta_k\big(F-F^{(1)}\big)=-\frac{\beta_k}{\beta}\sum_{i<j}\int_0^1\!\!\int_0^1\mathrm{Cov}_{ij}^{s,t}(\beta H_i,\beta H_j)\,ds\,dt,$$
the covariance in the ensemble with cost $C_0+\sum_{l<i}H_l+sH_i+tH_j$.
*Proof.* Put $F(\delta)=-\frac1\beta\log\int e^{-\beta(C_0+\sum\delta_bH_b)}$; then $\partial_i\partial_jF=-\beta\,\mathrm{Cov}(H_i,H_j)$. Switch the blocks on in turn. Step $j$ differs from $F_{\{j\}}-F_\varnothing$ by the second differences with all $i<j$, taken with the earlier blocks already on. $\square$
*Gap between theorem and tests:* here the coarse model keeps all variables and drops limits. The tests replace the variables of a coarse block by one aggregate. There the full expansion is still exact, but the covariance formula is only a guide.

**Corollary [P], blocks = weeks.** Without stores the weeks are independent and $F^{(1)}=F$. With stores the weeks form a Markov chain in the levels at their ends (first level given). Let $\gamma<1$ bound the maximal correlation of consecutive end levels and $\sigma^2$ the variance of $\beta H_b$, in all ensembles above. Then
$$\beta_k|F-F^{(1)}|\le\varepsilon:=\frac{\beta_k}\beta\,\frac{M\sigma^2}{1-\gamma},\qquad\text{total variation of }\rho^{(1)}\text{ and }\rho\ \le\tfrac12(e^{2\varepsilon}-1).$$
*Proof.* Condition on the levels between $i$ and $j$: the covariance is at most $\gamma^{\,j-i-1}\sigma^2$, since maximal correlations multiply along a Markov chain. Sum over pairs. $\square$

**What is missing for the full system:** a bound, uniform in $N$ and $T$, on $\sum_j|\mathrm{Cov}(\beta H_i,\beta H_j)|$ for each block $i$. For a seasonal store $\gamma\approx1$ and the corollary is useless.

**Test in time [M].** One node, two gas units, wind, solar, a 6-hour battery, a long store; blocks = days. Free energies by the closed formula of review 3 at $\beta=9.6\cdot10^{-4}$/EUR, so smoothed, *not* the flat density. One day by the hour, the others one step each. Error of a capacity's value, % of the fully fine model:

| case | | gas A | wind | solar | battery | long store |
|---|---|---|---|---|---|---|
| 96 days, 1 000 h store, scarce | coarse | −62 | −14 | 3 | −99 | −95 |
| | zoom, 119 of 2 304 steps | −2.7 | −1.5 | −1.6 | −0.5 | −1.1 |
| the same, ample capacity | coarse | −39 | −3 | 3 | −85 | −91 |
| | zoom | −8.6 | −1.5 | −0.8 | 1.4 | 5.1 |
| 48 days, 120 h store, scarce | zoom | 1.2 | 7.1 | 2.2 | −0.9 | −8.4 |
| 12 days, 120 h store | zoom | −5.2 | −3.5 | −1.4 | 6.0 | **53** |
| | zoom, 6 h steps outside | −0.9 | −0.5 | 0.5 | 2.2 | 7.2 |

- **The case with ample capacity is closest to an optimum and has the larger gas error;** it was not run with 6 h steps outside.
- No growth with the number of days is visible, but the cases also differ in the store: weak evidence.
- The error of $F$ itself is at most 2.2 million EUR, $0.09/\beta_k$, for this single node. Over many nodes such errors add up; only their variation with $K$ matters.
- A second gas unit is off by 14 to 46 % where it is worth little, by up to 8 % otherwise.
- Pairs of neighbouring days did not help reliably (12 days only). Steps of 6 h outside did, in all three cases tried.

**Test in space [M].** Seven recorded steps at 40 nodes, ten regions, storage fixed. The free energy error falls from 462–617 nats to 1–23, with neighbour pairs to 0–11. On five scarce days the coarse network is already good. On the congested day 150 the root-mean-square error falls from 13.3 to 4.3 and 2.6, of 140.
*Not tested:* space and time together, the flat density, networks beyond 40 nodes.

## Noise is free in a law

Each capacity moves up or down at constant speed, $\theta_i=\pm1$. Let $G_i$ be *any* unbiased estimate of $\partial_iU$, $U=-\log\rho^{(1)}$: draw a block at random, draw one dispatch of its small model at the present $K$, take the reweighted score. Direction $i$ flips at rate $\mathbb E(\theta_iG_i)_+$. A capacity grows until its capital cost stops it, and shrinks until a random week objects.

**Theorem 3 [T].** This process leaves $\rho^{(1)}$ invariant, exactly, however noisy $G$ is. [Bierkens, Fearnhead, Roberts](https://arxiv.org/abs/1607.03188), Theorem 2.2, needs smooth $U$ and rates with $\lambda_i(\theta)-\lambda_i(F_i\theta)=\theta_i\partial_iU$. Here the difference is $\mathbb E(\theta_iG_i)_+-\mathbb E(-\theta_iG_i)_+=\theta_i\,\mathbb EG_i$. If $|G_i|\le M_i$, propose flips at rate $M_i$ and accept with probability $(\theta_iG_i)_+/M_i$ from one draw (their Theorem 4.1).

- A random weather year is one more random index, so rung 7 needs no new idea.
- *Contrast:* an optimum to accuracy $\epsilon$ from noisy gradients needs about $1/\epsilon^2$ calls ([Agarwal et al.](https://arxiv.org/abs/1009.0571), Theorem 1). At the fixed gap $d/\beta_k$ I see no separation. Both papers were read only through a tool's summary of their web versions: check the hypotheses before building on them.
- *What it assumes:* exact draws in the small models; finite passes leave a bias. At $K_i=0$ the process must reflect.
- *In practice* the Langevin step is cheaper: one draw serves all capacities of a region, at the known cost in temperature (Prop. 13).

## Cost and memory

Regions of 30 nodes, weeks fine by the hour, days outside; 10 coordinates per node and step; 100 passes of 100 operations per coordinate; $10^3$ to $10^4$ draws per region and independent capacity sample. The last three are **[G]**.

| | 1 000 × 8 760 | 10 000 × 10 000 |
|---|---|---|
| node-steps of a zoom model (today 14 600) | 33 000 | 210 000; less with coarser far regions |
| memory per model | 3 MB | 17 MB |
| blocks | 1 700 | 20 000 |
| operations per independent capacity sample | $10^{14}$–$10^{15}$ | $10^{16}$–$10^{17}$, all in parallel |
| *one* direct Newton step for the year | $9\cdot10^{14}$, 1 300 GB | $10^{18}$, 150 000 GB |

**To be fair to the present sampler:** its full state has only 1 and 8 GB, and one pass costs $10^{10}$ and $10^{11}$ operations in the same units. If its number of passes does not grow, it is far cheaper than the zoom expansion and has no expansion error. The expansion is the insurance if it does grow. Its models grow only through their coarse part (33 000 to 210 000 above), so the open question "how do sweeps scale" becomes milder, not void. The new question, "how large is the expansion error", can be measured on small systems.

## Killed or parked

- **Certified bounds (6):** must be tight to 25 million EUR to be of use.
- **Independent weeks without a coarse year:** loses seasonal storage; the zoom keeps it.
- **Weekly levels at the capacity temperature** (one joint law, no lag): reservoirs would be nearly random.
- **Price auctions with temperature:** a first-order global solver.
- **Aggregation with error bounds** exists for optimisation ([2510.09357](https://arxiv.org/abs/2510.09357), abstract). A brief search found no zoom expansion there.

## First thing to try

The recorded 40-node year with all stores, at near-optimal capacities: values of all capacities from the closed free energy, fully fine against first-order zoom (regions of about six nodes × months, five-day steps outside). No sampling. **Kill criterion:** for units above 200 MW the error exceeds 10 % of the capital cost, or it grows from 40 to 76 nodes. If it passes: the same with the flat density, scores from the present sampler.

*Checks.* About 42 s on one thread in all. Scripts `zoomt.py` to `zoomt3.py` and `zooms.py` in the session's scratch folder `review3/`, not in the repository.

## Addendum: check by the author of the notes (2026-12-24)
- **Wording, corrected by the project owner:** the largest programs are out of reach of *generic* solvers such as Gurobi, not unsolvable. "Cannot be solved" in this report is to be read that way. Proposition 1 then has a second side: a scalable solve inside the sampler is also a near-optimal solver ([../16_optimiser.md](../16_optimiser.md)).
- **Proposition 1, Theorem 2 and the corollary hold as written.** Theorem 2 never uses $H_b\ge0$. *Theorem 3:* invariance re-derived in one line: the probability flow $-\theta_i\partial_i\rho$ is balanced by $\rho\,[\lambda_i(F_i\theta)-\lambda_i(\theta)]=-\theta_i\rho\,\partial_iU$. That the process reaches the whole space, and how fast, is not covered.
- **The corollary is far from any real size**, not only for seasonal stores: $M\sigma^2$ is at least of the order of the number of pressed limits, so $\varepsilon$ is already well above 1 at 40 nodes (an estimate). The case for the expansion rests on measurements.
- **The test in time was run 24 times too cold.** $\beta=9.6\cdot10^{-4}$ per EUR against $4\cdot10^{-5}$ in the ensemble. The test in space has the right value; I reproduced both.
- **At the right temperature the report's version fails its own 10 % criterion**, on a single node. The coarse steps merge 24 hourly variables into one and so lose their room; that is also why Theorem 2 does not describe them (in the tests the fine model has the *lower* free energy).
- **Repair: coarse prices instead of coarse variables.** Keep every hourly variable and only force the prices of the balances and store equations to be constant within a coarse step. Then
$$F_S(K)=\tfrac1\beta\max_{\pi\in V_S}\Big[-\pi\cdot b-\sum_j\log z_j\Big],\qquad V_\varnothing\subset V_{\{b\}}\subset V .$$
  Every coarse model is a **lower bound**, every correction is $\ge0$, all of them stay convex in $K$, and only the coarse prices are unknowns. [Immediate from Theorem B1 of [03](03_new_samplers.md).] For the flat density it is the case Theorem 2 covers: the hourly imbalances are priced through their daily sum. In space the report already does this: a coarse region keeps its units and has one price.

Errors of the values in % at $\beta=4\cdot10^{-5}$, one node, days fine one at a time (`../scripts/check_zoom.py`, 1 to 6 s a case):

| case | outside | version | gas A | gas B | wind | solar | battery | long store |
|---|---|---|---|---|---|---|---|---|
| 12 days, 120 h, scarce | 24 h | merged variables | −7 | −43 | −5 | 3 | 2 | 9 |
| | | **coarse prices** | −0.9 | −1.9 | −0.7 | 1.7 | −2.2 | 0.3 |
| 48 days, 120 h, scarce | 24 h | merged variables | −37 | −43 | −29 | −30 | 0.6 | −1.3 |
| | | **coarse prices** | 2.5 | 3.9 | −0.7 | 12 | −4.2 | −2.9 |
| | 6 h | **coarse prices** | 0.9 | 1.3 | −0.5 | 3.2 | −0.1 | −0.2 |
| 96 days, 1 000 h, scarce | 24 h | merged variables | −29 | −35 | −24 | −24 | 3 | −5 |
| | | **coarse prices** | 0.3 | 0.4 | −0.9 | 4.6 | −2.0 | 1.9 |
| 48 days, 1 000 h, ample | 24 h | merged variables | −7 | −39 | −5 | 1 | 2.5 | 9 |
| | | **coarse prices** | −0.9 | −3.6 | −0.5 | 1.1 | −0.6 | −0.5 |
| | 6 h | **coarse prices** | −0.2 | −0.8 | −0.1 | 0.2 | 0.0 | −0.1 |

- In all eight cases run, 12 to 96 days, coarse prices leave at most 5 %, except 12 % for solar in one. No growth with the number of days (12, 48, 96 days with the 120 h store).
- For comparison, the coarse model alone with coarse prices is off by up to 60 %. At the report's cold value coarse prices are better with 6 h steps outside (at most 8 %) and mixed with 24 h (up to 19 % for gas B).
- *Cost:* all variables stay, but within a coarse step they enter through one price, so their sums can be tabulated once. Not worked out.
- *Still untested:* a real network over a year, space and time together, the flat density.
- *My reading:* the claim that sampling cannot be easier than solving the dispatch roughly stands for the dispatch. For the capacities the report found a way around it that deserves the test on a real year ([../NEXT_EXPERIMENTS.md](../NEXT_EXPERIMENTS.md), X9).
