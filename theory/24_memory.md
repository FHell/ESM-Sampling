# 24. From a window to the year: rounds at the present density that do not grow with $T$

2026-12-24. Status: Theorem 21 refereed ([reviews/07](reviews/07_prices_memory.md)): correct for the closed year, repaired for the open one. The first table of §24.2 was wrong (an error in the script) and is replaced. The memory of one store computed (`scripts/check_memory.py`, 60 s).

## In short
- **Theorem 21.** At the present density ($b=0$), for the whole grid with stores and without any extra move: if a change of the store levels now moves the *law* of the levels $L$ steps away by less than half as much, the relaxation time of the rounds is bounded by a constant that depends on a **window of $2L$ steps**, not on the length of the year, nor (given the memory) on the temperature. (With the Gaussian second step up to a factor $\log T$, from a start in equilibrium or close to it.)
- It is the first bound for the present density with stores *on a grid* in which $T$ does not appear (for a single store: Theorem 15, 21). What was missing in problem A (HANDOVER §4) in the time direction is thereby reduced to one measurable number, the **memory** of the stores.
- **How long does one store remember?** At a flat price about $0.3E^2$ steps, $E$ its size in steps of full power: its level wanders like a random walk. Irregular prices reset larger stores much sooner. Strong *regular* price cycles make it longer, the more so the colder the temperature; it stays finite.
- *Limits:* the constant is useless as a number. Seasonal stores remember all year: for them the theorem says nothing. The form without burning (22 §22.8) is not log-concave and not covered. Nothing new in space.

## 24.1 The theorem
$\pi\propto e^{-c\cdot x}$ on the polytope of the dispatch, all nodes, $T$ steps, year closed or open. Each limit contains the variables of one step $t$ and the levels $e_t,e_{t+1}\in\mathbb R^S$ at its ends. $G=\sum_aa_aa_a^\top/u_a^2$. Wanted: the best $c_*$ in $\mathrm{Var}f\le c_*\,\mathbb E\nabla f^\top G^{-1}\nabla f$, which gives the rounds by 22, Theorem 16 (2), or 08.

**Memory.** Fix a norm on $\mathbb R^S$. $\alpha_L$ is the smallest number such that for every $t$ the law of $e_t$, given $e_{t-L}$ and $e_{t+L}$, moves by at most $\alpha_L|\delta|$ in Wasserstein distance when one of the two ends moves by $\delta$. In an open year with free ends this includes the law of the first (last) level given the one level $L$ steps away. For one store the law moves monotonically with its ends, $\alpha_L$ is the largest derivative of the *mean* of $e_t$, and $\alpha_L\le1$.

**Window.** $c_{2L}$ is the largest $c_*$ of any $2L$ successive steps with fixed levels at both ends; in an open year also of the first and last $L$ steps with one end free.

**Theorem 21.** *Let $T$ be a multiple of $2L$ and $2\alpha_L<1$. Then*
$$c_*\le\frac{2\,c_{2L}}{1-\theta}\le\frac{2\,c_{2L}}{1-2\alpha_L}\le\frac{32\,(m_{2L}+1)}{1-2\alpha_L},$$
*$\theta$ the largest correlation between a function of the levels at $0,2L,4L,\dots$ and one of the levels at $L,3L,\dots$; $m_{2L}$ the number of limits in a window. The first inequality only needs $\theta<1$.*

*Proof.* Let $A$ be the levels at the times $0,2L,4L,\dots$, $B$ those at $L,3L,\dots$, and $P_A,P_B$ the conditional expectations given them.

*(i) $\theta=\|P_AP_B\|\le2\alpha_L$ on functions of mean 0.* Let $f$ depend on the levels in $A$ with Lipschitz constant $\ell_i$ in the $i$-th of them. Given $B$, the levels in $A$ are independent, and each depends on its two neighbours in $B$ only. So $P_Bf$ has in the $i$-th level of $B$ a constant of at most $\alpha_L(\ell_i+\ell_{i+1})$, and the sum of the constants falls by the factor $2\alpha_L$. (Two neighbouring levels move at once, and the mixed pairs may be infeasible; on a convex set constants in single levels still add up, by small steps along the segment.) The same on the way back. So $Q=P_AP_BP_A$ shrinks the sum of the constants by $(2\alpha_L)^2$, and as the levels are bounded, $\langle f,Q^nf\rangle\le\mathrm{const}\,(2\alpha_L)^{2n}$ for $f$ of mean 0. $Q$ is self-adjoint and Lipschitz functions are dense, so $\|Q\|\le(2\alpha_L)^2$.

*(ii) Two families of windows suffice.* For two projections $\|P_A+P_B\|=1+\|P_AP_B\|$, so
$$(1-\theta)\,\mathrm{Var}f\le\mathbb E\,\mathrm{Var}(f|A)+\mathbb E\,\mathrm{Var}(f|B).$$

*(iii) Inside the windows.* Given $A$ the windows between are independent, since every limit and every cost belongs to one step. The variance of a product law is at most the sum of the variances in its factors, so $\mathrm{Var}(f|A)\le c_{2L}\,\mathbb E\big[\sum_w\nabla_wf^\top G_w^{-1}\nabla_wf\,\big|A\big]$, $G_w$ the block of $G$ of window $w$. The sum is the largest value of $(\nabla f\cdot\delta)^2/\delta^\top G\delta$ over all $\delta$ that vanish at the levels in $A$, because two windows share no limit. Without that restriction it is $\nabla f^\top G^{-1}\nabla f$. The same for $B$. The last inequality of the theorem is the bound $c_*\le16m$ for any polytope (08 §8.5, after Gu et al.); unbounded shed and dump cost one limit more, moved to infinity. $\square$

- **What it says about rounds:** relaxation time at most $O(c_*J)$, for every $T$, with Gamma variables. With the Gaussian second step $J\approx k\ge c_0\log\frac{mBR}\delta$, so $\log T$ enters; from a cold start $\log B$ is of the order of $TN$.
- *$\theta$ is often much smaller than $2\alpha_L$* (referee, 60 small closed years: 0.19 against 1.05, 0.35 against 1.50, at most 0.90 of it), so the bound also holds in cases with $2\alpha_L>1$.
- **Scaling in $T$ becomes a finite test.** To know that the rounds do not grow with the year one needs the memory and *one window*, not runs with ever longer years. The measured flatness from 64 to 4 096 steps (E51) and the slow half-year contrasts are what the theorem allows.
- **Temperature.** $16\,m_{2L}$ does not contain it, only $\alpha_L$ does.
- *Why Wasserstein and not a comparison of densities:* the ends can exclude parts of the range (hard limits), so densities have no bounded ratio.

## 24.2 How long does a store remember?
One store, change per step at most 1 (full power), size $E$, exact recursion on 160 levels. $2\alpha_L$, the largest value over all pairs of ends and all times (bold: first value below 1):

| $E$ | prices | $L=E$ | $2E$ | $4E$ | $8E$ |
|---|---|---|---|---|---|
| 4 | flat | **0.77** | 0.29 | 0.04 | 0.00 |
| | 6 steps up, 6 down, force 1 | 1.10 | **0.33** | 0.03 | 0.00 |
| | the same, force 5 | 1.78 | **0.43** | 0.00 | 0.00 |
| | random blocks of 1 to 10 steps, force 3 | 1.73 | **0.68** | 0.05 | 0.00 |
| 12 | flat | 1.00 | **0.90** | 0.48 | 0.10 |
| | 6 up, 6 down, force 1 | 1.00 | **0.92** | 0.52 | 0.12 |
| | the same, force 5 | 1.00 | 1.00 | 0.99 | **0.84** |
| | random blocks, force 3 | 1.58 | 1.15 | **0.24** | 0.01 |

(Force: price per full step in units of the temperature.)
- **At a flat price the memory grows like $E^2$:** $2\alpha_L=\frac12$ at $L=21,47,79,197,284$ for $E=8,12,16,24,32$, that is $0.28$ to $0.34\,E^2$. The level wanders until it meets a wall; the walls reset it.
- Strong regular cycles: a store of 12 steps with 6 up and 6 down runs at full power all the time. Whether it swings between 0 and 6 or between 6 and 12 costs the same; only the small slack of each cycle moves it. Then $2\alpha_L$ at $L=96,192,384$ is 0.82, 0.36, 0.06 at force 5, and 1.00, 0.97, 0.68 at force 10 (referee). So the memory grows with $\beta$ there. In a real year weeks without wind reset such stores.
- Irregular prices reset the larger store soonest (0.24 at $4E$ against 0.48 flat), not the smaller one.
- Several stores at one node or in a region remember together: what one gives up another may take over. Then the *sum* is reset by the walls, the split among them is not, except by losses and limits. Not computed.
- **A long memory need not mean slow rounds.** The bound $16m_{2L}$ is a worst case. With variables for all walls the rounds do slow down with the memory, because every step's walls hold the level; without the superfluous ones they do not ([26](26_skipping_walls.md)).

## 24.3 The same in space?
The proof only needs a separator. Freezing the variables of two adjacent lines of nodes every $\ell$ lines in a window of time gives the same statement with a memory across space, and in the end blocks in space and time whose size is independent of $N$ and $T$. But here the condition is probably *not* met: a megawatt more at one end has to go somewhere, about half of it passes the middle, and $2\alpha\approx1$. The balance of power is a conserved quantity, that of a store is reset by its walls. What resets a region is units at their limits; whether that suffices is open (problem A in space). The measured growth from 16 to 1 024 nodes is small (17 §17.4).

## 24.4 Next
1. The memory of the real stores from kept states: the regression of $e_{t+L}$ on $e_t$ (conditional on the season) for batteries and pumped storage at 40 nodes. That is an average, not the largest value the theorem wants: it can show which stores are *not* covered. Canonical correlations between levels $L$ apart bound $\theta$ from below.
2. Long stores: a version with the shift among the moves. The pair "levels up to a common shift" and "shift" are two projections as in (ii); their angle is what is missing.
3. A better $c_{2L}$ than $16m$: measured constants are 1 to 6 (E55).
