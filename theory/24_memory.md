# 24. From a window to the year: rounds at the present density that do not grow with $T$

2026-12-24. Status: Theorem 21 proved here, read by nobody else. The memory of one store computed (`scripts/check_memory.py`, 10 s).

## In short
- **Theorem 21.** At the present density ($b=0$), for the whole grid with stores and without any extra move: if a change of the store levels now changes the *expected* levels $L$ steps away by less than half as much, the number of rounds is bounded by a constant that depends on a **window of $2L$ steps**, not on the length of the year, nor (given the memory) on the temperature.
- It is the first bound for the present density with stores in which $T$ does not appear. What was missing in problem A (HANDOVER §4) in the time direction is thereby reduced to one measurable number, the **memory** of the stores.
- One store forgets in 2 to 8 times its size. **Exception:** strong regular price cycles much shorter than the store: then its mean level is a flat valley that nothing resets. There the shift of the whole level is needed, as seen in all tests.
- *Limits:* the constant is useless as a number. Seasonal stores remember all year: for them the theorem says nothing. Nothing new in space.

## 24.1 The theorem
$\pi\propto e^{-c\cdot x}$ on the polytope of the dispatch, all nodes, $T$ steps, year closed or open. Each limit contains the variables of one step $t$ and the levels $e_t,e_{t+1}\in\mathbb R^S$ at its ends. $G=\sum_aa_aa_a^\top/u_a^2$. Wanted: the best $c_*$ in $\mathrm{Var}f\le c_*\,\mathbb E\nabla f^\top G^{-1}\nabla f$, which gives the rounds by 22, Theorem 16 (2), or 08.

**Memory.** Fix a norm on $\mathbb R^S$. $\alpha_L$ is the smallest number such that for every $t$ the law of $e_t$, given $e_{t-L}$ and $e_{t+L}$, moves by at most $\alpha_L|\delta|$ in Wasserstein distance when one of the two ends moves by $\delta$. For one store the law moves monotonically with its ends, and $\alpha_L$ is the largest derivative of the *mean* of $e_t$.

**Window.** $c_{2L}$ is the largest $c_*$ of any $2L$ successive steps with fixed levels at both ends.

**Theorem 21.** *Let $T$ be a multiple of $2L$ and $2\alpha_L<1$. Then*
$$c_*\le\frac{2\,c_{2L}}{1-2\alpha_L}\le\frac{32\,m_{2L}}{1-2\alpha_L},$$
*$m_{2L}$ the number of limits in a window.*

*Proof.* Let $A$ be the levels at the times $0,2L,4L,\dots$, $B$ those at $L,3L,\dots$, and $P_A,P_B$ the conditional expectations given them.

*(i) $\|P_AP_B\|\le2\alpha_L$ on functions of mean 0.* Let $f$ depend on the levels in $A$ with Lipschitz constant $\ell_i$ in the $i$-th of them. Given $B$, the levels in $A$ are independent, and each depends on its two neighbours in $B$ only. So $P_Bf$ has in the $i$-th level of $B$ a constant of at most $\alpha_L(\ell_i+\ell_{i+1})$, and the sum of the constants falls by the factor $2\alpha_L$. The same on the way back. So $Q=P_AP_BP_A$ shrinks the sum of the constants by $(2\alpha_L)^2$, and as the levels are bounded, $\langle f,Q^nf\rangle\le\mathrm{const}\,(2\alpha_L)^{2n}$ for $f$ of mean 0. $Q$ is self-adjoint and Lipschitz functions are dense, so $\|Q\|\le(2\alpha_L)^2$.

*(ii) Two families of windows suffice.* For two projections $\|P_A+P_B\|=1+\|P_AP_B\|$, so
$$(1-2\alpha_L)\,\mathrm{Var}f\le\mathbb E\,\mathrm{Var}(f|A)+\mathbb E\,\mathrm{Var}(f|B).$$

*(iii) Inside the windows.* Given $A$ the windows between are independent, since every limit and every cost belongs to one step. The variance of a product law is at most the sum of the variances in its factors, so $\mathrm{Var}(f|A)\le c_{2L}\,\mathbb E\big[\sum_w\nabla_wf^\top G_w^{-1}\nabla_wf\,\big|A\big]$, $G_w$ the block of $G$ of window $w$. The sum is the largest value of $(\nabla f\cdot\delta)^2/\delta^\top G\delta$ over all $\delta$ that vanish at the levels in $A$, because two windows share no limit. Without that restriction it is $\nabla f^\top G^{-1}\nabla f$. The same for $B$. The last inequality of the theorem is the bound $c_*\le16m$ for any polytope (08 §8.5, after Gu et al.). $\square$

- **What it says about rounds:** at most $O(c_*J)\log\frac B\delta$, for every $T$, with Gamma variables or the Gaussian second step.
- **Scaling in $T$ becomes a finite test.** To know that the rounds do not grow with the year one needs the memory and *one window*, not runs with ever longer years. The measured flatness from 64 to 4 096 steps (E51) and the slow half-year contrasts are what the theorem allows.
- **Temperature.** $16\,m_{2L}$ does not contain it, only $\alpha_L$ does. This fits the runs in 22 §22.10.
- *Why Wasserstein and not a comparison of densities:* the ends can exclude parts of the range (hard limits), so densities have no bounded ratio.

## 24.2 How long does a store remember?
One store, change per step at most 1 (full power), size $E$, exact recursion on 160 levels. $2\alpha_L$, the largest value over all pairs of ends and all times:

| $E$ | prices | $L=E$ | $2E$ | $4E$ | $8E$ |
|---|---|---|---|---|---|
| 4 | flat | 0.91 | **0.38** | 0.05 | 0.00 |
| | 6 steps up, 6 down, force 1 | 1.39 | **0.48** | 0.04 | 0.00 |
| | the same, force 5 | 3.6 | **0.62** | 0.00 | 0.00 |
| | random blocks of 1 to 10 steps, force 3 | 2.8 | **0.78** | 0.08 | 0.00 |
| 12 | flat | 1.03 | 1.03 | **0.62** | 0.14 |
| | 6 up, 6 down, force 1 | 1.13 | 1.06 | **0.69** | 0.18 |
| | *the same, force 5* | 1.6 | 1.10 | 1.05 | *1.02* |
| | random blocks, force 3 | 3.3 | 2.7 | **0.38** | 0.02 |

(Force: price per full step in units of the temperature; bold: first value below 1.)
- Reset is by the walls: once the store has been full or empty, the past is gone. Irregular prices do that quickly.
- **The exception shows which move is needed.** A store of 12 steps with a cycle of 6 up and 6 down at a strong price runs at full power all the time; whether it swings between 0 and 6 or between 6 and 12 costs the same, and nothing decides it. That is the shift of the whole level. In a real year weeks without wind reset such stores.
- Several stores at one node or in a region remember together: what one gives up another may take over. Then the *sum* is reset by the walls, the split among them is not, except by losses and limits. Not computed.

## 24.3 The same in space?
The proof only needs a separator. Freezing the variables of every $\ell$-th line of nodes in a window of time gives the same statement with a memory across space, and in the end blocks in space and time whose size is independent of $N$ and $T$. But here the condition is probably *not* met: a megawatt more at one end has to go somewhere, about half of it passes the middle, and $2\alpha\approx1$. The balance of power is a conserved quantity, that of a store is reset by its walls. What resets a region is units at their limits; whether that suffices is open (problem A in space). The measured growth from 16 to 1 024 nodes is small (17 §17.4).

## 24.4 Next
1. The memory of the real stores from kept states: the regression of $e_{t+L}$ on $e_t$ (conditional on the season) for batteries and pumped storage at 40 nodes. That is an average, not the largest value the theorem wants, but it tells which stores the theorem covers.
2. Long stores: a version with the shift among the moves. The pair "levels up to a common shift" and "shift" are two projections as in (ii); their angle is what is missing.
3. A better $c_{2L}$ than $16m$: measured constants are 1 to 6 (E55).
