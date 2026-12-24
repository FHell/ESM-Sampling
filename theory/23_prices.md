# 23. Prices from the solve: scores for all capacities at once

2026-12-24. Continues [22](22_gaussian_rounds.md). Status: Prop. 20 refereed and correct ([reviews/07](reviews/07_prices_memory.md)), except for the size of its error term, which is open; its corrections are worked in. Tests on toys only.

## In short
- The solve of a Gaussian round contains a **price for every limit**. These prices balance the costs exactly in every single round, and their mean is the derivative of the free energy with respect to the limit (Prop. 20). Cost: one more solve per round.
- Summed over the limits of a capacity they are its **score**: for gas, stores and lines at once, also for units that are *scarce*. On a toy network the noise of one round is 0.5 to 7 % of the score for scarce units, and successive rounds are anticorrelated. Estimates from line draws are 1.5 to 50 times noisier per round and take about 10 times as many rounds to forget.
- **Mean cost and mean prices enclose the optimum; the distance between the two is exactly $n/\beta$.** The value of the prices was 0.2 and 0.8 % below the optimum, the mean cost 1 and 11 % above.
- A quiet score allows **momentum in the capacity step**. In an example with known law and temperature ratio $r$ the capacity relaxes in $4/\sqrt{Jr}$ rounds instead of $4/(Jr)$: at $r=10^{-3}$ and $J=1$ some 130 instead of 4 000. $J$ measures how far one step may throw the dispatch off.
- **At one temperature no separate capacity step is needed:** as further coordinates of the same Gaussian draw all capacities relax in 20 to 35 rounds together with the dispatch, without growth from 12 to 192 steps (§23.5).
- *Not shown:* anything on the real system. With two temperatures and many capacities the version with momentum is slow so far.

## 23.1 The prices
Let a parameter $\kappa$ (a capacity, a load) enter the limits: $u_a=a_a\cdot x+a_{a0}+h_a\kappa$. Present density $b=0$, $Z(\kappa)=\int_Pe^{-c\cdot x}dx$, notation of 22 §22.2: $\rho$ the auxiliary variables of a round, $\hat x$ the mean of its Gaussian. Define
$$\lambda_a=k\rho_a\big(1-\rho_au_a(\hat x)\big).$$

**Proposition 20.**
1. *In every round $\sum_a\lambda_aa_a=c$.*
2. $\partial_\kappa\log Z=\mathbb E\sum_ah_a\lambda_a+e$, *with $e=\mathbb E\,\partial_\kappa\log\hat Z_\rho$ and $\hat Z_\rho$ the probability that the Gaussian passes the test (§22.2), $1-\hat Z_\rho$ being of the order of the refusals.*
3. *Up to such terms* $\mathrm{Var}\sum_ah_a\lambda_a\le\mathbb E\min_\delta k\sum_a\rho_a^2(h_a+a_a\cdot\delta)^2$: *the stiffness of the limits against a change of $\kappa$ that the dispatch follows as well as it can.*
4. *Let $\bar\lambda$ be the exact derivatives of $\log Z$ with respect to the $a_{a0}$. They are $\ge0$, $\sum\bar\lambda_aa_a=c$, and*
$$c\cdot\mathbb Ex-\Big(-\sum_a\bar\lambda_aa_{a0}\Big)=n .$$
*So in money the mean cost lies above the optimum, the value of the prices below it, and their distance is $n/\beta$.*

*Proof.* (1) is the condition for the minimum $\hat x$. (2) $Z=\int Z_\rho\,d\rho$ with $Z_\rho=C_\rho\,e^{-\varphi_\rho(\kappa)}\hat Z_\rho$, $\varphi_\rho=\min_x\big[c\cdot x+\frac k2\sum(1-\rho_au_a)^2\big]$; $C_\rho$ holds the $\rho_a$, $c_g$ and the determinant of $M$, none of which depends on $\kappa$ (at $b=0$). $-\partial_\kappa\varphi_\rho=\sum h_a\lambda_a$ by the envelope theorem. (3) Differentiate twice: $\partial^2_\kappa\log Z=\mathbb E[-\partial^2\varphi_\rho]+\mathrm{Var}(\partial\varphi_\rho)$ without the terms in $\hat Z$; $\partial^2\varphi_\rho$ is the minimum in (3), and $\log Z$ is concave in $\kappa$ by Prékopa. (4) Moving a limit outwards enlarges $Z$; translations give $\sum\bar\lambda_aa_a=c$. Enlarge $P$ about $\bar x=\mathbb Ex$ by $1+\varepsilon$: $\log Z$ changes by $\varepsilon\sum_a\bar\lambda_au_a(\bar x)$, and also by $\varepsilon(n-c\cdot\mathbb E(x-\bar x))=\varepsilon n$. Insert $\sum\bar\lambda_aa_a\cdot\bar x=c\cdot\bar x$. Weak duality gives the rest. $\square$

- *The exchange of derivative and mean in (2)* follows from log-concavity (referee): $D_h=\frac1h\log\frac{Z_\rho(\kappa+h)}{Z_\rho(\kappa)}$ is monotone in $h$, and Jensen gives $\mathbb ED_h\le\frac1h\log\frac{Z(\kappa+h)}{Z(\kappa)}$ for $h>0$, the reverse for $h<0$; let $h\to0$. It fails where two limits coincide in *all* variables: then $\mathbb E|\lambda_a|=\infty$.
- *What is not proved:* a bound for $e$. Tested below: 0.3 % at $k=16$, invisible from 24 on.
- (1) explains why the noise is small: a scarce unit's price is what the others cost, and that balance holds in each round, not only on average. For a single pressed limit there is no noise at all.
- (3) can be infinite. If two limits on the same side nearly coincide, their *sum* is quiet, but how it is split is as noisy as $\sqrt k/u$, with a heavy tail. **Clip the price of a limit** at a multiple of what prices can be; without that single rounds spoil a capacity chain (§23.4). *Clipping is not free:* where two limits coincide the clipped price is off by about half a marginal price, with opposite signs on the two sides. Over a smooth load curve that cancels, at a plateau it does not. So record the part cut off, per capacity; its mean must be small against the capital cost.
- With reflections (22 §22.3) successive $\lambda$ swing around the mean: $\tau<1$ round.
- For conjugate gradients (22, Prop. 19): $\hat x$ needs its own solve, whose error enters $\lambda$ directly and does **not** average out, since it is a function of $\rho$ with a mean of its own. It must be small against the accuracy wanted of the *average*. Check with a tighter solve every hundredth round.

## 23.2 Tests of the score
**Against quadrature** (`scripts/check_price_chain.py exact`): one node with gas up to $G$, dump, shedding; derivative with respect to $G$, 2 000 chains of 1 300 rounds.

| $G$, load | exact | $k=4$ | 8 | 16 | 24 | 24, $\alpha=0.8$ |
|---|---|---|---|---|---|---|
| 3, 6 (scarce) | 3.0004 | 2.607 | 2.859 | 2.990 ± 0.001 | 3.002 ± 0.002 | 3.001 ± 0.001 |
| 3, 3 (two limits coincide) | 3.0000 | 1.92 | 2.60 | 2.95 ± 0.02 | 2.96 ± 0.02 | 2.99 ± 0.01 |
| 3, 1 (ample) | 0.0524 | −0.025 | 0.048 | 0.053 ± 0.002 | 0.055 ± 0.002 | 0.054 ± 0.001 |
| 1, 1.2 | 2.0800 | 1.283 | 1.830 | 2.074 ± 0.005 | 2.079 ± 0.006 | 2.081 ± 0.004 |

**On the network** of 22 §22.4 (16 nodes, 24 steps, `scripts/check_dual_score.py`), 1 200 rounds, €/MW over the horizon:

| scarce gas, units from most to least valuable | 1 | 3 | 5 | 8 |
|---|---|---|---|---|
| **prices of the solve:** mean | 60 100 ± 6 | 45 900 ± 24 | 38 100 ± 21 | 23 200 ± 7 |
| scatter of one round | 311 | 952 | 951 | 399 |
| $\tau$, rounds | 0.5 | 0.8 | 0.6 | 0.3 |
| **line draws, gas with shedding:** mean | 60 000 ± 38 | 45 600 ± 296 | 38 000 ± 544 | 23 100 ± 41 |
| scatter of one round | 682 | 4 930 | 5 350 | 583 |
| $\tau$ | 4 | 4 | 12 | 6 |
| line draws, gas with dump: scatter | 15 900 | 19 300 | 13 700 | 15 100 |

- In the row with two coinciding limits the variance diverges (slowly), so its errors are too small.
- Of 30 comparisons with line draws (ample and scarce gas) two deviate by more than 2.5 errors (4.6 and 6.4). In both this line estimate has a heavy tail, so few rounds carry its mean and its error is too small; the other line estimate agrees with the prices.
- Stores (power) 14 400 to 24 500 with a scatter of 550 to 900; saturated lines 35 000 to 46 000 with 1 400 to 2 400. All from the same solve.
- With *ample* gas the scatter is 60 to 270 €/MW over 24 steps, whatever the mean, so perhaps 1 000 over a year of 365: 2 % of a capital cost of some 50 000 €/MW. For idle units an average over the unit's own line (15: 0.01 capital costs) is as good.
- Scatter grows like $\sqrt T$, the score like $T$. For a year at daily steps expect less than 1 % for scarce units, more where few steps are scarce.

## 23.3 A gap for free
The same runs, with the optimum of the linear program ($n=1\,224$, one unit of $1/\beta$ = 1 042 €):

| million € | value of the mean prices | optimum | mean cost of the sampler |
|---|---|---|---|
| ample gas | 10.464 | 10.545 | 11.742 |
| scarce gas | 105.36 | 105.52 | 106.64 |

- The distance of the outer two is $n/\beta$ within 0.3 %. The prices sit 7 and 15 times closer to the optimum than the states.
- The negative part of the averaged prices was $2\cdot10^{-4}$ of their sum: not exactly feasible, only up to noise.
- **Use:** every run of the sampler comes with a bound on how far its states are from the optimum, without a solver for the linear program. (To make it a strict bound set negative averaged prices to 0 and put the missing balance on the limits of shed and dump.) And the temperature needed for a gap of 0.1 % is known beforehand: $\beta=n/(0.001\cdot\text{cost})$, as in 16.

## 23.4 The capacity step with momentum
The capacities have their own temperature, $r=\beta_k/\beta_v=10^{-3}$: their law is $\propto e^{-r(\beta_vK(\kappa)-\log Z(\kappa))}$. Two limits set the speed.
- *How far may one step go?* The dispatch must follow. Measure a step by $J=\delta^2H$, $H=-\partial^2\log Z$ (15 calls the resulting loss the jump).
- *How far must it go in all?* The spread is $1/\sqrt{rH}$, that is $1/\sqrt{Jr}$ steps.

A Langevin step is a random walk: $\tau=\frac4{Jr}$ rounds. With momentum (underdamped, friction twice the frequency) the way is walked in one direction: $\tau=\frac4{\sqrt{Jr}}$. (Both as integrated autocorrelation times.) A noisy score heats the capacities by a factor $1+\frac14r\sqrt{Jr}\,\mathrm{Var}(s)/H$, which is nothing here.

**Test** (`check_price_chain.py chain`): a base unit of capacity $\kappa$ before gas, 120 steps with different loads, no stores; law of $\kappa$ known (10 000 ± 761 MW), $r=3\cdot10^{-3}$. One Gaussian round per capacity step, price score, following along the response of the solve. 32 chains × 12 000 rounds.

| step | $J$ | mean | spread | $\tau$, rounds | formula |
|---|---|---|---|---|---|
| Langevin | 0.3 | 10 151 ± 88 | 811 | > 550 | 4 400 |
| | 3 | 10 017 ± 26 | 764 | > 297 | 444 |
| momentum | 0.1 | 9 997 ± 24 | 782 | 195 | 231 |
| | 0.3 | 9 993 ± 15 | 755 | 133 | 133 |
| | **1** | **10 005 ± 13** | **752** | **71** | 73 |
| | 3 | 10 063 ± 52 | 794 | 74 | 42 |
| | 10 | 10 115 ± 54 | 840 | 117 | 23 |

- Up to $J=1$ right within the errors and as fast as the formula. Beyond that the following fails too often. A refused capacity step turns the momentum round, so refusals must be rare; where the response would cross a limit, 0.3 of the old distance is kept.
- **Without clipping the prices the chain is wrong** (spread 1 445 at $J=1$, far worse at 3): the heavy tail of §23.1.
- *Limits:* one capacity, no stores, a dispatch that relaxes in a few rounds. The Langevin rows are too short to show their $\tau$ (the batches hold 600 rounds). A score that is late by $\tau_d$ rounds, because the dispatch needs them, widens the variance by $1/(1-\frac12\sqrt{Jr}\,\tau_d)$ (referee; seen as predicted). That is for a score that belongs to the *old* capacity. A score at the new capacity with a dispatch that is still behind errs the other way: it pulls back like a friction and cools (27 §27.2). That is of first order: $Jr\tau_d^2=0.1$ already costs 20 %, so $\sqrt{Jr}\,\tau_d\lesssim0.1$ and $\tau\gtrsim40\,\tau_d$. With several capacities $H$ becomes a matrix, and what counts is how well the mass approximates it.

## 23.5 Capacities as coordinates of the draw
At one temperature ($r=1$) capacities and dispatch have a linear density on one polytope, so Theorem 16 applies to both together: the capacities are $d$ more coordinates, a border of the matrix. No score, no lag, no following: the solve moves a capacity with the best response of the whole year.

**Test** (`scripts/check_capacity_network.py joint`): square grid with voltage law, cyclic time, stores at a quarter of the nodes; gas, wind, store power and lines free. $\tau$ in rounds, $k=26$ to 32, $\alpha=0.8$; optimum from the linear program.

| nodes, steps (capacities, limits) | factor on $\beta$ | mean total cost over the optimum | $\tau$ of the total | $\tau$ of single capacities, median / 90 % |
|---|---|---|---|---|
| 9, 12 (32, 816) | 1 | 11 % | 7 | 34 / 58 |
| 9, 48 (32, 3 264) | 1 | 10 % | 4 | 36 / 92 |
| 9, 192 (32, 13 056) | 1 | 8.9 % | 11 | 20 / 28 |
| 25, 48 (96, 9 792) | 1 | 8.3 % | 10 | 25 / 35 |
| 9, 48 | 10 | 1.1 % | 5 | 14 / 53 |
| 9, 192 | 10 | 0.90 % | 8 | 22 / 33 |
| 25, 48 | 10 | 0.84 % | 8 | 16 / 27 |
| 9, 48 | 100 | 0.11 % | 6 | 9 / 17 |

- **No growth** with the number of steps, of nodes, nor with the temperature. (The values at 192 steps and 25 nodes come from 700 to 1 000 rounds and cannot show a $\tau$ much above 40.)
- In 12 §12.4 a capacity was the hub that made alternate draws need of the order of $T$ rounds. Here it costs nothing visible, because dispatch and capacity move together.
- Both far starts (capacities 1.6 and 0.5 times the usual, the latter at 7 times the optimal cost) reach the mean, with the damped warm-up of 22 §22.5.
- **A near-optimal solver for capacity expansion** follows: states within 0.1 % of the optimum, one after another, each 10 to 20 solves from the last. For a single solution an interior-point method needs no more solves; the gain is many independent near-optimal ones, exactness with inexact solves (22, Prop. 19) and a gap known beforehand (§23.3).
- *The border with the cheap matrix:* tested since, [28](28_capacity_solver.md). It needs no dense border, 11 to 16 iterations.

**What one temperature does not give** is the wide spread of capacities the project wants, $\beta_k=10^{-3}\beta_v$: the excess cost is shared equally among all $n+d$ coordinates, and the capacities are few. The chain of §23.4 with many capacities (`momentum`, mass from the solves) is a first attempt only: $\tau$ of 400 to 1 000 rounds and more at $r=0.01$, and the check of the temperature (mean of force times distance) shows that it had not settled. At $r=1$ it is wrong, as expected, because the dispatch does not keep up. Directions in which the dispatch is stiff and the cost is flat need another mass than those where both agree. **Few long steps do much better: [27](27_long_capacity_steps.md).**

## 23.6 What it means
1. **For the measuring session** (X14 in [NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md)): record the price sums of all capacities in the runs of E61 and compare their noise with the scores in use.
2. The capacity score of a scarce unit was the noisy part of the present sampler (E57, E58). If this holds on the real system, the averaging over many states between capacity steps is no longer needed for the noise, only for the relaxation of the dispatch.
3. *For the optimiser* (16): at falling temperature the same quantities are the steps of a primal–dual method with noise. The prices converge first.
4. *Open:* a bound for $e$; two temperatures for many capacities: **done since, by long steps, [27](27_long_capacity_steps.md)**; the score when a capacity also scales the availability (wind, solar): then $h_a$ is the availability on the balance, no other change.
