# 27. Long capacity steps at two temperatures

2026-12-24. Status: estimates in a quadratic model, and tests on toys: one node against a law known by quadrature (`scripts/check_long_steps.py`), small networks (`scripts/check_capacity_network.py long`). On the real system: two runs of 500 steps at 40 nodes (§27.10). §§27.1–27.2 refereed ([reviews/08](reviews/08_skipping_long_steps.md)); the second row of the table there was wrong and is repaired, and how few rounds suffice after the drag is an observation, not derived.

## In short
- The capacities have their own temperature, $r=\beta_k/\beta_v\approx10^{-3}$. The chain of [23](23_prices.md) §23.4 moved them a little in every round, and with many capacities it needed 400 to over 1 000 rounds.
- **Better: few long steps.** Move all capacities by a fifth of their width, drag the dispatch along, take three rounds for the prices, next step. (On the real grid 20 rounds have to be thrown away before these three: §27.8.) On networks with 32 to 194 capacities **about 100 to 400 rounds per independent state of a typical capacity, for every $r$ from $10^{-2}$ to $10^{-4}$**, no growth with the number of steps. The rounds per step grow with the logarithm of the nodes (§27.5: 7 at 9 nodes, 10 at 100, with a primal–dual jump).
- The noise of the prices does not matter at small $r$, and the dispatch only has to *arrive*, not to be sampled for long. *Arriving takes longer on the real grid than on the toys: §27.8.*
- **What limits the step is a wall of the capacities' own law:** where supply stops covering the peak, the cost rises steeply. Steps of 0.4 widths run into it and heat the chain (mean off by more than a spread), *without a single refusal*. At 0.2 the means are off by up to 0.1 spreads on one node and about 0.4 for the total cost of the network, at 0.1 by nothing visible and about 0.1.
- **Free alarm:** the mean squared velocity must be 1 (or a little less, §27.3). It was 1.1 to 2.9 wherever the result was clearly wrong. *On large grids look at it per capacity too: a dozen hot ones among 1 344 raise the mean only to 1.12 and shift sums by up to 1.8 spreads (§27.11).*
- **On the real 40 nodes** step, prices and all sums come out right, but single gas units are exchanged between nodes too slowly: only their *sum* is held firmly. The sum needs a width of its own (§27.10; tested on a surrogate, not yet on the real grid).
- **Why sums of capacities are stiff, and what to do on a new grid** (§27.11, not refereed): without voltage law and losses more of one capacity never raises the value of another (Theorem 105), so the stiffest direction is always a sum and gets stiffer with the grid. The curvature is a shared part that hardly changes over the law plus $\nu_i/\kappa_i^2$ (confirmed on fresh states of the real runs). The solver's centre alone gives the stiff direction (overlap 0.985 with the real run at 40 nodes) and the widths (98 % within a factor of 1.5), without a learning run, once the cost a unit does not earn is counted (last section). *On a model law from the centre the number of steps does not grow from 40 to 256 nodes* (90 % of the capacities: 16 and 19 steps), with one stiff direction, if $k/\beta_\kappa$ is the same; colder capacities run hot. 1 730 nodes are open: the stiff frequencies grow, and more directions alone did not help.
- An accept test does not repair long steps: at 0.2 it costs more than it gains, at 0.4 the chain sticks.

## 27.1 The step
Law of the capacities: $\propto e^{-U}$, $U=r\,(\beta_vK(\kappa)-\log Z(\kappa))$; $\log Z$ is concave for fixed impedances, so $U$ is convex. Force $r(s-\beta_vK')$, $s$ the price sums of 23 §23.2, clipped as there.
1. *Move* the capacities by $\epsilon$ in units of their widths $\sigma_i$, with momentum (friction 1; order of the sub-steps: half kick, half way, friction and noise, half way, half kick). At a bound the velocity turns round.
2. *Drag.* The dispatch first moves to the centre of its Gaussian. Only if that needs no shortening do the capacities move, with the best response of the solve, as far as no distance loses more than 0.7 of itself. Repeat until the whole step is made and two rounds in a row needed no shortening. These rounds are not exact and need not be: they only make a start.
3. *Coordinates:* on a real system all this in $\log\kappa$, not $\kappa$ (§27.9).
4. *Prices:* three exact rounds, mean of their price sums. **On the real grid not enough straight out of a centre: throw 20 rounds away first (§27.8).**

*Widths:* $\sigma_i=(\text{spread of }\kappa_i/\text{spread of the force}_i)^{1/2}$, learned in the first third, then fixed. Not the spread alone: with it the chain heats already at $\epsilon=0.2$ (squared velocity 5.6), because the wall is much steeper than the rest. Diagonal; no matrix of all capacities was needed. *In detail* (`check_capacity_network.py`): force $=-\partial U/\partial\kappa_i$, so with the factor $r$; both spreads from the later half of the steps so far, renewed every ten steps; for a harmonic law the ratio is the spread itself, also while the chain is still arriving. Before the first estimate 0.3 of the smaller of $1/(\beta_k\times\text{annual capital cost per MW})$ and a quarter of the range.

*Capacities at a bound* (added 2026-12-24, night). There the force hardly changes, the ratio can become far too large, and the cap of a third of the range does not help if the range is wide. One coordinate with constant force, exact mean and spread 1 (`scripts/check_width_bound.py`):

| width, in spreads | 1 | 2 | 3 | 10 | 33 |
|---|---|---|---|---|---|
| mean at $\epsilon=0.1$ | 1.01 | 1.01 | 1.04 | **1.98** | **14** |
| mean at $\epsilon=0.2$ | 1.01 | 1.04 | 1.14 | **3.95** | **36** |
| squared velocity at $\epsilon=0.1$ | 1.00 | 1.00 | 1.01 | 1.74 | 11.6 |

On the network of 9 nodes this does not happen, also not with bounds ten times wider: no width was above 2.4 spreads, because the prices of all units move. **Safeguard:** $\sigma_i\le2/|\text{mean force}_i|$ (for a constant force two spreads; for a capacity away from its bounds the mean force vanishes and nothing changes). In the toys it changed neither means nor $\tau$ by more than about two errors (single runs). *Not* a cap by the spread seen so far: a short history shows too small a spread, small widths keep it small, and the capacities stick ($\tau$ of a typical capacity 1.2 to 1.7 times as long, the identity of §27.4 off by many errors).

With the wide bounds the hottest capacity (seen: gas units, a line) has a squared velocity of 1.5 to 9 at $\epsilon=0.2$ and of 1.2 to 4 at 0.1, with and without the safeguard. The wall is steeper there, seen from the width. On a real system, whose bounds are wide too, look at $\epsilon=0.1$ first.

Moving capacities before the dispatch is centred stalls the drag. That was the main fault of a first version.

## 27.2 Why so few rounds are enough
In a quadratic model: $U''=rH$, $H=-\partial^2\log Z$, $\sigma=1/\sqrt{rH}$, friction $\gamma$, mean of $n$ prices whose time is $\tau_s$ rounds. $P$: the stiffness of 23, Prop. 20 (3), a bound on the variance of one price.

| error | size | at $r=10^{-3}$ |
|---|---|---|
| noise of the prices heats by the factor $1+\dfrac{\epsilon^2\sigma^2r^2\mathrm{Var}\,\bar s}{2\gamma\epsilon}$ | $\le1+\dfrac{\epsilon}{2\gamma}\,r\,\dfrac{\tau_sP}{nH}$ | nothing, unless $\tau_sP/H$ is in the thousands |
| dispatch not yet arrived, distance $\chi^2$ of its law from the right one, factor $\varrho$ per round | force wrong by $\le\sqrt{r\,\chi^2P/H}\;\varrho^{n_0+1/2}\,\frac1n\sum_{i<n}\varrho^i$ in units of $1/\sigma$ (Cauchy–Schwarz; $n_0$ exact rounds thrown away, then $n$ averaged) | small only if $\chi^2$ is not huge |
| step length | $\propto\epsilon^2$, factor given by the steepest place of $U$ | **decides** |

- *Second row:* here $n_0=0$, so averaging more rounds removes this error only like $1/n$; throwing the first ones away removes it like $\varrho^{n_0}$. Valid for $\alpha=0$; with reflections $\varrho$ is a rate for late rounds only.
- *$\chi^2$ after the drag is not known.* Without a drag it would be hopeless: one capacity step is $\delta^2H=\epsilon^2/r=40$ squared spreads of the dispatch, $\chi^2\sim e^{40}$. That the drag brings it down to a moderate number is an assumption; what supports it is that one round of prices was as good as three and ten as good as three (§27.3, below).

So the smaller $r$, the less exact the prices have to be; what remains is the way itself. In widths it is the same for every $r$; the drag needs more rounds for a longer way in MW, but only slowly.

**Compared** (rounds per independent capacity state): Langevin with a small step per round $4/(Jr)$; with momentum $4/\sqrt{Jr}$, and at least $40\,\tau_d$ because of the lag (23 §23.4); long steps $\approx\tau_\kappa(\epsilon)\times(\text{drag}+3)$ without $r$.

*The lag* (prices at the new capacities, dispatch still behind) is a force against the velocity, $-V_{\kappa x}V_{xx}^{-1}V_{x\kappa}\Delta\kappa$ in a quadratic model: it adds to the friction without adding noise, and cools by about its ratio to $\gamma$. (A price that belongs to the *old* capacities does the opposite and heats, 23 §23.4; the bound $40\,\tau_d$ above is for that case.) After two calm rounds nothing of it was seen; fresh variables after the drag or ten rounds instead of three changed nothing.

## 27.3 Against a known law
One node, 48 hours, base and peak unit, shortage at 3 000 €/MWh, no stores; law of both capacities by quadrature. 64 chains × 1 000 steps, $k=20$, $\alpha=0.8$. The peak unit is the harder one: its law is one-sided, wall on one side, slow decay on the other.

| $r$ | $\epsilon$ | sum of the capacities: mean off by, in spreads | its spread, over the exact one | squared velocity, base / peak | $\tau$ of the sum, steps |
|---|---|---|---|---|---|
| 0.1 | 0.2 | +0.10 ± 0.03 | 1.04 | 1.04 / 1.03 | 30 |
| | 0.4 | **+0.64** | 1.35 | 1.23 / 1.33 | 14 |
| 0.01 | 0.1 | +0.01 ± 0.05 | 0.98 | 0.93 / 1.01 | 110 |
| | 0.2 | +0.11 ± 0.04 (second run +0.03) | 1.08 | 0.99 / 1.02 | 63 |
| | 0.3 | **+0.62** | 1.44 | 1.13 / 1.54 | 49 |
| | 0.4 | **+1.33** | 1.79 | 1.45 / 2.92 | 19 |
| 0.001 | 0.2 | +0.12 ± 0.02 | 1.03 | 1.05 / 1.09 | 22 |

*On the alarm:* for a harmonic force this splitting has the right positions but the squared velocity $1-\epsilon^2\omega^2/4$ ($\omega$: frequency in units of the width; 0.99 at $\epsilon=0.2$, 0.91 if $\omega=3$). So a value above 1 is a sure sign of an error, a value of 1.00 no certificate.

Right up to 0.2, then a sharp end. The method does not fail by its noise: one round of prices instead of three gave the same (+0.12).

## 27.4 Networks
Grid with voltage law, cyclic time, stores at a quarter of the nodes; gas, wind, store power and lines free. $\tau$ in capacity steps, times rounds per step. *Identity*: an integration by parts that must give 1.

| nodes × steps (capacities) | $r$ | $\epsilon$ | $\tau$ total cost / median single capacity | rounds per step | identity |
|---|---|---|---|---|---|
| 9 × 48 (32) | 0.01 | 0.2 | 34 / 36 | 8.4 | 0.99 ± 0.02 |
| | 0.001 | 0.2 | 8 / 12 | 13 | 1.01 ± 0.02 |
| | 0.0001 | 0.2 | 4 / 15 | 18 | 1.00 |
| 9 × 192 | 0.001 | 0.2 | 10 / 17 | 13 | 1.09 ± 0.04 |
| 25 × 48 (96) | 0.001 | 0.2 | 11 / 13 | 19 | 1.02 |
| 49 × 24 (194) | 0.001 | 0.3 | 3 / 8 | 31 | 0.95 ± 0.01 |
| 9 × 48, 10 times colder | 0.001 | 0.2 | 14 / 23 | 21 | 0.97 ± 0.05 |

- 150 to 500 rounds for a typical capacity, up to twice that for the slowest tenth. (Rows from single runs; the first from four seeds. The rows with 192 steps and with 25 and 49 nodes used a slightly different order of the sub-steps.)
- *Far starts* (capacities 1.6 and 0.5 times the usual, the latter at 3.4 times the cost): both arrive within 10 steps, means 424.0 ± 1.2 and 420.9 ± 2.0.
- *Step length*, $r=0.01$, total cost, four seeds: 366.3 ± 0.2, 368.2 ± 0.3, 373.7 ± 0.2 at $\epsilon=0.1,0.2,0.4$. This follows $365.8+50\,\epsilon^2$; the spread is 6. Longer relaxation (15 rounds) does not change it. **Two step lengths and a line in $\epsilon^2$ remove most of it.**
- *With an accept test* (energy difference from the prices at both ends): 0.94, 0.80, 0.30 accepted at $\epsilon=0.1,0.2,0.4$, $\tau$ two to three times longer. The energy error has a heavy tail, from steps into the wall. (Tested with the older order of sub-steps. The test is not exact anyway, since prices are noisy.)

## 27.5 The drag grows with the grid, not with the year
$r=0.001$, $\epsilon=0.2$. Rounds of the drag per step, second half of the run:

| nodes × steps (capacities) | 9 × 24 (32) | 25 × 24 (96) | 49 × 24 (194) | 100 × 24 (405) | 196 × 24 (805) | 9 × 192 | 9 × 768 |
|---|---|---|---|---|---|---|---|
| as in §27.1 | 10 | 14 | 18 | 23 to 28 | 30 | 9.5 | 10.6 |
| without noise, along the centre | 8 | 12 | 15 | 20 | | | |
| **primal–dual jump** | 6.9 | 8.0 | 9.2 | 10.3 | 11.6 | 7.1 | |

- **Per factor 4 in the nodes about 7 rounds more:** a logarithm fits, $N^{0.37}$ as well. At 10 000 nodes that would be 45 to 130 rounds per step. (Runs of 70 to 900 steps, and at 100 and 196 nodes still short of an equilibrium of the capacities. In $T$ the widths in MW shrink as the cost of the year grows, which helps the longer rows.)
- *Why:* three quarters of the rounds move the capacities by a part of the step only, 0.3 of it at 9 nodes and 0.16 at 100. Somewhere a limit changes from far to binding, and it falls by at most a fixed factor per round. Interior-point methods have the same trouble when started from the solution of a neighbouring problem. Tried without effect: letting every capacity advance at its own pace; limits of 0.85 to 0.99 instead of 0.7. Harmful: a smaller $k$ during the drag, whose noise keeps asking for shorter steps.
- **Better: drag without noise** (`newton`): Newton steps towards the minimum of $c\cdot x-\sum\log u$, that is $\rho=1/u$, matrix $\sum aa^\top/u^2$, until one needs no shortening; then the exact rounds with fresh variables. About a fifth fewer rounds; all following exact rounds accepted; identity 1.00 ± 0.02 and the same total cost (816 to 830 ± 5 for all variants at 25 nodes, 809 ± 6 with 15 further rounds before the prices). So the centre is close enough to a typical state for the prices.
- **Best: a primal–dual jump** (`pd`; added later the same day). Give up the way: set the new capacities at once and solve for the new centre from the last *centre*, with distances $s$ and prices $\lambda$ as separate unknowns, both kept positive, while $s=Ax+b$ and $A^\top\lambda=c$ may be violated on the way. Target $s\lambda=\mu$, where $\mu=\min(10,\max(1,\text{largest relative violation}))$: a short rise of the temperature while limits are violated. Predictor and corrected direction, longer one taken, 0.95 of the way to the wall. Stop when $\mu=1$, all distances are right to 1 % and all products within a factor 3 of 1. Then the exact rounds.
  - **About one round more per factor 3 to 4 in the nodes**, instead of 5 to 7: at 10 000 nodes 15 to 20 rounds (extrapolated), not 45 to 130. (100 and 196 nodes: 80 and 48 steps, not in equilibrium.)
  - The law is the same: total cost 833 ± 7 at 25 nodes, 1 141 ± 8, 1 138 ± 4 and 1 132 ± 5 at 49 nodes (last two from far starts), Newton drag 828 ± 5, 1 134 ± 5; identity 1.00 ± 0.05, 1.04 ± 0.03, 0.96 ± 0.02; squared velocity 0.96 to 1.04; largest number of rounds in a step 53, from far starts.
  - *Two things that matter:* start from the last centre with its prices, not from the present random state (that sometimes never arrives); and stop tightly. With a loose stop it is one to three rounds shorter, but at 100 nodes only 0.75 of the exact rounds are accepted and the cost spreads too wide.
  - Each round: one matrix, two solves, as the Newton drag with conjugate gradients.
- *With conjugate gradients* a round of the drag costs two solves (centre and response) instead of one.

## 27.6 What it means
1. The capacity step no longer needs hundreds of sweeps of averaging. On the real 40 nodes at 0.2 to 0.4 s per round (E64), 150 to 500 rounds would be 1 to 3 minutes per independent set of capacities on four threads. *A guess from toys.* Test: X17 in [NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md).
2. **For any capacity step with momentum:** record the mean squared velocity per capacity. Refusals and noise say nothing about this error.
3. *Several weather years* sharing the capacities: each is dragged, the prices are averaged. The noise falls with their number; the drag waits for the slowest. Not tried, and not wanted before a fixed year is settled.
4. *GPU:* nothing but the solves of a round.

## 27.7 Open
- *The jump at real scale* (§27.5): conjugate gradients with its matrices, single precision.
- *Without random rounds at all:* prices from a centre whose limits are weighted by their leverages, [29](29_price_function.md).
- *The wall.* A cheap stand-in for $U$ that has it, such as merit order per hour or the highest of the cutting planes the prices give anyway ($U$ is convex), could carry the steep part in many small sub-steps without solves, and the prices only the difference. That allows longer steps; since the drag then takes more rounds, I expect a factor of at most 2.
- A proof: $U$ convex and the errors of §27.2 give bounds of the kind known for noisy underdamped Langevin, with the steepest curvature of $U$ in them.
- Impedances that follow the line capacity (13): $U$ need not be convex.

## 27.8 Prices that are wrong the same way in every step
Added 2026-12-25, after the first trial on the real 40 nodes (measuring session, E74). Prop. 33 is one line and not refereed.

**What was seen.** Price sums of rounds 1 to 3 out of a centre, against 620 rounds at the same capacities: too high for every carrier, by 13 % of the capital cost for gas, 7 % for batteries and hydrogen, 3 to 5 % for wind and solar. In rounds 10 to 12 still 2 to 3 % for wind and solar. So "three rounds are enough" (§27.1) was an observation on toys that does not carry over. The table of §27.2 has the right cure: averaging removes this error like $1/n$, throwing rounds away like $\varrho^{n_0}$.

**Prop. 33 (constant error of the prices).** Let the force be wrong by a constant, $f_i=r\,b_i$. Then the chain has the law $\propto e^{-U+f\cdot\kappa}$ in place of $e^{-U}$: exactly the law for annual capital costs lower by $b_i/\beta_v$ per MW. To first order the mean of any $g(\kappa)$ moves by $\mathrm{Cov}(g,f\cdot\kappa)$, so in units of its own spread by at most $\mathrm{sd}(f\cdot\kappa)$, reached by $g=f\cdot\kappa$.
*Proof.* $-U+f\cdot\kappa$ has the gradient of the wrong force; $U$ contains $r\beta_vK\cdot\kappa$. The derivative of a mean under $e^{tf\cdot\kappa}$ is the covariance; Cauchy–Schwarz.

- **No check inside the chain sees it:** squared velocity, the identity of §27.4 and the agreement of two starts all hold for the wrong law. It has to be measured at fixed capacities.
- *How bad is it?* An error of 2 % is a capital cost 2 % off, less than such costs are known. The yardstick inside the ensemble is $\mathrm{sd}(f\cdot\kappa)$; it grows with the number of capacities (at most like its root if they are independent), so a large grid needs smaller $b$ for the same number of spreads, not for the same meaning.
- *A second run with more rounds does not show it either.* 333 steps with $\tau$ of 14 to 28 steps: three errors of a difference are 0.9 to 1.2 spreads.
- **Side check:** at some steps go on for 60 rounds at the same capacities, compare the price sums used with rounds 31 to 60, restore the state. 14 times: error per capacity about 0.2 % of the capital cost for renewables, 1 % for gas and batteries, 2 % for hydrogen (estimated from the noise of one round), for 5 minutes per run.

**The error depends on the size of the capacity, and percent of the capital cost is the wrong measure** (29 December 2026, side checks of H86, 104 of them; `scripts/check_price_bias.jl`). Too high by, in % of the capital cost:

| capacity in units of $w$ | below 0.1 | 0.1 to 0.3 | 0.3 to 1 | 1 to 3 | 3 to 10 | shift of the sum, in its spreads |
|---|---|---|---|---|---|---|
| hydrogen | 21 ± 2 | 5.8 ± 0.3 | 1.4 ± 0.1 | 0.0 | −0.5 ± 0.1 | 0.07 |
| battery | 4 ± 6 | 2.0 ± 0.3 | 0.8 ± 0.1 | 0.3 | 0.1 | 0.08 |
| gas | 3 ± 4 | 0.0 ± 0.2 | 0.2 ± 0.1 | 0.3 ± 0.1 | 0.4 ± 0.2 | 0.13 |
| wind, solar | below 0.1 | | | | | 0.02 |

- *Averaged over the steps and stores hydrogen is 2.3 % off, more than the 2 % that H86's rule allows; averaged with the capacities as weights, as the rule does, 0.1 to 0.3 %.* The rule's reading is the better one: with an error $b(\kappa)$ the law gets the factor $e^{\phi}$, $\phi=\int b\,d\kappa/w$ (Prop. 33 with $b$ inside the integral), and a large $b$ on a short stretch near zero is a small $\phi$: 21 % on 0.1 $w$ is 0.02. **The verdict on H86 stands.**
- *The measure that counts* is the shift of a sum in its own spreads, to first order $\mathrm{Cov}(S,\sum\phi_i)/\mathrm{sd}(S)$; last column.
- **It grows with the grid.** At the same $b$ it is $b\cdot\mathrm{sd}(\sum\kappa_i/w_i)$, for independent capacities like the root of their number: 2.6 times larger from 256 to 1 730 nodes, 0.34 for gas. The error falls geometrically with the rounds thrown away, so $\ln\sqrt N$ over the decay rate more rounds make up for it: a logarithm, no new obstacle, but not nothing. Rule for the full grid: X53.

**A state carried along instead of the centre.** Out of a centre the error starts anew in every step. A state that moves along with the centre keeps its own: if every step adds an error $\delta$ of the same sign, the long run has $\delta/(1-\theta\varrho)$ ($\varrho$: decay over the rounds of a step, $\theta$: factor by which its distance from the centre is shortened to stay inside). On the numbers of the trial a factor of about 2 for wind and solar. If the sign follows the direction of the step, it cancels. A trial of one step cannot tell the two apart. And $\theta$ is set by the worst of all limits, so I expect it to fall as the grid grows. *Outcome of a pilot of 40 steps:* $\theta$ fell from about 0.9 to values between 0.1 and 0.6, the error for solar is 0.023 ± 0.002 with 10 rounds thrown away (from the centre with 20: 0.019 ± 0.005). Dropped. The single step had looked better because it went back and forth between two centres.

## 27.9 Capacities near zero: step in the logarithm
Added 2026-12-25, after stores of a few MW were thrown to thousands of MW in the first trial on the real grid. Check: `scripts/check_small_capacity.py`. Prop. 34 is not refereed.

**Prop. 34 (law near zero).** Let a store, or a unit, have one coordinate per step, let all its own limits be proportional to its capacity $\kappa$, and let the system be feasible without it. Then $\kappa\,\partial\log Z/\partial\kappa\to T$ for $\kappa\to0$, and the law of the capacity goes like $\kappa^{rT}$.
*Proof.* Put $x=\kappa y$ for its $T$ coordinates. $Z(\kappa)=\kappa^T\int_{Y}\Phi(\kappa y)\,dy$ with $Y$ fixed and bounded and $\Phi$ the integral over everything else, continuous and positive at 0. $\square$

*Exact numbers*, one store, 48 steps: $\kappa s=48.00$, 48.02, 48.55, 56.3 at 0.1, 1, 5, 20 MW. *Real 40 nodes:* $r\,s\,\kappa$ has the median 0.40 for hydrogen below 20 MW; $rT=0.365$.

- **Not an artefact of the method:** it is the volume of the dispatch, which every number of the ensemble contains. A capacity of no use has the mean $(1+rT)/(\beta_kK)$ instead of $1/(\beta_kK)$. With $\beta_v\propto n$ (30 §30.7) $r\propto1/T$, so $rT$ does not grow with the year; on the full grid it is of order 1.
- **Steps in $\kappa$ fail there, at every step length:** the force is $rT/\kappa$, and its mean square under the law diverges for $rT\le1$. Smaller steps make the hits rarer, not harmless.
- **In $\eta=\log\kappa$ the force is $r\,s\,\kappa+1-r\beta_vK\kappa$**, bounded near zero, and so is its noise, since the store's part of a round scales with $\kappa$. Against the exact law $\kappa^{0.365}e^{-\kappa}$ (20 000 chains):

| | $\epsilon$ | mean / exact | spread / exact | squared velocity | largest velocity |
|---|---|---|---|---|---|
| $\kappa$ | 0.05, 0.1, 0.2 | 9.4, 20, 44 | 63, 126, 280 | 64, 102, 256 | 1 800 to 6 500 |
| $\log\kappa$ | 0.05, 0.1, 0.2 | 1.000, 1.002, 1.001 | 1.000, 1.000, 1.001 | 1.000, 0.997, 0.989 | 5.6 to 5.8 |

- *So:* all free capacities in $\log\kappa$, widths learned there by the same rule, reflection at the bounds, floor 0.1 MW. Capacities far from zero lose nothing. Prices clipped by the size of $\kappa h_a\lambda_a$, on both sides alike; limits that do not scale with $1/\kappa$ cut off true prices of small capacities.
- *Why the toys of §27.3 and §27.4 did not show it:* all their capacities were needed, none came near zero.
- *Not tested:* many capacities at once in $\log\kappa$ on a network. The real 40 nodes come first.
- **A start near zero drifts, and that is no error.** There the force on $\log\kappa$ is constant ($1+rT$, or 1 for a renewable), the width becomes 2 and the capacity rises with a mean velocity; the squared velocity is 1 in equilibrium only. Known law, start at 0.005 of the scale: 1.0, 1.9 to 2.0, 2.5 to 3.1, 1.7 to 2.1, 1.0 to 1.1 in steps 1–10, 11–20, 21–30, 31–50, 51–100; after learning 1.00 and the law right to 1 %. Widths capped at 1 only stretch it. *Real 40 nodes, steps 12 to 18:* the 51 capacities near zero have a mean velocity of 0.83 and a scatter of 0.89 around it, the other 168 a mean of −0.04 and a square of 1.12 ± 0.11. So judge the squared velocity after the learning.

## 27.10 Exchanges between capacities: the sum gets its own width
Added 2026-12-25, after the first two full runs on the real 40 nodes (X17, H57: 500 steps from two starts). Checks: `scripts/check_exchange.py` (surrogate, 1 to 5 min), `scripts/check_stiff_directions.py` (the records). No proposition here; an observation, a model of it, and a proposal.

**What was seen.** Squared velocity 1.00, all sums agree within 1.7 errors, but 25 of 219 single capacities differ by more than three errors between the two starts, gas units by 1.9 GW (root mean square). The estimated $\tau$ still grew with the length of the run (9, 13, 15 steps at 280, 400, 500), so the errors were too small as well.

**Why.** Someone has to cover the peak, but it hardly matters who. The force on the *sum* of the gas capacities has a scatter of 1.3 per GW, common to all 40 units; what is left on a single unit is 0.1 to 0.2. The sum moves within 3 GW, a unit alone could move by 2 to 2.5 GW. One width per capacity must be small enough for the sum, and then the exchange crawls: with friction 1 it needs about $2s^2/\epsilon$ steps, $s$ the spread in units of the width.

**From the records** (in sample, steps 168 to 501 of both runs; own spreads as widths; the product of softest spread and steepest frequency is 1 in the ideal case):

| directions with their own width | 0 | 1 | 3 | 12 | 50 |
|---|---|---|---|---|---|
| steps in $\log\kappa$ | 91 | 37 | 34 | 31 | 31 |
| steps in the mixed coordinate | 68 | 30 | 25 | 21 | 21 |

- The one direction that counts is 93 % gas with equal signs: the sum. It is known beforehand and need not be learned.
- The softest spread left (4.5) is about what 219 capacities and some 27 independent samples give by chance ($1+\sqrt{219/27}=3.8$). The records can neither show nor exclude further slow directions.
- *Learning the metric from the run fails:* a linear fit of force on capacity from one run explains nothing of the other ($R^2\le0.07$). Stiff directions learned from one part of the record gained little on the other.

**The step.** Two changes:
1. *Coordinate* $\kappa=w\log(1+e^{z/w})$, $w=1/(r\beta_vK)$ (0.05 to 0.6 GW): the logarithm near zero (§27.9), $\kappa$ itself above $w$. In $z$ an exchange at constant sum is a straight line; in $\log\kappa$ it is curved. Force: $g(rs-r\beta_vK)+(1-g)/w$ with $g=1-e^{-\kappa/w}$.
2. *Widths* $L=D\,(1-(1-\rho)\,qq^{\mathsf T})$, $q=Da/|Da|$, $a$ = 1 for gas and 0 otherwise, $D$ the spreads of the single capacities. The sum then moves with $\rho|Da|$, the exchange with the full $D$. Cost $O(\text{number of capacities})$, no solve.

**Surrogate:** 40 units with $\kappa^{0.365}$ and free exchange, a one-sided wall for their sum whose position moves, sizes from the records (law known by exact moves; the first line has the widths of H57):

| widths | $\epsilon$ | friction | $\tau$ of one unit, steps | spread / exact | squared velocity |
|---|---|---|---|---|---|
| one per unit, 0.3 in $\log\kappa$ | 0.1 | 1 | 111 | 0.85 | 1.13 |
| | 0.1 | 0.5 | 45 | 0.74 | 1.29 |
| | 0.1 | 0.15 | 23 | 0.70 | 1.76 |
| | 0.05 | 1 | 318 | 0.98 | 1.00 |
| | 0.05 | 0.15 | 91 | 0.97 | 1.04 |
| sum with its own width | 0.1 | 1 | 36 | 1.00 | 1.01 |
| | 0.1 | 0.5 | 26 | 1.00 | 1.03 |
| | 0.2 | 1 | 18 | 1.00 | 1.10 |
| 160 units: one per unit, 0.3 | 0.1 | 1 | 49 | 0.61 | 1.27 |
| 160 units: one per unit, 0.15 | 0.1 | 1 | 419 | 0.84 | 1.03 |
| 160 units: sum with its own width | 0.1 | 0.5 | 25 | 1.00 | 1.07 |

- **It explains the outcome:** $\tau=111$ steps gives 1.9 GW between the unit means of two runs of 334 steps; seen: 1.93.
- **Less friction alone** is faster only where the chain is already too hot.
- **It matters more on larger grids.** With one width per unit the frequency of the sum grows with the number of units; with its own width $\tau$ stays the same from 40 to 160 units.
- *Limits.* The wall of the surrogate is harsher than the real one (squared velocity 1.13 there, 1.00 on the grid). It has one kind of unit and no network. Where lines are full, sums over regions may need their own widths too: a tree of regions would do it at the same cost up to a logarithm. *Not tested.*
- *The dense curvature of the price function* as metric would contain all this. After the first direction the records promise at most a further factor of 1.4, so it waits.

## 27.11 Units replace each other at every temperature: why sums are stiff, and which
Added 2026-12-27, *not refereed*. *Occasion:* §27.10 found one stiff direction, the sum of the gas units, and learned it from a run. With Theorem 98 ([31](31_crowding.md) §31.40) it follows for all units, with no unit type named.

**Theorem 105.** *Take a network of links and stores as in Theorem 98 (fixed impedances play no role: no voltage law; no losses), any steps, costs and demand. Let unit $a$ at one node and step run between 0 and $U_a$. Then for any two different units, at any nodes and steps,*
$$0\ \le\ -\frac{\partial^2\log Z}{\partial U_a\partial U_b}\ \le\ \varpi_a\varpi_b,\qquad\varpi_a=\frac{\partial\log Z}{\partial U_a}\ \text{(the price of the limit)}.$$
*Hence for capacities $\kappa_g$ with $U_{gt}=\alpha_{gt}\kappa_g$, any availability $\alpha\ge0$: more of one capacity never raises the value of another. In the law of the capacities at two temperatures, $U=r(\beta_vK-\log Z)$ (§27.1), $\partial^2U/\partial\kappa_g\partial\kappa_{g'}\ge0$ for any two units.*

*Proof.* $\varpi_a=f_a(U_a)$, the density of $x_a$ at its upper end, and $\partial\varpi_a/\partial U_b=f_{ab}(U_a,U_b)-f_a(U_a)f_b(U_b)$. By the corollary of Theorem 98 $f_{ab}(U_a,U_b)f_{ab}(x,y)\le f_{ab}(U_a,y)f_{ab}(x,U_b)$ for $x\le U_a$, $y\le U_b$. Integrate over $x$ and $y$: $f_{ab}(U_a,U_b)\le f_a(U_a)f_b(U_b)$. The lower bound is $f_{ab}\ge0$. The sum over steps keeps the sign; $K$ adds nothing off the diagonal. $\square$

With losses it holds where Theorem 104 holds. For links and stores the sign can be either: a line helps the unit behind it.

**What it says about the chain.** Let $\hat H$ be $\partial^2U$ over the units, scaled to diagonal 1. All its entries lie in $[0,1]$. By Perron its *stiffest* direction is a sum with weights of one sign, and its stiffness is at least the mean row sum, so it grows with the number of units that can replace each other. The soft directions are exchanges. One width per capacity has to serve both, and the number of steps grows with the ratio. That is what §27.10 saw with 40 gas units, and it must get worse with the grid.

**Which sums.** *Lemma 106 (the stiffness of an exchange is a distance).* *In the network of Theorem 98 let $d(a,b)=\partial_{ab}^2V$, the curvature when one unit more goes in at $a$ and out at $b$. Then $d(a,b)\le d(a,c)+d(c,b)$.* *Proof.* $\partial_{ab}=\partial_{ac}-\partial_{bc}$, so $d(a,b)=d(a,c)+d(b,c)-2\,\partial_{ac}\partial_{bc}V$, and the last term is $\ge0$ by Theorem 98. $\square$
With ground as $c$: $\partial_a\partial_bV=\frac12\big(d(a,0)+d(b,0)-d(a,b)\big)$. Places joined by free lines are close, places behind full lines far apart. Such a matrix is what a tree of groups can imitate: groups of places that are close, and one width for the sum over each group. The groups come from the distances, not from a map or from names.

**Measurement** (`scripts/check_capacity_curvature.jl`, `check_capacity_groups.py`). The solver of [28](28_capacity_solver.md) at its centre, 40 and 256 nodes, daily, near-optimal capacities; $H$ = curvature over the capacities after the dispatch has been eliminated (one solve per capacity), without the walls of the capacities' own bounds. This is the Gaussian model of $-\log Z$, with voltage law and losses, which the theorem leaves out. Only capacities whose own bounds make up less than half of the diagonal. Compared as metrics for the chain, by the ratio of largest to smallest eigenvalue of $H$ in the metric: the diagonal; the diagonal with the stiffest direction; a tree of groups from $d$ (average linkage; each group's weight half the difference of its height to that of the group above; *as programmed: the mean entry between the pairs that join in the group, less that of the group above, on the matrix scaled to diagonal 1*).

*Predictions, before the script was written:*
1. Of all pairs of units, at most 2 % have an entry of $\hat H$ below $-0.01$ (75 %).
2. The stiffest direction of the units has at least 95 % of its weight on one sign (85 %).
3. Its stiffness is 10 to 60 at 40 nodes (65 %) and 3 to 7 times that at 256 (60 %).
4. Diagonal: the ratio grows by at least a factor of 4 from 40 to 256 nodes (65 %). One direction more does not stop the growth (70 %).
5. Tree of groups: ratio at most a tenth of the diagonal's at 256 nodes (60 %), and it grows by less than a factor of 3 (55 %).

**Result at 40 nodes** (2026-12-27; 217 capacities, solves to $10^{-6}$; 256 nodes run).

| | $H$ alone, 146 capacities away from their bounds | $rH$ + own walls, $r=10^{-3}$, all 217 |
|---|---|---|
| pairs of units below $-0.01$; smallest | none; $+0.06$ | none; 0 |
| stiffest direction: stiffness, weight on one sign | 44 (units alone 42), 100 % | 40, 100 % |
| next | 4.4, 2.3, 1.8 | 3.5, 2.1, 1.5 |
| largest / smallest: diagonal | 19 300 | 5 610 |
| and 1, 3, 10 stiffest directions | 1 930, 791, 442 | 500, 218, 142 |
| **tree of groups** | **35** | **21** |

- *The sign holds although the grid has the voltage law and losses,* also for batteries and hydrogen nearly everywhere (smallest entry $-0.04$).
- **It agrees with the runs.** The chain's steps go with the root of the ratio (softest spread times steepest frequency). Second column: 75 with the diagonal, 22 with one direction; the records of §27.10 gave 68 to 91 and 30 to 37. So the Gaussian model at the centre describes the slow exchange, without a run.
- **More single directions do not help much, groups do:** root of the ratio 22 with one direction, 12 with ten, 4.6 with the tree. §27.10 expected at most a further factor of 1.4 from the records; they were too short to see it. In this model it is about 5.
- *Not shown:* the law at $r=10^{-3}$ is wide and $H$ changes across it; a fixed metric from one point can lose much of this. No chain was run with it.

**Does a metric from one point serve elsewhere?** *First try, failed as a test:* the capacity costs tilted by a draw from the Gaussian model and the centre sought again. With factors on the costs between 0.2 and 3 the centres landed far outside the law (some capacities ten thousand times larger, asked for were changes of 60 %). My predictions for it (tree at most 100, one direction at least 500, no pair below $-0.01$) cannot be scored there, but one thing is seen: with that much cheap capacity 0.4 to 2.6 % of the pairs of units are below $-0.01$, the smallest $-0.20$. *So with the voltage law and losses the sign is not a law of nature.*

*Second try: states that a real run visited.* H67 (40 nodes, two starts, 3 000 steps each): the capacities at steps 1 000, 2 000 and 3 000 of both runs, each held within 10 %, $H$ there, at the coldness of the run. The chain's own coordinate (§27.10: $z$ with $\kappa=w\log(1+e^{z/w})$, $g=d\kappa/dz$): compared is $A=g\,rH\,g+(\kappa+w)^{-2}$, the second term for how far a capacity can move before it meets zero. Metrics: from the centre; from the mean $A$ of the three states of one run, tried on the three of the other.
*Predictions, before the runs:* at most 2 % of the pairs of units below $-0.01$ in each state (75 %); stiffest direction of the units at least 95 % on one sign in each (80 %); tree from the centre: ratio at most 100 in at least four of six (60 %); one stiffest direction from the centre: median at least 300 (65 %); tree from the other run's three states: median at most 60 (60 %).

*Outcome at the six visited states.* Signs: no pair of units below $-0.01$ at any of them, the stiffest direction 100 % on one sign, stiffness 52 to 54 (both predictions right). *A fixed metric does not carry over* (both predictions for the tree **wrong**): median ratio 141 with the tree made at the state itself, 49 000 with that from the centre, 7 900 with that of the other run; one direction from the centre 9 400 (at least 300 predicted, right).

**Why, and the repair (found after seeing these states).** Largest over smallest value among the six states, medians:

| | capacity | $H_{ii}$ | $H_{ii}\kappa_i^2$ |
|---|---|---|---|
| batteries, hydrogen | 12 | 94 to 98 | **1.4, 1.1** |
| gas, wind, solar | 5 to 16 | **1.2 to 1.4** | 23 to 186 |
| couplings between two capacities (23 807 above 0.01) | | **1.16** (90 %: 1.22) | |

So the curvature has two parts: $H(\kappa)\approx P+\mathrm{diag}(\nu_i/\kappa_i^2)$. $P$ is what capacities do to each other; it hardly changes over the whole law. The other part is each capacity's own room, a constant over its square. Both can be read off at the centre alone, for all kinds by one rule: the shared part of $H_{ii}$ is the largest scaled coupling of $i$ to another capacity, the rest is $\nu_i/\kappa_i^2$. Root of the ratio at the six states:

| metric | six states |
|---|---|
| diagonal of the state itself | 98 to 168 |
| that and its stiffest direction | 38 to 66 |
| $rP+$ local part, from the centre | **3.3 to 5.8** |
| the same with a tree of groups for $P$ | **9.2 to 10.8** |

The local part has to follow the state ($1/\kappa_i^2$); that is a diagonal and costs nothing, but a chain with such a metric needs its correction terms. With a *constant* metric in the coordinate $z$ and the tree the root is only 41 to 69 instead of 90 to 153.

*Confirmation on fresh states* (steps 500, 1 500, 2 500 of both runs; $P$, $\nu$, tree from the centre, nothing changed). *Predictions, before the runs:* tree of $P$ + local part: root of the ratio at most 15 at all six (80 %); without tree at most 8 at all six (80 %); diagonal of the state itself at least 80 at all six (85 %). *At 256 nodes* I have no states; there the same rule can be tried only at the centre.
*Outcome (2026-12-27, evening): all three right.* Tree and local part 8.6 to 9.7, without tree 2.3 to 6.0, diagonal of the state itself 118 to 160, with its stiffest direction 45 to 65. Couplings again within a factor of 1.15 (90 %: 1.25) among the states.

**The recorded prices know it too, but at a fifth of the size** (`check_capacity_force.py`; found by looking, not predicted). Predicted price sum of each capacity from the centre alone, $s=\beta K-P(\kappa-\kappa_0)+\nu(1/\kappa-1/\kappa_0)$, against the 3 000 recorded steps of each run of H67:

| | hydrogen | battery | gas | wind at sea | wind on land | solar |
|---|---|---|---|---|---|---|
| correlation, median (both runs) | 0.97 | 0.96 | 0.82 | 0.76 | 0.75 | 0.77, 0.83 |
| slope, measured on predicted | 0.23 | 0.26 | 0.26 | 0.31 | 0.35 | 0.48 |

A fit learned from one run explained nothing of the other (§27.10); this one comes from no run. For the mean price of the gas units the parts of all six kinds want the same factor, 0.19 to 0.25 ($R^2$ 0.45 to 0.48; with factor 1 far below 0). *Why too strong:* the solver's centre gives every limit the weight 1, in the exact law the weights add up to the number of coordinates (Prop. 29): $n/m=136\,729/388\,798=0.35$. That explains the larger part; what is left (a factor 1.3 to 1.8 for most kinds) is not explained. *It hardly matters for a metric:* if the true curvature is 0.22 times the model's, the root at the twelve states is 5.2 to 6.7 with the right factor and 6.5 to 8.6 with factor 1. Diagonal then 50 to 85 and with one direction 18 to 31; the records gave 68 to 91 and 30 to 37 (§27.10), closer than with factor 1.

**Does a chain gain what the ratio promises?** (`check_capacity_step.py`.) *Model law* of the 219 capacities: $U=rf\,[\frac12\Delta^{\mathsf T}P\Delta-\sum\nu_i(\log\kappa_i/\kappa_{0i}-\Delta_i/\kappa_{0i})]$, $\Delta=\kappa-\kappa_0$, $f=0.22$, between the bounds, with $P$ from one of the *fresh states*, and noise on the force as recorded. *Present step* (H67): coordinate $z$, own widths, one stiff direction, $\epsilon=0.1$, friction 1. *New step:* momentum with the metric $G(\kappa)=r f'(P_{\rm tree}+\mathrm{diag}(\nu_i/\kappa_i^2))+\mathrm{diag}(\kappa_i+w_i)^{-2}$ from the *centre*; the price is asked once per step, the motion under $\frac12p^{\mathsf T}G^{-1}p+\frac12\log\det G$ in between is free of prices (implicit midpoint).
*Predictions, before the script was written:*
1. Present step on the model law: spread over mean per kind within 30 % of the records (0.55 to 0.88) for at least five of six kinds (55 %); median integrated time of $\log\kappa$ 15 to 45 steps (70 %; H67: 19 to 35).
2. New step at $\epsilon=0.2$: that time at most 10 steps (60 %).
3. Contrasts between gas units are faster by at least a factor of 3 (55 %).
4. $f'=1$ in place of 0.22 costs less than a factor of 1.5 (75 %).
5. Means and spreads of the two steps agree within their errors or 10 % (75 %).

*Outcome* (`check_capacity_step.sbatch`; present step 32 chains of 20 000 steps, new step 16 chains of 500 to 1 500):

| step, $\epsilon$ | $\log\kappa$, typical | 90 % of capacities below | contrasts of gas units | sum of wind on land | sum of gas, GW |
|---|---|---|---|---|---|
| present, 0.1 | 37 | 202 | 28 | 1 180 | 103.3 ± 4.5 |
| new, 0.1 | 32 | 58 | 14 | 29 | 100.4 |
| present, 0.2 | 17.4 | 101 | 13 | 604 | 102.6 |
| new, 0.2 | 17.2 | 27 | 7 | 14 | 98.4 |
| new, 0.4 | 9.2 | 13 | 3.6 | 7 | 95.3 |
| new, 0.8 | 6.2 | 15 | 2.0 | 3 | 90.8 |

(integrated times in steps). *1 right:* spreads within 30 % for all six kinds, typical time 37. *2 wrong:* 17, not 10. *3 wrong:* a factor of 2. *4 right:* a factor of 1.3. *5 wrong:* at $\epsilon=0.2$ the gas sum is off by one spread, that of a hydrogen store too wide by half; a coarser solution of the free motion was worse still (three spreads; from $\epsilon=0.4$ on it broke down). Solved finely it runs at 0.4, but the gas sum is 1.8 spreads off and hydrogen twice as wide as it should be.
- **The ratio of eigenvalues speaks of the slowest capacities, not of the typical one.** Its root fell by about 4 and so did the slow end (90 % quantile: 3.5 to 3.7). The typical capacity only feels $\epsilon$ and the friction, and gains nothing.
- *The model law is not the real one.* In the records the sums are fast (8 to 32 steps) and held twice as tightly; slow there are contrasts between gas units (median 44, largest 150) and wind at sea (27).
- **So at 40 nodes this step is not worth building.** The present one mixes there, and halving the time of the slowest exchanges would cost a more delicate integrator. Whether it is needed on larger grids depends on how the ratio with one stiff direction grows (256 nodes, below). If it has to be built, the free motion must be solved to parts of 0.025.

**Is the missing factor that of the weights?** (2026-12-27, night.) Away from bounds a stationary law has $\mathrm{Cov}(\kappa,\,r s)=-1$, so the slope above must equal $P_{ii}/(r\,\mathrm{Var}(P\kappa)_i)$, from the spreads alone. It does, kind by kind: slope over all steps 0.20 to 0.22 gas, 0.31 to 0.37 wind, 0.33 to 0.38 battery, 0.56 to 0.59 solar, 0.74 to 1.1 hydrogen; from the spreads 0.19 to 0.21, 0.32 to 0.46, 0.39 to 0.42, 0.57 to 0.65, 1.3 to 1.4. So the factor is real, neither lag nor noise, and *not the same for all*. The candidate that needs no learning: weights that add up to $n$ in place of the weight 1 per limit, by the recipe of [29](29_price_function.md) §29.8 with $e=0.35$ (`check_capacity_curvature.jl … weights`): centre and curvature of the capacity solver with these weights, everything else as before.
*Predictions, before the run:* the weights add up to $n$ within 2 % (95 %); slope of the recorded on the predicted price sums, now with factor 1: median per kind between 0.6 and 1.7 for at least five of the six kinds in both runs (55 %); largest over smallest of these medians smaller than now (4 to 5) (65 %); no kind's correlation worse by more than 0.03 (65 %).

*Outcome: half of it.* Weights add up to $0.9995\,n$ (right). Slopes with factor 1: hydrogen 0.70, battery 0.75 (0.24 and 0.26 before), but gas 0.16, wind 0.19 to 0.23, solar 0.28 to 0.35 (before 0.26, 0.30 to 0.36, 0.48): two of six kinds in the range, **wrong**; largest over smallest 4.7, **wrong**; correlations of gas, wind and solar fall from about 0.8 to 0.6, **wrong**. So the weights explain the *local* part $\nu_i/\kappa_i^2$, a store's own room. The *shared* part $P$ is 3 to 7 times too strong with either kind of weights. A likely reason, not tested: a logarithmic barrier lets every hour contribute to $P$, also hours with room to spare, where in the exact law the price falls off exponentially. *For use:* shapes from the solver with weight 1, one number for the size of $P$ learned from the run's own forces; a metric hardly cares.

**What it can be used for now: widths and stiff direction without a run.** The present step needs one width per capacity, one direction and its width; H67 had them from the 1 500 steps of H57 and H62. On a new grid there are no such runs. *Recipe:* draw from the model law made from the centre alone ($P$, $\nu$, one factor $f$; seconds on one core), take the spreads of $z$ as widths and the first direction of the model's forces. *Test at 40 nodes* (`check_capacity_step.py … widths`) against the widths H67 used and the direction of its recorded forces. *Predictions, before the run,* for $f=0.22$: widths within a factor of 1.5 for at least 75 % of the capacities (55 %); overlap of the directions at least 0.9 (65 %); its width $\rho$ within a factor of 1.5 (60 %). For $f=1$ in its place, a factor nobody had to learn: overlap still at least 0.9 (60 %), widths within a factor of 2 for 75 % (60 %).
*Outcome:*

| | widths within 1.5, within 2 | model width / used, median: hydrogen, battery, gas, wind at sea, wind on land, solar | overlap of the directions | $\rho$: model, runs |
|---|---|---|---|---|
| $f=0.22$ | 34 %, 55 % | 2.2, 1.9, 1.3, 1.5, 3.2, 2.3 | 0.937 | 0.102; 0.09 to 0.125 |
| **$f=1$** | 69 %, 82 % | 0.98, 1.03, 1.26, 1.45, **2.8**, 1.18 | **0.959** | 0.068 |

(against the spreads seen in H67 instead of the widths it used: 77 %, 84 %, overlap 0.974 for $f=1$.) Right: overlap and $\rho$ for $f=0.22$, overlap and widths for $f=1$. Wrong: widths for $f=0.22$. *So the factor nobody has to learn is the better one here:* it is too stiff in $P$ and so makes up for the exchanges that the model law allows and the real one does not. *Weak point:* wind on land comes out nearly three times too wide; such widths would heat the chain. **Recipe for a new grid:** widths and direction from the centre with $f=1$, the first 100 steps with $\epsilon=0.05$, then new widths and direction from the chain's own record as in H62 and H67. The mean squared velocity (1) tells if a width is too large. Cost: one solve per capacity (40 nodes 3 min, 256 nodes about 3 h on 16 cores), no run.

### 256 nodes
*The curvature table stands. The runs on the model law in this section and its correction used a law with a missing cost term; their numbers are replaced by the last section.*

Computed 2026-12-27, 23:30, in eight parts of 168 columns (`part=i/8`, 40 min each; the first try in one piece grew too slow and was stopped). 1 344 capacities, 836 away from their bounds, same relative coldness as the 40 nodes ($n/\beta=1.5$ % of the cost). In brackets the 40 nodes.

| | $H$ alone, away from bounds | $rH$ + own walls, $r=10^{-3}$, all |
|---|---|---|
| pairs of units below $-0.01$; smallest | 1.36 %; $-0.47$ (none; $+0.06$) | 0.15 %; $-0.36$ |
| stiffest direction of the units: stiffness, weight on one sign | 145 (42), 100 % | 133, 100 % |
| largest / smallest: diagonal | 335 000 (19 300) | 29 700 (5 610) |
| and 1, 3, 10, 30 stiffest directions | 36 800, 18 000, 4 250, 2 130 (1 930, 791, 442, –) | 3 070, 1 440, 374, 210 (500, 218, 142, –) |
| tree of groups | **4 510** (35) | **941** (21) |

*Predictions of the start of this section:* 1 right (1.4 %, not far from the 2 %), 2 right, 3 right (3.4 times), 4 right (17 and 5 times; with one direction 19 and 6), **5 half wrong:** the tree is below a tenth of the diagonal, but it grows by a factor of 45 to 130, not 3. *The tree does not do on 256 nodes what it did on 40;* single directions are as good.

**How many steps, then?** The ratio speaks of the slowest capacities only. So the present step again on the model law from the centre, at both sizes with their own temperature, widths and directions learned from the model law itself, 0 to 30 directions with a width of their own (`check_capacity_step.py … directions`). *Predictions, before the run* ($f=1$, $\epsilon=0.1$, integrated times of $\log\kappa$ in steps): (1) typical capacity, one direction: at 256 nodes 0.7 to 1.5 times that at 40 (70 %). (2) 90 % quantile, one direction: 1.5 to 3 times that at 40 nodes (55 %). (3) Ten directions lower the 90 % quantile at 256 nodes by at least a factor of 1.5 against one (55 %). (4) Without any direction the 90 % quantile at 256 is at least twice that with one (60 %).

*At the setting of the predictions the chain runs hot* ($r=10^{-3}$, $\epsilon=0.1$, relative coldness of the dispatch 1.5 %): at 256 nodes with 0, 1, 3, 10 and 30 directions, at 40 nodes with 0 and 1. So (2) to (4) cannot be scored there. What decides is how cold the *capacities* are, $k/\beta_\kappa$ with $\beta_\kappa=r\beta$ and $k$ their number: the energy they may waste. H67 had $5.5\cdot10^9$ EUR; the setting of the predictions has only 1.4 (40 nodes) and $1.6\cdot10^9$ (256). *Chosen after seeing this*, other $r$ at 256 nodes ($\epsilon=0.1$, $f=1$; times of $\log\kappa$ in steps; sums and contrasts are single runs, some tens of per cent uncertain):

| nodes, $\beta$, $r$ | $k/\beta_\kappa$, $10^9$ EUR | directions | typical | 90 % | 99 % | sums of a kind | gas contrasts, median (largest) |
|---|---|---|---|---|---|---|---|
| 40, H67 itself (real run) | 5.5 | 1 | 12.5 | 39 | – | 8 to 32 | 44 (150) |
| 40, $4\cdot10^{-5}$, $10^{-3}$ | 5.5 | 1 | 20 | 31 | 50 | 17 to 42 | 37 (48) |
| 40, $1.59\cdot10^{-4}$, $2.5\cdot10^{-4}$ | 5.5 | 1 | 21 | 28 | 54 | 19 to 48 | 34 (45) |
| **256, $8.36\cdot10^{-4}$, $2.93\cdot10^{-4}$** | 5.5 | **1** | **21** | **28** | 45 | 13 to 26 | 33 (51) |
| 256, same, $5\cdot10^{-4}$ | 3.2 | 1, 3, 5 | hot | | | | |
| | | 10 | 20 | 28 | 51 | 16 to 81 | 33 (69) |
| | | 1, $\epsilon=0.07$ | 29 | 39 | 63 | 15 to 35 | 47 (97) |
| 256, same, $10^{-3}$ | 1.6 | up to 30 | hot | | | | |
| | | 3, $\epsilon=0.05$ | 41 | 65 | 458 | 24 to 373 | 66 (1 229) |

- **At equal $k/\beta_\kappa$ the number of steps does not grow from 40 to 256 nodes, and one direction is enough** (model law; hydrogen, gas, all kinds). Of the predictions, asked at this setting instead: (1) right (21 against 20 and 21), (2) wrong, no growth at all (28 against 31 and 28), (3) wrong, ten directions gain nothing, (4) without any direction it runs hot, so "at least twice" is true only in that sense.
- **The ratio of eigenvalues was the wrong measure.** It is ruled by the few softest capacities, whose own walls and the curvature of $\log\kappa$ carry them; the typical time does not see it. The tree is not needed.
- *What limits the step* is the steepest direction left without a width of its own. Its frequency times $\epsilon$ was 0.5 to 1.5 where the chain stayed calm and 1.1 to 4 where it ran hot, so this is no usable rule; the squared velocity decides. More directions than needed make sums slower: their widths are learned from sums that hardly move.
- *With $f$ between 0.25 and 1* the same times (20 and 26 to 28), so the open factor of the previous section does not matter here.
- *Colder capacities* need smaller steps or more directions, and a few capacities then become very slow. How cold they should be is a question to the owner of the ensemble, not to this test.
- *Not tested:* the dispatch. Whether it follows in 20 rounds at 256 nodes is what the real run has to show.

*Why the typical capacity does not notice the size, and what will* (estimate, from the learned widths and directions of both sizes at $5.5\cdot10^9$ EUR). A capacity's own scale is $w_i=1/(\beta_\kappa c_i)$. The mean of $\kappa_i/w_i$ is the capital cost divided by $k/\beta_\kappa$, here about 8 at 256 nodes: the same at every resolution as long as $k/\beta_\kappa$ is. The learned widths follow it: in units of $w_i$ the medians are 1.5 and 1.6 (hydrogen), 1.7 and 1.75 (battery), 2.8 and 2.5 (gas), 8.0 and 8.3 (wind on land) at 40 and 256 nodes. **But the stiff directions do grow:** the frequencies of rank 1, 2, 3, 4, 10 go from 19, 4.8, 4.5, 4.2, 3.0 to 48, 12.4, 11.6, 8.9, 5.9, a factor of 2 to 2.6, about $\sqrt k$. The first is the sum of gas at both sizes; at 256 nodes the second and third are gas with both signs, probably regions against each other. From 40 to 256 nodes this costs nothing, because one direction has its own width and the next stays just below the limit ($\epsilon$ times frequency 1.2; hot from 1.1 upwards in other cases). *There is no room left.* If the growth goes on, 1 730 nodes need several directions with their own width (by the list of frequencies perhaps 30 or more), or smaller steps, or a larger $k/\beta_\kappa$. Directions are cheap ($k$ numbers each); steps are not. So "no growth" holds between these two sizes, not beyond.

*Predictions for the real run at 256 nodes* (written before it; $r=2.93\cdot10^{-4}$, $\epsilon=0.1$, widths and direction from `curvature_256_widths_1_r0.000293.txt`): squared velocity below 1.15 without learning (65 %); 90 % quantile of the times of $\log\kappa$ 20 to 45 steps (65 %), largest contrast of gas units below 200 (60 %); widths of wind on land come out too wide against the spreads of the run by more than 1.5 (60 %, as at 40 nodes).

**Correction, 2026-12-28, 00:13: the mean squared velocity hides a few hot capacities.** The runs above had friction 1; the real step has 0.5 (H67, and H84 at 256 nodes). Repeated with 0.5, one direction, $\epsilon=0.1$: typical 13, 90 % 22 steps at 40 nodes (H67 itself: 12.5 and 39; the typical time now agrees), 11 and 19 at 256. But at 256 nodes the mean squared velocity is 1.12, and *all of the heat sits in about a dozen wind units* (up to 59). Against $\epsilon=0.03$, in spreads:

| widths, $\epsilon$ (256 nodes, friction 0.5) | $v^2$: mean, largest of a capacity | shift of the sums: wind at sea, on land, solar | typical, 90 %, 99 % | sums of wind, steps |
|---|---|---|---|---|
| spread, 0.1 | 1.124, **59** | **+1.8, +0.8, −0.6** | 11, 19, 38 | 10 to 16 |
| spread, 0.05 | 1.008, 5.3 | +0.4, +0.6, −0.1 | 22, 39, 72 | 48 to 57 |
| at most 3, 0.1 | 1.001, 2.8 | +0.3, +0.5, −0.1 | 11, 20, 45 | 56 to 74 |
| **at most 3, 0.07** | 0.999, 1.4 | 0.0, +0.1, 0.0 | **16, 29, 68** | 101 to 130 |
| at most 2, 0.1 | 0.996, 1.2 | 0.0, 0.0, 0.0 | 12, 26, 73 | 114 to 190 |

(Errors of the shifts 0.02 to 0.05. In one of the clean cases, at most 3 and $\epsilon=0.05$, wind on land is off by $-0.18\pm0.04$, so shifts below 0.2 mean nothing.)
- *Cause.* These units have widths of up to $170\,w_i$ and still visit zero. In the coordinate $z$ the wall at zero is about $w_i$ thick with the force $1/w_i$; a step of $\epsilon\sigma_i\gg w_i$ runs deep into it and is thrown back with the kick $\epsilon\sigma_i/w_i$.
- *Remedy, no unit type named:* shorten a width until the spread of the capacity's own force times the width is at most 3, with the stiffest direction taken out of the force (`width=cap3`). Some 70 of 1 344 widths change. The price: sums of wind need 100 to 130 steps instead of 10 to 16, but those short times belonged to a wrong law. At 40 nodes this is not needed: the real H67 has no capacity above 1.5, the model law none above 1.35.
- **The free alarm of this document is not enough on large grids.** Look at the squared velocity *per capacity*, not only at the mean.
- "No growth from 40 to 256 nodes" holds with these widths for the typical capacity and the 90 % quantile (at equal $\epsilon$: 13 and 22 against 11 and 20), *not* for the sums of wind.

*Predictions for the restarted real run* (H85, submitted 00:16; corrected widths, $\epsilon=0.07$; committed 00:13 as c649811. The run with the first widths, H84, was stopped at step 7 and nothing judged, so the predictions above for it are void): no capacity above 3 in squared velocity after step 200 (65 %); mean below 1.05 (75 %); 90 % quantile of the times of $\log\kappa$ 25 to 60 steps (65 %); sums of wind slower than 60 steps (55 %).

### The missing cost term (2026-12-28, 02:15): replaces the numbers of "256 nodes" and of the correction above
**The fault.** The model law took the slope of $\log Z-\beta K$ as zero at the centre $\kappa_0$. But at the centre the capacity's own walls help to balance it:
$$\beta K_i-s_i(\kappa_0)=\frac1{\kappa_{0i}}-\frac1{\bar\kappa_i-\kappa_{0i}}=:n_i .$$
For a unit that earns its cost, $n_i$ is small. A unit that does not is held by its lower wall alone, $n_i\approx\beta K_i$; its true law is an exponential with mean $w_i=1/(r\beta K_i)$, and the model made it wide. Found by the measuring session's run H85: the pull on five onshore units was constant at $-\sigma_i/w_i$. The share of its cost a unit earns, from the centre against H85's records: 0.009 and 0.011, 0.033 and 0.034, 0.050 and 0.051, 0.039 and 0.038, 0.035 and 0.034. *Remedy:* the term $-r\,n_i\kappa_i$ in the model law (`check_capacity_step.py`, now the default in the modes `directions` and `widths`; `net=no` gives the old law). No run and no unit type needed.

**Test against the real 40-node run** (H67; model widths over real spreads):

| | within 1.5 | within 2 | median: H2, battery, gas | wind at sea, on land, solar | direction's overlap |
|---|---|---|---|---|---|
| without the term | 77 % | 84 % | 0.99, 0.94, 1.00 | 1.23, **2.60**, 1.01 | 0.975 |
| **with it** | **98 %** | **100 %** | 1.01, 0.95, 0.95 | 0.96, 1.01, 0.92 | 0.985 |

Times of $\log\kappa$ at friction 0.5, $\epsilon=0.1$: typical 10, 90 % 34, largest 65 steps; the real run 12.5, 39, 94. *So the centre alone gives the law of the capacities well, at 40 nodes.*

**256 nodes, $k/\beta_\kappa=5.5\cdot10^9$ EUR, friction 0.5, one direction:**

| $\epsilon$ | $v^2$: mean, largest of a capacity | largest shift of a sum against $\epsilon=0.03$ | typical, 90 %, 99 %, largest | sums |
|---|---|---|---|---|
| 0.1 | 0.997, 1.08 | 0.02 ± 0.03 | 9, 19, 47, 74 | 8 to 16, wind at sea 35 |
| 0.07 | 0.998, 1.06 | 0.02 ± 0.02 | 12, 27, 69, 113 | 11 to 17, wind at sea 51 |
| 0.13 | hot | | | |

40 nodes at the same two temperatures ($r=2.5\cdot10^{-4}$, factor 3.97): 9, 16, 43, 56.

*What stands and what falls:*
- **Stands: no growth of the steps from 40 to 256 nodes at equal $k/\beta_\kappa$** (typical 9 and 9, 90 % 16 and 19), on a law that now agrees with the real one at 40 nodes. Also for wind.
- *Stands:* colder capacities run hot at 256 nodes and $\epsilon=0.1$: $r=5\cdot10^{-4}$ (fine at 0.07: 12, 27) and $10^{-3}$ (at 0.05: 17, 43, but single units take thousands of steps). At 40 nodes $r=10^{-3}$ is fine with one direction.
- **Falls: the capped widths.** With the right law the cap changes 21 of 1 344 widths and nothing measurable. The hot wind units were an effect of the wrong law. Their lesson stays: the squared velocity per capacity, not only the mean.
- **Falls: "larger grids need many directions".** 6 or 20 directions do not make a longer step or colder capacities possible. Two limits meet. (i) The curvature left after one direction has frequency 16.2, and a step needs $\epsilon<2/16.2=0.12$; with six directions it is 7.6. (ii) Wide units that come near zero, where the model's $\nu/\kappa^2$ grows. (ii) is probably too steep in the model: $\nu$ is up to thousands of times the number of time steps, while the true law near zero cannot have more than about one per time step (not worked out).
- *Not repeated with the term:* the comparison with the step on the full two-part metric ("Does a chain gain what the ratio promises?"). Its verdict, not worth building at 40 nodes, rests on the old law.
- *Growth of the frequencies* at equal $k/\beta_\kappa$, ranks 1, 2, 3, 10: 18.9, 3.6, 3.4, 2.0 at 40 nodes, 45.4, 12.1, 10.8, 4.0 at 256. By (i) one direction will not carry 1 730 nodes at $\epsilon=0.1$ if this goes on; whether several do is open because of (ii).

*Predictions for the real run H86* (256 nodes, these widths, $\epsilon=0.1$; sent before its data, committed there as 3ba3ac2): no capacity above 3 in squared velocity (85 %); mean 0.95 to 1.05 (80 %); 90 % quantile of the times 15 to 40 steps (70 %); widths within a factor 2 of the run's spreads for at least 90 % of the capacities (75 %); wind on land, median ratio 0.7 to 1.4 (75 %); all six points of the rule (60 %). H85 (capped widths) was stopped at step 103, nothing judged: its predictions above are void; its five hot units show that the first of them would have failed.

**Outcome (H86, judged by the implementing session, 29 December, 06:40): all six points hold. At a fixed weather year the capacities mix at 256 nodes, in no more steps than at 40.** Two starts (near-optimal and 1.5 times that), steps 201 to 1 500, 1 344 capacities; [../docs/barrier_test.md](../docs/barrier_test.md), section on H86.

| | predicted | H86, two starts | 40 nodes (H67) |
|---|---|---|---|
| squared velocity, mean | 0.95 to 1.05 | 0.995, 0.997 | |
| largest of one capacity | below 3 | 1.71 | |
| 90 % quantile of the times, steps | 15 to 40 (model law 19) | 27.9, 26.6 | 39 |
| median time | (model law 9) | 11.6, 11.5 | 12 |
| widths over the run's spreads, medians per kind | wind on land 0.7 to 1.4 | 0.84 to 1.05 | |
| starts beyond 3 errors | | 0.82 %, largest 3.8 | |

All predictions right as far as reported. **So widths and the one stiff direction can be had from the solver's centre alone, without a learning run, on a new grid.** The model law is too fast by a factor of 1.3 to 1.5. The slowest sum is gas, 94 steps in one start and 11 in the other: with 1 300 steps such a time is hardly measured. *Not shown:* finer steps than daily, 1 730 nodes; there one direction will probably not be enough at $\epsilon=0.1$ (frequencies above).

### From few solves instead of one per capacity
*29 December 2026, 10:01. `scripts/check_few_solves.py`, seconds; no predictions were written before it.*

The recipe takes one solve per capacity: 1 344 at 256 nodes, 8 688 on the full grid, and the number of solves times their size grows like $N^2T$. The curvature does not need them all: with diagonal 1 its eigenvalues at 256 nodes are 292, 114, 45, … 10.1 (10th), 4.5 (20th), 1.4 (50th), 1.0 (100th), so it is a diagonal and some 50 directions. *Few solves:* $H$ times $M_1$ vectors of random signs in units of $\kappa_0+w$ gives a first diagonal; $H$ times $M_2$ more, in units of that diagonal, gives a Nyström form of the stiff part, and leaving out one vector at a time the diagonal that is left. Then the model law as before, a force costing $O(kM_2)$ instead of $O(k^2)$. Widths over the spreads of H86 itself (steps 201 to 1 500, both starts):

| solves | within 1.5 | within 2 | too wide, at most | too narrow, at most | medians: gas, solar, others | overlap of the first direction | frequencies 1, 2, 3, 10 |
|---|---|---|---|---|---|---|---|
| 1 344, all | 92 % | 98.8 % | 2.6 | 3.4 | 0.91, 0.86, 0.82 to 1.04 | 0.995 | 56, 12.5, 11.2, 4.1 |
| 64 + 300 | 83 % | 94.8 % | 1.7 | 5.7 | 0.79, 0.73, 0.81 to 1.03 | 0.987 | 42, 9.1, 7.5, 3.3 |
| **64 + 160** (three seeds alike) | 82 % | 93.2 % | 1.6 to 1.9 | 6.3 to 6.9 | 0.78, 0.72, 0.89 to 1.04 | 0.94 to 0.95 | 37, 7.4, 5.8, 3.2 |
| 32 + 32 | 66 % | 86.4 % | 2.2 | 10.6 | 0.70, 0.62, 0.74 to 0.99 | 0.84 | 36, 5.9, 5.1, 3.2 |

- **About 220 solves give a usable start, and err on the safe side:** too narrow costs steps, too wide heats the chain. Solar and gas come out a quarter too narrow, since stiffness that neighbours share is taken for each unit's own. Adding the near partners from 100 further probes gained nothing (their entries are too noisy); 600 solves gain nothing within 1.5 either. What is missing can be learned from the run's own forces, as H62 and H67 did.
- *It does not choose $m$ and $\epsilon$:* the frequencies come out a third too low.
- **The number of solves will grow with the grid** (added 29 December, 11:00; `scripts/check_stiff_count.py`). I had written that some 50 directions are the stiff part, as if that were a constant. The 40 nodes say otherwise:

| nodes (capacities) | largest eigenvalue, diagonal 1 | above 2, 4, 10 | $rH$ in units of $\kappa_0+w$: above 10, 100 |
|---|---|---|---|
| 40 (219), at the runs' coldness | 97 | 5, 4, 2 | 13, 5 |
| 256 (1 344) | 292 | 39, 22, 10 | 51, 20 |
| exponent in the number of capacities | 0.6 | 1.1, 0.9, 0.9 | 0.75, 0.75 |

  So the stiff part is not a few Europe-wide sums but about one group per 10 to 20 nodes. *Predictions for the full matrix at 1 730 nodes, before it exists:* largest eigenvalue 600 to 1 300 (65 %); 70 to 160 of them above 4 (65 %); 64 + 160 solves put at least 75 % of the widths within 1.5 of those from all columns: 30 %. If the number does grow like the nodes, few random solves are no way to large grids; right sides that are local, one per kind at nodes far apart, plus a few for the Europe-wide part, would be (their number need not grow). *One direction in the step was still enough at 256 nodes:* the widths take up most of this, so $m$ need not grow as fast.

**So for the full grid at daily steps: all 8 688 columns once.** It is a preemptible job of hours, it gives $m$ and $\epsilon$, and it tells whether 220 solves are still enough there. I doubt it (above). *Done, 15:29: they are enough, my doubt was wrong* (X59: 95 % of the widths within 1.5 of those from all columns, and a chain with them holds $\epsilon=0.15$ in the law of the full matrix).

### The curvature of the chain's own form is the better one
*29 December 2026, 13:28. The implementing session noticed that the recipe takes centre and curvature from the capacity solver's form, in which charge and release of a store are apart (with burning), while the chain samples the form without. No prediction was written before the test.* Its card code makes the full matrix in either form (`barrier/gpu/scripts/curvature.jl`; 14 s at 256 nodes). $H_{jj}$ without over with burning, own bounds taken off, at equal capacities, medians: gas 0.59, batteries 0.69, solar 0.77, hydrogen 0.82, wind on land 0.86.

| model law from | within 1.5 of H86's spreads | within 2 | too wide, at most | medians: hydrogen, battery, gas | first frequencies |
|---|---|---|---|---|---|
| form with burning (as used in H86) | 92 % | 98.8 % | 2.6 | 0.85, 0.83, 0.92 | 54, 12.7, 11.1 |
| **form without, with its own prices** | 93 % | 99 % | **2.1** | 0.91, 0.89, 0.91 | 36, 9.6, 6.4 |
| form without, prices of the solver's form | 74 % | 85 % | **44** | 0.95, 0.95, 0.88 | 38, 10, 7.1 |
| recorded forces of H86 | | | | | 21 to 24 |

- **Used from now on: the form without.** A small gain everywhere, and the frequency nearer to the recorded one (still 1.6 times too high).
- *The prices must come from the same centre* (`scripts/check_centre_prices.jl`). In the solver's form what a capacity does not earn is known from its own bounds, $1/(\kappa-lo)-1/(hi-\kappa)$. In the other form, or where a start lifts capacities to 1 MW (four fifths of the wind units), it is not, and the widths of wind come out up to 44 times too large: the fault of H84 and H85 again.
- *Along the stiff direction* the run of H86 moves by 0.03 from step to step and wanders slowly by 0.2 (unit: widths). The valley is bent: its floor along a fixed direction depends on the other capacities. No harm at this size; a reason to look at it again if $m>1$ is needed.

### How fast the chain moves along flat directions, and whether there are other valleys
*29 December 2026, 13:30; question of the project owner. `scripts/check_flat_directions.jl` on the two starts of H86 (256 nodes daily, steps 201 to 1 500 each), in annual capital cost.*

| | times, steps |
|---|---|
| the 60 directions of largest spread (87 % of the variance) | median 23, 90 % 59, largest 135 |
| the five flattest: wind and solar moved between places | 20 to 63 |
| swaps of two places, by kind | median 18 to 30, 90 % 31 to 59 |
| total of a kind | 6 to 39; gas 11 in one start, 90 in the other |

- Two independent systems have 30 % of their capital cost in other places or kinds, at 47.8 ± 0.3 billion EUR a year in both. Ranges seen: wind on land 146 to 159 GW, solar 524 to 568, gas 67 to 83, batteries 23 to 32, hydrogen 3.2 to 4.5. Wind and solar replace each other (correlation of the totals −0.57).
- The starts agree in 59 of the 60 directions within 3 errors, the last is 3.8 apart. One slow direction is therefore not well settled, like the gas sum.
- *Flat directions are slower than single capacities, by a factor of 2* (median 23 against 12), not by orders of magnitude: a direction is as slow as its spread is wide in units of the step, and the widths are the spreads.
- **Other valleys:** the cost of a system as a function of its capacities is convex for a linear program with fixed lines, so all systems below a given cost form one connected, convex set. There are no valleys apart from each other, only long ones, and mixing two good systems gives a good one. *This is about the set, not quite about the law:* without burning the law has a small extra factor (29 §29.10) and is not strictly log-concave, so two maxima are not excluded by proof; nothing in the runs looks like them. Unit sizes in whole numbers, falling unit costs or line expansion with the voltage law would break convexity.
- **At 1 730 nodes** (H102, 30 December, daily steps, $\epsilon=0.15$ in place of 0.1): the 60 directions of largest spread hold 80 % of the variance, times median 16, 90 % 76, largest 143 steps; no direction is more than 2.7 errors apart between the starts. Swaps of two places: median 12 to 22, 90 % 18 to 43. Two independent systems have 29 % of their capital cost in other places or kinds, at 47.4 ± 0.1 billion EUR a year. In units of the step length the flat directions are 1.9 times slower than at 256 nodes in the 90 % quantile, single capacities no slower (25 against 28).

## 27.12 What the rounds add to the price at the centre is nearly a constant
*29 December 2026, 14:49. Rule and predictions: X55, written before the data. `scripts/check_centre_force.jl`, `.py`, `check_centre_share.py`.*

At 100 states each of both runs of H67 (40 nodes) and of both runs of H86 (256 nodes) the centre was found again and its price sums $s_c$ set beside those the chain had used, the mean of three rounds. $\delta=s_{\rm rounds}-s_c$, in units of the widths, noise taken off. The fit is made on one run and tried on the other, which began elsewhere.

| variance of what is left | 40 nodes: mean, 99 % | **256 nodes: mean, 99 %, largest** | 256, stiff direction in its own width | allowed |
|---|---|---|---|---|
| nothing fitted | 1.44, 8.9 | 0.11, 0.86, 3.6 | 0.07 | |
| **a constant per capacity** | 0.20, 2.6 | **0.007, 0.03, 0.08** | **0.006** | 0.2, 1, –; 0.2 |
| constant and slope | 0.05, 1.1 | 0.002, 0.02, 0.06 | 0.006 | |

- **The rule is met at 256 nodes, by a factor of 30.** At 40 nodes the constant alone would do for a share of one half; there $r$ is 3.4 times larger, and $\delta$ goes with $r$.
- *Why it is so small:* $\delta$ is the difference between the most likely and the mean dispatch. In the capacities it varies over the scale on which the set of binding hours changes, which is that of the widths, and in the force it carries the factor $r$, once for every limit that binds. The larger the system at a given slack per capacity, the smaller $r$ times the hours of one capacity.
- *Three calibrations give the constant* to 0.010 to 0.014, ten to 0.008 to 0.010, thirty to 0.008.

**What a share $p$ of the steps with rounds costs** (constant only, 256 nodes; $f=s_c+\hat\delta+\frac Ip(s_{\rm rounds}-s_c-\hat\delta)$, unbiased at every $p$):

| $p$ | variance added to the force: mean, 99 %, largest | squared velocity above 1: mean, 99 %, largest |
|---|---|---|
| 1 (today) | 0.003, 0.03, 0.10 | 0.0003, 0.003, 0.01 |
| 1/5 | 0.045, 0.24, 0.54 | 0.005, 0.02, 0.05 |
| **1/10** | 0.10, 0.51, 1.2 | **0.01, 0.05, 0.12** |
| 1/20 | 0.20, 1.0, 2.4 | 0.02, 0.10, 0.24 |

So rounds in every tenth step are enough. The rounds that remain can be more careful, 20 thrown away and 5 used: the error of arrival (§27.8) falls and the cost does not count.

**Warmer centres are worse, a colder one is better** (`check_centre_levels.jl`, 40 nodes, 50 states of each run, all products $M$ in place of 1; run without a prediction, in the hope that a warmer centre, which is reached sooner, would do):

| $M$ | 0.5 | 1 | 2 | 4 | 32 |
|---|---|---|---|---|---|
| root mean square of $\delta$, nothing fitted | 0.48 | 1.2 | 2.7 | 5.5 | 45 |
| variance left with a constant: mean, 99 % | **0.04, 0.5** | 0.20, 2.8 | 1.1, 12 | 4.9, 53 | 330 |
| with a slope | 0.02, 0.2 | 0.05, 1.1 | 0.3, 4.6 | 1.5, 20 | 85 |

$\delta$ is close to linear in $M$ and would vanish near $M=0.2$. *Reading:* at a centre every limit has a price $M/u$, also the many that are far from binding, and all hours in which a unit is not at its limit together pay for spare capacity. In the law itself a limit out of reach pays nothing. A colder centre has less of that. It costs more steps (45 against 34 with today's way). Not needed at 256 nodes, where the constant is enough at $M=1$; a reserve where $\delta$ turns out to be large, for instance near the edge of shortage.

**Can a cheaper centre carry the force in between?** *No* (on the recorded forces of H86; a quick test, script not kept). The force along the stiff direction changes by 200 to 1 000 times its unit variance within 1 to 5 steps, and neither the model matrix nor a response learned in 12 directions predicts more than half of that. All other directions are nearly constant. So every step needs its true centre; §27.13 makes that cheap instead.

## 27.13 The way to the new centre in eight steps
*29 December 2026, 13:50 to 14:40. Question of the project owner: can every step be made faster now? `scripts/check_warm_way.jl`; no predictions were written before it. (§27.12 is kept for X55.)*

**Why the way is long.** Today's search takes the Newton direction for distances $s$ and prices $p$ of all limits and shortens it until none of them falls by more than 95 %. *One* limit in two millions sets the length for all: at 40 nodes the first steps have lengths of 0.02 to 0.1, with the aim held ten times too warm on the way.

**The method** (`curve`). At the centre $s_ap_a=1$ for every limit: each pair lies on a hyperbola, and only $s=u(x)$ and the balance $A^\top p=\beta c$ are to be found. Newton's method on these curves:
1. direction as today, for $M=A^\top{\rm diag}(p/s)A$ and aim 1: $dx$, $ds=A\,dx+u-s$. One solve;
2. $x\leftarrow x+dx$, the full step, always;
3. each limit takes the part that grows: if $ds_a>0$, $s_a\leftarrow s_a+ds_a$ and $p_a\leftarrow1/s_a$; else $p_a\leftarrow(1-p_a\,ds_a)/s_a$ and $s_a\leftarrow1/p_a$.

End: $|u_a/s_a-1|<0.01$ for all limits, balance within 0.01, as today. *Why this is allowed:* on the curve both parts of step 3 agree with the Newton step to first order, so near the centre it converges quadratically (the last steps: $2\cdot10^{-1}$, $2\cdot10^{-2}$, $3\cdot10^{-4}$). The part that grows is linear, the one that shrinks is its reciprocal, so nothing becomes negative and no length has to be cut: a limit that would be passed by a thousand times its distance simply gets a thousand times its price. *What is not proved:* that it arrives from everywhere. It is a relative of two known methods: active-set steps read as Newton's method (Hintermüller, Ito, Kunisch, SIAM J. Optim. 13), whose number of steps does not grow with the mesh for many problems, and interior points in logarithms (Permenter, arXiv 2212.02294), which also keep the products exact but let the growing part grow exponentially.

| ways of a capacity step (record of H67, H86) | today: steps, solves, iterations, seconds | **curve** |
|---|---|---|
| 40 nodes daily, $\epsilon=0.1$, 4 ways | 28, 57, 440, 4.9 | **5, 5, 50, 0.6** |
| 256 nodes daily, 5 ways | 65, 130, 1 710, 38 | **8, 8, 290, 5.1** |
| 40 nodes, 100 steps of the record in one | 32, 64, 450, 3.8 | 12, 12, 93, 0.7 |
| 256 nodes, 26 steps of the record in one | 219 (halved once), 4 500, 103 s | 20 to 34, 410 to 750, 7 to 12 s |
| 256 nodes, 100 steps in one | 225 (halved once), 4 400, 104 s | 22 to 48, 420 to 940, 8 to 17 s |
| **40 nodes hourly**, $\epsilon=0.1$, 3 ways (10.0 M limits) | 66, 131, 2 920, 214 | **9.7, 9.7, 880, 50** |
| **1 730 nodes daily** (full grid, 12.0 M limits), 3 ways; today with 400 steps allowed | 131, 262, 4 130, 408 | **10.7, 10.7, 750, 44** |
| 256 nodes in 3-hour steps (16.7 M limits), 1 way | not within 80, also halved five times | runs away after 30 steps; **with solves by Corollary 124 ($\eta=0.3$): 25, 25, 2 860, 229** |

**The failure at 3-hour steps (15:53; solved 17:13, table in §27.14).** There the balance never comes below 0.6 of its terms, for 30 steps some thousand limits are passed in each, then the numbers explode. *Suspected:* the solves are too loose. They stop after 7 to 20 iterations because their error is measured against the whole step, and with a few limits jumping by hundreds of their distances that whole is large. Tested next with accuracies $10^{-2}$ to $10^{-4}$ (`tries=`). *Prediction:* arrives with one of them, in at most 25 steps (60 %). Right: with $10^{-2}$ in 19 steps, but 9 130 iterations and 630 s.

All ends have the same price sums as today's to four digits. (Seconds on 32 cores, at 40 nodes on 4.)

**Tried beside it.**
- *A second, warmer centre kept from step to step* (products 3 000), cooled down at the new capacities: 43 steps in place of 65, half the seconds. Not needed any more.
- *Old helper matrices* ([review 21](reviews/21_implementation_ideas.md), P1): with today's way blocks and coarse chain can be kept for five steps at no more iterations (65 steps, 14 full set-ups, 1 700 iterations). With the full steps of `curve` the weights change too much in one step; perhaps for its last two.
- *Correctors* (Gondzio's, as on the card): 31 in place of 41 steps in the cooling. A second solve per step in `curve`: no fewer steps.
- *Full steps in which the limits that would be passed stop at 0.05 of their value:* 4 steps at 40 nodes, 7 to 12 at 256, but two solves each, and one long way did not arrive. `curve` arrived in all.
- *Other accuracies of the solves in `curve`* (256 nodes, five ways; `acc` 0.01, **0.05**, 0.2, 0.5): 8.4, **8**, 10.2, 12.4 steps and 414, **290**, 214, 153 iterations. A set-up costs as much as 80 iterations on the card at hourly steps, so 0.05 stays.
- Letting only a small share of the limits lag ($10^{-5}$ to $10^{-3}$) is no better than today or cycles: the violation wanders.

## 27.14 Why full steps are allowed: what one step does to the distance from the centre
*29 December 2026, 15:20. `scripts/check_curve_identity.py` (a ring of nodes with gas, wind, shedding, dump, stores, lines; seconds).*

**One number per limit is enough.** Write `curve` with $p_a=g_a/s_a$ ($g_a$ the aim, 1 for the plain centre). Then $x$ drops out: the new $\hat x$ depends on the $s_a$ only, it is the minimum of $c\cdot x-\sum g_a\log u_a(x)$ with every logarithm replaced by its parabola at $s_a$. With $\delta_a=u_a(\hat x)/s_a-1$ and a step length $\alpha\le1$ the rule is
$$s_a^+=s_a(1+\alpha\delta_a)\ \text{ if }\delta_a\ge0,\qquad s_a^+=\frac{s_a}{1+\alpha|\delta_a|}\ \text{ else.}$$

**Theorem 123.** *Let $s^*$ be the distances at the centre, $z_a=s_a/s_a^*$ and*
$$V=\sum_ag_a\Big(z_a+\frac1{z_a}-2\Big)\ \ge0,\ \text{ zero only at the centre.}$$
*For exact solves one step gives exactly*
$$V^+=(1-\alpha)V+\alpha\sum_ag_a\delta_a^2(\alpha m_a-1),\qquad m_a=\frac1{z_a^+}\ \text{ if }\delta_a\ge0,\quad m_a=z_a^+\ \text{ else.}$$
*A solve that leaves the balance off by $\varrho=A^\top\hat p-c$, $\hat p_a=p_a(1-\delta_a)$, adds $-\alpha(\hat x-x^*)\cdot\varrho$.*

*Proof.* The step solves $A^\top\hat p=c$, and $A^\top p^*=c$. So $\hat p-p^*$ is orthogonal to $A(\hat x-x^*)$: $\sum_a(u_a(\hat x)-s_a^*)(\hat p_a-p_a^*)=0$. With $u_a(\hat x)=s_a^*z_a(1+\delta_a)$, $\hat p_a=p_a^*(1-\delta_a)/z_a$ and $p^*_as^*_a=g_a$ the product of the brackets is $-g_a[\,z_a+\frac1{z_a}-2+\delta_a(z_a-\frac1{z_a})+\delta_a^2]$, so
$$\sum_ag_a\delta_a\Big(z_a-\frac1{z_a}\Big)=-V-\sum_ag_a\delta_a^2 .\tag{*}$$
For $\delta_a\ge0$: $z^+-z=\alpha\delta z$ and $\frac1{z^+}-\frac1z=\frac1z\big(-\alpha\delta+\frac{\alpha^2\delta^2}{1+\alpha\delta}\big)$, together $\alpha\delta(z-\frac1z)+\alpha^2\delta^2/z^+$. For $\delta_a<0$ the same with $z$ and $\frac1z$ exchanged: $\alpha\delta(z-\frac1z)+\alpha^2\delta^2z^+$. Sum and insert (*). $\square$

**What it says.**
- *Full steps, $\alpha=1$:* $V^+=\sum g_a\delta_a^2(m_a-1)$. A limit that reaches its goal or *passes* it has $m_a\le1$ and only lowers the sum. The same holds for one that moves away from it. **Going too far costs nothing. Only limits that move towards their goal and stop short of it leave an error.** (*Read with care, [review 23](reviews/23_held_forces_pieces.md):* this is about the terms of the sum, not about limits. $V^+$ holds the distance of every limit, and in one example a limit that moves away has 98 % of it while its term is negative. What is proved is the size of $V^+$ below, not that no limit has to be stopped.)
- *How much is left at most:* with $q_a=\min(z_a,\frac1{z_a})$: $V^+\le\frac4{27}\sum_ag_a\big(\frac{1-q_a}{q_a}\big)^3$, because $(y-q)^2(1-y)\le\frac4{27}(1-q)^3$. If every distance is within a factor 3.1 of its value at the centre, $V$ falls; if $V<1.46$ ($g=1$) it falls for good. Near the centre the errors are squared; that does not follow from this bound (it gives the power $\frac32$) but from the balance: with $z=1+\epsilon$ the goal is off by $O(\epsilon^2)$, and so is $z^+$.
- *From anywhere:* for $\alpha\le\min_aq_a$, and so for $\alpha\le\frac1{V+2}$ ($g=1$), $V^+\le(1-\alpha)V$. **So with short enough steps the method arrives from every start.** The number of steps this proves is useless; that the size enters through $V$ alone is the useful part.
- *Why not the logarithm as in Permenter:* $s^+=se^{\alpha\delta}$ also satisfies (*), but its remainder $e^{\alpha\delta}-1-\alpha\delta$ is exponential in the step, so there a large $\delta$ does cost, and he needs step lengths. $V$ itself is his measure.

**How exact must a solve be?** *(16:44.)* Conjugate gradients end at an error $\|e\|_M$, and $\varrho=-Me$. Today's end is a share of the whole step, $\|e\|_M\le\eta\,|\delta|_g$ with $|\delta|_g^2=\sum g_a\delta_a^2=\|\hat x-x\|_M^2$ up to $s\ne u$.

**Corollary 124.** *Let $\hat V=\sum_ag_a\frac{\delta_a^2}{1+|\delta_a|}$. If the solve ends at $\|e\|_M\le\eta\,\hat V/|\delta|_g$, its error adds at most $\eta\hat V(1+S/|\delta|_g)$ to $V^+$ of a full step, where $S^2=\sum g_a(1-1/z_a)^2$ over the limits that stop short of their goal or move away from it.*

*Proof.* The added term is at most $\|\hat x-x^*\|_M\|e\|_M$, and $\|\hat x-x^*\|_M^2=\sum g_ar_a^2$ with $r_a=1+\delta_a-1/z_a$. If a limit moves towards its goal and reaches or passes it, $|r_a|\le|\delta_a|$: for $\delta_a\ge0$ because $1\le1/z_a\le1+\delta_a$, for $\delta_a<0$ because $1\le z_a\le1+|\delta_a|$, so $0\le1-1/z_a\le|\delta_a|$. For the others $|r_a|\le|\delta_a|+|1-1/z_a|$. $\square$

$\hat V$ is what the step removes: if every limit just arrives, $z_a=(1+\delta_a)^{\mp1}$ and $\hat V=V$. *So this is the reason for the failure at 3-hour steps:* a jump of $J$ distances enters $|\delta|_g^2$ with $J^2$, but $V$ with $J$ only. With a few jumps of 100 distances leading the sum, a share of 0.05 of the step is several times all there is to gain. Without long jumps both rules are the same. All three sums are at hand in every iteration (the change of the distances comes along at one more vector operation, and the sums are taken every fifth). `solve_even` in `scripts/curve.jl`, $\eta$ is the only number, no size and no unit type in it.

**A guard for full steps** *(29 December, 21:47).* Full steps may raise $V$ when many limits stop short of their goal. $\hat V$ shows it one step later: where it has risen, this step is shortened to $\alpha=\max(\frac14,\hat V_{\rm old}/\hat V)$, which by the theorem weighs the error with $\alpha$ twice and the gain once. No proof that this arrives, as $\hat V$ is not $V$ and nothing is taken back. On the five hardest ways of the full grid at daily steps: 13 400 iterations in place of 17 400, all there, on CPU nodes; on the card no gain over the ten slowest ways together (88 s with and without) (NEXT_EXPERIMENTS X60; `guard` in `scripts/curve.jl`).

**Tests.** The identity holds to all 7 digits printed for distances off by random factors $e^{0.05}$ to $e^2$, $\alpha=1$ and $\frac12$. Steps on the ring with exact solves:

| | full steps | $\alpha=0.7$ | 0.5 |
|---|---|---|---|
| from the centre at a tenth of the costs | **9** | 22 | 34 |
| cold, all distances set to 0.3 | **22** | 39 | 57 |

The same numbers for 3 744, 15 000, 60 000 and 120 000 limits (6 or 24 nodes, 48 to 1 536 hours): *no growth with the size.*

*The large systems* (one way each; steps, iterations, seconds on 32 cores; `check_warm_way.sbatch` 23, 25 to 27):

| end of a solve | 256 nodes × 3 h | 1 730 nodes daily |
|---|---|---|
| 0.05 of the step (so far) | runs away | 10, 872, 64 |
| 0.01, 0.001 of the step | 19, 9 130, 630; 14, 14 550, 995 | |
| 0.05 of $\sum\min(\delta^2,1)$, root | 15, 7 130, 564 | |
| **Corollary 124,** $\eta=0.1$ | 18, 6 010, 473 | |
| $\boldsymbol{\eta=0.3}$ | **25, 2 860, 229** | **12, 438, 39** |
| $\eta=1$ | not within 40 | 35, 355, 44 |

So one $\eta$ serves the daily and the 3-hour system, and where the old end worked the new one halves the iterations.

**The first way at 3-hour steps is a hard one.** It leaves the start of the test, the near-optimal capacities of the optimiser. Once two ways away from there, the next three arrive with the old end, too: 12, 9 and 9 steps, **10.0 on average, 1 240 iterations, 107 s, against 95 steps, 5 820 iterations, 730 s of today's way** (`check_warm_way.sbatch` 24). *So the typical way at 3-hour steps costs a seventh of today's, and the stopping rule is the insurance for hard ones.*

**The way can end earlier.** The prices are settled long before every limit agrees with its distance to 1 % (`sums=1`; error of the price sums in widths, root mean square over the capacities, largest):

| | first step with all of $x$ inside | error there | steps to the full end |
|---|---|---|---|
| 1 730 daily, $\eta=0.3$ | 8 | 0.001, 0.09 | 12 |
| 256 × 3 h, first way, $\eta=0.3$ | 16 | 0.007, 0.07 | 25 |
| 40 daily | 2 | 0.42, 6 (step 3: 0.11, 1.7; step 4: 0.008, 0.1) | 5 |

At 40 nodes being inside is not enough. So the end has two conditions: $x$ inside all limits, and the price sums changed in the last step by less than 0.02 widths (root mean square; 0.2 for every single capacity). At 40 nodes daily, six ways in a row: 3.8 steps in place of 4.5, 26 iterations in place of 32, prices off by at most 0.001 widths. *Larger systems (`row=`, 30 to 33). Predictions (17:58):* a fifth to a third fewer steps at each of them (65 %), 35 to 60 % fewer iterations on the full grid (60 %), prices off by less than 0.02 widths everywhere (80 %), and every way of the row arrives (75 %). 

| ways in a row, each from the end of the last; steps, iterations, seconds | full end, 0.05 of the step | full end, $\eta=0.3$ | early end, 0.05 | **early end, $\eta=0.3$** | prices off, widths (root mean square; single) |
|---|---|---|---|---|---|
| 256 daily, 8 ways | 8.5, 312, 5.5 | 8.8, 217, 5.3 | 6.8, 198, 3.6 | **6.4, 143, 3.5** | 0.001; 0.01 |
| 1 730 daily, 5 ways | 11.6, 789, 44 | 12.4, 364, 26 | 9.8, 448, 27 | **9.6, 230, 18** | 0.001; 0.06 |
| 40 hourly, 3 ways | 9.7, 879, 51 | 11.3, 433, 31 | 9.0, 643, 38 | **9.0, 305, 22** | 0.032 in one way, else 0.004; 0.08 |
| 256 × 3 h, 4 ways, the first the hard one | runs away in the first | 17.8, 1 490, 151 (steps 25, 21, 16, 9) | not run | **12.0, 1 070, 108** (17, 14, 11, 6) | 0.018 in one way, else 0.007; 0.07 |

*Outcome (19:48):* every way arrived. A fifth to a third fewer steps: right at 256 daily (27 %), 1 730 daily (23 %), 40 hourly (21 %) and 256 × 3 h (32 %). Iterations on the full grid: 37 % fewer (right). Prices: one way of three at 40 nodes hourly 0.032 off (wrong by the letter, harmless in size). **Both together: two fifths of the seconds of the first version on the full grid, 1/23 of the old way.**

Tighter solves for the last steps only ($\eta=0.1$ once all $|u/s-1|<1$) save a step or two and cost more iterations: no gain.

*Inexact solves (Corollary 124)* on a ring with 2 500 limits, from centres at a tenth, a hundredth, a thousandth of the costs: what a solve adds is 0.02 to 0.41 of its bound, in every step. Ended at a share of the gain it arrives even with $\eta=1$ (10, 11, 17 steps); ended at a share of the step it runs away with $\eta=1$. With 0.3 both arrive (5, 7, 13 steps against 6, 7, 16). No limit goes over ten distances there, so the ring does not show the failure of the 3-hour steps.

**Not explained:** the start from the interior point of the real 40 nodes (products 3 900 at first) runs away, with full and half steps, with solves of accuracy $10^{-5}$, with products 1 from the start, and with a bound on how far a distance may fall in one step (a factor 4, 31, 301). Today's search needs 52 steps there. On the ring even distances 1 000 times too large are no trouble (42 steps). For the ways between neighbouring capacities this does not matter. For the search of a start, and for a solver of the capacity problem without a sampler, it would be worth knowing.

## 27.15 The first rounds after a centre: refusals and slow prices
*29 December 2026, 15:42, rewritten 16:39 after the runs. Question of the implementing session: at 1 730 nodes daily only 0.72 of the 18 rounds after a centre are accepted at $k=39$ (0.82 at 43), of settled rounds 0.91 (0.97); after 15 rounds gas, batteries and hydrogen still cost 1 to 4 % too much.*

**What pushes.** A round samples the flat law and knows no barrier. At the centre the barrier just holds the cost, $c=A^\top(1/u)$; in the first round nothing does. Its middle moves by $-M^{-1}c/k$ with $M=A^\top{\rm diag}(u^{-2})A$, reflected by $1+\alpha$ times that: limit $a$ loses the share $(1+\alpha)d_a/k$ of its distance, $d=(AM^{-1}c)/u$. One solve gives $d$ (`scripts/check_centre_drift.jl`):

| | $d$: root mean square, 99.99 % | largest | mark $k/(1+\alpha)$, and with 3 deviations of the round's noise | limits beyond the latter |
|---|---|---|---|---|
| 40 nodes daily, $k=32$ | 0.5, 3.6 | 6 | 17, 8 | 0 |
| 256 daily, $k=35$ | 0.5, 3.0 | 8 | 19, 9 | 0 |
| **1 730 daily, $k=43$** | 0.6, 2.9 | **16** (lower level limit of a pumped store) | 23, 13 | **2** |

The bulk is the same at every size, the largest grows with the number of limits. This explains refusals in rounds 1 and 2 of a large grid, no more.

**Which limits refuse** (`scripts/check_refusals.jl`, 256 nodes, 6 seeds, the first 12 rounds; 22 of 72 refused):
- **7 times the same one,** the release of a hydro plant in one step. At the centre it is 973 MW from its limit, and the law of the rounds has it much nearer. It runs there by some hundred MW per round, because a round feels a limit only when it is near ($M$ weighs it with $1/u^2$, taken before the jump), so the last jump goes too far. The round is refused, the state stays, the next one is refused as well.
- **10 times no limit at all:** the error term of the solve is $-0.1$ to $-2$. In these rounds the residual correlates with the way still to go.
- The rest one by one; two of them at $t\approx0.01$, the rare small draws that every round has.

*The larger part of the lost rounds is a state that knows where to go and is not let.*

**Remedy: shorten instead of refuse,** in the first of the rounds that are thrown away anyway (`short=N` in `scripts/check_cold_start.jl`): a refused round goes the same way, but only so far that every limit keeps a tenth of its distance, and its $t$ go along ($t\,u'/u$). This is no exact step of the flat law and need not be one: like the centre itself it only chooses where the exact rounds start. The rounds that count and enough exact ones before them stay as they are.

| 256 nodes, 12 seeds × 60 rounds | accepted in rounds 1 to 10 | error of the price sums, root mean square over the capacities in widths, rounds 1 to 3 | 4 to 6 | 7 to 9 | 10 to 12 | 13 to 15 | 16 to 20 | 21 to 30 |
|---|---|---|---|---|---|---|---|---|
| today | 0.66 | 5.0 | 4.2 | 1.6 | 1.5 | 0.1 | 0.5 | 0.3 |
| shortened in rounds 1 to 3 | 0.78 | 2.6 | 0.9 | 0.4 | 1.2 | 0.3 | 0.3 | 0.2 |
| 1 to 6 | 0.78 | 2.6 | 0.7 | 0.2 | 1.0 | 0.2 | 0.4 | 0.2 |
| **1 to 10** | 0.78 | 2.6 | 0.7 | 0.2 | 0.5 | 0.1 | 0.5 | 0.2 |

One to three rounds per seed are shortened. *The prices are where they belong six rounds earlier:* rounds 4 to 6 are as good as 10 to 12 were, and with shortening in rounds 1 to 10 all blocks from the 7th round on stay at 0.5 widths or below, today from the 13th on. Gas in rounds 7 to 9: 0.3 to 0.7 % too dear in place of 3.6 %. (All four rows rise again at rounds 10 to 12, gas by 0.6 to 1.5 %, which is more than its error of 0.2 to 0.4 and not explained.) So of the 20 rounds thrown away at 256 nodes some 14 are enough. On the full grid, where 43 rounds were set for the same reason, the gain should be larger; not measured.

**A colder or warmer centre as the start is no help** (all products distance × price $=M$; 256 nodes, 12 seeds × 60 rounds):

| $M$ | accepted in rounds 1 to 10, 11 to 40 | error of the price sums, root mean square over the capacities in widths, rounds 4 to 6 | 10 to 12 | 16 to 20 | 31 to 40 |
|---|---|---|---|---|---|
| 0.3 | 0.49, 0.81 | 4.0 | 3.0 | 1.8 | 0.1 |
| 0.5 | 0.68, 0.84 | 3.1 | 1.9 | 0.6 | 0.0 |
| **1** | 0.66, 0.86 | 4.2 | 1.5 | 0.4 | 0.1 |
| 2 | 0.25, 0.66 | 6.1 | 4.2 | 3.1 | 0.8 |
| 4 | none | | | | |

Predictions of 15:41 for $M=0.3$: "halves the error of wind and solar in rounds 1 to 6" (60 %) wrong; "the round from which all kinds are settled falls by less than a third" (65 %) right, it grows.

## 27.16 Rounds in every tenth step: does the shared coin heat the sums?
*29 December 2026, 17:55. The implementing session built X58 and stopped after a pilot (256 nodes daily, 200 steps, $p=1/10$): along the mean residual of each kind the squared velocity was 3 to 7, not 1. `scripts/check_coin_heat.py`, `check_centre_sums.py`, `check_rounds_schedule.py`; seconds each.*

**The worry is right in principle.** In a step with rounds *all* capacities get their correction $e_j/p$ at once, $e$ being what the prediction misses. This adds $\frac{\epsilon}{2\gamma}\frac{1-p}{p}\,E[(u\cdot e)^2]$ to the squared velocity along a unit direction $u$, for $p=1/10$, $\epsilon=0.15$, $\gamma=\frac12$: 1.35 $E[(u\cdot e)^2]$. §27.12 looked at single capacities and the stiff direction only, not at sums. That was a gap.

**For a direction fixed beforehand the effect is small.** Measured at the 200 states of X55, a constant fitted on one run and tried on the other (stiff direction in its own width):

| along the sum of a kind, $E[(u\cdot e)^2]$ | battery | hydrogen | gas | wind | solar |
|---|---|---|---|---|---|
| constant | 0.02 | 0.02 | 0.01 | 0.02 | 0.11, mostly noise of the 3 rounds |
| constant and slope | 0.00 | 0.01 | 0.01 | 0.02 | 0.11 |

So 1 to 3 % for the sums. The largest eigenvalue of $E[ee^\top]$ is 0.31, a direction of a few very wide solar units whose price is noisy, with or without slope.

**The pilot's number comes from choosing the direction afterwards.** The mean residual of a window points where the capacities happen to stand in that window, and the velocities that brought them there are in the same average. *Simulation:* 1 344 independent capacities with the spreads and slopes measured in X55, one coin for all, same schedule, same evaluation:

| squared velocity, steps 31 to 200 | hydrogen | battery | gas | solar |
|---|---|---|---|---|
| pilot, along the mean residual of the window | 6.9 | 4.9 | 3.3 | 3.1 |
| **simulation, the same number** | 7.2 | 7.6 | 4.5 | 3.6 |
| simulation, rounds in every step | 3.3 | 3.0 | 3.1 | 3.2 |
| simulation, along the sum of the kind | 1.03 | 0.97 | 0.95 | 0.95 |
| **pilot, along the sum of the kind** (one window scatters from 0.6 to 1.4) | 1.39 | 0.90 | 1.41 | 0.64 |

In the simulation the variance of the sums of capacity over 1 500 steps is 1.04 (battery), 1.02 (hydrogen), 0.99 (gas) of the right one, per capacity the squared velocity is 1.008. *The simulation leaves out what couples the capacities; the table above it has that in.*

**A slope is worth having all the same.** What a constant misses in 170 steps does not average out, so the steps without rounds see prices shifted by more than a spread (batteries, hydrogen), and at every new place of a chain that is still arriving the constant is that of the old place. Constant and slope per capacity in its own coordinate, the slope held back:
$$\hat\delta_j(z)=\bar\delta_j+b_j(z-\bar z_j),\qquad b_j=\frac{\overline{z\delta}-\bar z\bar\delta}{\overline{z^2}-\bar z^2+0.1},$$
$\delta$ as a force and $z$ in widths, means over all earlier steps with rounds. It depends on the past only, so the mean of the force stays exact. In the pilot, each later step with rounds predicted from those before it, beginning with 30 steps in a row: mean square missed 0.0092 with the constant, 0.0032 with a free slope, **0.0026** held back by 0.1 (0.03 to 0.3: 0.0027 to 0.0030; the noise alone is 0.0006).

**Other schedules are no better.** Rounds in exactly every $n$-th step, or in one drawn step of every $n$, are quieter than the coin only where a direction is slow, $\omega n\epsilon\ll\pi$. At $\omega n\epsilon\approx\pi$ the fixed schedule resonates, and the full grid has directions with $\omega\approx6$ in units of the widths: every fifth step at $\omega^2=18$ is six times too wide where the coin is 1.14. The coin has no such place, so it stays.

**A guard by the largest eigenvalue of the last 20 residuals cannot work:** 20 vectors in 1 344 dimensions have a largest eigenvalue of at least their mean square length over 20, 0.6 for the constant, whatever the true matrix.

### 27.17 The wall at zero is too thin for wide capacities (29 December 2026, 20:14)

**Seen** in H102 (1 730 nodes daily, $\epsilon=0.15$, steps 101 to about 220, both starts; `scripts/check_wall_heat.jl`): the mean squared velocity is right for the kinds (0.97 to 1.07), but single onshore wind and solar capacities reach 4 to 8.5. All that matters is the width of a capacity over the thickness of its wall, /w$ (the recipe caps it at 25):

| $\epsilon D/w$ | 0.1–0.3 | 0.3–1 | 1–2 | 2–4 |
|---|---|---|---|---|
| capacities (of 8 688) | 3 960 | 3 372 | 813 | 535 |
| squared velocity, start 1 / start 2 | 0.99 / 0.99 | 1.01 / 1.01 | 1.03 / 1.04 | **1.14 / 1.11** |
| share with $\lvert v\rvert>4$ (normal: 0.6e-4) | 0.7e-4 / 0.6e-4 | 0.7e-4 / 0.9e-4 | 2.5e-4 / 1.6e-4 | **23e-4 / 21e-4** |

At 256 nodes (H101, 1 300 steps) the last class has 1.01 and 3e-4.

**Why.** In $z=\kappa+w\log(1-e^{-\kappa/w})$ the wall is a slope of $1/w$ over the stretch from $z=0$ down to the floor of 0.1 MW, 79 MW for the worst solar plant. Its step is 300 MW. So it crosses the whole slope in one step without being slowed, turns round at the floor, and is then pushed outwards by the slope (kick $\epsilon D/w=3.75$): every bounce heats. The prices have no part in it (their kicks on wind and solar are 0.13 rms).

**Remedy: the thickness in the coordinate is free.** For every $W>0$, $z=\kappa+W\log(1-e^{-\kappa/W})$ with the force $g f+(1-g)/W$, $g=1-e^{-\kappa/W}$, has the same law of $\kappa$; $w$ was a choice of scale, not part of the target. Take
$$W_i=\max(w_i,\ D_i/4),$$
the widths $D$ as they are. No kick of a wall is then larger than $4\epsilon=0.6$. No unit type is named, nothing is learned.

**Check on one capacity** (`scripts/check_wall_thickness.py`: the same integrator, exact law by quadrature; noise 0.003, flat laws up to 0.008; times in steps, of $\kappa$):

| law, $D/w=25$ | wall | squared velocity | mean off, spreads | spread off | time |
|---|---|---|---|---|---|
| bell of width $D$ centred at zero | $w$ | 1.38 | **+0.18** | **+28 %** | 25 |
| | $D/8$ | 0.98 | +0.002 | +0.1 % | 8.5 |
| | $D/4$ | 0.99 | +0.002 | +0.1 % | **3.5** |
| bell centred at 1.5 $D$ | $w$ | 1.05 | +0.017 | +2 % | 5.8 |
| | $D/4$ | 1.00 | 0.000 | +0.2 % | 4.8 |
| flat up to 3.7 $D$ | $w$ | 1.12 | +0.018 | −0.4 % | 22 |
| | $D/4$ | 1.00 | 0.000 | −0.1 % | 19 |

At $D/w=10$ the old wall is right to the noise, but takes 11 steps in place of 3.6 in the first law: above the thin wall the coordinate has a long tail below zero, in which a capacity at zero wanders about.

**What it is worth** (H101, 256 nodes, both starts, `scripts/check_wall_times.jl`): the 31 % of the capacities with $D/w>4$ are 70 % of the slowest tenth. With times like those of the others the 90 % quantile of the times of $\log\kappa$ would be 12.8 in place of 16.2 steps. *Not so (H106, 22:15):* 16.2 and 16.1 with the thick wall. They are slow because their widths are too small for their spread (X61), not because of the wall. The heat did go: 1.021 ± 0.009 in place of 1.053 ± 0.010 in the last class, and the rest is the coin's of X58. *Limits:* one capacity alone; the stiff direction and the widths were learned with the old wall and are kept.
