# Review 22: variants that give up some proof for speed and robustness

2026-12-29. A fresh-eyes review by an agent with no part in the work. Read: 27, 28, 29, 30, 33, `docs/gpu_sampler.md`, reviews 03 and 04, X53 to X55 of NEXT_EXPERIMENTS, `barrier/src/longstep.jl`. Nothing in the repository was changed or run. Marks: **[M]** measured, with file; **[D]** derived here; **[T]** toy of mine (numpy, about a minute each); **[G]** guess.

## Answer
1. **No exact dispatch chain is needed inside the capacity chain.** Noise in the force is 20 to 50 times below what the step tolerates [M, X55]; only an error of one sign counts (27, Prop. 33). The rounds are then a measuring instrument: they calibrate a cheap deterministic force, on other cards, and deliver the dispatch at the designs that are kept. There their exactness is worth keeping; it is the only unbiased reference in the system.
2. The present design already reaches "days" on about eight cards for the slowest tenth of the capacities, *if* hourly steps behave like daily ones [D: 1 150 steps per card-week (X55), 27.9 steps per sample, 200 of burn-in per chain]; not for the flattest directions (135 steps). The proposals below buy a factor of 2.5 to 5 in wall-clock per step, and remove the rounds' numerics from the chain's path. I found no single idea worth a factor of 10.
3. One change of the dispatch law is worth its price: a floor on the distances (proposal 3). It is exact for a law whose limits are smoothed over a thousandth of their scale or less.
4. **A number that disagrees:** the task said 9 to 15 minutes per hourly capacity step; X55 counts 520 s (310 s of rounds, 210 s of way) and says the 15 was an overcount. I use 520 s.

**A decision for the owner first: in what unit is a price error tolerable?** The rule "shift of a kind's sum at most 0.25 of its own spreads" tightens with the root of the number of capacities. From the spreads in `runs/G5/x54/judge.txt` (solar 67.9, gas 26.0 in units of $w$) times 2.6 for 1 730 nodes [D, with 27 §27.8]: 0.25 spreads is an error of 0.14 % of the capital cost of solar and 0.37 % of gas. No capital cost is known that well. A same-sign error of a whole kind moves its total, which the ensemble pins sharply, and hardly moves the exchanges between places, which are the wide directions and the product. *Proposal:* 1 % of the capital cost for the same-sign error of a kind; 0.25 spreads only for contrasts within a kind. This alone shortens `calm` and lets every proposal below pass more easily.

## Ranked by expected gain

### 1. Judge the capacity step by its own product: rounds off the critical path
*X55 taken to its end; what is new is in (b) and (c).*
- **Algorithm.** (a) The chain's card does only the way to the new centre; force $=s_c(\kappa)+\hat\delta(\kappa)$, $s_c$ the centre's price sums, $\hat\delta$ a fit per capacity (constant, slope in its own coordinate, a few shared directions). (b) Other cards take the saved centre of every tenth step, run 30 + 30 rounds from it and send back $\delta=s_{\rm rounds}-s_c$; the fit is renewed as data arrive. No coin, no factor $1/p$. (c) The way stops when the *price sums* have stopped moving, not when the worst of 287 million products is within 0.1 of 1.
- **Given up.** The force is no longer unbiased at every $\kappa$ (X55 keeps that). The error is $\delta-\hat\delta$ out of sample and acts as a capital-cost error (Prop. 33). Its size is unknown until X55's test; $\delta$ itself is large (rounds 1 to 3 are still off by 2.9 spreads for gas, 11 % of its capital cost [M, judge.txt]; the centre's own prices by more), so everything rests on its smoothness.
- **Detected by.** Every calibration point is an out-of-sample test before it enters the fit: shift per kind (`check_price_bias.jl`). This is the present side check, run all the time.
- **Cost.** Wall-clock 210 s per step, 100 to 130 s with (c) [G], against 520 s; card-seconds about 315. Per independent sample of the slowest tenth (27.9 steps, H86): 0.9 to 1.6 h against 4.0 h.
- **Simpler.** The chain depends on the centre solver alone. Refusals, restarts, $k$, $\alpha$, the first rounds after a centre: none of them can stall or bias it. Calibrations use 30 discarded rounds, so the arrival error (X54) leaves the chain too.
- **Risk.** $\delta$ is not smooth where shedding ends: there the rent of gas falls sixfold within 1.5 % of capacity [M, gpu_sampler.md, H92]. Fallback there: X55's coin.
- **Smallest experiment.** X55's residual test (planned). Then a replay at 256 nodes daily (3.7 s a step): 1 500 steps, two starts, fit lagging by ten steps, judged by H86's six points. For (c): record the price sums at every step of 20 ways; seconds.

### 2. Many short chains from draws of the model law
- **Algorithm.** Draw $K$ capacity sets from the model law of 27 §27.11 (centre, curvature, the cost term). Find each centre from scratch (1 485 s [M]). Run each chain about 60 steps, keep its end. One chain per card.
- **Given up.** Exactness in every direction slower than the run; those keep the model's shape (widths within 1.5 for 92 to 98 % [M, 27]).
- **Detected by.** Mean and spread of the ensemble, by step, along each kind's sum and the 60 flattest directions: flat over the last third, or the run is too short.
- **Cost.** About 63 steps per sample whatever the direction: worse than one long chain for the slowest tenth (27.9), better for the flattest (135). The gain is wall-clock, 9 h at 520 s a step for any $K$ given cards; samples that are independent by construction; a cancelled `gpupreempt` job loses one sample, not a week.
- **Risk.** Draws land where no centre is found, as the tilted costs did (27, first try). Then draw at half width and run longer.
- **Smallest experiment.** 256 nodes daily, 32 draws × 100 steps (3.5 card-hours), moments by step against H86.

### 3. A floor on the distances: cap the auxiliary variables
- **Algorithm.** Draw $t_a$ from $g$ cut off at $t_a\le u_a/\delta_a$, so $\rho_a\le1/\delta_a$; $\delta_a=\eta\times$ (distance of limit $a$ at a reference centre), $\eta=10^{-3}$ to $10^{-4}$; move the constants out by $\delta_a\mathbb E t$. Step 4 and its test are unchanged; the reflection uses the cut-off law's score; line draws treat $u_a\ge\delta_at_a$ as the wall. Limits further than $2\delta_a$ from their wall run today's code to the bit.
- **Given up.** The law becomes $e^{-c\cdot x}\prod_aG(u_a/\delta_a)$, $G$ the distribution function of $g$: flat, with each limit smoothed over $\pm0.15\,\delta_a$. Step 4 of Theorem 30 holds unchanged [D: the joint density is the old one times $1[\rho_a\le1/\delta_a]$, and step 4 keeps $\rho$]; steps 1 to 3 need the changes above. An original limit may be passed by about $0.5\,\delta_a$.
- **Size.** [T] Interval with cost, $k=45$, $\alpha=0$, exact solve: means equal the formula within 0.7 errors for $\delta$ up to 5 % of the length; smallest distance in 2.7 million states $0.29$ to $0.5\,\delta$ (without the cap $2\cdot10^{-6}$ of the length); price of the wall changed by $3\cdot10^{-6}$ at $\delta=10^{-3}$ and $1.6\cdot10^{-4}$ at $5\cdot10^{-2}$ (a kind case: with an exponential density the cost pins the price; in general the change is of the order $\eta$ or below). Without moving the constants out, the total cost would shift by $\eta\sqrt n\approx9$ of its spreads [D]: move them.
- **Detected by.** It is a known law; compare the scores of two chains with $\eta$ and $\eta/10$.
- **Cost and numerics.** Weights are bounded by $k/\delta_a^2$: at most $\eta^{-2}$ above the typical one, instead of the 16 orders that distances of $10^{-8}$ imply [D]. Capped pivots, and perhaps the doubled digits in the factors, could go [G]; whether the iterations fall is open.
- **Risk.** None for the law; the gain may be small if the lost digits have another cause.
- **Smallest experiment.** 40 nodes hourly, $\eta=10^{-3}$, against H99: score times, iterations, capped limits, refusals.

### 4. Extrapolate the arrival instead of waiting for it
- **Algorithm.** Two windows of three rounds, A then B; price sums $=B+\gamma(B-A)$ with one fixed $\gamma$ (later one per capacity, learned).
- **Evidence.** [D from M, judge.txt, arm "now"] Rounds 4 to 6 and 7 to 9, $\gamma=0.5$: largest shift of a kind 0.11 spreads. Plain means: 0.21 after 9 rounds, 0.15 after 12, 0.07 after 15. So 9 rounds do the work of about 14. $\gamma=1$ overshoots for gas (−0.19). The gas numbers carry errors of 0.05 to 0.09.
- **Given up.** Assumes a geometric decay; the noise variance is 2.5 times that of a three-round mean, well inside the margin.
- **Cost.** 4 to 6 of 18 rounds: 70 to 100 s of 520, wherever rounds still run.
- **Smallest experiment.** None needed: recompute from the per-round sums of X54, per capacity.

### 5. Implicit capacity steps: let the solver take the step
- **Algorithm.** $m=\arg\min_\kappa U(\kappa)+|\kappa-y|^2/\eta$ with $y=\kappa+\sqrt{\eta/2}\,\xi$ in units of the widths; new capacities $2m-\kappa$; $\eta$ drawn log-uniformly over two orders. With $U\approx r(\beta K\cdot\kappa+\min_xc\cdot x-\sum\log u)$ plus the fitted $\hat\delta$ this is *one* joint centre problem in $(\kappa,x)$, the solver of 28 with a quadratic term on the capacities. With function values there is an exact test, ratio $e^{-U(\kappa')+U(\kappa)+(\kappa'-\kappa)\cdot\nabla U(m)}$ [D: the Jacobians cancel, $m$ is symmetric].
- **Given up.** Without the test, an error from third derivatives; no squared-velocity alarm. With it, the step must shrink like $d^{-1/3}$, so at 8 688 capacities the test is a diagnostic, not a cure.
- **Evidence.** [T] One node, 48 hours, five capacities, shedding wall, curvature ratio 2 900. Explicit steps with the *true covariance* as metric: fine at $\epsilon=0.05$ (times 25 to 42 steps), squared velocity 1.24 at 0.1. With a diagonal metric: hot already at 0.05 (stiff sum 2.5 times too wide). Implicit, no test, diagonal metric: no heating at any step, spreads of the capacities within 6 %, times 3 to 10, stiff sum shifted by −0.35 to −0.45 spreads; full metric: times 4 to 8, shift at most 0.18. With the test: exact, times 7 to 22. Means are known to 0.03 to 0.06 spreads.
- **Cost.** Steps per sample 2 to 5 times fewer; a step costs a joint solve, 1.5 to 2.5 ways [G]. Net 0.8 to 3.
- **Simpler.** No stiff directions, no step limit from the wall. *This is insurance:* 27 expects that one direction will not carry 1 730 nodes.
- **Risk.** The joint solver is CPU only and slow in the cold; the quadratic term should help [G]. Same-sign errors in sums of many capacities.
- **Smallest experiment.** 40 nodes daily on the CPU: `near_optimal.jl` with the quadratic term, 300 steps against H67.

### 6. Radical alternatives
- **The centre's function as the definition of the capacity law**, no rounds in the sampler ever; flat dispatch only at kept designs. Allowed by ensemble.md §3.1 in spirit. It pays for spare capacity: even three rounds out of a plain centre are still off by 3 to 13 % of the capital cost (27 §27.8). *I would bet on its corrected form, which is proposal 1, not on the pure one.*
- **No large solves at all: fit the capacity law from forces at a few hundred scattered designs, sample the fit.** Each training point costs half an hour at hourly steps, about what the chain pays per sample, and nothing bounds the fit in 8 688 dimensions. *No bet.* The model law is good as a start (proposal 2).
- **Zero-temperature dispatch by a first-order LP solver on the card.** The solve here needs 250 *preconditioned* iterations; without the preconditioner that is tens of thousands, and the owner keeps the flat density. *No bet.*

## Looked at and not proposed
- *Rounds without the accept test:* 3 to 5 % refused once H98 had settled [M]; nothing to gain.
- *Starting the solver from the state:* saves about a tenth of the iterations [G] and breaks Theorem 30.
- *A weak quadratic tether to bound the condition:* shortens the flat valleys the owner wants explored, and biases prices unless centred on the law's own mean.
- *A base with coarser uniform time steps:* the cliff of the gas rent sits elsewhere (rent over cost 2.24 hourly, 1.54 at 3 h, same capacities [M]), so the correction is not smooth. A grid that stays hourly where prices move could work; it needs step lengths that vary.

## What I would try first, in order
1. **Free, today:** proposal 4 on X54's files; price sums along 20 ways (1c).
2. **After X55's test:** the replay of proposal 1 at 256 nodes daily.
3. **Beside it:** proposal 3 at 40 nodes hourly; then proposal 2.

*Checks.* One thread, niced. Proposal 3: 6 s. Proposal 5: three runs of 58 to 79 s give the numbers above, a little over the agreed minute; earlier attempts are not used, among them two that ran for some minutes before I stopped them and one with a wrong gradient (the corrected one agrees with finite differences). Scripts `cap.py`, `prox_head.py`, `kc.py`, `q1.py`, `q2.py`: `/tmp/claude-3147/-p-projects-coen-esm/2c25e394-9d4c-5a0a-afc3-1aff14d57298/scratchpad/r22`, a scratch folder that may be cleared, not in the repository.
