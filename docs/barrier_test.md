# Test: a density that vanishes at the limits (experiment E51)

2026-12-23. Development note, not a description of the system. The user agreed to this test ("Yes please, build the small test"): $b=2$, $\beta=2\cdot10^{-4}$, small synthetic systems first, then 40 nodes with daily steps, at fixed weather and fixed capacities.
**Everything else keeps the present density** (code, campaigns, `docs/system/`). Theory: [../theory/08_full_model.md](../theory/08_full_model.md) §8.2–8.4, [../theory/10_beyond_lines.md](../theory/10_beyond_lines.md) §10.3–10.6.
**§1 to §4 were written before any code or data.**

## 1. The density and the sampler
The dispatch as a linear program: coordinates $x$, limits $u_a(x)=a_a\cdot x+a_{a0}\ge0$ (hard), cost $c\cdot x$;
$$\pi(x)\propto e^{-\beta c\cdot x}\prod_a u_a(x)^b .$$
Shed and dumped power are two variables per node and step, charging and releasing two per store. One **round** from $x$, parameter $k$ (8):
1. for every limit $r_a\sim\Gamma(k,\text{rate }u_a(x))$;
2. heat baths for $\pi_r(x)\propto e^{-(\beta c+\sum_ar_aa_a)\cdot x}\prod_au_a(x)^{b+k}$, started at the present $x$, along directions computed from $r$ alone: with $v_a=(b+k)/r_a$, $M=\sum_a\frac{b+k}{v_a^2}a_aa_a^\top=LL^\top$, the columns of $L^{-\top}$, one level of the elimination tree after the other. One **pass** = every level once.

The target is invariant for every $k$ and every number of passes; only the rate depends on them.
Proved: a round with an exact step 2 relaxes in at most $1+k/b=5$ rounds, for every size. Not proved: how many passes a round needs at $k=8$ (the bound is $9h$ levels, $h$ the tree's height).

## 2. Questions
1. Is the number of passes to an independent sample bounded, or logarithmic, in $T$ and $N$?
2. Do far-apart starts **arrive**, in the cost too, and in how many passes?
3. What does an independent sample cost, in operations and seconds, against the present sampler (H31, arm FG)?
4. What does the ensemble look like: excess cost, gas, dump, unserved load, seasonal storage, capacity scores, against the present one and the LP?

## 3. Stages
| stage | systems | purpose |
|---|---|---|
| A | polytopes with 1 to 3 coordinates, random costs | exactness against quadrature |
| B | ladder systems: gas and surplus on independent steps; one store over $T=64$ to $4096$ steps; meshed grid of one step, $N=16$ to $1024$, lines at their limits; both together | growth in $T$ and $N$ |
| C | the real 40 nodes × 24 h, weather 2013, the capacities of H31, two far-apart starts | arrival, cost, ensemble |

76 nodes, where the present sampler does not settle, only after C passes.

## 4. Rules, stated before the data
**Checks that must hold** (else a bug): stage A quantiles and means to quadrature accuracy or four standard errors; invariance under a change of $k$ (4, 8, 32) and of the number of passes; balances to round-off.

**Arrival.** Independent of any other run: in equilibrium
$$\beta\,\mathbb E[c\cdot x-c\cdot x^*]=n+b\sum_a\Big(1-u_a(x^*)\,\mathbb E\frac1{u_a(x)}\Big),$$
$x^*$ an LP optimum, $n$ the number of coordinates. A run has arrived if both sides agree within three standard errors **and** first and last fifth of the run agree **and** the starts agree, in cost, gas, dump, hydro and PHS contrast. Starts that agree only with each other have met, not arrived.

**τ** by the pooled lag estimate (`device/scripts/lagtau.jl`), in passes; no τ for an observable that has not arrived. Observables: cost, gas, dump, seasonal contrasts, and the slowest of 50 random linear functions and of $\log u_a$ for the tightest limits.

**Growth** (stage B), $R$ = τ of the slowest observable at the largest size over the smallest (64 times in $T$, 64 in $N$): passes if $R\le2.5$ (logarithmic growth gives 2.0 in $T$ and 2.5 in $N$); fails if $R\ge8$ ($\sqrt{\cdot}$); between: undecided.

**Stage C passes** if all four hold:
1. every observable above has arrived from both starts within 300 passes;
2. seconds per independent sample of the slowest observable at most ten times those of H31's FG for its hydro contrast on the same cores (a prototype; more than that is a fail for now);
3. the excess cost is between 0.5 and 2 times the prediction of the theory notes at these values, $1185\,(1+b)\,\beta_0/\beta\approx710$ MEUR ($\beta_0=4\cdot10^{-5}$), and unserved load at most 0.2 TWh a year;
4. the capacity scores of gas agree with the scarcity prices of the LP at least as well as those of the present ensemble do (rank correlation over the nodes, and total), with the normalisation $p^b(1-p/k)^b$.

**The idea fails** if stage B fails in $T$ or in $N$, or if the starts do not arrive at 40 nodes in 1 000 passes.
**What a pass does not show:** anything about varying weather or capacities, 76 or 256 nodes, or the scaling rule in space: the exact directions cost a factor of the number of stores too much ($O(TN\,h)$ per pass, $h=O(N_s\log T)$). The operations per pass are therefore recorded at every size.

**Changes before any data (2026-12-23, evening),** after the objections of the theory work ([../theory/11_weights.md](../theory/11_weights.md) §11.4):
- One weight per limit, $b_a$, with $k_a=\kappa b_a$; the bound becomes $1+\kappa$ rounds for any positive weights. Reason: a level limit repeats at every step, so $b=2$ on each of them holds the mean level of a stiff store almost fixed (sd about 0.013 of its size at $T=365$ against 0.29 without the factor), the more so the finer the steps. Stage B runs two settings: $b=2$ on every limit, and $b=2$ on power, line, link, shed and dump limits with $2/T$ on level limits. The sd of the mean level of every long store is recorded.
- The bound is about starts of bounded relative density; it does not cover the arrival from far starts. Starts lie strictly inside all limits.
- An arm with the present density ($b=0$, $k>0$) would separate the effect of the density from that of the method. The code allows it and stage A tests it; whether it is measured in stages B and C is the user's decision, open. The identity of §4 does not hold as written at $b=0$.
  If it is measured, it gets a plain line draw along the shift of each long store's level (what `:slevel` does); without it the arm would fail in $T$ for a known reason. Estimate from H31's 40-node run ([../theory/11_weights.md](../theory/11_weights.md) §11.5): at $b=0$ a few times slower per round, really slow only for that shift; nothing known at 76 or 256 nodes.
- The prediction of the theory work for stage B (11 §11.4) was written before any result.

**The user's decision (2026-12-23, night, before any data of stage B):** the arm with the present density is wanted, and: *"I heavily lean towards keeping the linear density and treating the alternative as an analytical regularisation for now."*
- The present, linear density stays the ensemble. $b>0$ is a means of proof and a reference in this test, not a candidate for the sampler. The main question becomes: **do the new rounds sample the present density in a number of passes that hardly grows with $T$ and $N$?**
- **Stage B, in this order:** (1) $b=0$, $k=8$, $\beta=2\cdot10^{-4}/3$, with the draw along the level shift; (2) $b=2$ with $2/T$ on level limits; (3) $b=2$ on every limit; both at $\beta=2\cdot10^{-4}$ without that draw. For $b=0$ also without the draw (stores over $T$ only) and $k=2,4$ at one middle size. The growth rule of §4 holds for every arm.
- **Arrival at $b=0$:** far-apart starts agree, first and last fifth agree within three errors, and the mean cost agrees with an exact value where quadrature is possible.
- **Stage C** runs $b=0$ first, at the present ensemble's $\beta_v=4\cdot10^{-5}$: then it has the target of H31's 40-node runs, and cost, gas, dump and the contrasts must agree with them (after a check that both describe the dispatch by the same variables). This replaces rules 3 and 4 of stage C for this arm; rules 1 and 2 hold. $b>0$ at 40 nodes only if it answers a question that is still open then.
- **"The idea fails"** is judged per arm: a fail of $b=0$ with a pass of $b=2$ says that the density matters, and goes back to the user.

**Cost at the target sizes** (2026-12-23, night). The user: $O(N^2T\log NT)$ may be acceptable if the coefficients are good; $T$ and $N$ up to about 10 000, typically $T>N$. So the $O(TN\,h)$ of a pass is no longer a reason against the method; two other parts are. Counts at 256 nodes × 365 steps (`theory/scripts/count_factor.py`), extrapolated with $N_s\propto N$: factorisation $\propto N_s^3T$ per round, factor in memory $\propto N_s^2T$, per chain:

| | stores | factorisation, operations | factor, GB | entries drawn along per pass |
|---|---|---|---|---|
| 1 000 nodes × 8 760 | hydro, PHS | $7\cdot10^{12}$ | 66 | $3\cdot10^{11}$ |
| | all | $9\cdot10^{14}$ | 1 300 | $3\cdot10^{12}$ |
| 10 000 × 10 000 | hydro, PHS | $8\cdot10^{15}$ | 7 500 | $4\cdot10^{13}$ |
| | all | $10^{18}$ | 150 000 | $4\cdot10^{14}$ |

The logarithm in the entries is left out (at most a factor 1.6). With exact directions the method reaches about 1 000 nodes with the long stores; beyond that, and with batteries and hydrogen in the tree, it needs directions cut off in space, which also removes the $N_s^3$. The operations of the factorisation, those of the passes and the memory are recorded separately at every size.

## 5. Results

### Stages A and B (2026-12-23, night)
Code `barrier/` (host prototype, not part of the packages); outputs `results/barrier/` (not versioned). Checked by the main session: the tests rerun (517 of 517), the sampler read against §1, τ recomputed with another estimator (batch means, `barrier/scripts/batch_tau.jl`): agrees within the errors.
Stage A: all quantiles and means within 2.2 standard errors of quadrature, for $b=0$ and $b>0$. Mean cost at $b=0$ against the exact value on the nine solvable systems of stage B: within 2.1 standard errors on eight (deviation at most 0.1 %, but 0.4 % for the independent steps at T = 64, whose error is 0.2 %); the short store at T = 4 096 is 0.07 % low, 3.4 standard errors against the finest reference grid run, about 1.7 with the grid error extrapolated.

**τ of the slowest observable in passes** (one round = one pass; two far-apart starts, burn-in 1 000; one seed). $R$ over a factor 64 in size; passes at 2.5, fails at 8.

| arm | short store, T = 64 … 4 096 | seasonal store, same | grid, N = 16 … 1 024 |
|---|---|---|---|
| $b=0$, $k=8$, whole-path shift | 67, 142, 253, 329: R 4.9 ± 1.3, **undecided** | 83, 67, 52, 127: R 1.5 ± 0.9 | 46, 57, 94, 87: R 1.9 ± 1.3 |
| the same without the shift | 70, 128, 231 (to 1 024): 3.3 | 68, 294, 738 (to 1 024): ≥ 11 | – |
| $b=2$ on all limits, $k=8$ | 11, 12, 13, 13: 1.3 | 11, 13, 13, 13: 1.2 | 10, 12, 11, 12: 1.2 |
| $b=2$, $2/T$ on level limits, $k=8$ | 31, 135, 313, 697: 22, **fails** | 31, 12, 122, 222: 7.2 | – |

- **The present density:** cost, gas and unserved load have τ 12 to 20 at every size, without growth. Only the store levels are slower.
- **The modified density is no alternative.** With $b=2$ on every limit it is fast, as the theory predicted (11 §11.4: cost 4–7, slowest 7–12, R ≤ 1.5), but the mean level of the seasonal store has a spread up to 24 times smaller than under the present density. The remedy $2/T$ makes the levels slow: its Gamma variables are mostly near zero and now and then large, and then hold the level at random steps. *Corrected 2026-12-24:* the variables are not the cause by themselves. With an exact second step this arm would have τ of at most 9 rounds (theory/22, theory/reviews/05), so the slowness comes from the single pass of line draws per round.
- Smaller $k$ is better at $b=0$: $k=2$ shortens τ of the cost threefold, of the slowest observable 1.5 to 3 times (middle sizes).
- **Operations** (counts; 4 stores per 16 nodes): in T factor and memory linear, solves and draws T log T. In N the exponents from 256 to 1 024 nodes: draws 2.0, memory 1.7, factor 2.8, **solves for the directions 2.5**, the last two still rising. At 10⁴ × 10⁴ the exact form is out of reach (weeks to months per pass on a core).

**The short store: what is slow and what helps** (`barrier/scripts/window_b.jl`, added after these results). Between two surplus periods gas sets the price at every step, and the store may release its energy at any time at no cost: a fixed sum over many equal slots.
Shifts of the level on tiled windows of every length do not help (T = 256: τ of the mean level 97 → 91): they contain few pairs of distant steps. **T random pairs of steps per round**, uniform start, log-uniform distance, both ends balanced by gas or dump, do (97 → 14 at $k=8$, 66 → 13 at $k=2$), as `:upair` does in the present sampler. Exact mean costs are kept.

| $b=0$ with whole-path shift and T random pairs | T = 64 | 256 | 1 024 | 4 096 | R |
|---|---|---|---|---|---|
| short store, $k=2$: slowest of all | 13.4 ± 1.3 | 14.7 ± 2.2 | 14.0 ± 1.6 | 16.1 ± 1.8 | **1.2 ± 0.2** |
| short store, $k=8$ | 50 ± 18 | 55 ± 16 | 47 ± 19 | 32 ± 5 | 0.6 ± 0.3 |
| seasonal store, $k=2$: slowest of all | 14.9 ± 1.9 | 12.8 ± 1.1 | 14.3 ± 1.4 | 24.2 ± 4.5 | **1.6 ± 0.4** (named: 2.1 ± 0.5) |
| cost, either store, $k=2$ | 4.1, 4.2 | 3.4, 3.7 | 4.3, 3.8 | 3.8, 3.9 | 0.9 |

- **With the pairs the present density passes the growth rule in T.** Far starts arrive within 63 passes at every size. The half-year contrast of the seasonal store may still grow slowly (9.9 → 24.2, R 2.4 ± 0.5, at the threshold).
- Limits: the move was added after the first result on the same systems, one seed each, one node.
- Cost: the pairs take 0.75 ms per pass at T = 1 024 and 8.1 ms at 4 096, as much as the levels of the tree there; as programmed O(T²/log T), with a tree of range minima O(T log² T).
- **Reading.** The directions from the limits remove the slow cost, but not the valleys in which nothing holds the state: there every move is short because each single step has little energy to give. Such valleys need many moves between distant steps, whatever the density. The same holds for the present sampler (`:upair`).


**The grid of one step at $k=2$, and random gas exchanges** (`barrier/scripts/gaspair_b.jl`, 2026-12-24). The exchanges: per round $N$ draws between two random nodes of the whole grid, gas or dump at each end, angles by the voltage law, links held; exact, $O(N)$ per draw.

| $b=0$, $k=2$, one grid per size | N = 16 | 64 | 256 | 1 024 | R |
|---|---|---|---|---|---|
| slowest of all | 14.0 ± 3.5 | 19.8 ± 2.2 | 29.0 ± 4.9 | 38.9 ± 8.6 | 2.8 ± 0.9, **undecided** |
| the same with the exchanges | 13.3 ± 1.9 | 19.0 ± 2.9 | 34.4 ± 8.3 | 38.1 ± 8.9 | 2.9 ± 0.8 |
| left-right balance of gas minus dump | 8.3 | 11.2 | 24.4 | 38.9 ± 8.6 | 4.7 ± 1.1 |
| the same with the exchanges | 4.4 | 10.8 | 23.5 | 38.1 ± 8.9 | 8.6 ± 2.1 |
| cost, without / with | 4.5 / 3.8 | 5.8 / 4.3 | 4.6 / 3.6 | 7.0 / 5.7 | 1.6 / 1.5 |
| dump, without / with | 4.1 / 1.9 | 6.5 / 5.8 | 4.5 / 2.4 | 23 / 32 | 5.6 / 17 |

- **Random exchanges in space do not do for the grid what random pairs of steps do for a store.** They help at 16 nodes only. (Their larger R comes from the smaller τ at 16 nodes.) Mean costs agree with and without.
- What is slow at 1 024 nodes is collective: the balance between the halves of the grid and the total dump.
- Each size is one random grid, and τ jumps between them (dump 2.4 at 256, 32 at 1 024 nodes): how much is growth and how much the grid is open. More grid seeds, and grid with time: E52, campaign H33.

### Grids of one step: four grids per size, and the choice of $k$ (E52, campaign H33, 2026-12-24)
Slowest of the six named observables (cost, gas, dump, shed, both balances), mean over four random grids per size, two far starts each; passes. Table: `barrier/scripts/table_gt.jl`.

| | N = 16 | 64 | 256 | 1 024 | R (factor 64; passes at 2.5, fails at 8) |
|---|---|---|---|---|---|
| $k=1$ (two grids) | 9.7 | 93 | 301 | 278 | 29 ± 6, **fails** |
| $k=2$ | 10.2 ± 1.1 | 20.0 ± 4.7 | 43 ± 24 (one grid 114) | 33.7 ± 4.7 | 3.3 ± 0.6, undecided |
| **$k=4$** | 15.6 ± 1.2 | 23.4 ± 3.8 | 28.0 ± 3.5 | 26.1 ± 2.6 | **1.7 ± 0.2, compatible with logarithmic growth** |
| $k=8$ | 30.5 ± 2.4 | 31.5 ± 3.5 | 43.7 ± 3.9 | 44.5 ± 5.5 | 1.5 ± 0.2, compatible |
| cost, $k=2$ / $4$ / $8$ | 4.3 / 8.2 / 16 | 5.9 / 9.3 / 17 | 5.9 / 8.3 / 16 | 6.4 / 9.3 / 17 | |

- **The growth at $k=2$ was the choice of $k$, not the grid.** On kept states (`barrier/scripts/loss_k.jl`, test of [theory/17](../theory/17_choice_of_k.md) §17.3), the spread of the named observables against the room the limits leave is 0.5 to 2 at every size, on the slow grid as on the others.
  The loss of the draws from random Gamma variables is up to thousands at $k=2$, mostly 2 to 46 at $k=4$, and 1.4 to 3.4 at $k=8$ without a trend from 16 to 1 024 nodes (one grid at 1 024).
- The reason: a direction shared by many units leans on limits whose Gamma variable happens to be small. That gets rarer with larger $k$; the price is a step shorter by about $\sqrt k$. $k=4$ was chosen for the test after five values had been tried on one grid (256 nodes, seed 2); its rule was stated before all other data. The other three grids at 256 nodes alone: 24, 26, 24.
- The slowest direction on the slow grid (`barrier/scripts/slow_mode.jl`): dump down 540 MW at one node, up at three others, gas up at two, the loaded lines held. A joint exchange of about six units; random pairs do not make it (108 passes with them, 114 without).
- Limits: synthetic grids, one step, no stores.

### Grid and time together (E52, campaign H33, 2026-12-24)
A store at every fourth node, seasonal (0.1 $T$ hours) or short (6 steps); full tree, T random pairs per store and round. Slowest of the common set (the same number of observables at every size), mean over three random grids, two far starts each; passes.

| nodes × steps | 16 × 64 | 16 × 1 024 | 64 × 64 | 64 × 256 | 256 × 64 | R in T, 64 → 1 024 | R in N, 16 → 256 | R, 16 × 64 → 64 × 256 |
|---|---|---|---|---|---|---|---|---|
| **$k=4$**, seasonal | 20.8 ± 2.7 | 27.6 ± 3.4 | 27.0 ± 3.6 | 32.4 ± 6.8 | 27.1 ± 5.0 | **1.3 ± 0.2** | **1.3 ± 0.3** | 1.6 ± 0.4 |
| **$k=4$**, short | 20.9 ± 4.1 | 24.4 ± 3.7 | 24.9 ± 3.3 | 31.9 ± 8.2 | 27.3 ± 4.1 | **1.2 ± 0.3** | **1.3 ± 0.3** | 1.5 ± 0.5 |
| $k=2$, seasonal | 15.5 ± 1.1 | 30.6 ± 3.1 | 29.0 ± 3.0 | 29.9 ± 4.3 | 25.3 ± 9.5 | 2.0 ± 0.2 | 1.6 ± 0.6 | 1.9 ± 0.3 |
| $k=2$, short | 15.5 ± 1.0 | 20.6 ± 4.8 | 30.4 ± 3.0 | 29.1 ± 6.0 | 30.9 ± 3.6 | 1.3 ± 0.3 | 2.0 ± 0.3 | 1.9 ± 0.4 |

- **Verdict by the stated rule (R at most 2.2 passes, at least 4 fails, error below R/4): no growth beyond logarithmic is seen, in T or in N, at the present density.** All verdicts that the errors allow are "compatible"; at $k=2$ seasonal in N, and at $k=4$ short in both directions together, the errors are too wide.
- $k=4$ against $k=2$: the smaller R of the two in every row, but not the lower τ at every largest size, so by the rule stated for it $k=4$ does not replace $k=2$ in general. On single steps it does. Both stay options; $k=4$ is used from here on because its growth is the smaller.
- Runs that "did not arrive" (some observable of the common set more than three errors apart between starts or fifths) are left out of the means, as stated: 11 of 121. They are not the slow ones, τ is like that of their neighbours, and with about 25 comparisons per run at estimated errors some are expected by chance. Not tested further.
- Random gas exchanges (one grid) change nothing beyond the errors: 14.7, 23.7, 20.7 passes at 16, 64, 256 nodes.
- Slowest among *all* recorded functions, which include the logarithms of single distances: up to 114 passes at $k=4$, 113 at $k=2$; no verdict, since their number grows with the size.
- Predictions: theory "flat in both directions" (70 %) and ours for T (75 %) right; ours for N (R 1.5 to 3 at $k=2$) in range.
- Limits: factor 16 per direction, synthetic grids, exact directions of the full tree, whose cost per pass grows like $N^{2.5}$ (see E53 for the cheaper ones).

### Stage C: settings and rules, stated before its data (2026-12-23, 23:55)
The 40 nodes × 24 h of H31 and H32 (weather 2013, their capacities), $b=0$, $\beta=\beta_v=4\cdot10^{-5}$, $k=2$, one pass per round; per round and store the shift of the whole level path and $T$ random pairs in time. Two far-apart starts, two seeds.
**Same target?** Not quite, as a polytope needs two variables where the device sampler has one:
- *Shed and dump.* Harmless: the balance fixes only their difference $r$, and $\int e^{-\beta(c_ss+c_dd)}$ along it is $e^{-\beta\,\mathrm{cost}(r)}$ times a constant. All other variables have exactly the same law; the expected cost is higher by $1/\beta$ per node and step, 365 MEUR here. (Exact if neither is bounded above.)
- *Charge and release* of PHS, batteries and hydrogen: a real difference. With both at once a store can burn energy, which the device's single net variable cannot. The amount burnt is recorded; cost, gas and dump are compared with it in view.
- Every other term of the device's cost (losses, walls, violation prices) is listed as kept, linearised or dropped.
- *What was found when it was built (2026-12-24, 00:35, before the long runs):*
  - Kept exactly: running costs, shed, dump, voltage law, line and link flows. Nothing is linearised.
  - The device's priced walls (width 0.35 MW, 33 to 35 MEUR in all) are hard limits here. H32's states exceed them by at most a few MW.
  - Dropped: spill of hydro beyond full release, free in the device (80 of 5 840 unit-steps, about 300 MW in sum).
  - The LP optimum burns 5.9 TWh in the stores (dump 19.3 TWh).

**Reference:** H32's arm with loop draws (FG+O from H31's state, FC+O), which is lower in cost than H31's FG.
*Made precise before the long runs, since the reference runs disagree with each other:* the reference is **line 20 of H32 (FG+O from H31's state)**, second half. Seasonal contrast of hydro −10.03 ± 0.01 TWh, gas 487.67, dump 35.41 TWh; these three decide point 3.
FC+O from the far starts (line 24) still drifts in gas and dump (τ 47 and 44 of 200 sweeps); it agrees in hydro (−10.02). For pumped storage the two differ (−0.98 against −1.03 TWh, some eight errors): there is no reference for it, and our value is reported beside both.
**Checks first:** the LP optimum of the new form equals the year optimum of `year_lp.jl` (lower bound, same relaxation) to 0.01 % or the difference is explained term by term; balances and voltage law to round-off; the pairs and shifts keep them.
**Outcome of the checks (00:35):** LP optimum 58 645.523 MEUR in both. On the same states the two codes agree in linear observables to 3e-11, in cost plus violation price to 0.24 of 59 600 MEUR (the walls and the spill). Pairs and shifts keep the distances to 4e-10 MW. Tests 525 of 525.
**Cost:** 5.6 s per round and chain on 4 threads (factorisation 0.9, pass 4.6 to 5.2; 10.4 s on one thread), 2.3 GB. The reference: 1.65 s per chain and sweep. Long runs: campaign H34.

**Passes if**
1. cost, gas, dump, hydro and PHS contrast arrive from both starts within 300 passes (starts agree within three errors, first and last fifth agree);
2. seconds per independent sample of the slowest of these at most ten times those of the reference for its slowest one, on the same 4 cores;
3. the hydro contrast, gas and dump agree with the reference within three combined errors, or the difference is explained by the burnt energy or by a remaining drift of the reference.

**Fails** if the starts do not arrive within 1 000 passes, or if 3 is violated without an explanation. Between: undecided.

**Results of the long runs (H34, 2026-12-24).** 1 500 rounds per start, burn-in 300; starts A, B; tables in `results/barrier/h34/` (not versioned), made by `barrier/scripts/table_c.jl`.

| | arrives after (rounds) | τ, $k=2$, seeds 1, 2 | τ, $k=4$ | mean, $k=2$ (two seeds) | mean, $k=4$ | H32 line 20 |
|---|---|---|---|---|---|---|
| cost, MEUR | 27–45 | 4.8, 6.8 | 7.9 | 59 899 | 59 899 | 59 553 |
| gas, TWh | 23–46 | 4.6, 5.6 | 6.5 | 490.61 | 490.61 | 487.67 |
| dump, TWh | 29–58 | 9.3, 13.6 | 16 ± 6 | 32.59 | 32.57 | 35.41 ± 0.04 |
| hydro contrast, TWh | 11–46 | 23.5 ± 7.7, 19 ± 8 | 28 ± 9 | −9.977 ± 0.010 | −9.955 ± 0.016 | −10.031 ± 0.014 |
| PHS contrast, TWh | 3–27 | 22.9 ± 3.8, 11.8 ± 4.3 | 7.2 ± 3.6 | −0.957 | −0.958 | −0.978 ± 0.005 |
| slowest of 20 random directions | up to 75 | 52 ± 13, 55 ± 16 | 71 ± 21 | | | |
| burnt in the stores, TWh | | | | 7.15 | 7.15 | cannot |

1. **Arrival: passes.** Both far starts agree within three errors in all five, after at most 58 rounds.
2. **Cost: passes.** 21 passes × 5.6 s ≈ 120 s per independent sample of the slowest deciding observable, against 20 sweeps × 1.65 s ≈ 33 s for the reference's slowest (dump): a factor 3.6, where 10 was allowed. (With the directions of E53 a pass takes a tenth of the time.)
3. **Agreement: open, not passed.** Gas is 2.94 TWh above and dump 2.82 TWh below the reference, far beyond the errors; the hydro contrast differs by 0.054 ± 0.017 TWh (0.5 %, 3.2 errors), at $k=4$ by 0.076 ± 0.021. All runs of the new form agree with each other.
   This form burns 7.15 TWh, which the device cannot, and the energy balance needs the 5.8 TWh that gas and dump differ by; that makes the burning the likely cause but does not show it, least of all for the hydro contrast. The form without burning decides (being built).
- *Two passes per round* (lines 5, 6; 600 rounds): τ of the hydro contrast 8.7 ± 1.5 rounds against 21, of the slowest random direction 25 ± 5 against 53. In rounds the second pass gains a factor of about 2, so per pass it costs nothing and gains nothing. The prediction (less than 15 % fewer rounds, theory/11 §11.4, there for $b=2$) was wrong here.
- Predictions: arrival within 150 passes in cost, gas, dump (75 %) and 300 in the contrasts (65 %): right. Slowest τ 15 to 50: right. Hydro contrast agrees with the reference (75 %): wrong by a small but clear amount.

**A form without burning (design, 2026-12-24, 01:40, before the long runs were finished; built the same night, results below).** After 430 of 1 500 rounds gas is 2.9 TWh above and dump 2.8 TWh below the reference, while 7.1 TWh are burnt. Whether the burning explains that is to be tested by taking it away:
- One variable per store and step, the change $d$ of the level. The node then gets $I(d)=\min(d_-,\,d_+)$ with $d_-=-\eta_{out}d$ and $d_+=-d/\eta_{in}$, which is concave. "Dump $\ge0$" with the smaller of the two is two linear limits: the states still form a polytope, with fewer coordinates, and it is the device's (spill and walls apart).
- Only the cost of dump and of the store's use has a kink at $d=0$, in the direction that destroys log-concavity. It is weak (dump 5 EUR/MWh: $1.5\cdot10^{-3}$ per MW and step). A line draw uses a fixed linear part of the cost, then accepts or rejects with the rest (Metropolis): exact for the present density. To be watched: the acceptance on directions over many steps.
- Where a node has several stores that charge, every combination of signs gives a limit: $2^m$ for $m$ stores (at most 3 here: 8 limits per node and step instead of 1).
- *Test:* hydro contrast, gas and dump within three errors of the reference, burning absent by construction.

**Results of the form without burning (2026-12-24, 04:10; trial, 600 rounds from A and from B, burn-in 150, $k=4$, directions of steps and store nodes; long runs: campaign H36).** `real_system(d; burn=false)`, `stage_c.jl form=net dirs=local`; 557 of 557 tests, among them small systems with an exaggerated kink against exact recursions. On the device's own states both codes give the same numbers, and states handed back to the device (`barrier/scripts/to_device.jl`) have the same cost, gas and dump there and no penalty.

| | form without burning | H32 line 20 | form that can burn |
|---|---|---|---|
| gas, TWh | 487.723 ± 0.004 | 487.669 ± 0.002 | 490.61 |
| dump, TWh | 35.410 ± 0.016 | 35.408 ± 0.041 | 32.59 |
| hydro contrast, TWh | −10.016 ± 0.026 | −10.031 ± 0.014 | −9.975 ± 0.008 |
| PHS contrast, TWh | −0.951 ± 0.003 | −0.978 ± 0.005 | −0.959 |
| cost, MEUR | 59 559.5 ± 0.4 | 59 553.2 ± 0.3 | 59 899 |

- **The burning explained the difference**: gas from +2.94 to +0.05 TWh, dump from −2.8 to 0.00, hydro contrast within the errors.
- What is left: gas 0.054 TWh (0.011 %, 13 errors) and cost 6 MEUR (0.01 %) above line 20. Probable reason, not shown: the device's walls are priced and 0.35 MW wide, ours are hard, so its units sit at full rating more often. Campaign H37 tests it by starting the device sampler from our states.
- **H37 at 40 nodes (2026-12-24, 05:23): explained by the state space; point 3 of stage C passes.** The present sampler, started from four of our states, left our gas level within some 50 sweeps and settled where line 20 is; everything else stayed. Second half of 500 sweeps, two seeds, four chains each; ours from H36 (32 000 rounds in all, still running):

  | | started from our states | H32 line 20 | form without burning (H36) |
  |---|---|---|---|
  | gas, TWh | 487.661 ± 0.002, 487.662 ± 0.007 | 487.669 ± 0.002 | 487.723 ± 0.001 |
  | cost without wall prices, MEUR | 59 551.9 ± 0.2, 59 552.3 ± 0.6 | 59 553.2 ± 0.2 | 59 559.5 ± 0.1 |
  | dump, TWh | 35.364 ± 0.023, 35.371 ± 0.023 | 35.408 ± 0.041 | 35.405 ± 0.003 |
  | hydro contrast, TWh | −10.028 ± 0.014, −10.002 ± 0.016 | −10.030 ± 0.013 | −10.007 ± 0.004 |
  | PHS contrast, TWh | −0.957 ± 0.006, −0.954 ± 0.004 | −0.978 ± 0.005 | −0.949 ± 0.001 |

  The pumped storage of line 20 had not arrived: from our states the present sampler gives our value. Prediction right (gas falls by 0.06 TWh; contrast and dump stay).
- **H37 at 76 nodes (2026-12-24, 07:39): the level of the new rounds is confirmed as the equilibrium.** The present sampler, started from our states, stays within 0.024 % of our cost (0.05 % allowed) without drift. H32's best run from a far start (line 22) was still falling when it ended. Second half of 500 sweeps, two seeds; H36 at 6 000 rounds:

  | | started from our states | H32 line 22 | form without burning (H36) |
  |---|---|---|---|
  | cost without wall prices, MEUR | 74 605.3 ± 0.4, 74 606.7 ± 0.3 | 74 614.9 ± 1.2 | 74 622.9 ± 0.1 |
  | gas, TWh | 598.809 ± 0.003, 598.819 ± 0.002 | 598.907 ± 0.009 | 598.963 ± 0.001 |
  | dump, TWh | 90.580 ± 0.018, 90.639 ± 0.026 | 90.580 ± 0.017 | 90.732 ± 0.004 |
  | hydro contrast, TWh | −47.47 ± 0.10, −47.56 ± 0.07 | −47.51 ± 0.13 | −47.473 ± 0.008 |
  | PHS contrast, TWh | −4.761 ± 0.005 (both) | −4.739 ± 0.002 | −4.758 ± 0.001 |

  Gas falls by 0.15 TWh (0.025 %) and dump by 0.09 to 0.15 TWh, as at 40 nodes: soft against hard walls is the likely cause, not separately shown here.
- **H37 at 3 h, 40 nodes (2026-12-24, 08:47): the cost limit is missed by a little, and the reason is the state space.** From our states the present sampler goes to 85 947.2 ± 1.7 MEUR (second half of 300 sweeps, no drift), 0.056 % below our 85 995.7; allowed were 0.05 % or a tenth of the gap to H32's best run, which is no gap here: H32 line 28, from far starts, had arrived at the same 85 947.9 ± 1.1.
  So the present sampler reaches one level from both sides, and ours is 48 MEUR above it: gas 698.09 against 697.71 TWh, dump 233.41 against 232.90. The contrasts agree (hydro −4.676 ± 0.004 against −4.708 ± 0.014, 2.2 errors; PHS −1.3110 ± 0.0006 against −1.3105 ± 0.0024).
  The device's walls are wide in proportion to one over the step length, at 3 h 8 times as wide as at 24 h (2.8 MW). The gas difference is 6 times that at 24 h (0.39 against 0.06 TWh). That fits soft against hard walls; it was read off afterwards, not predicted.
- **H37 at 256 nodes (2026-12-24, 10:44): the cost level is confirmed, the hydro contrast misses its limit by a little.** Second half of 400 sweeps from our states, no drift in cost: 35 825.1 ± 2.1 MEUR, 0.15 % below our 35 879.5 ± 0.3. That is 4 % of the gap between ours and H32's best full run from far starts (37 275; allowed 10 %), which has therefore not arrived.
  Gas 211.562 ± 0.009 against 212.054 TWh, dump 93.29 ± 0.04 against 93.57, PHS contrast −1.4934 ± 0.0024 against −1.4942 ± 0.0007. Hydro contrast −6.602 ± 0.014 against −6.552 ± 0.002: 3.5 errors (3 allowed), 0.8 % of the contrast. All four chains lie on that side, as at 3 h (2.2 errors). Probably the soft walls again, not shown; with τ about 80 sweeps the run holds only some ten independent values.
- Acceptance of the kink test 0.998 (directions, any length) and 0.999 (pairs): no further trick is needed. The time per round is that of the other form.
- The full tree does not know the kink; only the local directions sample this form.

### Directions that stay local in space (E53: X3 and X4 of theory/NEXT_EXPERIMENTS.md, 2026-12-24)
**Question.** The exact directions cost about $N^{2.5}$ per step. Can they be replaced by the directions of single steps (levels held) plus one chain over the year per block of stores, with followers within two hops? The loss is bounded by $K_t$ (theory/reviews/02, Prop. S). Code `barrier/scripts/local_dirs.py`, on recorded states of 40 and 76 nodes (H32) and of 256 (H31, **not arrived; this holds for every number at 256**).

| $K_t$: median / 90 % / largest | 40 nodes | 76 | 256 |
|---|---|---|---|
| stores of one node, 2 hops | 1.5 / 9.8 / 188 | 3.2 / 27 / 267 | 33 / 158 / 641 |
| merged greedily, at most 16 stores, 2 hops | 1.2 / 3.1 / 25 (at most 8) | 2.2 / 7.2 / 35 | 12 / 56 / 172 |
| merged greedily, at most 64 stores, 2 hops | – | – | 5.6 / 13.6 / 35 |
| **stores of one node, followers anywhere** | 1.0 / 1.4 / 8.7 | **1.6 / 4.3 / 31** | **1.9 / 4.4 / 14** |

- **X3 fails** (goal: 90 % below 10, none above 30, blocks of at most 16 stores): met at 40 nodes only. The largest block needed grows 8, 18, more than 64. The prediction (blocks of 8 at 76 nodes, mostly batteries, hydrogen and pumped stores) holds for the 90 % value only; the bad directions are pumped and reservoir hydro.
- **X4 fails** as a preconditioner too: 323 to 375 iterations to $10^{-6}$ at 256 nodes, growth 2.8 to 3.3 from 40 (goal: 100 and 2.5); with blocks of 16 stores 147 to 170. Not a few bad functions but tens of them, each in one or two steps with two to five hydro stores. To $10^{-2}$: 29 to 76 iterations.
- **What is missing is reach, not exchanges between stores.** With followers anywhere no blocks are needed, and $K_t$ does not grow from 76 to 256 nodes (it does from 40 to 76: 1.4 to 4.3 at 90 %). The unit that sets the price can be far away.
- **Consequence.** (1) Steps plus one chain per store node with followers anywhere: about $N_sNT\log T$ per pass, $N^2T\log T$ with a small constant; within what the user allows for exploring. Built into the prototype (X5, next section). (2) For $NT\log(NT)$ the far followers have to be reached through a coarse level over the grid; not designed yet.
- Limits: $K_t$ bounds the loss, passes were not measured. About five versions of the greedy rule were tried on the 76-node states before one was fixed for 256.

### Steps and one yearly chain per store node: X5 on the synthetic grids (E53, campaign H35, 2026-12-24)
Code `barrier/src/local.jl`. One pass: for every step the exact directions of that step with all levels held, then for every node with stores the exact directions of its levels over the whole year, the other coordinates of each step answering with least energy (followers within a *reach* of hops over lines and links, or anywhere). Every direction depends on the Gamma variables alone, so every draw stays exact, whatever is left out.

Slowest of the common set, $k=4$, mean over three grids, same systems and estimator as E52; passes. All 27 runs arrived.

| nodes × steps | 16 × 64 | 64 × 64 | 256 × 64 | 16 × 1 024 | R in N (factor 16) | R in T (factor 16) |
|---|---|---|---|---|---|---|
| seasonal, followers anywhere | 21.2 ± 2.2 | 27.0 ± 3.4 | 29.4 ± 3.7 | 31.4 ± 4.9 | 1.4 ± 0.2 | 1.5 ± 0.3 |
| short, followers anywhere | 25.5 ± 3.3 | 28.7 ± 4.1 | 27.6 ± 4.1 | 25.3 ± 2.9 | 1.1 ± 0.2 | 1.0 ± 0.2 |
| passes over those of the full tree, seasonal / short | 1.0 / 1.2 | 1.0 / 1.2 | **1.1 ± 0.2 / 1.0 ± 0.2** | 1.1 / 1.0 | | |
| seasonal, reach 4 hops | | | 30.6 ± 4.2 | | | |

- **X5 passes** (fails if more than 4 times the full tree's passes, or if that factor grows by more than 1.5 from 16 to 256 nodes): the factor is 1.0 to 1.2 and does not grow. The prediction (at most twice) was right.
- **Reach 4 suffices at 256 × 64** by the stated rule (1.04 times the passes, 1.5 allowed). Finite reach is what makes a pass cost $NT\log T$ on a large grid; how the reach has to grow on the real grids: H35, H36.
- Milliseconds per round at 256 × 64 on 8 threads: full tree 600 to 700, followers anywhere 126 to 150, reach 4 82 to 89.
- The loss bound $K_t$ (above) is far too pessimistic for the passes: at two hops it reached hundreds. It bounds the worst function, and the observables are not that function.
- **A factor 64 in T (16 × 4 096, amendment to H35, 2026-12-24, 07:35; 8 000 rounds, three grids): compatible with logarithmic growth.** Seasonal 41.5 ± 6.0 passes (39, 36, 50), $R=2.0\pm0.4$ from 16 × 64; short 22.7 ± 3.2, $R=0.9\pm0.2$ (allowed 2.5). Against 16 × 1 024: 1.3 and 0.9 (predicted at most 1.5).
  One of the six runs (seasonal, grid 2) counts as not arrived by the table's rule: one contrast between two stores differs between the starts by more than three errors. Without it seasonal 44.4 ± 8.7, $R=2.1\pm0.5$, the same verdict. What is slowest there is the half-year contrast of single stores.
- **Real grids, form that can burn (H35, final, 2026-12-24, 08:47; 2 500 rounds, $k=4$, two seeds):** all runs arrive within 85 rounds with followers anywhere. Slowest of the five: 27 ± 9 passes at 40 nodes, 18 ± 10 at 76, 33 ± 8 at 256, 46 ± 11 at 3 h. $R$ in N 1.2 ± 0.5, in T 1.7 ± 0.7: **undecided**, the runs are too short. H36 (longer, form without burning) decides.
  Reach 4 at 256 nodes: 88 ± 32 passes and 208 rounds to arrive, so what held on the synthetic 256 × 64 does not hold on the real grid. $k=8$ is no faster (35, 28, 65 ± 30).
- 256 × 256 (6 000 rounds): 43 ± 9 passes by lag differences, 31 ± 3 by batch means; all three arrived within 133 rounds.
- **Real grids, form without burning (H36, final, 2026-12-24, 15:55; $k=4$, followers anywhere; two seeds at 40 and 76 nodes, four at 256 nodes and at 3 h, judged once on all four as stated before the added runs): compatible with logarithmic growth in N and in T.** All runs arrive within 139 rounds. Slowest of the five: 22 passes at 40 nodes, 17 at 76, 34 at 256, 30 at 3 h. $R$ in N 1.51 ± 0.38 (allowed 1.7), in T 1.36 ± 0.32 (allowed 1.8). The errors only just meet the stated bound of $R/4$, and with these errors a true ratio somewhat above the allowed one is not excluded. At 256 nodes the slowest is the pumped storage contrast in all four seeds (20 to 40).
  *Finite reach (one seed):* at 76 nodes 22, 34, 79, 189 passes for reach 4, 2, 1, 0 against 17; at 256 nodes 135 ± 64, 159, 252, 347 against 34. Reach 4 suffices at 76 nodes by the rule (1.5 times), no reach tried does at 256: a fixed short reach is paid for in passes on the real grid.
- Limits: synthetic grids, a store at every fourth node. 1 024 × 64 of H35 gave no result: stopped at its limit of 2 days (2026-12-26, 03:33) before writing anything; not repeated.

### The capacity scores: settings and rules, stated before the data (E54, 2026-12-24, 04:48)
**Question.** What has to mix are the scores of the single capacities and their coarse contrasts in space (CLAUDE.md, "What has to mix"). The runs so far were judged by cost, gas, dump and the storage contrasts, not by the scores. The states kept by H36 (every 10th round after round 300, form without burning) and, for gas units, H35 answer it without new runs.

**The score.** For a limit $a$ that contains the capacity $k$, $\partial\log Z/\partial k_a$ is the mean of the density that the conditional law on a line through the state has at that limit, for any line that moves it (theory/15, Prop. 14). The lines used are the own lines, on which shed and dump of the node react:
- *Gas unit* (one line per step): with the residual $z$ of the node without the unit, density $\propto e^{-\beta\Delta t\,(c\,p+\varphi(z+p))}$ on $[0,k]$, $\varphi$ the cost of dump above 0 and of shed below. Score of the year: the sum over the steps of the density at $p=k$; divided by $\beta$ it is the value of a MW in EUR per MW and year.
- *Price of a node with a gas unit*: $c+(f(k)-f(0))/(\beta\Delta t)$; its sum over the year is the value of a MW that always produces. It stands for wind and solar, whose availability is not in the extracted data.
- *Store* (form without burning): the line of one level, on which the node reacts in the two steps that it touches; the density at its two ends, credited to the limit that ends the line (energy, or rating by charge or release). Score of the rating at fixed hours: rating part + hours × energy part.
- *Contrasts*: difference of the mean score of the two sides of the cuts of the node tree (the 14 of H32), for gas and for the price.

All in units of the annual capital cost of a gas unit, 43 900 EUR/MW. The states are 10 rounds apart: a τ below about 10 rounds is not resolved, only bounded.

**Report** per size: noise of one state (standard deviation of the year's score; median, 90 % and largest over the units); correlation after 10, 20 and 50 rounds; $\tau=10\,(1+2\sum_{j\le5}\rho_{10j})$ rounds; the difference of the starts in standard errors.

**Predictions.** (a) The scores of gas and the prices are nearly independent after 10 rounds: correlation below 0.2 for 90 % of the units at every size (75 %). (b) The slowest are the energy parts of reservoir hydro, with τ like that of the storage contrasts, 20 to 40 rounds (65 %). (c) Contrasts are not slower than single units (75 %). (d) No growth from 40 to 256 nodes (70 %).

**Rule.** *Mixing of the scores is shown at a size* if at most 2 % of the scores and none of the contrasts differ between the starts by more than three standard errors, and none by more than five. *Growth* of the 90 % quantile of τ, 40 → 256 nodes: at most 1.7 compatible with logarithmic growth, 2.5 or more fails; 365 → 2 920 steps: 1.8 and 2.8 (the thresholds of H35). Units whose score is zero in all states (never at the limit) are counted and left out.

**Results (2026-12-24, 08:47; 256 nodes of H36 added 09:47).** `barrier/scripts/scores_c.jl`; outputs `results/barrier/e54/h36_0745.txt`, `h36_256.txt`, `h35_0845.txt` (not versioned). $k=4$, followers anywhere, two seeds; 90 % quantile over the scores and contrasts of τ in rounds, mean of the seeds:

| | 40 nodes | 76 | 256 | 40 nodes, 3 h | R in N, 40 → 256 | R in T |
|---|---|---|---|---|---|---|
| form without burning (gas, prices, stores), all | 14.9 ± 0.3 | 14.8 ± 0.3 | 21.6 ± 0.5 | 14.2 ± 0.4 | **1.45 ± 0.04** | **0.95 ± 0.03** |
| – gas contrasts | 12.5 ± 0.6 | 13.8 ± 1.3 | 18.1 ± 1.7 | 12.6 ± 1.0 | 1.45 ± 0.15 | 1.0 ± 0.1 |
| – price contrasts | 16.9 ± 0.5 | 18.5 ± 1.0 | 24.4 ± 1.8 | 14.8 ± 0.8 | 1.44 ± 0.11 | 0.9 ± 0.05 |
| form that can burn (gas, prices only), all | 14.2 ± 0.5 | 14.3 ± 0.9 | 17.6 ± 0.4 | 14.8 ± 0.8 | **1.24 ± 0.05** | **1.04 ± 0.07** |
| – gas contrasts | 12.3 ± 1.6 | 13.6 ± 2.1 | 17.1 ± 1.6 | 14.6 ± 2.6 | 1.4 ± 0.2 | 1.2 ± 0.3 |
| – price contrasts | 13.2 ± 1.8 | 13.9 ± 1.1 | 18.0 ± 1.9 | 14.3 ± 2.1 | 1.4 ± 0.2 | 1.1 ± 0.2 |

- **Mixing of the scores is shown** by the rule at every size evaluated, with one exception: at 3 h, seed 2 of the form without burning, 1 of 22 contrasts differs between the starts by 3.5 errors (none allowed above 3). Of the single scores 2 to 3 of 1 066 differ by more than 3 at 256 nodes (0.2 %, 2 % allowed), none at the other sizes. With a dozen such runs of 22 to 26 contrasts one value beyond 3 is not surprising; the rule did not allow for that and stays as stated.
- **Growth: compatible with logarithmic growth** in N (allowed 1.7) and in T (1.8).
- Noise of the gas score of one state: median 0.05, 90 % 0.09 annual capital costs at 40 nodes (score in use 2.3), at 3 h 0.07 and 0.12. Gas is ample here (median mean score 0.01, at 3 h 0.16); scarce gas: E58.
- Predictions: (a) right (correlation after 10 rounds below 0.2 for 90 % of the units); (b) **wrong**: the energy parts of reservoir hydro are not slow (τ about 10), the prices are the slowest (17, at 256 nodes 27); (c) right; (d) right by the rule, but there is a growth of about 1.45, close to that of $\log N$ (1.5).
- Limits: states are 10 rounds apart, so a τ below about 10 is only bounded. The scores of stores carry a part of the order $T/(\beta k)$ from the volume of the walls, so their means are no values in EUR per MW.

### The worst ratio: settings, stated before the data (E55, X2 of theory/NEXT_EXPERIMENTS.md, 2026-12-24, 05:10)
**Question, prediction and rule** are those of X2 (growth of $C(V)$ at most 1.5 and $C(V)\le20$: the conjecture is supported on $V$; growth 3 or more: refuted as written). $C(V)$ is the largest ratio of $\mathrm{Var}f$ to $D(f)$, what the moves of one round can do for $f$, over linear functions $f$ in $V$. It uses independent states only and may find a slow function that nobody recorded. Fixed here, before any value was computed:
- **The same number of functions at every size** (a maximum over more functions is larger by chance): mean level of the stores of each quarter of the grid in each eighth of the horizon (32), gas minus dump of each quarter and eighth (32), gas, dump, cost: 67. At 16 nodes a quarter holds one store. Where a quarter has no store the function is left out and counted.
- **States:** the kept ones of H33 at $k=4$ (16×64, 64×64, 16×1 024, 64×256, 256×64; seasonal and short; three grids; starts A and B, 900 or 700 or 500 each). Fewer than the 20 per function that X2 asks for, so: the function is found on one start and its ratio is read off on the other, both ways, and the mean of the two is reported beside the biased maximum.
- **Real grids:** the kept states of H35 at 40 and 76 nodes (the form that can burn, a polytope with linear cost), quarters from the node tree's top cuts, levels summed per carrier (hydro, PHS, battery, hydrogen) instead of per quarter. 256 nodes only if a factorisation takes less than a minute.
- $D$ with the weights of one round as it is run: whole-path shift, $T$ pairs per store in the law of `draw_pair`. Reported besides: $C(V)$ without the pairs, without the shift, and the worst function in words.
- *Ours, beside X2's prediction:* $C(V)$ at 256×64 within a factor 1.5 of 16×64 (65 %); the worst function is a level pattern of the seasonal stores, not a flow (60 %).

**Results (2026-12-24, 06:55).** `barrier/scripts/worst_ratio.jl`; output `results/barrier/e55/report.txt` (not versioned). Checked against dense solves, quadrature, a box with known answer, and the pairs' intervals. $C(V)$, the function found on one start and evaluated on the other; mean over three grids (real: two seeds), error the larger of grids and blocks:

| | 16×64 | 64×64 | 256×64 | 64×256 | 16×1 024 | real, 40 nodes | 76 nodes |
|---|---|---|---|---|---|---|---|
| **seasonal** | 1.98 ± 0.12 | 2.48 ± 0.14 | 1.98 ± 0.07 | 3.05 ± 0.09 | 4.35 ± 0.33 | 2.17 ± 0.17 | 1.69 ± 0.11 |
| **short** | 2.06 ± 0.11 | 2.45 ± 0.08 | 1.96 ± 0.12 | 2.79 ± 0.48 | 3.18 ± 0.46 | | |
| seasonal without the pairs | 2.6 | 3.3 | 2.5 | 4.4 | 7.2 | 14 | 13 |
| seasonal without the shift | 2.1 | 3.5 | 2.4 | 3.1 | 18.6 | 105 | 216 |
| short without the pairs | 2.6 | 3.3 | 2.6 | 4.7 | 10.0 | | |

- **No function with a large ratio was found**: at most 4.4, where the rule allows 20.
- **In $N$ the conjecture is supported on $V$:** growth 1.00 ± 0.07 and 0.95 ± 0.08 from 16 to 256 nodes, 0.78 ± 0.08 from 40 to 76 real nodes.
- **In $T$ undecided:** 2.2 ± 0.2 (seasonal) and 1.6 ± 0.2 (short) over a factor 16 (supported up to 1.5, refuted from 3). Slow growth is not excluded; one more factor in $T$: below. The passes grow less (1.3 and 1.2, E52).
- **Both store moves are needed.** Without the shift or without the pairs the ratio grows with $T$ and reaches 13 to 216 on the real grids.
- *The worst function:* on the small grids and at 16×1 024 a neighbouring part of the grid holds more energy at one time of the year and less gas burns there; at 256×64 no component stands out. On the real grids the total level of reservoir hydro, alternating in sign from eighth to eighth: a pattern of about a quarter of a year.
- **At 4 096 steps (states of H35's amendment, 2026-12-24, 07:40; 700 per start, three grids): the growth slows down.** Seasonal 5.50 ± 0.82, short 2.90 ± 0.13; from 1 024 to 4 096 steps 1.26 ± 0.21 and 0.91 ± 0.14, as a power of $T$ 0.17 ± 0.12 and −0.07 ± 0.11, after 0.28 and 0.16 from 64 to 1 024.
  Over the whole factor 64 the short store **supports** the conjecture (1.41 ± 0.10); the seasonal one stays **undecided** by the rule (2.8 ± 0.4; refuted from 3), with one grid at 7.1 and two at 4.7. Predicted below 6 for both: right. The states of 16 × 4 096 come from the local directions, the others from the full tree; the equilibrium is the same.
- Predictions: X2's range 2 to 8 right within the errors, its growth below 1.5 over the whole range wrong in $T$; growth without the shift and without the pairs right. Ours for $N$ right; "a level pattern, not a flow" right on the real grids, half right on the others.
- Limits: 51 functions at 16 nodes instead of 67 (two quarters have no store; the same 51 functions give the same growth); on the real grids only 220 states per start, about 3 per function, so their numbers may be too low. A measured $C(V)$ is a lower bound for the constant. 256 real nodes left out (162 s per factorisation).

### Random reach: settings and rules, stated before the code and the data (E56, 2026-12-24, 05:20)
**Why.** On unfinished runs of H36 a fixed short reach is paid for in passes on the real 256 nodes: slowest of the five observables 47 (reach 4), 98 (2), 144 (1), 181 (0) against about 15 with followers anywhere, while at 76 nodes reach 4 and 2 need 20 and 28 against 15. So the reach would have to grow with the grid, and the seconds per independent sample come out nearly equal for every reach (about 100 s at 256 nodes). What is slow at short reach are gas, dump and pumped storage: exchanges over long distances, of which there are few kinds. Perhaps a few long directions per round are enough.

**The move.** In every round each store node draws its reach at random from 2, 4, 8 hops and "anywhere", by round number and seed alone, so every draw stays exact. A reach $h$ has probability proportional to $(b_2/b_h)^a$, $b_h$ the mean number of limits that a node's directions move per step at reach $h$; equal or nearly equal reaches (within 10 % of each other in $b$) are merged.
- $a=1$ (main arm): every scale costs the same, a pass costs (scales) × the pass at reach 2: $NT\log N\log T$ on a growing grid.
- $a=1/2$ (control): more long directions, about $N^{3/2}T\log T$.

**Runs:** real 40, 76, 256 nodes × 24 h, form without burning, $k=4$, starts A and B, seeds 1 and 2 for $a=1$, seed 1 for $a=1/2$; as many rounds as H36. Counted beside the passes: limits × evaluations per round of the chains, and seconds on the same threads.

**Rule** (slowest of the deciding five, against followers anywhere in H36):
- *Works* if at 256 nodes the passes are at most 2 times as many **and** passes × operations of the chains at most half of those with followers anywhere and of the best fixed reach; and if the passes grow by at most 1.7 from 40 to 256 nodes (2.5 or more: fails).
- *Fails* if passes × operations at 256 nodes is not below both.
- Then the far moments of theory/18 §18.3, which keep the directions and make their draws cheaper, are the way.

**Prediction.** $a=1$: 30 to 70 passes at 256 nodes (60 %), so more likely than not no clear gain: if rates simply add, long directions are worth what they cost. It works only if the many long directions of a pass are mostly redundant (35 %).

**Results (H38, 2026-12-24, 10:44): fails by the rule.** Slowest of the five in passes; work = passes × limits × evaluations per round, in $10^{12}$; time = passes × seconds per round on 16 threads. 256 nodes:

| reach | passes | R, 40 → 256 | work | time per independent sample |
|---|---|---|---|---|
| anywhere (H36) | 30 ± 8 | 1.3 ± 0.5 | 2.4 | 175 s |
| **random, $a=1$** | **90 ± 20** | 3.8 ± 1.1 | 1.05 | 193 s |
| random, $a=1/2$ (one seed) | 35 ± 16 | 1.3 ± 0.7 | 0.69 | 98 s |
| 4 hops | 135 ± 64 | | 1.6 | 316 s |
| 2 | 159 ± 87 | | 0.80 | 226 s |
| 1 | 252 or more | | 0.69 | 277 s |
| 0 | 347 or more | | 0.49 | 507 s |

- **$a=1$ fails**: three times the passes of followers anywhere (2 allowed), growth 3.8 (above 2.5, though its error is too large for a formal verdict), and the work is not below that of the best fixed reach.
- **$a=1/2$**, the control: hardly more passes and 3.5 times less work than followers anywhere, the shortest time of all. It still fails the rule as written, because the work of the shortest reaches is as low or lower (their time is not: other costs dominate there). One seed, and its passes were 51 ± 6 an hour before the run ended, so the gain is not established. Its work grows like $N^{3/2}T\log T$ at best.
- Prediction (30 to 70 passes for $a=1$; no clear gain more likely than not): passes too optimistic, conclusion right.
- By the rule the far moments are next (E59).

### The score near the optimum: settings, stated before the data (E57, X7 of theory/NEXT_EXPERIMENTS.md, 2026-12-24, 07:41)
**Question, prediction and rule** are those of X7: how much less noise the own-line score has than the score in use, where gas is scarce (mean score at least 0.3 annual capital costs). At least 3 times less for these units: worth building into the capacity step; less: the pair line. The definitions are those of E54.
- **States:** the last snapshots of the two runs of H11 at fixed weather with moving capacities (`fixed40_all`, `fixed40_fast`; 4 chains × 4 replicas that share the capacities). Every replica has its own dispatch, so the noise of one state is the spread between the replicas of a chain, pooled over the chains; both scores are taken on the same states.
- **Exact test first:** on 100 lines of the recorded states the mean of the score in use over the line equals the own-line score to $10^{-8}$, by quadrature.
- **Agreement:** the two means of every unit within three errors for 95 % of the units.
- Wind and solar with the averaged price of the gas unit's line (theory/15 §15.4) where a gas unit stands at the node; the others are counted and left out.
- Limit known beforehand: one state per replica, so 12 degrees of freedom per run for each noise; the median over the units is the number to judge, not a single unit.

**Results (2026-12-24, 08:07).** `device/scripts/score_noise.jl` (`check`, `run`, `law`); output `results/barrier/e57/` (not versioned). The loaded states give the recorded operating cost to $10^{-14}$. The identity on 100 lines holds to $2\cdot10^{-12}$ (gas) and $4\cdot10^{-13}$ (wind, solar). Noise of one state, in annual capital costs of the unit, run `all` / run `fast`:

| | units | noise, score in use (median) | noise, own line (median) | ratio (median) |
|---|---|---|---|---|
| gas, scarce (mean score ≥ 0.3) | 3 / 3 | 0.70 / 1.05 | 0.44 / 0.44 | **1.5 / 3.0** |
| gas, 0.05 to 0.3 | 2 / 7 | 0.31 / 1.14 | 0.17 / 0.07 | 1.4 / 14 |
| gas, below 0.05 | 20 / 16 | 0.24 / 0.31 | 0.00 / 0.00 | large |
| wind (all above 0.05) | 43 / 42 | 0.30 / 0.34 | 0.03 / 0.03 | **11 / 12** |
| solar | 33 / 37 | 0.45 / 0.52 | 0.05 / 0.04 | **8 / 12** |

- **Scarce gas: the rule is not met** (median 2.0 over six cases, 3 needed; predicted 5 to 50: wrong). Wind and solar are 8 to 12 times quieter with the averaged price (predicted range met). Few scarce gas units, all small (0.1 to 0.6 GW); 14 and 15 of 40 gas units sit at their lower bound in some state and were left out.
- **The two means disagree for too many units** (80 to 96 % of the units of a table within three errors, 95 % asked; largest 25 errors). They must agree at equilibrium, so the states are not in equilibrium. Shown directly, with a test added after this was seen (`law`): the place of a unit on its own line should be uniform; over all lines it nearly is, but in the steps that carry the scarcity (score above 0.01) 25 % (`all`) and 15 % (`fast`) of the units are in the top tenth, at node 2 34 %, at node 26 27 and 34 %.
- *Reading:* the snapshots are written after a capacity step and its dispatch following, before any sweep at the new capacities. That is the lag of theory/15, and it sits where the score comes from. The sampler itself takes its scores after its sweeps, so this does not measure the error of its scores, and the noise numbers above belong to lagging states.
- **Open:** the same comparison in equilibrium at scarce capacities. The new rounds can supply it (next section).

### The new rounds at optimal capacities: settings and rules, stated before the data (E58, campaign H39, 2026-12-24, 08:07)
**Why.** Every real system so far (H31 to H38) had the heuristic capacities: gas at the nodal peak load. Gas is then almost never scarce (median score 0.01 annual capital costs). The project needs the sampler near the optimum, where load is at the edge of being served, batteries and hydrogen are nearly absent and prices are set by scarcity. Nothing shows yet that the passes stay the same there.

**Systems.** As H36 (form without burning, $k=4$, followers anywhere, starts A and B, seeds 1 and 2) with the capacities of the reference LP of 2013 at daily steps (`extract_c.jl ... capacities=lp`; clamped into 0.001 to 0.999 of each potential as in every start of this kind): 40, 76, 256 nodes × 24 h and 40 nodes × 3 h (the daily capacities, so scarcer still). Problems made on the cluster by the campaign's step 1.

**Estimators** as H36 (`table_r.jl`, five deciding observables) and E54 (`scores_c.jl`).

**Rules.**
- *Arrival:* both starts agree within three errors in all five; reported in rounds.
- *Same speed:* the slowest of the five needs at most 2 times the passes of H36 at the same size. 4 or more: the regime matters and the claims so far hold for ample gas only.
- *Growth* with the thresholds of H35: 40 → 256 nodes at most 1.7 compatible, 2.5 fails; 365 → 2 920 steps 1.8 and 2.8; error below R/4.
- *Scores* by the rule of E54. Noise of the gas score of one state for units with a mean of at least 0.3: reported beside E57.

**Predictions.** Arrival within 150 rounds at every size (75 %). Passes at most 2 times H36's (65 %); the growth in N compatible (65 %). The scarce units' score has a noise of 0.1 to 0.5 annual capital costs per state (60 %).

**Results so far (2026-12-24, 13:17; 40 and 76 nodes complete; 3 h at 4 900 to 6 000 of 6 000 rounds, 256 nodes at about 1 900, both to be judged when complete).**

| | 40 nodes, optimal | ample (H36) | 76 nodes, optimal | ample (H36) |
|---|---|---|---|---|
| rounds to arrive | 97 | 62 | 255 | 78 |
| slowest of the five, passes, two seeds | 42 ± 18, 43 ± 12 (pumped storage contrast) | 22 ± 3 | 35 ± 23, 37 ± 9 | 17 ± 2 |
| cost, passes | 13 | 9 | 11 | 8 |
| scores, 90 % quantile of τ, rounds | 14.1 ± 0.4 | 14.9 ± 0.3 | 14.7 ± 0.4 | 14.8 ± 0.3 |

- *Scores:* mixing is shown by the rule at both sizes and both seeds; at 76 nodes none of 395 scores and none of 26 contrasts is beyond 3 errors. (An evaluation at 09:45, before the 40-node runs had ended, had 2 of 22 contrasts at 3.2 errors in seed 1.)
- *Slowest total:* 1.9 ± 0.6 times the passes of H36 at 40 nodes, 2.1 ± 0.7 at 76: around the limit of 2, below 4; undecided by its error.
- *Arrival* within 150 rounds: right at 40 nodes, wrong at 76.
- Gas scores have a noise of 0.31 (40 nodes, median) and 1.1 (76) annual capital costs per state. Many units have next to no capacity at the optimum; their scores are dominated by the volume term $T/(\beta k)$ and are large (up to 200). The scarce units with real capacity have to be looked at apart; open.
- *3 h, interim:* the pumped storage contrast takes 157 ± 55 and 108 ± 41 passes, arrival 210 and 175 rounds.

**H39 complete: judgement (E58, 15:29).** All 20 runs done.

| optimal capacities | 40 nodes × 24 h | 76 × 24 h | 256 × 24 h | 40 × 3 h |
|---|---|---|---|---|
| rounds to arrive, two seeds | 97, 81 | 216, 255 | 133, 167 | 210, 175 |
| slowest of the five, passes, two seeds | 42 ± 18, 43 ± 12 | 35 ± 23, 37 ± 9 | 66 ± 19, 94 ± 45 | 140 ± 40, 102 ± 30 |
| the same with ample capacities (H36) | 22 | 17 | 30 ± 8 | 23 ± 5 |
| cost, passes | 14, 13 | 8, 14 | 11, 14 | 14, 16 |
| scores beyond 3 errors, two seeds | 0, 0 of 197 | 0, 0 of 395 | 0.5 %, 0.1 % of 1 144 | 0, 0 of 197 |
| scores, 90 % quantile of τ, rounds | 14.1 ± 0.4 | 14.7 ± 0.4 | 22.3 ± 0.6 | 16.6 ± 0.6 |

- **The capacity scores mix at all four systems, both seeds, by the rule of E54.** Their slowest tenth grows by 1.58 ± 0.06 from 40 to 256 nodes (at most 1.7: compatible) and by 1.18 ± 0.05 from 365 to 2 920 steps (at most 1.8: compatible). States are kept every 10 rounds, so τ near 10 is a bound; that makes these ratios look smaller than they are.
- **The slowest total, always the pumped storage contrast, does not keep its passes.** At 3 h it needs about 5 times those with ample capacities: by the rule (4 or more) *the regime matters there, and what was said on the passes of the five totals holds for ample gas only.* At 256 nodes 2.7 ± 1.0 times, in between.
- *Growth of the five:* 40 → 256 nodes 1.9 ± 0.8, 365 → 2 920 steps 2.9 ± 1.0: both undecided by their error. In time the value lies at the limit of failing (2.8).
- By the project's criterion the scores decide; the pumped storage contrast is the flat valley that is wanted beside it. For it the Gaussian rounds have to be tried at these capacities.
- Predictions: arrival within 150 rounds at every size wrong (up to 255); at most twice the passes of H36 wrong at 3 h; growth in N open.
- *Open:* the scarce units with real capacity on their own.

### Far moments, step 1: are they worth building? Settings and rule, stated before the data (E59, 2026-12-24, 09:47)
**Why.** With followers anywhere the passes behave, but a chain draw at 256 nodes sums over all limits of every step it moves: the work per pass grows like $N^2T$. Shorter or random reach saves work and pays with passes (E56). theory/18 §18.3 proposes to keep the long directions and to make their draws cheaper: a store has its own followers near by and shares $q$ common far responses with the stores of its region; the far limits enter a draw through a few moments per region and step, with a bound that decides the draw, and the full sum is evaluated only when the bound does not decide.

**This step measures only**, on kept states of H36 at 40, 76 and 256 nodes (arrived) with fresh Gamma variables. No sampler is built. For the directions "the region and 2 hops around it + $q$ common responses", regions of about 16 store nodes, $q=2,4,8$, all computed from the Gamma variables alone:
1. the loss $K_t$ against followers anywhere, as theory/18 §18.2 (there on states that had not arrived);
2. for a sample of chain draws of every length: the near limits, the far limits, the far limits with too large a share to go into the moments (kept in a list), and the share of draws in which the third-order bound on the rest does not decide;
3. from 2 the limits × evaluations of a round including the moments and the full sums, against followers anywhere and against the random reach.

**Rule.** *Worth building* if with one choice of $q$ at 256 nodes the work of the chains is at most 1/5 of that with followers anywhere, $K_t$ is at most 10 for 90 % of the steps, and the work per store node and step grows by at most 1.5 from 76 to 256 nodes. *Not worth it* if the work is above 1/3 of followers anywhere for every $q$ with that $K_t$. Between: decided with the user.

**Predictions.** $q=4$ passes on $K_t$ (75 %). The bound decides at least 95 % of the draws (55 %). All three conditions met (45 %).

**Results (2026-12-24, 11:05).** `barrier/scripts/far_moments.jl` (`check`, `tune`, `run`, `report`); output `results/barrier/e59/` (not versioned). The last states of the four runs of H36 per size; every chain direction of every region drawn once per state, with the fast draw really carried out. Checks: directions equal the sampler's to $4\cdot10^{-7}$; on 1 775 lines the bound was never violated, the density agrees with the full sum to $1.4\cdot10^{-10}$, the law by quadrature to $2\cdot10^{-11}$. The drawing code itself is not tested statistically. 256 nodes:

| $q$ | work of the chains / H36 | the same, H36 without limits it does not move | $K_t$, 90 % | growth of the work per store node and step, 76 → 256 | rule |
|---|---|---|---|---|---|
| 2 | 0.164 | 0.228 | 22 | 0.87 | fails on $K_t$ |
| 4 | 0.169 | 0.236 | 10.2 (all 365 steps, added later: 10.8) | 0.88 | fails on $K_t$, narrowly |
| **8** | **0.187** | 0.260 | 4.9 | 0.91 | **met: worth building** |

- *Predictions:* $q=4$ passes on $K_t$: wrong, narrowly. The bound decides at least 95 % of the draws: right (99.8 %). All three conditions met: right, with $q=8$.
- **The margin depends on the baseline.** H36 also sums over the charge and release limits of all other stores, which a chain does not move (28 % at 256 nodes). Without them, a small change to the present sampler, $q=8$ costs 0.26 of it: between the limits of 1/5 and 1/3. With the directions included the ratio is 0.24 (H36 as it is).
- Counted work, not time; no speed-up in seconds is shown. The near limits are 86 % of what is left.
- The moments and the responses of the store nodes still grow with $N$ per store node (6 % of the chains' work at 256), so the flat growth does not carry on to thousands of nodes without nested regions. The uneven regions at 76 nodes flatter the growth.
- $K_t$ only bounds the loss of passes, which nothing here measures: E60.

### Far moments, step 2: do the directions keep the passes? Settings and rule, stated before the data (E60, no campaign yet, 2026-12-24, 11:05)
**Why.** E56 showed that a saving in work can be lost in passes. The directions of E59 can be tested in the sampler with full sums, before the moments, bounds and region-wise updates are built: the law and the moves are then the same as those of the fast form, only the cost is not.

**Systems.** 256 nodes × 24 h as H36 (form without burning, $k=4$, starts A and B, seeds 1 and 2, the same rounds), followers "region and 2 hops + $q$ common responses" with $q=0,4,8$: 12 runs. $q=0$ is the control: if it is as good, the common responses are not needed.

**Rule**, against H36 at 256 nodes (all four seeds, when judged):
- *Build the moments* for the smallest $q$ for which the slowest of the five needs at most 1.5 times the passes and the 90 % quantile of τ of the scores (E54) is at most 1.25 times as large, both starts agreeing in all five.
- *Drop them* if $q=8$ needs 3 times the passes or more. Between, or if the error of the ratio is above a quarter of it: decided with the user.

**Predictions.** $q=8$ within the limits (70 %); $q=4$ too (55 %); $q=0$ fails (75 %).

**Paused (2026-12-24, 11:22), before any run:** the theory session proposes a round without directions (theory/22, X13). If it works, E60 and the moments are not needed; it goes first. The option (`reach=c0`, `c4`, `c8`) is built and passes its checks, on the local branch `e60-common-responses`; missing are the evaluation of its files, smoke runs and the campaign.

*Defect found in E59's script on the way, not corrected there:* its cut of small eigenvalues drops real directions, so its energies are up to 13 % too high (median $2\cdot10^{-4}$, 40 nodes). In a spot check (one state, 6 steps per size) $K_t$ changed only at 256 nodes with $q=8$, by about 1 % and downwards. The tables of E59 are not recomputed; nothing suggests that the verdict changes.

### Rounds with a Gaussian second step: settings and rule, stated before the data (E61, X13 of theory/NEXT_EXPERIMENTS.md, 2026-12-24, 11:22)
**What.** The auxiliary variable of each limit gets another law than Gamma (theory/22 §22.2). Given these variables all coordinates of the year are jointly Gaussian up to an accept test: one factorisation and one solve per round in place of all line draws. Exact at $b=0$. Shift and pairs stay, drawn from the density itself between the rounds. Both draws can be reflected with weight $\alpha$ (§22.3).

**A point the proposal does not treat: the kink.** The form without burning has a factor $e^{a|d|}$ per store and step (section 5), tested today a few steps at a time. A draw of the whole year would test all stores and steps at once. So, in this order:
1. *Form that can burn* (linear cost, no kink), real 40 nodes × 24 h, exact factor of the year: the clean test of the round, against H35's runs of the same system.
2. *Form without burning* with the kinks simply in the accept test: how often is a draw accepted? If below 20 %, the kink needs its own auxiliary variable; proposed remedy to be written down before it is built.
3. Only if 1 passes: 76 and 256 nodes, conjugate gradients with the cheap matrix, the systems of E58.

**Settings.** $k=20,24,30$; $\alpha=0,0.7,0.85$. Checks first: small systems with exact recursions already in `barrier/test` (the law), one pressed limit (mean 1, second moment 2).

**Rule and predictions:** those of X13, unchanged, with H35 in place of H36 in step 1. *Stop* if the slowest of the five needs more than 5 times the passes of the reference for every $k$ and $\alpha$, or fewer than 20 % are accepted at $k=30$. *Adopt* as the main line if at 256 nodes the seconds per independent sample are at most half of H36's. My own prediction for step 2: naive acceptance below 20 % at 40 nodes (65 %).

**Amendment (2026-12-24, 11:28), before any data of E61:** the theory session gives an exact remedy for the kink, so step 2 becomes: a short look at the plain test, then the form without burning with this remedy. $e^{a|d|}=1+\int_0^\infty a\,e^{as}\,1[|d|\ge s]\,ds$, so each round, for every store and step, either no extra limit is drawn (probability $e^{-a|d|}$) or one linear limit $\mathrm{sign}(d)\,d\ge s$ on the side where the state is. Given these limits the density is linear with walls, and the kink does not enter the accept test. Reference in one dimension: `theory/scripts/check_kink.py`. Rules unchanged.

**Second amendment (2026-12-24, 11:43), after the first screening data (11:31 to 11:41; none on τ yet).** The review of the theorem (theory/reviews/06) gives the number of violated limits per draw as $q\approx0.66\,m\sqrt k\,e^{-k/2}$, and acceptance about $e^{-q}$; the theory session asked, without having seen data, for $k_0$ with $q=0.3$ and $k_0+4$ instead of 20, 24, 30. The screening existed by then: real 40 nodes, $m=388\,360$, from arrived states of H35 and H36, 6 to 22 draws per setting.

| $k$ | violated limits per draw, burning form | formula | accepted, burning form | without burning, with the drawn limits |
|---|---|---|---|---|
| 20 | 19 to 25 (one run 43 ± 81) | 52 | 0 | 0 |
| 24 | 2.7 to 3.4 | 7.7 | 0.05 to 0.09 | 0.05 to 0.20 |
| 30 | 0.08 to 0.23 | 0.43 | 0.64 to 0.86 | 0.75 to 0.95 |

- The dependence on $k$ is that of the formula, the constant about 0.25 instead of 0.66. With it $k_0=30$: the runs take $k=30$ and 34, $\alpha=0,0.7,0.85$, and the stop rule stays literally as it was.
- The plain test of the kink accepts 0.47 at $k=30$, $\alpha=0.85$ (15 draws; the term has a spread of 2.2). My prediction (below 0.2) was wrong.
- A round takes 0.93 s on 4 threads, 0.89 of it the factorisation.
- **From the far start A no draw is accepted** (6 draws, $k=20$; some 70 000 limits violated per proposal). So far starts need line draws first; how the switch is made is stated with the campaign.

**Runs of E61 at 40 nodes (campaign H40), stated 11:44, before any run.**
- *Passes:* both forms, $k=30,34$, $\alpha=0,0.7,0.85$, starts A and B, one seed: 24 lines. If A is refused at these $k$ too, the first 150 rounds are those of today (line draws, $k=4$), then the switch at that fixed round. Such runs give τ and the means, not the arrival of the new rounds.
- *Arrival:* new starts A', B' (proposal of the theory session): the centre of the log barrier, minimum of $\tilde c\cdot x-\sum_a\log u_a(x)$, for costs tilted in opposite directions (level of all stores, half-year contrasts of hydro and pumped storage, gas price west against east), by Newton steps with the same matrix. Then the new rounds with the true cost from the first round. $k=30$, $\alpha=0.7,0.85$, both forms: 8 lines. **These starts are not A and B of H35 and H36**, so the rounds to arrive cannot be compared one to one.
- The means against H35 and H36 are the check of the law on the real system.

**Built and submitted (11:59).** `barrier/src/gauss.jl`; 994 of 994 tests, among them the exact means of the small systems with an exaggerated kink. On the real system 3 to 8 pivots per round are lost, so the factor is not exactly that of $M$; the accept test then uses the full Metropolis ratio (one more half solve), which keeps the round exact.
- Start A is refused at $k=30$ and 34 as well, so the 24 lines begin with 150 rounds of line draws. B was not tested.
- *Known before the runs:* the tilted starts are far away, but **not on opposite sides** in cost, gas and dump: all lie above the mean (burning form: 82 to 101 standard deviations in cost and gas; without burning about 500). In the storage contrasts A' and B' differ, both above the mean too. So their agreement shows arrival from two different places, not from both sides.
- From B' without burning all 62 draws of a trial were refused, and shift and pairs carried the state further off (violated limits per draw 1 → 15, nearly all the lower limit of hydro release). From the other three tilted starts 32 to 40 % of the first 25 draws were accepted, and cost and gas fell by a fifth to two thirds in 20 rounds. The two lines of that start run as stated.

**The stuck start: cause and next step (12:02, theory session; the runs of H40 are not changed).** A force $c$ that the state does not yet balance moves the Gaussian mean by $cu^2/k$ at a limit with distance $u$. Where $cu>k$ the mean lies beyond the limit and every draw is refused. The tilt of the levels adds up over all later steps of the year, so the tilted centre is far too wrong for a hydro reservoir once the tilt is gone.
- *Cure, to be built after the first evaluation of H40:* warm-up rounds with a shortened step of the mean (no distance may shrink by more than about half per round), without shift and pairs and without the test by $w$, until five rounds running need no shortening; from then on the exact round. The warm-up only makes the start, so it need not be exact; its rounds are counted as part of the arrival and left out of every mean.
- To be run then: from A and B directly, without line draws (4 lines); that would also give arrival times that can be compared with H35 and H36.

**Interim numbers of H40 (12:25, about 1 300 of 7 000 rounds, not the judgement; burn-in 50; errors 20 to 60 %).** τ in rounds; start A, B after the 150 rounds of line draws. In brackets the passes of line draws with $k=4$ (H35, H36).

| | $k$, $\alpha$ | accepted | cost | dump | slowest of the five |
|---|---|---|---|---|---|
| burning form | 30, 0 / 0.7 / 0.85 | 0.80 | 54 / 18 / 14 | 60 / 29 / 3 | 61 / 34 / 28 (27) |
| | 34, 0 / 0.7 / 0.85 | 0.95 | 50 / 13 / 8 | 69 / 7 / 7 | 69 / 29 / **21** (27) |
| without burning | 30, 0 / 0.7 / 0.85 | 0.85 | 12 / 18 / 9 | 89 / 29 / 46 | 89 / 38 / 46 (22) |
| | 34, 0 / 0.7 / 0.85 | 0.95 | 22 / 9 / 7 | 90 / 31 / 28 | 90 / 31 / **28** (22) |

- The reflection pays, as predicted: about threefold. The means agree with H36: gas 487.723 ± 0.002 against 487.7232 ± 0.0005 TWh, dump 35.404 ± 0.015 against 35.402 ± 0.003 ($k=34$, $\alpha=0.85$).
- Random directions take 70 to 110 rounds, no fewer than with line draws (61 to 71).
- *Tilted starts without a warm-up:* runs of up to 1 271 refusals. Of the four pairs only one has arrived so far (without burning, $\alpha=0.7$, after 114 rounds). So the plain centre is no start for the rounds; the damped warm-up is being built.

**Damped warm-up and the first coupled chains (E61, E62; 13:15; login01, $k=34$, $\alpha=0.85$).** `damped!` in `barrier/src/gauss.jl`, `barrier/scripts/coupled.jl`; 996 of 996 tests; outputs `results/barrier/e61/warm_summary.txt`, `results/barrier/e62/` (not versioned).
- *From the tilted centres the warm-up works:* 46 and 5 rounds (burning form), 39 and 5 (without, the second is the start that was stuck). After it 88 to 98 % are accepted. After 100 rounds in all the five observables are within 1.5 standard deviations in the three runs that went that far.
- *From the far starts A and B it fails:* after 300 rounds the cost is still 3 100 to 9 800 standard deviations off. One limit out of 390 000 sets the length of the step for the whole year.
- *E62, two pairs, 400 rounds: the chains approach but do not meet.* The root mean square difference falls from 2.6 to about 0.6 in a few tens of rounds; its smallest value is 0.30 (0.1 asked), the largest single difference stays above 3.6 (1 asked). Best median of the slowest kind 0.25. **"Shown" by X15 is not met.** Whether "not shown" applies is open: in 31 to 42 of the 400 rounds only one chain accepts, which drives them apart again (to 0.6 to 1.2), but in the quiet stretches the fall also slows down near 0.3.
- Last to meet: levels of hydrogen, pumped storage and batteries (medians 0.25, 0.21, 0.15). Large reservoirs are among the first (0.009). X15's prediction: right for pumped storage, wrong for reservoirs.
- *Next (campaign H41, submitted):* the four starts with warm-up over 7 000 rounds; two pairs at $k=40$, where refusals should be rare, over 1 200 rounds.

**H40 complete: judgement (E61 at 40 nodes, 14:10).** 32 runs of 7 000 rounds, one seed, burn-in 100. τ in rounds; in brackets passes of the line draws with $k=4$, two seeds (H35, H36).

| | $k$, $\alpha$ | accepted | cost | dump | hydro contrast | slowest of the five |
|---|---|---|---|---|---|---|
| burning form | 30, 0 / 0.7 / 0.85 | 0.82 / 0.80 / 0.78 | 56 / 15 / 7 | 43 / 20 / 15 | 85 / 31 / 25 | 85 / 31 / 25 (37, 18) |
| | 34, 0 / 0.7 / 0.85 | 0.97 / 0.95 / 0.94 | 66 / 10 / 9 | 48 / 16 / 10 | 38 / 26 / 13 | 66 / 26 / **13 ± 7** (37, 18) |
| without burning | 30, 0 / 0.7 / 0.85 | 0.87 / 0.85 / 0.84 | 30 / 13 / 9 | 147 / 26 / 57 | 58 / 28 / 25 | 147 / 28 / 57 |
| | 34, 0 / 0.7 / 0.85 | 0.98 / 0.96 / 0.95 | 28 / 12 / 9 | 119 / 36 / 28 | 35 / 22 / 22 | 119 / 36 / **28 ± 7** (25, 20) |

- **The stop rule is not met**, by a wide margin (at most 5 times the reference passes, at least 20 % accepted at $k=30$). At $k=34$, $\alpha=0.85$ the round needs about as many repetitions as a pass of line draws, in both forms. Whether it is *adopted* is decided at 256 nodes (E64).
- *Predictions of X13:* means as H36 (right); cost and gas at most the passes of H36 (9 and 8 against 9 and 8: equal within the errors); slowest of the five at most twice (right). The walls for the kink: acceptance no worse than in the burning form (right).
- *Means:* gas 487.722 ± 0.001 against 487.723 ± 0.0005 TWh; pumped storage contrast, all six arrived settings without burning together, −0.9500 ± 0.0004 against −0.9493 ± 0.0005 of H36: 1.2 errors, so the earlier 2.3 errors were chance.
- *Seconds:* 0.88 s on 4 threads, against 0.4 s on 8 threads for a pass of line draws: the same core-seconds at 40 nodes.
- *Scores* (E54's rule, states kept every 10 rounds, so τ near 10 is only a bound): shown for all eight settings with reflection from the ordinary starts, nothing beyond 3 errors except one of 197 in one setting; 90 % quantile of τ 13 to 18 rounds. Without reflection 24 to 29, shown in three of four settings.
- *Tilted starts without a warm-up:* one of four pairs arrives; in the other three one chain is stuck, up to all 7 000 rounds. Warmed-up starts: H41.
- One chain of an ordinary start had a run of 28 refusals ($k=30$, $\alpha=0.85$); at $k=34$ the longest is 4.

**E62 with $k=40$ (campaign H41, array 4154569, 14:10): "shown" by X15 is not met.** Two pairs, 1 200 rounds. The smallest root mean square difference is 0.27 and 0.28 (0.1 asked), the largest single difference never below 3.5 (1 asked).
- **Rarer limit violations did not make refusals rare enough.** 0.950 to 0.967 are accepted, although the formula gives 0.001 violated limits per draw at $k=40$. So nearly all refusals left are the correction for the inexact factor (lost pivots, round-off). In 76 of 1 200 rounds only one chain accepts (31 to 42 of 400 at $k=34$); each time the distance jumps back to 0.6 to 1.0.
- *In the longest quiet stretches* (rounds 337 to 433, 387 to 459) the distance falls to 0.3 in about 40 rounds and then hardly further (0.30 to 0.27 in 40 rounds). What remains are levels: hydrogen 0.41, pumped storage 0.42, batteries 0.36 (root mean square), medians 0.25, 0.18, 0.14; outputs have a median of 0.02 to 0.07, sheds and large reservoirs less still.
- So it stays open which clause of X15 applies: refusals are one cause, but not visibly the only one. The clean test needs an exact solve; that is step 1 of E64.

**Why the pairs stop approaching: the kink? (14:27, theory session, toy `theory/scripts/check_coupled_kink.py`).** In the form without burning each store and step gets its drawn wall on the side of the present sign (charging or releasing). If one chain charges and the other releases, equal numbers push the two apart. In the toy the chains meet to 1e-14 without the kink and stay 0.3 to 1.3 apart with it. The same then holds for any mixing chain of this form, so there X15 could not give "shown", and observables and scores decide.
- *Look at the last states of the four pairs* (`barrier/scripts/coupled_signs.jl`, `results/barrier/e62/signs.txt`): the signs are opposite in 12 % of the store steps at $k=40$, in 31 to 33 % among the 5 % largest differences, in 7 to 8 % of the smaller half. This fits, but it does not decide: a large difference gives opposite signs by itself, and the opposite steps hold only 0.23 of the squares.
- **Test, stated before its data:** the same pairs ($k=40$, 1 200 rounds, seeds 1, 2, tilted starts, 50 damped rounds) in the *form that can burn*, which has no kink; spreads from H35. Still with the inexact factor, so the pair with exact solves follows after E64, step 1.
- *Prediction of the theory session:* root mean square below 0.1 within 300 rounds if one-sided refusals are rarer than 1 in 150 rounds (70 %). They will not be that rare here. *Mine:* in a quiet stretch of at least 60 rounds the distance falls below 0.15 (65 %). *Reading:* below 0.15 there, the kink explains the plateau near 0.27; a plateau above 0.2 again in such a stretch speaks against it; X15's own rule stays as it is.

**H41, lines 1 to 4 (15:29): from the tilted centres with a damped warm-up all runs arrive.** Warm-up 46 and 5 rounds (burning form), 39 and 5 (without); then the pairs of starts agree in the five after 53 and 81 rounds. 7 000 rounds: slowest of the five 17 ± 3 and 33 ± 9, 94 % accepted, the means are those of H40 and H36 (gas 490.612 and 487.722 TWh). So the rounds need no line draws at the start; the start from A and B still does.

### Store walls that are implied: settings and rule, stated before the code and the data (E63, X16 of the theory session, theory/26, 2026-12-24, 13:17)
**Why.** What is left slow in H40 are single store levels (about 35 rounds) and random directions (90 to 120). Every step draws new variables for "level ≥ 0" and "level ≤ full" although neighbouring steps say nearly the same; together they hold the level in place, more so the longer the year.

**What.** The variables of the charge and release limits are drawn first. Then, over the steps of the year from coarse to fine, a level limit gets a variable only if no level limit drawn so far implies it by $z$ standard deviations. The decision looks at the variables only, never at the state, and all limits are checked in the accept test: exact (theory/26, Prop. 22). $z=5$, $k=50$ for the level limits, the two bias tables of theory/26 §26.2.

**System.** Real 40 nodes × 24 h, $k=34$, $\alpha=0.85$, otherwise as H40, starts A and B, both forms; reference: the same lines of H40 (all level limits).

**Predictions** (theory session, by message at 13:15, before data): single reservoir levels and the hydro contrast at least 1.5 times faster (65 %); the slowest random direction at least 1.3 times (45 %); accepted not lower by more than 0.03 (75 %). Nothing is expected for batteries and pumped storage of 6 h at daily steps.

**Rule.** *Kept* if the means agree with H40, H35 and H36 within three errors and the slowest single level is at least 1.5 times faster without a loss of acceptance above 0.03; *dropped at daily steps* if neither the levels nor the random directions gain 1.3 times. Between: the theory session decides. Beside it: which coordinates carry the slowest random directions.

**Built, submitted as campaign H42 (13:46).** `barrier/src/thin.jl`; 1 125 of 1 125 tests, the small stores with exact means among them, also with a loose rule ($z=2$). Four lines with the rule and the same four without it with a second seed. Known before the runs:
- *Acceptance falls* in trials from arrived states: 0.885 against 0.945 over 200 rounds each (difference 0.06 ± 0.03; the rule allows 0.03). Mostly not limits below 0 but the correction for the inexact factor: a whole level is soft without its variables, and round-off shows. The theory session's remedy is a few steps of conjugate gradients on the exact matrix; it comes with the solver.
- *Share of level limits with a variable:* hydro 0.005, hydrogen 0.05 to 0.09, pumped storage 0.46 to 0.65, batteries 0.66 to 0.71.
- **The random directions say almost nothing but voltage angles.** The angles carry a share of 1.00 of the slowest one, because all coordinates enter with their nominal scale and that of the angles is 1 against a spread of 10³ to 10⁴. This holds for the row "random" in *every* table of this file since stage C. So E63 cannot be judged by them; single levels and the storage contrasts decide. Flows over the DC links are slow themselves: median τ of single steps 38 to 72 rounds, up to 160; all but one run parallel to AC lines.

**H42 complete (15:55): neither kept nor dropped by the rule in the burning form, dropped without burning; no use at daily steps; the theory session agrees (dropped there, one try at 3 h: E65).** One seed with the rule, against the same setting without it (seed 1 from H40, seed 2 from H42); 7 000 rounds, τ in rounds.

| | accepted | slowest of the five | slowest single store value |
|---|---|---|---|
| burning form, all limits | 0.94, 0.94 | 13 ± 7, 22 ± 5 | 24 ± 8, 27 ± 5 |
| implied limits left out | 0.867 | 15 ± 2 | 16 ± 2 |
| without burning, all limits | 0.95, 0.945 | 28 ± 7, 36 ± 5 | 33 ± 9, 31 ± 5 |
| implied limits left out | 0.867 | 33 ± 9 | 28 ± 8 |

- *Means* agree with H40, H35 and H36 within three errors.
- *Single levels:* 1.5 times faster in the burning form (error about 0.3), 1.1 times without burning. The hydro contrast 15 against 13 and 22 (burning), 15 against 22 and 18 (without): no gain of 1.5 shown.
- *Random directions* do not gain (they are voltage angles, see above); the groups of level coordinates have the same τ with and without the rule (8 to 19 rounds).
- *Acceptance* falls by 0.07 to 0.08, above the allowed 0.03. That is the old exact factor: with conjugate gradients the rule costs nothing (H43).
- *Predictions:* 1.5 times faster single levels and contrast: not shown; random directions 1.3 times: wrong; acceptance: wrong with this factor.
- Where the rule could still pay is a longer year in steps, where more level limits are implied: 3 h or 1 h steps.

### Gaussian rounds without the factor of the year: settings and rule, stated before the code (E64, X13 step 2 and 3, 2026-12-24, 13:48)
**What.** At 40 nodes 0.86 of 0.9 s per round is the exact factor of the year, whose cost grows much faster than the grid. In its place: conjugate gradients on the exact matrix (applied as $A^\top WA$), preconditioned by exact factors of the single steps and yearly chains with joint blocks for the stores of a region (theory/22 §22.9). The accept test of theory/reviews/06 contains the residual, so the round is exact at any accuracy; the accuracy only decides the acceptance.

**Order.**
1. *40 nodes, exact factor as preconditioner* (one or two iterations): does the acceptance lost to round-off come back, with all level limits and with those of E63?
2. *40 nodes, cheap preconditioner:* iterations to the accuracy that keeps the acceptance, seconds per round, single chains against joint blocks of a region (4 to 16 store nodes).
3. *76 and 256 nodes × 365 steps* from arrived states of H36: the same, and the largest value and 99 % quantile of $K_t$. The full year from the start, since the iterations grow with $T$.
4. *Campaign:* 76 and 256 nodes, $k$ by the formula with the constant 0.25, $\alpha=0.85$, two starts, two seeds, form without burning.

**Rule** (X13): *adopt* as the main line if at 256 nodes the seconds per independent sample of the slowest of the five are at most half of H36's on the same 16 threads. H36 has 30 ± 8 passes at 6 s, 175 s; so 87 s, or about 3 s per round if the rounds stay near 28. Growth of the slowest of the five from 40 to 256 nodes: at most 1.7 compatible, 2.5 or more fails; the error below a quarter of the ratio.

**Predictions.** Theory session: 40 to 70 iterations at 256 nodes. Mine: joint blocks at 256 nodes at most 40 (55 %); at most 3 s per round on 16 threads (50 %); the rounds grow by at most 1.7 (70 %).

**Built, steps 1 and 2 in trials (14:45; `barrier/src/cg.jl`, `solver=cg` in `stage_c.jl`; 1 298 of 1 298 tests).** Real 40 nodes × 24 h, $\alpha=0.85$, $k=34$, 60 rounds per setting on 4 threads, from arrived states; the outputs are in `results/barrier/e64/` (not versioned).
- *Exactness:* the iteration reads the variables of the limits and the noise only, never the state, and starts at a fixed one; the residual enters the accept test in full. Moving back returns to the state within 3e-14 MW also at loose accuracy; the means of two small stores with known answers hold at loose accuracy (largest of 28 deviations 2.9 errors).
- *Refusals from round-off are gone as far as measured:* 62 of 62 and 61 of 62 accepted (without burning, burning; accuracy 0.1), the one refusal a limit truly below 0. With the exact factor 0.93 and 0.97. Cause of the old refusals: pivots lost in the factorisation. Steps with a lost pivot are now factored again with twice the digits (70 to 100 of 365 per round).
- *Rule of E63 with this solver:* 0.98 of 60 accepted in both forms, against 0.90 and 0.85 with the exact factor.
- *Speed:* 0.21 s per round against 0.95 s. Accuracy 0.1 with joint blocks for about 4 store nodes: 14 (without burning) and 16 (burning) iterations; single chains 17 and 23; blocks of 8 nodes 12, but dearer to set up.
- $K_t$ (without burning): median 1.04, 99 % quantile 5 to 10, largest 7.5 to 14.
- *Deviation from the settings:* as preconditioner of step 1 one joint block over all stores (the exact factor in another order) is used, since the old factor of the year with its lost pivots gave only 0.77 to 0.97.
- $k=40$ is only smoke-tested. Campaign H43 repeats all settings with 300 rounds at $k=34$ and 40.

**The coupled pairs with this solver, stated before their data (14:51; campaign H44).** $k=40$, 1 200 rounds, both forms, seeds 1, 2, tilted starts with 50 damped rounds, accuracy 0.1, blocks of 4 store nodes. Both chains solve from one common fixed state. This is the clean form of E62, without refusals from round-off.
- *Prediction of the theory session (14:20):* burning form, root mean square below 0.1 within 300 rounds if one-sided refusals are rarer than 1 in 150 rounds (70 %). Mine: X15's "shown" met in the burning form by both pairs (55 %); without burning a plateau of 0.2 to 0.4 (70 %).
- *Rule:* X15, unchanged, for the burning form. Without burning the test cannot show mixing if the kink keeps the chains apart; there the observables and the scores decide.

**What keeps the pairs of chains apart: the random pairs in time, not the kink (15:10).** H44 is running; so far one-sided refusals are rare (none in the longest stretches of 270 to 420 rounds), and the distance is constant there: 0.20 in the burning form, 0.245 without burning. H41's supplement with the old factor shows 0.20 in the burning form too. So by the reading stated above (a plateau of 0.2 or more in the form without a kink) *the kink does not explain the plateau.*
- What is left sits in store levels, charging and gas; nuclear, run of river and lines have met (medians 1e-4 and below, lines 0.015). These are the coordinates that the $T$ random pairs per store move between the rounds. A pair draws from an interval whose ends depend on the state, so equal numbers do not bring two states together.
- **Test on login01** (burning form, seed 2, $k=40$; `coupled.jl pairs=150`, `results/barrier/e62/pairs_off_burn.txt`): with the pairs left out after round 150 the distance falls from 0.203 to 0.039 by round 330, its median from 0.03 to 3.6e-4. Then one chain alone accepts, the distance jumps to 0.77 and falls again to 0.08 within 130 rounds. The largest single difference was still 1.4 to 2.

**Formal runs, stated before their data (campaign H46).** The rounds without pairs are an exact sampler of their own (Gaussian draw and shifts of whole levels). Two chains, $k=44$ (about one refusal in 2 500 rounds by the formula), pairs only in the first 150 rounds, 1 200 rounds, both forms, seeds 1, 2.
- *Rule:* X15 unchanged: both pairs below 0.1 in the median of every kind and the largest single difference below 1. Met in a form: mixing at a fixed weather year is shown at 40 nodes for the rounds without pairs in that form.
- *Predictions:* burning form met by both pairs (75 %); without burning not met, because the drawn walls of the kink remain (theory session's toy; 60 %).
- Whether pairs are of any use beside the Gaussian draw is then a question of its own: τ with and without them.

**H44 and H46 complete: the chains meet once the random pairs are left out (15:29).** 1 200 rounds, two pairs of chains per form; root mean square difference over all coordinates, in standard deviations.

| | with pairs, $k=40$ (H44) | pairs only in the first 150 rounds, $k=44$ (H46) |
|---|---|---|
| burning form | stands at 0.20, 0.20 | falls to **0.004, 0.012** |
| largest single difference (1 asked) | never below 3 | **0.16, 0.41** |
| without burning | stands at 0.25, 0.25 | 0.04, 0.05 at best |
| largest single difference | never below 2.7 | 1.6, 1.7 |

- **Burning form: X15's rule is met by both pairs.** In the best round the median of every kind of coordinate is below 0.007 (0.1 asked), and the largest of all differences below 1. By this rule *mixing at a fixed weather year is shown for the real 40 nodes × 24 h*, for the rounds without pairs in the form in which stores can burn energy. The distance falls by $e$ in about 60 rounds at first, later more slowly; what is last are hydrogen levels.
- *What this does not say:* it is one size, two pairs of chains, and starts that differ but do not lie on opposite sides in cost (see E61); the pairs were still used in the first 150 rounds. The main form is the one without burning.
- **Without burning the rule is not met**, though only by the largest difference: the medians are below 0.02 (seed 1, round 670; seed 2 below 0.08). In seed 1 the distance stands at 0.04 from round 500 to 1 200, with no refusal in that time. This small rest fits the theory session's argument on the drawn walls of the kink; the large part of the plateau (0.25) came from the pairs. For this form the scores and observables decide, as stated.
- Predictions: mine right in both forms. The theory session's (burning form below 0.1 within 300 rounds): wrong with pairs, right without them (round 210 and 230).
- *Refusals:* with $k=44$ a few draws per 1 200 are still refused although no limit is below 0 (up to 6 per chain). It is the residual of the solve at accuracy 0.1: its logarithm in the test is 0.003 to 0.006 in the median, 0.01 to 0.02 at 90 % (H43), which refuses about one draw in 200.
- **Consequence:** the campaign over the sizes (H45) runs without pairs, with a control at 40 nodes. The theory session agrees: its theorem needs the rounds only; the shift of whole levels stays.

**H43: accuracy and blocks at 40 nodes (15:30).** 300 rounds per setting; accepted (without burning, burning form):

| | $k=34$ | $k=40$ | iterations | ms per round, $k=40$, 4 threads |
|---|---|---|---|---|
| exact factor, all limits | 0.94, 0.94 | 0.95, 0.98 | – | 860 |
| exact factor, rule of E63 | 0.88, 0.88 | 0.89, 0.85 | – | 870 |
| **accuracy 0.1, blocks of 4** | 0.98, 0.98 | **0.993, 0.993** | 14, 16 | **270** |
| the same, rule of E63 | 0.98, 0.99 | 0.997, 0.997 | 14, 16 | 290 |
| accuracy 0.3 | 0.97, 0.98 | 0.99, 1.00 | 12, 14 | 260 |
| accuracy 1 | 0.95, 0.95 | 0.97, 0.95 | 11, 12 | 240 |
| single chains, 0.1 | 0.98, 0.99 | 1.00, 1.00 | 18, 25 | 290 to 340 |
| blocks of 8, 0.1 | 0.97, 0.99 | 0.99, 0.99 | 13, 15 | 390 |
| one block (exact factor, refined) | 0.99, 0.99 | 1.00, 1.00 | 2 | 1 820 |

- **The refusals were round-off of the old factor:** at $k=40$ the refined solve accepts 300 of 300 in both forms. With one iteration's error left (accuracy 0.1) 0.993; one refusal is 0.003, so the settings at 0.1 do not differ.
- The rule of E63 costs no acceptance with this solver. So the loss counted against it in H42 belongs to the old factor.
- *Setting for the campaign over the sizes:* accuracy 0.1, blocks for 4 store nodes.

**The round at 76 and 256 nodes, and the campaign over the sizes, stated before its data (E64 steps 3 and 4, campaign H45, 15:43).**
- *Trials (3 to 6 rounds, 4 threads, blocks of 4 store nodes, accuracy 0.1):* 12, 15, 18 iterations at 40, 76, 256 nodes, 11 at 40 nodes × 3 h; largest $K_t$ 13.5, 14.2, 11.3. Single chains need 38 iterations at 76 nodes ($K_t$ 34).
- The blocks of the preconditioner are now made from the forward half of the solves only, over the coordinates they reach (`blocks!` in `barrier/src/cg.jl`); same iterations. Seconds per round, 4 threads: 0.18, 0.41, **0.98**, and 1.45 at 3 h. This part still grows like $N^2T$, with a small coefficient (0.11 of 0.98 s at 256 nodes).
- *Runs:* form without burning, $\alpha=0.85$, $k$ from $0.25\,m\sqrt k\,e^{-k/2}\le0.1$ (32, 33, 35, and 36 at 3 h), starts A and B, seeds 1 and 2, 7 000 rounds, **without the random pairs**; control with them at 40 nodes. Start by line draws, 150 (300 at 256 nodes and at 3 h). So the runs give τ, means and scores, not the arrival. Beside them 200 rounds per size on 16 threads for acceptance and seconds.
- *Rule:* that of E64 above for 256 nodes (at most 87 s per independent sample on 16 threads, recording left out) and for the growth in $N$; for the growth in $T$ from 365 to 2 920 steps the thresholds of H35 (1.8, 2.8); errors below a quarter of the ratio. Scores by E54. *The pairs are dropped* if without them no contrast (hydro, hydrogen, pumped storage) is slower by more than 1.5 times and the means agree within three errors.
- New rows "scaled 1 to 20": random directions divided by the spread of each coordinate; the old random rows remain for comparison.
- *Predictions:* adopted at 256 nodes (85 %); growth in $N$ compatible or undecided by error (80 %), in $T$ the same (75 %); the pairs dropped (75 %).

### Gaussian rounds where gas is scarce, and implied store walls at 3 h: settings and rule, stated before the data (E65, campaign H47, 2026-12-24, 16:00)
**Why.** At the optimal capacities (E58, H39) the line draws keep their number for the capacity scores, but the pumped storage contrast is slow: 42, 36, 80 passes at 40, 76, 256 nodes and 121 at 40 nodes × 3 h, against 22, 17, 30, 23 with ample gas. The theory session's reading (not proved): with little gas left in the dear steps energy moves only against other stores, so the slow direction is a joint one of many stores and steps, and a line soon meets a limit. A Gaussian round draws all directions at once.

**Runs.** As H45 (form without burning, `solver=cg`, accuracy 0.1, blocks of 4 store nodes, $\alpha=0.85$, $k$ = 32, 33, 35, 36, starts A and B, seeds 1 and 2, 7 000 rounds, without random pairs), with the capacities of H39; start by 300 line draws, since H39 needed up to 255 to arrive.
- Lines 1 to 4: 40 nodes × 24 h; 5 to 8: 40 nodes × 3 h. Submitted now.
- Lines 13 to 16: 76 nodes, 17 to 20: 256 nodes. Submitted only if H45 passes its rule at 256 nodes.
- Lines 9 to 12, a separate question (E63 at 3 h): *ample* capacities, 40 nodes × 3 h, level limits implied by 5 standard deviations without a variable, against lines 17 to 20 of H45.

**Rule.**
- *Scarcity cured at a size:* τ of the pumped storage contrast at most 1.5 times that of H45 at the same size at daily steps, at most 2 times at 3 h; 3 times or more: not cured. The error of the ratio must be below a quarter of it, else undecided. The scores by E54.
- The means agree with H39 within three errors.
- *Implied walls at 3 h* by the rule of E63: kept if the slowest single store value is at least 1.5 times faster without a loss of acceptance above 0.03, dropped if neither single levels nor contrasts gain 1.3 times; dropped means they wait for hourly steps.

**Predictions.** Theory session: contrast at most 1.5 times the ample one at 40 nodes (70 %), at most 2 times at 3 h (60 %); implied walls at 3 h make the slowest single store value at least 1.3 times faster (55 %). Mine: at least 0.9 accepted at both sizes (80 %); the contrast at 3 h at most half of the 121 passes of the line draws (70 %); no gain of 1.3 from the implied walls (60 %).

**Check on the old runs (16:04, `barrier/scripts/phs_modes.jl`, `results/barrier/e65/phs_modes.txt`): the slow contrast is that of single large stores, not a joint movement of the pumped stores.** τ in passes of the half-year level contrast, line draws, means of the seeds:

| | sum of all pumped stores | random differences between them, median | single stores, median | the store with the largest spread |
|---|---|---|---|---|
| 40 nodes, ample / optimal | 13 / 42 | 4 / 10 | 4 / 8 | 16 / 46 |
| 40 nodes × 3 h | 20 / 121 | 5 / 11 | 5 / 9 | 21 / 120 |
| 76 nodes | 11 / 30 | 6 / 24 | 4 / 17 | 11 / 57 |
| 256 nodes | 34 / 80 | 9 / 17 | 4 / 9 | 45 / 108 |

The variance of the sum is 0.7 to 1.05 times the sum of the variances in both regimes, so the stores move nearly independently, and the sum is slow because its largest members are. This speaks against a direction shared by many pumped stores; a store moving jointly with something else (reservoirs, gas in other regions) is not excluded. The errors of single values are 30 to 50 %.

### The random pairs in time are needed after all; H45 at 40 nodes, and the main arm with pairs (E64, E65, E66; campaign H48, 2026-12-24, 16:35)
**H45 at 40 nodes (complete, 7 000 rounds, two seeds; $k=32$; 0.94 accepted): the pairs stay.** τ in rounds:

| | cost | dump | hydro contrast | pumped storage contrast | slowest single store value | mean over 20 scaled directions |
|---|---|---|---|---|---|---|
| with the pairs | 9.0, 9.2 | 29, 25 | 18, 25 | **25, 31** | 33, 33 | 14.3 ± 0.3 |
| without | 25, 28 | 36, 33 | 71, 99 | **92, 162** | 367, 340 | 33.2 ± 1.5 |

- By the stated rule (no contrast more than 1.5 times slower) the pairs cannot be dropped: the pumped storage contrast is 4.6 times slower without them, single pumped stores 10 times. The means agree. At 76 nodes the runs without pairs show the same so far (about 150 rounds).
- *My prediction (pairs dropped, 75 %) was wrong.* That the pairs keep two chains with the same random numbers apart (H46) says something about that test, not about the speed of the sampler. The theorem's rounds alone mix, but the single large pumped stores slowly.
- So the main arm of H45 (without pairs) answers the question of the scaling for a sampler that is not the best one. Its runs at 76, 256 nodes and at 3 h go on as the measurement of the rounds alone.

**Amendment, stated before the data of H48.** The campaign is repeated *with the pairs*, otherwise unchanged:
- *Ample capacities* 76, 256 nodes, 40 nodes × 3 h (12 runs), with the pairs-on lines of H45 as 40 nodes × 24 h. The rule of E64 (87 s per independent sample at 256 nodes; growth in $N$ and $T$) is judged on these runs.
- *Optimal capacities* at all four sizes (16 runs). The rule of E65 is judged on these, against the ample runs with pairs. Lines 5 to 8 of H47 (3 h, without pairs) were stopped after about 200 rounds; 1 to 4 finish; 9 to 12 (implied walls, without pairs, against H45 without pairs) go on as stated. Lines 13 to 20 of H47 are replaced and will not be submitted.
- The 256-node runs at optimal capacities are submitted together with the ample ones: they are cheap (about 2 h on 16 threads each).
- Predictions: at 256 nodes at most 40 s per independent sample (75 %); growth in $N$ compatible (60 %) or undecided by error (30 %); in $T$ the same; pumped storage contrast at optimal capacities at most 1.5 times the ample one at 40 nodes (65 %).

**E66: the correlation time of every kind of coordinate from pairs of chains (X20 of the theory session, theory/25 Prop. 25; `barrier/scripts/memory_pairs.jl`).** Four pairs of 300 rounds per size from arrived, independent states (H36 and H45), equal random numbers, *with* the random pairs in time; rule and the theory session's predictions as in X20 (allowed ratios 1.7 in $N$, 1.8 in $T$, by more than two errors, for every kind).
- *Trial at 40 nodes, without the pairs in time, two pairs of 100 rounds:* mean over all coordinates 28.5, and 0.036 of the correlation left at round 100, against 33.2 ± 1.5 of the long runs. Slowest kinds: levels of hydrogen 76, voltage angles 56, link flows 53, levels of pumped storage 42; reservoirs, gas, sheds 5 to 10.
- The mean over the scaled directions in the *long* runs has an error of 2 to 5 % as well, because it averages over many coordinates; it is the check of E66 at every size.

**Interim results (17:15).**
- **E66: the mean over all coordinates does not grow.** τ 15.9 ± 1.1 rounds at 40 nodes, 13.8 ± 0.7 at 256 nodes, 16.3 ± 0.2 at 40 nodes × 3 h. The long runs agree at 40 nodes: 14.3 ± 0.3 over the scaled directions (difference 11 %).

  | kind | 40 nodes × 24 h | 256 nodes × 24 h | 40 nodes × 3 h | ratio in $N$ | ratio in $T$ |
  |---|---|---|---|---|---|
  | levels of pumped storage | 14.5 ± 0.3 | 31.7 ± 1.3 | 13.3 ± 0.4 | **2.2 ± 0.1** | 0.9 |
  | levels of batteries, hydrogen, reservoirs | 6.9, 3.3, 4.5 | 6.4, 2.4, 6.2 | 8.0, 4.0, 1.2 | 0.9, 0.7, 1.4 ± 0.4 | 1.2, 1.2, 0.3 |
  | angles, link flows | 58, 55 | 42, 23 | 57, 60 | 0.7, 0.4 | 1.0, 1.1 |
  | gas, sheds | 9.5, 5.6 | 8.6, 7.9 | 11.4, 6.0 | 0.9, 1.4 ± 0.4 | 1.2, 1.1 |
  | nuclear, run of river | 6.4 ± 1.8, 9.6 ± 2.1 | 14.7 ± 1.2, 15.2 ± 1.1 | 7.5, 12.0 | 2.3 ± 0.7, 1.6 ± 0.4 | 1.2, 1.3 ± 0.3 |

  *76 nodes (17:17):* all coordinates 14.2 ± 0.6; levels of pumped storage 16.0 ± 1.3; batteries 7.2 ± 0.6, hydrogen 3.0 ± 0.2, reservoirs 4.1 ± 1.1; angles 49.8 ± 1.6, link flows 39.9 ± 1.6; gas 8.5 ± 1.1, sheds 5.7 ± 1.0, nuclear 7.0 ± 1.2, run of river 9.2 ± 1.4. So the pumped storage levels are as fast as at 40 nodes, and the slower ones appear at 256 nodes only.

  By the rule of X20 the growth in $T$ is compatible for every kind but run of river (too wide an error), and the growth in $N$ is *not* compatible for one kind: the levels of pumped storage (2.2 against 1.7 allowed). Every kind stays below 60 rounds. With 40, 76, 256 nodes at 14.5, 16.0, 31.7 a steady growth and a property of the stores at 256 nodes cannot be told apart; which stores carry it is to be looked at. The single stores' contrasts have too much noise with four pairs, as the theory session said.
- **Ample capacities with the pairs, 76 nodes (2 500 of 7 000 rounds):** slowest of the five 28 ± 7 against 30 ± 5 at 40 nodes, 0.93 accepted.
- **The capacity scores of H45 at 40 nodes (what has to mix, by E54's rule; ample capacities):** with the pairs shown for both seeds, 90 % quantile of τ over all scores 16 and 15 rounds; without the pairs 25 and 26 rounds, shown for one seed, for the other two of 22 price contrasts differ by more than 3 errors (largest 3.5). The single large pumped stores that are slow without the pairs do not slow the scores much.
- **Without the pairs, 76 nodes complete:** pumped storage contrast 140 ± 39 and 165 ± 55 rounds, single stores up to 490; cost 19, gas 20.
- **Optimal capacities, 40 nodes (about 4 000 of 7 000 rounds; H47 without the pairs complete): not cured.** Pumped storage contrast 135 ± 16 rounds with the pairs, 189 ± 33 without, against 28 ± 5 with ample capacities (4.8 times; 3 or more is "not cured") and against 42 passes of the line draws. Both predictions wrong. It is one store: the one with the largest spread takes 150 rounds, the median store 10, random differences 15. Everything else keeps its pace (cost 13, gas 12, hydro contrast 27).
- So where gas is scarce the Gaussian round is *slower* than the line draws for the single large store, while it is as fast elsewhere. A mixture of both is the obvious remedy to try; E67 may make it unnecessary.

**Complete at 40 and 76 nodes, daily (18:06); the other sizes are running.**
- *Ample capacities, 76 nodes with the pairs:* slowest of the five 21 ± 5 and 28 ± 5 rounds against 29 ± 7 and 31 ± 7 at 40 nodes, 0.93 accepted, 0.42 s per round on 8 threads. Scores shown for both seeds, 90 % quantile of τ 16.2 ± 0.5 and 15.5 ± 0.5 rounds (40 nodes: 15.9, 15.0).
- *Optimal capacities, 40 nodes:* pumped storage contrast 175 ± 39 and 92 ± 25 rounds, mean 133 against 28: 4.8 times, **not cured** by the rule of E65 (3 or more).
- **The capacity scores do not feel the slow store:** at the optimal capacities their 90 % quantile of τ is 14.9 ± 0.8 rounds in both seeds, the slowest of 197 needs 21. Shown for seed 2; in seed 1 two of 22 contrasts, gas and price of the same cut (12), differ by 3.1 errors between the starts (no single contrast may exceed 3), so by the rule not shown there. What has to mix by CLAUDE.md is fast also where gas is scarce; the seasonal level of the large pumped stores is a cost-flat direction, the second goal.

**Which limits hold the slow store (17:23; recipe of the theory session, `barrier/scripts/wall_shares.jl`, `results/barrier/e65/shares_*.txt`)?** 40 nodes, 4 last states, 2 draws each; share of every limit in what holds the half-year contrast of one store in a round.

| store with the largest spread | ample | optimal |
|---|---|---|
| dump not negative, at nodes with stores (a limit per sign pattern of the kinks) | 0.54 | 0.27 |
| its own level limits | 0.29 | 0.29 |
| its own charge and release limits | 0.05 | 0.18 |
| drawn walls of the kink | 0.09 | 0.18 |
| gas units, lines, links, all others | below 0.03 | below 0.1 |
| variance over the long run / variance of one draw | 123 | 162 |
| rounds needed (with the pairs) | 33 | 150 |

- **Not the scarce partners:** gas limits hold about 0.02 at the optimal capacities. The suspicion of both sessions is refuted; it is the store's own limits, the dump at the nodes and the kink. The largest single limit holds 0.02 (ample) and 0.05 (optimal); some 290 and 140 limits share the rest.
- **A round moves the store nearly as far in both regimes** (variance ratio 123 and 162), so the rounds alone do not explain 33 against 150. What differs is the random pairs in time: they take the large store from about 200 to 150 rounds with scarce gas, but from 350 to 33 with ample gas. A pair needs room for the store's own partners at both steps, and that is where gas is scarce.
- Consequence for a later remedy, if E67 fails: more or better pairs for the few large stores, not other rounds.

### The dispatch from one convex problem: settings and rule, stated before the data (E67, X21 of the theory session, theory/29, 2026-12-24, 17:12)
**Why.** On toys the "volumetric centre" (the minimum of cost minus the weighted sum of log distances, each limit weighted by its leverage) has the mean of every coordinate to 0.01 to 0.15 spreads, slow stores included. If this holds on the real system it checks every long run without mixing. If centres with *random* weights then turn out to be good independent draws (X22, stated on its own after this), the relaxation time of the stores no longer decides anything.

**Set-up.** Real 40 nodes × 24 h, ample capacities, **the form that can burn** (all limits linear). References: the four runs with $k=34$, $\alpha=0.85$ and pairs in time of H40 and H42, 7 000 rounds each. Recipe of X21: from the plain centre 8 passes of leverages from 8 random solves and primal–dual steps to the centre with these weights; exact factor of the year first, then conjugate gradients.
- *Deviation from X21:* it names the long runs of H48, which have the form without burning. There every store and step has a kink; X21's "two pieces of a kink as limits of an extra variable" is the burning form itself and has another law. A treatment that keeps the law is open.

**Rule** (X21): *works* if every tracked slow quantity (pumped storage and hydro contrast, the single stores with the largest spread) is off by at most 0.2 spreads or two errors of the long run, and the root mean square over all coordinates is at most 0.15 spreads. *Fails* if a slow contrast is off by more than 0.5 spreads. Then X22 follows, or the reason is looked for.

**Predictions.** Theory session: the slow quantities 65 %, all coordinates 70 %, total cost off by at most 1 spread 60 % and low rather than high 75 %, capacity scores within 10 % of the capital cost 60 %. Mine: the slow quantities within the rule (60 %); more than 50 iterations of conjugate gradients per solve with the present blocks (60 %).

**Added before any result was reported (17:49, theory/29 §29.8):** a second variant beside the stated one, leverages of the matrix with weights $w^e/u^2$, $e=0.35$ (0.5 if cheap). The rule above is judged on the stated recipe, $e=0$, with the average of the leverages repaired (the running average starts afresh after three passes; the weights must add up to the number of variables). Predictions of the theory session for $e=0.35$: total cost within 0.3 spreads (60 %), closer than with $e=0$ (85 %), coordinates not worse (80 %).

**Results (18:15): the stated recipe fails by its rule.** `barrier/src/volumetric.jl`, `barrier/scripts/volumetric.jl`; 1 874 of 1 874 tests; output `results/barrier/e67/` (not versioned). (Centre − mean of the four long runs) in spreads; the runs agree with each other, their error is 0.01 to 0.05:

| | $e=0$ (stated) | $e=0.35$ | $e=0.5$ | $e=0$, 30 passes × 32 solves | $e=0.35$, the same |
|---|---|---|---|---|---|
| pumped storage contrast | **0.78** | 0.45 | 0.33 | 0.49 | 0.16 |
| hydro contrast | 0.40 | 0.23 | 0.12 | 0.66 | 0.40 |
| hydrogen contrast | 1.44 | 0.82 | 0.37 | 1.57 | 1.01 |
| largest single pumped, reservoir store | 0.62, 0.59 | 0.41, 0.29 | 0.35, 0.17 | 0.30, 0.66 | 0.09, 0.24 |
| all coordinates, root mean square | 0.151 | 0.157 | 0.168 | 0.066 | 0.057 |
| total cost | −3.7 | +1.1 | +3.2 | −3.2 | +1.4 |

- *Rule:* a slow contrast off by more than 0.5 spreads while the runs agree: **fails**. Part of it is noise of the 8 random solves (another seed: 0.29 and 0.60 for the two contrasts), but the last two columns, a diagnosis and not part of the rule, show a real offset.
- *In absolute terms the offsets are small:* 0.02 of 0.96 for the pumped storage contrast, 0.06 of 10.0 for hydro, 0.6 % of the thermal part $n/\beta$ of the cost. Prices of gas, nuclear and lines are right to about 1 to 2 %; those of hydrogen and reservoir stores are off by up to a third.
- *Limits that others imply:* the release ceiling of 16 of 21 pumped stores and 4 of 158 line limits. Left out, the prices of pumped storage improve (release +70 % to +1 %), the means hardly change.
- *Predictions:* theory session: slow quantities, total cost within 1 spread (−3.7), cost within 0.3 for $e=0.35$ (1.1) wrong; low rather than high, $e=0.35$ closer in cost right. Mine: slow quantities wrong; **more than 50 iterations per solve wrong: 4 to 6, largest 13.** The whole centre takes 1 113 iterations and 23 s on 4 threads.
- *What it is good for as it stands:* a start within a spread of the mean in every slow quantity but hydrogen, where the plain centre is 10 to 17 spreads off, for the price of some 100 rounds. It is no check of a long run at the level of 0.1 spreads.
- X22 (draws from centres with random weights) is built and smoke-tested (three draws: 8 to 9 steps, 84 iterations, 1.5 s per draw). By X21's rule it does not follow; the theory session decided to run it once all the same (next section).

### Draws from centres with random weights: settings and rule, stated before the data (E67, X22 of the theory session, 2026-12-24, 18:21)
**Why.** X21 failed: the centre is no substitute for the mean. Draws followed by exact rounds are another question: the rounds remove the error of the start. A local error of 0.01 spreads per variable is coherent and adds up to $0.01\sqrt n$ spreads in a sum, 3.7 at $n=136\,510$, the size found (theory session).

**Set-up.** Real 40 nodes × 24 h, ample, the form that can burn. Centre with exponent $e=0.5$, 30 passes × 32 solves, implied limits left out; 32 draws, weights $g=\sigma/s\cdot\Gamma(s)$, $s=\min(1,2\sigma)$; 30 exact rounds with random pairs in time and level shifts, $k=34$, $\alpha=0.85$; recorded after 0, 1, 3, 10, 30 rounds. References: the four runs of X21. Exponent 0.5, not 0.35: on toys random weights pull the total cost below that of the centre. `volumetric.jl … draws=32`, `draws_compare.jl`. After it the cost: 8 draws each at 256 nodes daily and at 40 nodes × 3 h (steps, iterations, seconds).

**Rule** (X22's; the list and the errors made definite here). Deciding quantities: the contrasts of pumped, reservoir, hydrogen and battery storage and the total cost (`op_poly`, linear in the coordinates) within two errors; the four single pumped and the four single reservoir stores with the largest spread within three. One error: the spread over $\sqrt{32}$ and the error of the long mean, together.
- *Adopt* draws plus 10 rounds if after 10 rounds all of them agree and a draw at 256 nodes costs at most 40 rounds' time.
- *Use as starts only* if they agree but the cost does not hold. *Stop* if more than 100 iterations per solve are needed.
- If only hydrogen misses at 10 and holds at 30: reported as "draws plus 30 rounds", not adopted.
- Power: one error is 0.18 spreads, so agreement excludes offsets above about 0.4 spreads only; five quantities at two errors all agree by chance alone in about 4 of 5 cases.

**Predictions** (theory session). 0 rounds: total cost of the draws 1 to 2.5 spreads below the centre's (65 %); pumped and reservoir contrast off by at most 0.5 (65 %), hydrogen by more than 0.5 (60 %); spreads of the contrasts 0.75 to 1.3 of the long runs' (70 %). 10 rounds: total cost within two errors (60 %), hydrogen not yet (55 %). 30 rounds: all within two errors (60 %).

**Results at 40 nodes (18:41): not adopted, the total cost misses the rule at 10 rounds, and at 30.** (Mean of the 32 draws − mean of the long runs) in spreads; one error is 0.18:

| rounds | 0 | 1 | 3 | 10 | 30 | the centre itself |
|---|---|---|---|---|---|---|
| pumped storage contrast | −0.03 | 0.08 | 0.08 | 0.11 | 0.14 | 0.01 |
| reservoir contrast | 0.44 | 0.55 | 0.42 | 0.28 | 0.02 | 0.26 |
| hydrogen contrast | 1.47 | 0.83 | 0.10 | −0.17 | 0.27 | 0.57 |
| battery contrast | 0.09 | −0.09 | −0.02 | 0.10 | 0.21 | 0.17 |
| **total cost** | 1.02 | 1.10 | 1.52 | **1.63** (9 errors) | **0.49** (2.7 errors) | 3.25 |
| burnt energy (not deciding) | 1.50 | 1.71 | 1.93 | 1.40 | 0.27 | 19.8 |
| storage part of the cost (not deciding) | 3.26 | 3.33 | 3.66 | 2.94 | 0.85 | 5.97 |

- All eight single stores agree at 10 rounds; at 30 one of them (reservoir 34) lies at −0.54, 3.0 errors, just outside. It agreed at 3 and 10 rounds; among this many comparisons it may be chance, but by the rule it counts as off.
- Spreads of the four contrasts before any round are 0.87 to 1.23 of the long runs', at 10 rounds 1.00 to 1.11: no loss of spread seen (error 0.12).
- **The slow stores are not the obstacle here, the cost is:** its offset first *grows* over some 10 rounds and then decays, together with burnt energy and the storage cost (correlation times 27 and 28 rounds).
- Predictions of the theory session: right are the draws' cost below the centre's (by 2.2 spreads), pumped and reservoir contrast within 0.5, hydrogen beyond 0.5, the spreads. Wrong are total cost within two errors at 10, hydrogen not yet at 10, everything within two errors at 30.
- Cost of a draw: 11.3 steps (most 17), 100 iterations, 4 to 5 per solve, about 1.5 s on 4 threads, some 11 rounds of the solver with conjugate gradients (0.14 s). The centre with the fine weights: 73 s.

**Cost of a draw at larger sizes (19:01): within the rule.** 8 draws each, centre with the coarse recipe (8 passes × 8 solves), $e=0.5$, 4 threads; other work ran beside it, so seconds are rough:

| | variables | steps (most) | iterations per draw | per solve (largest) | seconds per draw | centre |
|---|---|---|---|---|---|---|
| 40 nodes × 24 h (32 draws, fine recipe) | 136 510 | 11.3 (17) | 100 | 4 to 5 (12) | 1.5 | 73 s |
| 40 nodes × 3 h | 1 092 080 | 13.6 (14) | 109 | 4.0 (4) | 13.8 | 124 s |
| 256 nodes × 24 h | 763 580 | 16.8 (21) | 172 | 5.1 (14) | 13.2 | 172 s |

- At 256 nodes a draw costs about 14 rounds (0.97 s on 4 threads); the rule allows 40. No solve gave up, no pivot was lost, although the weights $p/u$ reach $5\cdot10^7$.
- Steps: 2.3 more at 3 h, 5.5 more at 256 nodes. The theory session's "at most 2 more" is wrong at both, at 3 h only just. Whether the steps keep growing with $N$ is open.
- So the cost side of X22 holds and the accuracy side (total cost after 10 rounds) does not: **not adopted**. The theory session decides what follows.

### Near-optimal capacities from our own solver: settings and rule, stated before the data (E68, X19 of the theory session, theory/28, 2026-12-24, 19:05)
**Why.** HiGHS takes 1.1 to 1.9 hours for the optimal capacities of our program at 256 nodes daily (16 threads, 22 weather years, H2; 10 to 13 hours are for PyPSA's own program) and nothing generic solves the sizes beyond. If the solver of E64 keeps its few iterations with free capacities, near-optimal ones cost minutes. No sampling, no change of the ensemble; such capacities are ordinary input for other runs.

**Set-up.** One temperature: Newton (or primal–dual) steps to the minimum of $\beta\,\text{cost}-\sum\log u$ over dispatch and capacities together, cost = operation + capital cost, from an interior start; the form that can burn (all limits linear). Capacities, their potentials and costs as in the reference LP of 2013 (H39), so that its optimum is the reference. Solver of E64 with the capacities of a block's nodes as a border of the block; whole principal blocks only (28 §28.1); weights capped at $10^6$ relative inside the preconditioner only (28 §28.2).
1. 40 nodes × 24 h at the present $\beta$ and at $10\beta$: cost against the optimum; iterations to a relative error of $10^{-4}$ and to 0.1 in every step; the same with levels and capacities in separate blocks.
2. 76 and 256 nodes × 24 h at the present $\beta$.

**Rule** (X19). *Good* if 256 nodes take less than 30 minutes on 16 threads and the cost lies within 20 % of (number of variables)/$\beta$ above the optimum. *Not good* above 200 iterations in the median, or if they more than double from 40 to 256 nodes. In between: reported as it is.

**Predictions.** Theory session: cost as in the rule (75 %); median iterations to 0.1 at the centre 40 to 70 at 40 nodes (55 %), at most 1.6 times that at 256 (65 %); separate blocks at least 3 times as many at 256 (75 %); 40 to 90 steps (70 %); at $10\beta$ 2 to 4 times the iterations (70 %). Mine: fewer than 40 iterations to 0.1 at 40 nodes (55 %), since E67 needed 4 to 6 where more was expected; under 30 minutes at 256 nodes (75 %).

### H45 complete: the Gaussian rounds without random pairs in time, ample capacities (E64, 19:22)
Tables: `campaigns/H45/table_final.txt`, `scores_final.txt`. Rounds per independent state, seeds 1, 2:

| without the pairs | 40 × 24 h | 76 × 24 h | 256 × 24 h | 40 × 3 h |
|---|---|---|---|---|
| **capacity scores, 90 % quantile** | 25.4±0.9, 26.0±0.8 | 28.3±0.5, 28.9±0.7 | 31.6±0.1, 31.9±0.3 | 26.1±0.5, 26.8±0.4 |
| rule of the scores | seed 1 not shown (2 contrasts of 22), seed 2 shown | seed 1 shown, seed 2 not shown (3 of 26) | shown, shown | shown, shown |
| pumped storage contrast | 92±27, 162±43 | 140±39, 165±55 | 102±28, 144±99 | 324±104, 179±31 |
| slowest single store | 367, 340 | 404, 491 | 221, 240 | 334, 428 |
| seconds per round (threads) | 0.23 (4) | 0.36 (8) | 0.58 (16) | 0.78 (8) |

- **Corrected on the same evening: these correlation times are cut off at a lag of 50 rounds and too small; with a sufficient window the growth is 1.37 ± 0.13 in $N$ and 0.96 ± 0.07 in $T$ (section "The score times were cut off").**
- **Scores, the criterion of the project: growth 1.24 ± 0.03 in $N$ (40 → 256) and 1.03 ± 0.03 in $T$ (365 → 2 920),** compatible by the rule (≤ 1.7, ≤ 1.8; error far below R/4). Without the pairs a contrast between the two starts still misses three errors at one seed at 40 and at 76 nodes.
- Slowest dispatch contrast: R N 0.97 ± 0.48, R T 1.98 ± 0.79, both undecided (error).
- *Resolution:* states are kept every 10 rounds, so no correlation time below 10 can be seen. With the pairs the 90 % quantile (15 to 16 at 40 and 76 nodes) is near this floor, and a growth measured there comes out too small.

### Both sizes large: settings and rule, stated before the data (E69, X24 of the theory session, 2026-12-24, 19:32)
**Why.** Every growth number so far has one size small. The extrapolation to $N=T=10\,000$ assumes that the growths in $N$ (1.24) and in $T$ (1.03) multiply.

**Set-up** (campaign H49). 256 nodes × 3 h (2 920 steps), about 6 million variables, ample capacities, weather 2013; settings of H45 without the pairs in time, $k=39$ by the same formula ($0.25\,m\sqrt k\,e^{-k/2}\le0.1$); start by 300 line draws, starts A and B, one seed, 2 500 rounds, states every 5 rounds from round 300. First a trial of 60 rounds for memory and time. The scores with `scores_c.jl every=5 thin=2`, that is at a spacing of 10 rounds as in H45, so that the quantiles compare; at 5 rounds beside it. *Added before the data:* both readings are given, the old one (cut at 50 rounds) and `window=5`; by the theory session's note under X24 the second decides, against 46.4 rounds at 256 nodes × 24 h.

**Rule** (X24). *Compatible with growth by logarithms* if the 90 % quantile of the correlation times of the scores is at most 1.3 times that of 256 nodes × 24 h (31.7 rounds) with an error below a tenth. *Not compatible* above 1.7 times: then find the slow scores first.

**Predictions.** Theory session: 31 to 37 rounds (70 %; the product is 32.7); iterations per solve at most 1.3 times those at 256 nodes × 24 h (65 %).

**Trial** (20:59, 60 rounds at β after 20 line draws, 57 threads): accepted 0.933, no longer run of refusals than 1; **14.1 iterations per solve** (22 at 256 × 24 h, 10.0 at 40 × 3 h), so the solver gets no harder with both sizes large; 2.7 s per round and 4.1 s for recording it; 126 GB. One round of *line draws* takes 117 s: 300 of them would be 10 hours, and 20 are enough for the Gaussian rounds to be accepted. The two long runs are held until the theory session has decided whether to run them at β or at constant coldness (45β).

### Implied store walls at 3 h (H47, lines 9 to 12, 20:06): between "kept" and "dropped"
40 nodes × 3 h, ample, without the pairs; level limits implied by 5 standard deviations have no variable (31 % of those of batteries, 33 % of pumped stores, almost none of hydrogen and reservoirs keep one). Rounds, seeds 1, 2; tables `campaigns/H47/table_thin_3h.txt`, `scores_thin_3h.txt`:

| | all limits (H45) | implied ones left out |
|---|---|---|
| slowest single store | 334±126, 428±146 | 223±42, 182±61 |
| pumped storage contrast | 324±104, 179±31 | 118±29, 116±25 |
| capacity scores, 90 % quantile | 26.1, 26.8 | 29.9, 29.9 |
| accepted | 0.943, 0.942 | 0.912, 0.910 |
| seconds per round (8 threads) | 0.78 | 1.02 |

- *Rule:* the slowest store is 1.9 ± 0.6 times faster (1.5 asked), but 0.032 of the acceptance is lost (0.03 allowed): neither kept nor dropped. A round takes 1.3 times as long, so little of the gain is left in seconds, and the capacity scores get slightly slower.
- The pairs in time do far more for the same stores (contrast 30, 21 rounds, H48) at a tenth more time per round. **So the implied walls are not used for now;** the theory session may decide otherwise.
- Predictions: the theory session's 1.3 times for the slowest store holds as a point value; my "no gain of 1.3" was wrong.

### H48, ample capacities complete: the Gaussian rounds with random pairs in time (20:16)
Tables `campaigns/H48/table_ample.txt`, `scores_ample.txt`, `phs_modes_ample.txt`. Rounds per independent state, seeds 1, 2; "without" is H45:

| | 40 × 24 h | 76 × 24 h | 256 × 24 h | 40 × 3 h |
|---|---|---|---|---|
| **capacity scores, 90 % quantile, with pairs** | 15.9, 15.0 | 16.2, 15.5 | **24.5±0.6, 25.3±0.4** | 14.6, 14.4 |
| the same, without | 25.4, 26.0 | 28.3, 28.9 | 31.6, 31.9 | 26.1, 26.8 |
| node prices alone, with | 20.1, 18.0 | 20.2, 19.6 | 31.5, 32.9 | 17.2, 18.1 |
| node prices alone, without | 28.4, 30.7 | 31.7, 32.3 | 38.4, 38.0 | 28.8, 29.2 |
| rule of the scores | shown, shown | shown, shown | shown; seed 2 not (1 contrast of 26 at 3.3 errors) | shown, shown |
| pumped storage contrast | 25, 31 | 17, 16 | 59±14, 41±16 | 28, 27 |
| slowest single store | 33, 33 | 34, 52 | 108±37, 123±37 | 34, 39 |
| seconds per round (threads) | 0.23 (4) | 0.42 (8) | 0.58 (16) | 0.87 (8) |

- **Time at 256 nodes:** the slowest of the five deciding quantities takes 58.5 rounds, 34 s per independent state on 16 threads; 87 s were allowed. The capacity scores take 14 s.
- **Corrected on the same evening (cut-off at 50 rounds, section "The score times were cut off"): 1.92 ± 0.13 in $N$, beyond the limit of 1.7, and 0.94 ± 0.06 in $T$.**
- **Growth of the scores with the pairs: 1.61 ± 0.05 in $N$ (40 → 256), 0.94 ± 0.03 in $T$.** By the rule (≤ 1.7) compatible in $N$, but only just, and it is more than the 1.24 without the pairs. Since the value at 40 nodes lies near the floor of 10 rounds, the true ratio is rather larger.
- *Where it comes from:* the node prices. All store scores sit at 11 to 13 rounds at every size, prices go 19, 20, 32. The pairs speed up the prices 1.55 times at 40 nodes but only 1.19 times at 256. **So the pairs help less the larger the grid, and the numbers without them are the safer basis for an extrapolation.** Why is open: the jump comes between 76 and 256 nodes, and 256 is another cut of the grid with as many pumped stores (44) as 76 (43).
- Slowest dispatch quantity: R N 1.96 ± 0.57, undecided (error); R T 0.92 ± 0.22, compatible.
- Means agree with H45 at every size. The note "NOT ARRIVED: gas" at 256 nodes, seed 2, concerns the test window only: the four chains give 212.051 to 212.060 TWh with errors of 0.004 to 0.005.

**E68, step 1: 40 nodes × 24 h (20:30). Fast, but the cost part of the rule is missed.** `barrier/src/capacity.jl`, `barrier/scripts/{extract_capacity,near_optimal}.jl`; 1 899 of 1 899 tests; output `results/barrier/e68/` (not versioned). 136 729 variables, 219 of them capacities (wind, solar, gas, batteries, hydrogen; lines fixed as in the reference), 4 threads:

| | β together | β separate blocks | 10β together | 10β separate |
|---|---|---|---|---|
| steps | 57 | 54 | 110 | 130 |
| iterations in all | 1 253 | 1 608 | 5 074 | 16 664 |
| iterations to 0.1: median of the steps / near the centre | 2 / 60 to 65 | 6 / 110 to 115 | 3 / 335 to 548 | – / 1 040 to 1 260 |
| seconds (without set-up, 16 s) | 32 to 37 | 32 | 96 | 214 |
| cost above the optimum of the same polytope | **5.2 %, 1.50 n/β** | 1.50 n/β | 0.58 %, 1.65 n/(10β) | 1.66 n/(10β) |

- *Rule:* the cost should be within 20 % of n/β above the optimum; it is 50 % beyond it. So "good" is out of reach at this size, whatever the time at 256 nodes. The general bound is m/β = 2.84 n/β, so this belongs to the log barrier, not to the solver: colder is closer (0.58 % at 10β, for 3 times the time).
- *Predictions:* theory session: cost wrong; 60 to 65 iterations at the centre and 57 steps right; 2 to 4 times the iterations at 10β wrong (5 to 9 times near the centre, 4 times in all). Mine: under 40 iterations wrong at the centre.
- **The reference LP is not at identical terms, and its optimum is a lower bound only.** `src/lp.jl` lets stores that cannot charge (reservoirs, eta_in = 0) take in power up to their rating and lose it, at 0.01 EUR/MWh instead of 5 for the dump. HiGHS on our own polytope gives 9.7777e10 EUR a year against 9.7555e10 of the reference, 0.23 % more. This holds for every reference LP with reservoirs and dump, so also for the "optimal" capacities of H39, H47, H48: they are optimal for a slightly softer system. The size of the effect elsewhere and on the capacities is not known.

**Step 2** (campaign H50): 76 and 256 nodes × 24 h, together and separate, 16 threads; beside the set-up also 10β without counting.

### The score times were cut off: correction of the growth in N (20:36)
**The error,** found by the theory session: `scores_c.jl` summed the correlations up to a lag of 50 rounds only. Where they still are 0.12 at 50 rounds (node prices at 256 nodes), a good part of the sum is missing, and more of it the slower the score. So every 90 % quantile from E54 on is too small, and growth above all. New option `window=5`: every score is summed up to the first lag of at least 5 times its own correlation time. Checked with the states of H45 and H48 (`scores_final_window5.txt`, `scores_ample_window5.txt`):

| 90 % quantile, rounds, seeds 1, 2 | 40 × 24 h | 76 × 24 h | 256 × 24 h | 40 × 3 h | growth in $N$ | in $T$ |
|---|---|---|---|---|---|---|
| without the pairs | 32.2±3.5, 35.5±2.8 | 35.5±3.2, 37.0±1.5 | 47.2±4.8, 45.6±4.3 | 32.6±1.9, 32.4±1.6 | **1.37 ± 0.13** (was 1.24) | 0.96 ± 0.07 (1.03) |
| with the pairs | 16.5±1.3, 15.4±1.1 | 17.1±0.8, 15.5±0.8 | 31.3±2.2, 29.9±1.2 | 14.9±0.7, 15.0±0.4 | **1.92 ± 0.13** (was 1.61) | 0.94 ± 0.06 (0.94) |
| node prices alone, without | 44, 48 | 49, 52 | 70, 67 | 40, 44 | 1.47 | 0.90 |
| node prices alone, with | 22, 19 | 22, 22 | 44, 42 | 20, 18 | 2.13 | 0.94 |

- **By the rule (≤ 1.7 compatible, ≥ 2.5 fails): without the pairs still compatible in $N$; with the pairs no longer, but undecided.** In $T$ there is no growth in either.
- The theory session's own script gives 1.41 and 1.96 in $N$, 0.84 and 0.91 in $T$: the same picture.
- *Why the pairs help less at 256 nodes* (theory session, from the cached scores, not checked here): a pair moves a store at its own node and so helps that node's price; 13 of 40, 16 of 76, but 162 of 256 nodes have neither pumped storage nor a reservoir. For an extrapolation use the numbers without the pairs.
- With the longer window all runs of H45 and H48 (ample) pass the rule of the scores at both seeds: the single misses noted before came from errors that were too small.
- *Limit of the new measure:* a few scores (such as the gas score of one node) come out at 400 to 1 400 rounds. They are candidates for rare large values, which mislead a sum of lag differences; not looked into. The quantile does not depend on them.
- **A second reservation** (theory session): all sizes shared one $\beta$ per euro, so the larger system was the warmer one relative to its cost ($n/\beta$ = 2.5, 5.1, 14 billion EUR at 40, 76, 256 nodes). Growth at a fixed relative gap to the optimum has not been measured.

### E68, step 2: 76 and 256 nodes (H50, 20:37). Very fast, far too warm
16 threads, 24 h; the reference is the LP's lower bound (loophole for reservoirs), so the excess is an upper limit:

| | 76, β | 76, β separate | 76, 10β | 256, β | 256, β separate | 256, 10β |
|---|---|---|---|---|---|---|
| steps | 54 | 53 | 125 | 65 | 64 | 124 |
| iterations in all | 938 | 1 152 | 6 889 | 1 170 | 1 251 | 3 612 |
| iterations to 0.1: median / largest | 2 / 34 | 4 / 39 | | 3 / 39 | 4 / 36 | |
| seconds (+ set-up 22, 75) | 30 | 29 | 129 | **62** | 56 | 314 |
| cost above the reference | 8.3 % | 8.3 % | 1.16 % | **54.6 %** | 54.6 % | 5.8 % |
| the same in n/β of the run | 1.63 | 1.63 | 2.28 | 1.79 | 1.79 | 1.91 |

- *Rule:* time (30 minutes allowed, 2.3 used with the set-up) and iterations (below 200 and no growth: 60 to 65 near the centre at 40 nodes, 23 at 256) are good; the cost is not (1.2 n/β allowed). **Not "good" by the rule, for the temperature, not for the solver.**
- **At the present β the ensemble is far from near-optimal at 256 nodes:** n/β is 19 billion EUR a year where the whole system costs 63. The centre builds 212 GW of batteries that the optimum does not have. This bears on every plan with moving capacities: β has to grow with the size (theory session's point 3 on the growth numbers). At 10β the capacities are near the reference (wind 177 against 174 GW, solar 474 against 475, gas 58 against 63, batteries 29 against 0).
- *Predictions:* theory session: at most 1.6 times the iterations at 256 right (0.4 times); separate blocks 3 times as many wrong: no difference at 256 nodes; steps 40 to 90 right at β. Mine: under 30 minutes right.
- Added, outside the rule: 100β at 40, 76 and 256 nodes (H50). *Prediction of the theory session, written before it saw any number of 100β (received 20:38, no run had arrived):* iterations depend on the money per variable in units of the temperature, $C^*\beta/n$ (28.6 at 40 and 3.3 at 256 nodes at β), not on the size. Iterations to 0.1 near the centre: 350 to 700 at 256 nodes (60 %), 1 000 to 2 500 at 40 (55 %), 60 to 120 at 256 nodes and 10β (65 %); steps 160 to 200 (60 %); cost 1.6 to 2.4 n/β above the optimum (75 %).
- 256 nodes at 10β: the solves of the last steps (to a relative accuracy of 0.1) take 47 to 75 iterations: at the lower edge of that prediction.

**100β** (H50, 21:18; 16 threads; solves to a relative 0.1):

| | 40 nodes | 76 nodes | 256 nodes | 40 nodes, solves to 1e-3 (theory session, 4 threads) |
|---|---|---|---|---|
| steps | not arrived in 500 | 386 | 299 | 146 |
| iterations in all | 132 404 | 103 379 | 28 153 | 45 007 |
| iterations per solve near the centre, as taken | 440 to 560 | 540 to 680 | about 80 to 260 | 1 000 to 2 000 |
| seconds | 636 | 1 561 | 1 704 | 486 |
| cost above the reference | 0.288 % | 0.385 % | 0.676 % | 0.288 % |

- The reference is the LP's lower bound. Above the optimum of their own polytope the 40 nodes are 0.06 % (1.7 n/β).
- *Steps:* the cost stood still from about step 200 on at 40 nodes while single limits kept leaving the tolerance. **Cause (theory session, confirmed by its run in the last column): the solves stop too early.** An error of 0.1 of the whole step can be many times the distance of one limit, which then cuts the step to nothing; and the stopping rule also fires on plateaus. From now on `tol=1e-3` for X28.
- *Predictions:* the iterations needed for a true 0.1 were not counted (`count=off`), so that prediction stays open; the ones taken are fewer because the solves stopped early. Steps 160 to 200: wrong with the inexact solves (299 and more), 146 with exact ones. Cost 1.6 to 2.4 n/β above the optimum: right at 40 nodes (1.7), 2.2 above the *reference* at 256.
- At 256 nodes 1 031 of the 1 704 s went into the borders of the capacities, not into the solves.
- **Capacities at 256 nodes and 100β** are those of the reference to a few per cent: wind 176 against 174 GW, solar 468 against 475, gas 62.6 against 62.9, batteries 3 against 0.

### Growth at constant coldness: settings and rule, stated before the data (E70, X25 of the theory session, 20:49)
**Why.** All sizes so far shared one β per euro, so the larger system was the warmer one relative to its cost. A run on the full grid has to be as near to its optimum as the small one, that is β in proportion to the number of coordinates.

**Set-up** (campaign H51). H45 without the pairs in time, ample capacities, starts A and B, one seed, 2 500 rounds, states every 5 rounds from round 300, scores with `window=5`. 256 × 24 h at 5.6β, 40 × 3 h at 8β, 76 × 24 h at 2β; as a margin 40 × 24 h at 4β. Reference: 40 × 24 h at β (H45): 90 % quantile 33.9 rounds, 13.2 iterations per solve; at β the other sizes took 46.4 rounds and 22 iterations (256), 32.5 and 10 (3 h).

**Rule** (theory/NEXT_EXPERIMENTS.md, X25). *Go on* if the quantile at 256 nodes is at most 1.7 times that of 40 nodes at β and the iterations stay below 40 per solve. *Preconditioner first* (X26) above 60 iterations. *Stop and look* if the quantile more than doubles.

**Predictions** (theory session). Quantile: 256 nodes 40 to 60 (65 %), 40 × 3 h 28 to 42 (70 %), 40 nodes at 4β within 1.3 times (70 %). Iterations: 256 nodes 24 to 40 (65 %), 40 × 3 h 14 to 25 (60 %), 40 nodes at 4β 18 to 32 (60 %). Accepted above 0.88 everywhere (70 %).

### X25 complete: coldness costs no rounds, but iterations, and these grow with the grid (E70, H51, 22:50)
Tables `campaigns/H51/scores.txt`, `table.txt`. One seed, two starts, 2 500 rounds, `every=5 window=5`:

| | 40 × 24 h, β (H45) | 40 × 24 h, 4β | 76 × 24 h, 2β | **256 × 24 h, 5.6β** | **40 × 3 h, 8β** |
|---|---|---|---|---|---|
| capacity scores, 90 % quantile of τ | 33.9 | 25.0 ± 7.3 | 32.8 ± 4.0 | **46.3 ± 6.8** | **28.5 ± 3.7** |
| the same size at β | | 33.9 | 36.3 | 46.4 | 32.5 |
| iterations per solve, starts A, B | 13.2 | 27.8, 28.5 | 25.7, 26.3 | **65.7, 65.1** | 22.4, 22.4 |
| the same size at β | | 13.2 | | 22 | 10.0 |
| accepted | 0.94 | 0.939, 0.930 | 0.936, 0.916 | 0.901, 0.883 | 0.931, 0.928 |
| rule of the scores | shown | shown | shown | shown | shown |
| pumped storage contrast | 92, 162 | 203 ± 35 | 151 ± 22 | 162 ± 75 | 223 ± 50 |
| seconds per round (threads) | 0.22 (4) | 0.40 (4) | 0.55 (8) | 1.23 (16) | 1.36 (8) |

- **Rounds:** 46.3 against 33.9 is a factor 1.37 ± 0.2 (1.7 allowed), the same as at one common β. At 3 h 0.84. Coldness costs no rounds.
- **Iterations: 65 at 256 nodes, above the limit of 60. By the rule the preconditioner (X26) comes first.**
- At constant coldness the iterations go 13, 26, 65 from 40 to 76 to 256 nodes, nearly in proportion to $N$; in $T$ they grow little (13 to 22 over a factor 8). At 40 nodes 4β gives 28, at 256 nodes 5.6β gives 65, although both are at or beyond the coldness of the ladder: size matters besides coldness. One round with a fixed preconditioner would so cost up to $O(N^2T)$ (a reading of three points).
- *Predictions* (theory session): quantiles right at all sizes (256: 40 to 60; 3 h: 28 to 42; 4β within 1.3 times). Iterations: 256 nodes wrong (24 to 40), 3 h right (14 to 25), 4β right (18 to 32). Accepted above 0.88: right, at 256 nodes just so.
- Contrasts of the node prices alone at 256 nodes: 90 % quantile 96 ± 39 rounds (51, 57 at β), at 76 nodes 98 ± 32 (52, 77 at β). The slowest at 256 are cuts 4 (103) and 14 (67), the same two as at β. The errors do not allow a verdict on a growth with coldness; the rule counts the scores, not these.

### H48, optimal capacities complete: the slow pumped store is not cured, the capacity scores do not feel it (E65, 22:50)
Tables `campaigns/H48/*_optimal*.txt`. Gaussian rounds with the random pairs in time, 7 000 rounds, seeds 1 and 2:

| | 40 × 24 h | 76 × 24 h | 256 × 24 h | 40 × 3 h |
|---|---|---|---|---|
| pumped storage contrast | 175 ± 39, 92 ± 25 | 81 ± 23, 50 ± 39 | 107 ± 39, 135 ± 51 | 151 ± 21, 177 ± 51 |
| times the ample one | 4.8 | 4.0 ± 1.5 | 2.4 ± 0.9 | 6.0 |
| capacity scores, 90 % quantile (`window=5`) | 15.5, 15.5 | 16.8, 16.3 | 33.2, 30.8 | 18.4, 20.2 |
| rule of the scores (`window=5`) | shown, shown | shown, shown | seed 1 not (2 of 26 contrasts), seed 2 shown | shown, shown |
| seconds per round (threads) | 0.29 (4) | 1.13 (8) | 0.95 (16) | 1.8 (8) |

- *Rule of E65* (3 times or more: not cured): **not cured at 40 nodes and at 3 h**; 76 and 256 nodes undecided by the error of the ratio. The means agree with H39 within three errors for all five deciding quantities at all sizes (largest difference 2.8, reservoirs at 76 nodes). Theory session's predictions (1.5 times at 40 nodes, 2 at 3 h) wrong.
- Growth of the capacity scores: 2.06 ± 0.1 in $N$ (undecided, beyond 1.7; ample 1.92), 1.25 in $T$ (compatible).
- Time at 256 nodes: the slowest quantity takes 121 rounds, 115 s per independent state on 16 threads (87 allowed, missed); the capacity scores 30 s.

### Starts from the centre instead of line draws: 40 nodes, and settings and rule for 256 (E72, X27 of the theory session, 23:09)
**Why.** Every run so far begins with 20 to 300 rounds of line draws (117 s each at 256 nodes × 3 h); they will not reach the full grid. `stage_c.jl init=centre` starts from the centre at the given capacities (all weights 1), `init=lewis` with weights of exponent 0.35 (theory/29 §29.8). The centre is that of the form that can burn; charge and release at once is dropped and the energy goes to the dump, which stays strictly inside. `own=on`: the centre in the polytope without burning itself, its kinks left out.

**40 × 24 h** (150 rounds, one seed per start; spreads are standard deviations of the total cost in the long runs):

| | steps, iterations, seconds (4 threads) | accepted, first 20 rounds | cost at the start, spreads | mean of 10 rounds within 2 spreads from round (A, B) |
|---|---|---|---|---|
| 4β, weights 1 | 83, 2 086, 28 | 0.90 | 143 | 80, 74 |
| 4β, exponent 0.35 | 110, 5 788, 66 | 0.90 | 138 | 78, 74 |
| 4β, exponent 0.35, own | 89, 6 793, 62 | 0.90 to 1.00 | −1.0, then 15 to 18 | 73, 57 |
| β, weights 1 | 61, 1 091, 24 | 0.90 to 0.95 | 90 | 110, 126 |
| β, exponent 0.35 | 89, 2 673, 33 | 0.90 to 0.95 | 87 | 110, 125 |
| β, exponent 0.35, own | 73, 2 671, 29 | 0.90 to 1.00 | −2.9 | 107, 74 |

- Accepted from round 1 without any line draw. The cost needs 57 to 126 rounds, whatever the weights; the weights help the slow sums (seasonal contrast of the reservoirs at the start: 18 to 19 spreads off with weights 1, 0.5 to 0.8 with exponent 0.35). One run each: arrival good to perhaps ±25 rounds.
- *Predictions* (theory session): accepted above 0.8 right; within 2 spreads after 80 rounds with weights 1: right at 4β, not at β (110 to 126); after 40 with exponent 0.35: wrong.

**256 × 24 h at 5.6β** (campaign H52): the three variants, two chains each (same centre, other random numbers), 300 rounds, against the long runs of H51. **Rule** (X27): *good* if one variant arrives within 150 rounds: the mean of 10 rounds of the total cost within 2 spreads of the long runs, and staying there. *Predictions* (theory session): accepted above 0.8 in the first 20 rounds; 1.3 times the rounds of the 40 nodes.

*Result* (23:29, `campaigns/H52/arrival.txt`; 16 threads; one round 1.2 s):

| 256 × 24 h, 5.6β | start, s | accepted, first 20 (A, B) | cost at round 0, 20, 60, 100 (A), spreads | mean of 10 rounds within 2 spreads from round (A, B) |
|---|---|---|---|---|
| weights 1 | 161, 124 | 0.70, 0.85 | 111, 127, 28, 6 | 167, 180 |
| exponent 0.35 | 213, 209 | 0.90, 0.95 | 111, 68, 25, 6 | 134, 177 |
| exponent 0.35, own | 171, 242 | 0.85, 0.95 | −8, 38, 17, 3 | **125, 154** |

- **Rule not met, narrowly:** the best variant (`own=on`) has one chain within 150 rounds, the other 4 rounds late. The other two miss it. All six are inside before round 200, so **a burn-in of 300 rounds covers it, and line draws are no longer needed**: about 3 minutes of start against 30 minutes for 300 line draws, and no step that goes through the nodes one by one. From now on: `init=lewis own=on`.
- 256 nodes take about 2 times the rounds of the 40 nodes (theory session: 1.3): the start is further off in spreads (their number grows like $\sqrt n$) and has to decay further.
- With exponent 0.35 the seasonal contrasts of all stores are within 1.5 spreads from the first round; gas and dump are the last to settle.

**LOSS.** In `barrier/src/cg.jl` a block of the preconditioner is recomputed from full answers if a pivot falls below LOSS of its diagonal; now 1e-9 instead of 1e-6 (found by the theory session). 256 nodes with free capacities at the end state of 100β: borders 7.6 instead of 21.7 s per matrix, 3 419 instead of 20 563 of 23 360 blocks, no lost pivot; at 40 nodes the same iterations in a single solve. A whole run at 40 nodes and 100β gained nothing (534 against 473 s, its last solves end at the limit of 2 000 iterations). Draws of the sampler change by round-off only.

### A preconditioner for the cold: larger blocks (E71, X26, 23:09)
Arrived states of H51, 8 rounds from each of 2 starts, same random numbers, 4 threads (`barrier/scripts/regions_test.jl`). 76 nodes at 2β:

| store nodes per block | 1 | 4 (now) | 8 | 16 | 32 | 64 (all in one) |
|---|---|---|---|---|---|---|
| iterations per solve | 77.5 | 21.8 | 21.4 | 19.8 | 16.6 | 5.1 |
| set-up, s per round | 0.11 | 0.18 | 0.28 | 0.93 | 8.4 | 17.1 |

256 nodes at 5.6β (`results/barrier/e71/regions_hops.txt`):

| store nodes per block | 4 (now) | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| iterations per solve | 58.4 | 55.8 | 46.1 | 43.0 | 41.1 |
| seconds per round | 3.0 | 3.1 | 4.7 | 6.3 | 12.8 |

- **Larger blocks do not help:** 4 to 16 store nodes save a tenth of the iterations. Only a block that holds all stores does, so what is missing reaches across the whole grid. *Prediction* of the theory session (blocks of 16 halve the iterations): wrong here.

**Blocks by coupling: rule, stated before the run in the prototype (23:13).** The theory session extracted the matrices of the levels from X25's end states and found the slow directions: exchange of water between hydro stores of a few regions in one to three steps of the year, cut apart by blocks of neighbouring nodes. A second level with one unknown per region and step did not help there (71 against 68 iterations). Its form instead: blocks of at most 16 *stores*, merged by their strongest coupling in any step, chosen once from a late warm-up state and then fixed (so the rounds stay exact). On the levels alone: 68 to 24 iterations at 256 nodes. *Rule:* adopt if the prototype stays at or below 35 iterations at 256 nodes and 5.6β. *Predictions* (theory session): 22 to 30 at 256 nodes (80 %), 15 to 20 at 76, 17 to 22 at 40, set-up no slower than now (75 %).

**Result (00:13): adopted. 57 to 22 iterations at 256 nodes, half the time per round.** `stage_c.jl blocks=coupling most=16`; blocks chosen on start A, used on A and B; 6 to 8 rounds per state, 4 threads (`results/barrier/x26/`):

| | 40 × 24 h, 4β | 76 × 24 h, 2β | **256 × 24 h, 5.6β** | 40 × 3 h, 8β |
|---|---|---|---|---|
| iterations, neighbouring nodes (before) | 26.9 | 21.7 | 56.8 | 19.4 |
| at most 8 stores by coupling | 20.8 | 19.8 | 34.2 | 19.3 |
| **at most 16** | **17.2** | **16.8** | **21.9** | **18.1** |
| at most 32 | 15.2 | 15.5 | 20.2 | 16.7 |
| seconds per round, before / 16 | 0.24 / 0.18 | 0.48 / 0.38 | 2.97 / 1.48 | 1.73 / 1.72 |

- *Rule* (35 at 256 nodes): met. *Predictions* (theory session): 40 and 76 nodes right, 256 nodes at the lower edge (21.9, 22 to 30 predicted), set-up no slower: wrong at 256 nodes (0.46 against 0.37 s) and at 3 h.
- **At constant coldness the iterations are now 17 (40 nodes at 4β), 17, 22 for 40, 76, 256 nodes: the growth in proportion to $N$ is gone.** 17.2 is measured at 4β, not at β.
- The residual's factor is still large at 256 nodes (largest log 0.35 in 12 rounds); accuracy 0.03 brings 0.13 for 3 more iterations. The accept test contains it, so this costs acceptance, not exactness.
- *Exactness:* the blocks are chosen once before the recorded rounds. *Cost:* the choice takes 5 s at 256 nodes, but $N^3T$ operations; at 1 730 nodes it needs a sparse form. Set-up and preconditioner are linear in $T$ and in $N$ as long as 16 stores suffice, but for a scan of each step ($N^2T$ with a small coefficient).

### Both sizes large at constant coldness: settings and rule, stated before the data (E73, X25b of the theory session, 00:13)
**Set-up** (campaign H53, in place of the long runs of E69). 256 nodes × 3 h (4.5 million variables) at 45β, $k=39$, no pairs, one seed, 2 500 rounds, states every 5 from round 300, accuracy 0.03, blocks of at most 16 stores by coupling, chosen from every 8th step after 50 unrecorded rounds. Start A from the centre (`init=lewis own=on`), start B from the far start with 20 line draws. If B accepts fewer than half of its rounds 50 to 100, it is stopped and starts from the centre of a tilted cost. Its scores count from the round where total cost and the reservoirs' contrast stay within 2 spreads of A.

**Rule** (X25b). *The growths multiply* (time adds nothing at the larger grid either) if the 90 % quantile of the correlation times of the scores is at most 1.5 times that of 256 × 24 h at 5.6β (46.3 ± 6.8 rounds).

**Predictions** (theory session). Quantile at most 1.2 times (65 %); iterations 22 to 45 (60 %).

### Moving capacities at a fixed weather year: settings and rule, stated before the data (E74, X17 of the theory session, 00:15)
**Why.** So far the capacities were fixed. The project wants their distribution. Decided by the theory session on 2026-12-24 (the user had left the decision to its judgement, as it reports); weather fixed at 2013, no change of the ensemble.

**Set-up.** 40 nodes × 365 steps, linear density, generation and storage capacities free (219), lines and impedances fixed; β_v = 4e-5, β_k = 4e-8 per EUR. Long capacity steps (theory/27 §27.1): all capacities move by ε of their widths with momentum (friction 1), the dispatch is brought to the new capacities by the primal–dual jump from the last *centre* with its prices (solves to 1e-3), then three exact rounds give the prices. Widths as in theory/NEXT_EXPERIMENTS.md, X17, learned every ten steps in the first third, then fixed. ε = 0.1 first, then 0.2; 500 steps. Starts: the near-optimal capacities of E68 at β, and all free capacities 1.5 times larger within their bounds. Recorded: squared velocity per capacity (above 1.2 listed), the identity of 27 §27.4, rounds per drag, share of the prices cut off.

**Rule.** *Use it* if the median capacity needs at most 1 000 rounds, drag included, per independent value and both starts agree within three errors. *Stop* if the drag needs more than 100 rounds per step at ε = 0.1. No larger grid with moving capacities before it is passed.

**Predictions** (theory session). 10 to 40 rounds per step (60 %); 200 to 700 rounds for the median capacity (55 %); mean squared velocity 0.9 to 1.1 at ε = 0.1 (75 %), at least one capacity above 1.2 (60 %); both starts agree (65 %).


### Near-optimal capacities, cold enough: settings and rule, stated before the data (E75, X28 of the theory session, campaign H54, 00:21)
**Why.** The capacities of the reference LP come from a problem in which reservoirs burn energy, and the larger grids (X29) have no reference at all. The solver of E68 has to give capacities that are near-optimal on its own, in a time that fits every rung.

**Set-up.** `near_optimal.jl` with β such that n/β is 1.5 % of the cost: 3.4β at 76 nodes, 20β at 256 (daily steps, problem files of H50), solves to a relative accuracy of 1e-3 (0.1 made the solver stand still in the cold, E68), at most 500 steps, no counting solves, 16 threads. Since H50 the borders of the capacities cost a third (`LOSS` 1e-9 in cg.jl).

**Rule** (theory session). *Good* if the cost at 256 nodes is within 4 % of the best known value, the reference, in less than an hour. The reference is a lower bound, so the excess is an upper limit.

**Predictions** (theory session). At 256 nodes 130 to 160 steps, 10 000 to 25 000 iterations, 15 to 40 minutes on 16 threads (55 %); cost 1.6 to 2.3 n/β above the optimum, that is 2.4 to 3.5 %.

**Result** (H54, one run each, 16 threads):

| | 76 nodes, 3.4β | 256 nodes, 20β |
|---|---|---|
| steps | 79 | 136 |
| iterations in all; per solve at the end | 6 618 | 16 257; 200 to 500 |
| seconds (without set-up) | 101 | 411 |
| cost above the reference | 2.76 % | 3.02 % |
| the same in n/β of the run | 1.84 | 1.99 |
| memory | 4.1 GB | 16.5 GB |

- **Good by the rule:** 3.02 % (4 % allowed) in 7 minutes and the set-up (an hour allowed).
- *Predictions* (256 nodes): steps (130 to 160) and iterations (10 000 to 25 000) right, cost (1.6 to 2.3 n/β) right, measured from the reference; time (15 to 40 minutes) wrong, less than half of the lower end.
- Solves to 1e-3 repair the standstill seen in E68: no plateau at the end, the last three steps are taken in full or nearly so.
- Capacities at 256 nodes: wind 176 against 174 GW of the reference, solar 473 against 475, gas 60 against 63, batteries 16 against 0, hydrogen 2 against 0. The 16 GW of batteries are the price of the temperature (3 GW at 100β), not a finding about the system.
- The growth from 76 to 256 nodes (2.5 times the iterations) mixes size and coldness per limit; one run each, no exponent from it.

### X25b: the far start is refused; starts from a tilted centre in the cold (E73, campaigns H53 and H55, 01:29)
- **Start B of H53** (20 rounds of line draws from the far start) had none of its 50 settling and 40 recorded Gaussian rounds accepted. By the rule stated before the run it was stopped and will start from a tilted centre. Start A (centre) runs: 45 of its 50 settling rounds accepted.
- **The tilt as it was fails too:** 40 nodes × 24 h at 4β, 7 % of 60 rounds accepted. Its gas part is a share of the price (30 %) and so grows with β in units of the temperature; its store part does not. One run each (`tilted_starts.jl`), share accepted, both sides:

| factor of stores, gas | rounds 1–10 | 11–20 | 21–50 | 51–100 |
|---|---|---|---|---|
| 0, 0 (plain centre) | 1.00 | 1.00 | 0.93 | 1.00 |
| 1, 0 | 1.00, 0.90 | 1.00, 0.80 | 0.90, 0.97 | 0.98, 0.98 |
| 0, ¼ | 0.80, 0.70 | 0.60, 0.40 | 0.87, 0.80 | 0.98, 1.00 |
| ¼, ¼ | 0.80, 0.70 | 0.60, 0.70 | 0.87, 0.80 | 0.98, 1.00 |

  With the stores alone the two sides start at a hydro contrast of −6.6 and −4.6 against −10.1 at the plain centre and are back at −9.9 after 100 rounds.
- **Trial at the middle sizes before B is started again** (H55): 256 × 24 h at 5.6β and 40 × 3 h at 8β with (1, 0) and with the gas part constant in units of the temperature (1, β₀/β). *Rule:* B takes the strongest tilt with at least half of rounds 1 to 50 accepted at both sizes; the pair (1, 0) if both pass alike within 0.1. If none passes, B stays out and the theory session decides.

**H55, result:** the old tilt with stores alone passes the rule for the acceptance: 256 nodes at 5.6β 0.92 and 0.86 of rounds 1 to 50 (0.50 and 0.80 with the gas part at 0.18), 40 nodes × 3 h at 8β 0.98 and 0.98 (the same at 0.125). It is not used all the same: both sides lie on the same side of the plain centre in the hydro contrast (a store pushed towards full or empty all year has no season left), and prices and gas do not start apart (theory session).

**Start B of X25b: settings and rule, stated before its data (01:59).** The tilt is now that of the slow contrasts themselves (theory session; `contrasts`, `pushed` in gauss.jl, `stage_c.jl push= cuts= D=`): cost minus Σ_j θ_j g_j in units of the temperature, g = hydro and pumped storage first against second half of the year, gas energy of one side of a cut minus the other for the cuts 2, 4, 14, 11, 12; θ_j = 10 / (spread of g_j in chain A), side +1. It moves a yearly sum far and a single step by little, whatever β is. Test at 40 nodes × 24 h, 4β, one run: start 8 to 16 spreads from the mean (gas of cut 3: 3.2, the contrasts are correlated), 47 of 50 settling and 91 of 100 recorded rounds accepted; after these 150 rounds all but pumped storage (2.3) within 1.3 spreads.
- *Far enough apart* if hydro, pumped storage and the gas contrasts start at least 4 spreads of A from A's mean; recorded with the start. Price contrasts cannot be started apart by any tilt tried (theory session); for them the evidence is the correlation time inside the chains and the agreement of A and B.
- *Added at 02:02, B still waiting in the queue* (theory session): B counts as a far start if hydro, pumped storage and at least 3 of the 5 gas contrasts start at least 4 spreads out; a gas contrast below that is listed as "not tested from far". If fewer do, B still serves the correlation times and the agreement with A, but the independence of the start is not shown.
- *B's scores count* from where the total cost and all these contrasts are within 2 spreads of A (means over 10 rounds). Then the rule of E73 applies.
- *Fewer than half* of the 50 settling rounds accepted: D is halved once, then the theory session is asked.
- *Prediction* (theory session): at least half accepted 85 %, at least 0.8 accepted 60 %; pumped storage last, within 2 spreads after 80 to 200 rounds (55 %).

### X17: twenty rounds discarded, and a check of the prices inside the run (E74, change of the rule before any data, 01:59)
Three exact rounds straight out of a centre give prices that are too high (trial at 40 nodes, near E68, against 620 rounds at fixed capacities), as a share of the capital cost:

| rounds used | onwind | solar | offwind | gas | battery | H2 |
|---|---|---|---|---|---|---|
| 1–3, as first prescribed | 0.026 | 0.046 | 0.025 | 0.127 | 0.068 | 0.067 |
| 4–6 | 0.032 | 0.048 | 0.031 | 0.021 | 0.018 | 0.024 |
| 10–12 | 0.020 | 0.030 | 0.019 | 0.005 | 0.010 | 0.019 |

A constant error of a price sum is the same as a lower capital cost, so neither the squared velocity nor the identity nor the agreement of two starts can show it. Changes (theory session): 20 rounds are discarded after every drag, then 3 for the prices. Every 25th step after the learning a side check: 60 more rounds at the same capacities, b = price sum used minus the mean of side rounds 31 to 60, as a share of the capital cost; the run itself goes on as if nothing had happened.
- *Added to the rule:* the prices count as right if |b| of every carrier is at most 0.02 and the shift it causes, sd(f·κ) with f = r × the error, at most 0.5 spreads. Otherwise the run is repeated with 40 discarded rounds. The discarded rounds count in the 1 000 rounds per independent value (about 46 rounds per step from E68).
- *Predictions* (theory session): |b| at most 0.02 everywhere 75 %, at most 0.01 35 %; sd(f·κ) at most 0.3 70 %.

**Pilot, before any campaign (02:46): capacities near zero break the step.** The side check is built and leaves the run unchanged bit for bit. In trials of 26 to 40 steps at 40 nodes (from the centre with 20 rounds discarded, and with the moved state) single batteries and hydrogen stores reached 0.1 to 4 MW; there the price sum was 17 to 219 times the capital cost, and the next half kick threw them up by a factor of 10 to 1 000 (battery 4: 3.1 → 2 400 MW). Mean squared velocity 1.5 and 3.2. r·s·κ stays near 0.4 below 20 MW, so the law near zero looks like κ^0.4 and the mean squared force diverges: a smaller ε does not help. The clipping, not symmetric around the noise, makes the kick 2 to 3 times larger. The error of the prices: at most 0.01 but for solar, 0.019 ± 0.005 (2 checks; limit 0.02); with the moved state and 10 rounds discarded solar 0.023, and its θ falls to 0.1 to 0.6, so it is not used. The coordinate for small capacities and the clipping are with the theory session; the campaign waits.

### X17: steps in the logarithm of the capacities (E74, change of the rule before the campaign, 02:53)
**Change** (theory session, theory/27 §27.9). The chain moves y = log κ for all 219 capacities, with the force r κ (s − β K') + 1; near zero the law κ^(rT) (exponent 0.365 here) is exact and stays.
- *Bounds:* a lower bound below 0.1 MW becomes 0.1 MW; capacities below 1 MW start at 1 MW. Velocities turn round at the bounds in y.
- *Widths* learned in y: min[(spread of y / spread of its force)^½, 2 / |mean force|, log(hi/lo) / 3]; before the learning 0.3 · min(1, 1 / (r β · capital cost · κ)).
- *Clipping* symmetric, on what a price gives to the force: a price is cut at ± max(shed price + 3 200 EUR/MWh, 10 √k / (κ h)). The part cut off must stay below 0.002 of the capital cost for every carrier, else the theory session is asked first.
- *Side check:* b of a carrier is weighted with the capital of its units. For capacities with r β K κ < 1 the error of the force on y is given instead, r κ × (s used − s of the check); up to 0.05 is fine.
- The 20 discarded rounds stay; the moved state is dropped. Every |v| above 6 is listed. The identity is taken in y.

**Before the campaign:** 40 steps from E68 in y. *Go* if the mean squared velocity is at most 1.1 and no |v| exceeds 6. The other rules (1 000 rounds, both starts, prices, 40 discarded rounds if they fail) stand.

**Predictions** (theory session). Mean squared velocity 0.95 to 1.05 (80 %); no |v| above 6 in 500 steps (75 %); at most 20 steps per drag from E68 on average (55 %).

**Pilot in log κ (steps 1 to 20, E68, ε = 0.1): the go test failed as it was written, and was badly specified.** Mean squared velocity about 1.0 up to step 13, then rising to 1.69 at step 20; largest |v| 3.8; at most 4 prices clipped in a step. The rise sits in wind and solar units that E68 leaves at 1 to 10 MW: there the force on log κ is 1 within 2 %, the width becomes 2, and they drift up at a mean velocity of 2 without any large kick. That is the relaxation of a start that is far out, and v² = 1 holds in equilibrium only. The theory session tested this: 51 units with r β K κ < 0.3 have mean velocity +0.83 and scatter 0.89, the other 168 v² = 1.12 ± 0.11; on a known law κ^a exp(−κ) v² rises to 2 to 3 in steps 21 to 30 and is back at 1.00 to 1.07 in steps 51 to 100. Side check at step 20: at most 1.4 % of the capital cost (H2; solar 1.2 %).

**Rule, amended after this failed test and before the campaign** (theory session; H57). The other parts stand.
- Squared velocity over all capacities in the steps after the learning at most 1.1. Every |v| above 6 is listed, in all steps.
- So that the amendment can fail: if v² over steps 101 to 166 is above 1.15, the explanation is wrong or the start is not forgotten; the run then does not count and the theory session is asked.
- v² is listed per ten steps, separately for r β K κ below and above 0.3.
- *Predictions:* v² peaks between steps 15 and 40 at 1.3 to 2.2 (70 %); steps 101 to 166 at most 1.1 (80 %).

### The same recipe at 40, 256 and 1 730 nodes: problems and capacities (E76, X29 of the theory session, campaign H58, 03:20)
- **Problem files** come straight from the data files (`extract_series.jl`), without the reference LP and without the set-up of the device code, whose dense matrices do not fit the grid without clusters. At 40 and 256 nodes every field equals that of the old way on the same data, to 1.3e-15.
- **Capacities** from `near_optimal.jl` with β such that n/β is 1.5 % of an assumed cost of 6.1e10 EUR a year: factors 3.97, 20.9 and 127 at 145 487, 764 559 and 4 648 933 variables (217, 1 344, 8 688 capacities). The true share is printed. There is no reference; the excess is taken from the lower bound of the prices.
- **Then** `fix_capacities.jl`: β = 4e-5·n/99 645, n the coordinates at fixed capacities.
- *Prediction* (theory session, stated under X28): less than 2 hours at 1 730 nodes. *Good* if all three arrive.
- **Found on the way:** at 40 nodes the rounds at these capacities need 33 iterations with blocks by coupling, against 17 to 20 in X26; so do the rounds of X17 at the capacities of E68. The capacities are the likely reason. No growth run starts before the theory session has looked at it.
- **The 33 iterations, looked at by the theory session** on the end states: about 25 at accuracy 0.1, against 19 of X25's 40 nodes, so 1.3 times harder and of the same kind (exchanges over one or two steps between neighbouring places, now with batteries in them). Groups up to 32 stores give 20. *Go on* at 256 nodes with groups of at most 16; 32, then at all sizes, only if the seconds per round fall at 40 nodes; the steps for the choice of the groups by the solver rather than every 8th, if that is ready. *Prediction:* 33 to 50 iterations at 256 nodes with tol 0.03 (60 %); above 70 it is asked before the long run.
- **H58, results:** the capacities arrive at both smaller sizes.

| | 40 nodes | 256 nodes |
|---|---|---|
| steps; iterations | 56; 4 716 | 146; 19 497 |
| seconds on 16 threads (without set-up) | 42 | 671 |
| n/β, share of the cost | 1.493 % | 1.440 % |
| cost above the lower bound of the prices | 4.45 % (2.85 n/β) | 4.23 % (2.82 n/β) |
| wind on land, solar, gas, batteries, GW at 256 nodes | | 145, 540, 65, 16 |

  The excess is over a lower bound that itself lies about one n/β below the optimum, so it is not comparable with the 2.8 to 3.0 % of E75, which refer to an LP.
- **1 730 nodes: stopped in the set-up**, 9 nodes have no store at all (batteries and hydrogen below 1 MW are left out), but 11 wind and solar capacities. These now go with the block of the nearest node with a store (`store_homes`); on 40 nodes with three such nodes the solver arrives as before (38 steps, 1 615 iterations against 37 and 1 544). Repeated as H59.

### Growth from 40 to 256 nodes by one recipe: settings and rule, stated before the data (E76, X29's first two sizes, campaign H60, 04:05)
**Choice of the blocks, measured** (`fixed_40_t24`, one arrived state, 15 rounds, tol 0.03; every step / every 8th / 21 steps the solver points to): 32 / 35 / 31 iterations with groups of at most 16, 22 / 32 / 23 with 32; seconds per round 0.28 / 0.37 / 0.30 and 0.33 / 0.47 / 0.32. On end states of H51 at 256 nodes 22.9 with every step, 23.7 with the 24 steps of the solver. So groups of 16 (32 are not faster) and the solver's steps (`every=pick`), which do not depend on the length of the year.

**Set-up.** Problems of H58 at the near-optimal capacities, n/β about 1.5 % of the cost there; 106 945 and 560 275 coordinates at β = 4.29e-5 and 2.25e-4 (constant coldness, 4e-5·n/99 645). k = 32 and 35, α = 0.85, form without burning, no pairs in time, solves to 0.03, blocks chosen after 50 settling rounds, 2 500 rounds, states every 5 from round 300. Start A: weighted centre (exponent 0.35). Start B: the same of the cost tilted by D = 10 along hydro, pumped storage and the gas of the cuts 2, 4, 14, 11, 12, with the spreads of chain A of the same size; the signs are chosen from A's correlations so that no contrast is pushed back by the others (`signs=auto`; smallest row sum 1.0 and 1.3 on earlier chains instead of 0.3).

**Rule** (theory session, X29). The 90 % quantile of the correlation times of the scores: *compatible* with logarithmic growth if 256 nodes need at most 1.7 times the rounds of 40, *fails* from 2.5. Both starts must agree (at most 2 % of the scores and no contrast beyond 3 errors, none beyond 5). B is a far start if hydro, pumped storage and at least 3 gas contrasts begin 4 spreads or more from A's mean, and counts from where cost and contrasts are within 2 spreads of A (means of 10 rounds). Fewer than half of the settling rounds accepted: D is halved once, then the theory session is asked. Iterations above 70 at 256 nodes: it is told.

**Predictions** (theory session). Quantile at 256 over 40 nodes 1.2 to 1.7 (65 %); 33 to 50 iterations at 256 nodes (60 %).

**Start B of X25b (H56)** begins 9.2 (hydro), 13.9 (pumped storage), 9.2, 5.8, 13.6, 6.5, 7.9 (gas of the five cuts) spreads from the mean of 143 states of A: a far start by its rule.

**Result of X25b (H53 A, H56 B; 256 nodes × 3 h at 45β, 2 × 2 500 rounds, 440 states each from round 300): both starts mix, and the growths do not even multiply.**

| | 256 × 24 h, 5.6β | 256 × 3 h, 45β | ratio |
|---|---|---|---|
| capacity scores, 90 % quantile of τ, rounds (`tau=lag`, the rule's) | 46.3 ± 6.8 | **35.0 ± 5.5** | 0.76 ± 0.16 (1.5 allowed) |
| the same, `tau=ends` | — | 33.2 ± 1.7 | |

Of 1 082 scores one lies beyond 3 errors (H2 at n128, 3.5), of 26 contrasts none (largest 2.2). Median time 21 rounds; contrasts of the gas 16 to 31, of the prices 16 to 37 rounds. B began 6 to 14 spreads away. *Cost:* 7.3 and 6.9 s per round on 57 cores, 61.5 and 73.2 iterations, 125 GB, accepted 0.90 in both. *Predictions:* quantile at most 1.2 times: right; iterations 22 to 45: wrong (62 and 73, with the solver before zones and larger groups). *So:* at constant coldness per coordinate neither the finer time step nor the larger grid costs rounds up to 4.5 million variables. These scores say nothing about the levels of the hydrogen stores, which slow down with finer steps (theory/31, X34). Scores: `campaigns/H56/scores.sbatch`, `scores_lag.txt`, `scores_ends.txt`.

**H57 on the way (04:25, 280 and 300 of 500 steps).** Squared velocity over steps 101 to 166: 0.97 (E68) and 1.04 (big), limit 1.15; the peak was 1.67 and 2.01 in steps 21 to 30; largest |v| 4.9. So the amended rule's test is passed. *The identity in y as the table prints it* (3 to 15 where it should be 1) says little at this length: many units sit at a bound or far above the lower one, so the first term is large and nearly constant and its spread is a bad unit. The step itself keeps the identity on known laws (wall with constant force, half Gaussian, Gaussian): 1.00 to 1.01 at ε = 0.1, up to 1.05 at ε = 0.2 against a wall with σ = 2/|force|. Judged at the end as the ratio of the two means, kinds at and away from the bound apart.

**H57, result at ε = 0.1 (500 steps from each start, counted from 167; tables `campaigns/H57/table.txt`): the step is right, the starts do not agree in single gas units.**

| | from E68 | from 1.5 times E68 |
|---|---|---|
| squared velocity, steps 101–166; after 166 | 0.97; 1.00 | 1.04; 1.00 |
| largest velocity | 4.6 | 4.9 |
| rounds per step, drag included | 50.4 | 50.4 |
| correlation time, median capacity, steps (rounds) | 15.7 (792) | 14.5 (731) |
| the same, 90 % quantile | 35.8 (1 806) | 34.7 (1 748) |
| gas, median | 27.4 (1 382) | 26.2 (1 322) |
| prices too high, largest kind, share of the capital cost | 1.05 % (solar) | 1.27 ± 0.47 % (H2) |
| sd(f·κ) | 0.25 | 0.29 |
| identity: units at a bound; others | 0.86 ± 0.07; 0.95 ± 0.18 | 0.78 ± 0.10; 0.75 ± 0.15 |
| seconds per step on 8 threads | 12.4 | 13.0 |

- **Right by their rules:** squared velocity, velocities, prices, prices cut off (below 0.0015 of the capital cost). The identity lies at or a little below 1; its errors take the units as independent.
- **Sums agree:** wind on land 276 and 279, solar 618 and 620, offshore 95 and 93, gas 118.0 and 117.5, batteries 41 and 42, hydrogen 7.0 and 7.1 GW, capital 83.5 and 83.7 billion EUR a year; all within 1.7 errors.
- **Single capacities do not:** 25 of 219 are more than 3 errors apart, nearly all gas (gas 7 by 12.5: 8 against 3 GW). *The second half of the rule (both starts within three errors) fails,* and the correlation times above are lower bounds for these units.
- **Why:** gas capacity can move between nodes at almost no cost. The sum of gas has a spread of 3.4 GW, the single spreads added in squares give 9.8 GW. In units of the learned widths the joint record has directions with spreads of 13.5, 9.7, 7.9, 7.8, ..., all mostly gas against gas; friction 1 makes the chain diffuse along them, some 100 steps for the first even at the best friction and over 1 000 at the present one (estimate for a Gaussian). One width per capacity cannot see this.
- *Predictions* (theory session): 200 to 700 rounds for the median (55 %) just wrong, 730 and 790; at least one capacity above 1.2 in v² (60 %) right; both starts agree (65 %) wrong for single units, right for the sums.
- *Next:* widths for directions in place of single capacities, asked of the theory session. No larger grid with moving capacities before that. The runs at ε = 0.2 wait for it.

### X17: a width of its own for the sum of the gas capacities, and a coordinate linear above 0.6 GW: settings and rule, stated before the data (E74, theory session after H57, campaign H62, 05:32)
**What was wrong with H57's step.** The prices hold the *sum* of the gas capacities tightly; the exchange between nodes they leave nearly free. One width per capacity has to respect the sum and is then far too small for the exchange. The logarithm adds to it: at 5 GW its natural width is that of 0.6 GW.

**The new step** (`barrier/src/longstep.jl`, options `coordinate= widths= own=` of `capacity_steps.jl`).
- Coordinate $z$ with $\kappa = w\log(1+e^{z/w})$, $w_i = 1/(r\beta K_i)$, $K_i$ the capital cost: $w\log(\kappa/w)$ well below $w$, $\kappa$ itself above (gas: $w$ = 0.57 GW). Force on $z$: $g\,r(s-\beta K')+(1-g)/w$ with $g = 1-e^{-\kappa/w}$.
- Widths $D$ fixed for the whole run (`learn=0`): the spread of $z$ over the states of steps 168 to 500 of both runs of H57 taken together, so that the distance between the two runs counts as width; for gas one common value, their root mean square: 1.94 GW.
- $\dot z = Lv$ with $Lv = D(v-(1-\rho)q\,(q\cdot v))$, $q = Da/|Da|$, $a = 1$ for gas: the sum of the gas capacities has the width 1.1 GW, $\rho$ = 0.090. Any fixed $L$ leaves the law as it is. The reflection at the bounds is done event by event, since it now turns other velocities too.
- ε = 0.1, friction 0.5 (before 1), 20 + 3 rounds, side checks every 25 steps as before.
- *Tests without a dispatch* (`runtests.jl`, "moving capacities"): with ρ = 1 the same as the step of H57, to round-off; the sum of the gas moves with its own width; the step returns to its start when the velocity is turned round, bounds included.
- *Trial, 5 steps:* 28 steps of the drag per capacity step (H57 27), 16.5 s per step on 4 threads, squared velocity 0.96 to 1.01.

**Run.** Both starts go on from H57's last states with new velocities, 1 000 steps each.

**Rule** (theory session), counted over steps 101 to 1 000:
1. squared velocity 1.00 ± 0.05 overall; capacities above 1.2 are listed;
2. at most 3 of the 219 capacities more than three errors apart between the starts, none beyond 4.5 (errors with the correlation times);
3. gas: 90 % quantile of the correlation times at most 100 steps, and their median from all steps at most 1.25 times that from the first half.

All three: X17 passes at 40 nodes. (1) fails: ε is halved first. (2) or (3) fails with (1) right: the full curvature of the prices is next.

**Predictions** (theory session). Median correlation time of gas 25 to 60 steps (65 %); root mean square difference of the gas means between the starts at most 0.8 GW, from 1.93 (70 %); sums unchanged (90 %); (1) holds (75 %); all three (55 %).

**Result (H62, 2 × 1 000 steps, 3.5 and 3.7 h on 8 cores): the rule is missed, (1) holds, (2) and (3) do not.**

| | start 1 | start 2 | rule |
|---|---|---|---|
| (1) squared velocity, all | 0.97 | 1.02 | 1.00 ± 0.05: holds |
| capacities above 1.2, largest | 1.42 (gas) | 1.66 (onshore wind) | listed |
| (2) capacities beyond 3 errors; largest | 6 of 219; 4.1 | | at most 3: **missed**; none beyond 4.5: holds |
| (3) gas, 90 % quantile of the correlation times, steps | 49.7 | 39.0 | at most 100: holds |
| gas, median from all steps against the first half | 26.6 / 16.6 = 1.60 | 17.9 / 14.2 = 1.26 | at most 1.25: **missed** |

The six are of four kinds: onshore wind (nodes 2, 30), H2 (24, 25), solar (40), gas (6). Eleven of their twelve correlation times are measured at 7 to 21 steps, short beside the medians. All sums agree within 2.2 errors (gas 118.6 ± 0.7 and 117.6 ± 0.6 GW, capital 83.5 ± 0.15 and 83.7 ± 0.12 billion EUR/a). Prices right in both (gas −0.1 ± 0.6 % and +0.8 ± 0.4 % of the capital cost; single checks swing from −9 to +10 %).

*Predictions:* median time of gas 25 to 60 steps: 27 and 18, one of two; difference of the gas means at most 0.8 GW: 0.86, just missed (1.93 in H57); sums unchanged, (1): right; all three: wrong.

*What the miss says* (`campaigns/H62/rule_check.jl`, made after the result, so it changes nothing in the verdict). The correlation times are measured too short from 900 steps, hence the errors too small, also in chains that mix. The rule applied to pairs of synthetic chains (AR 1, stationary, 219 capacities, 900 steps):

| chain | beyond 3 errors, mean | more than 3 of them | one beyond 4.5 | growth of the median time, mean; 90 % |
|---|---|---|---|---|
| time 25 | 3.0 | 37 % | 13 % | 1.26; 1.43 |
| time 40 | 5.6 | 90 % | 40 % | 1.29; 1.47 |
| half of the variance on 10, half on 80 | 5.7 | 83 % | 40 % | 1.37; 1.60 |

So 6 capacities and a growth of 1.26 are what mixing chains with a time of some 40 steps would show; 1.60 is at the edge. With errors from means over batches, which need no correlation time, the differences are as large as chance makes them: rms 1.16 with 6 batches (Student: 1.12), 1.15 with 9 (1.07). The means of the two starts differ by 0.24 to 0.34 spreads per kind, less than the two halves of one run (0.3 to 0.5); the starts began 1.4 spreads apart. *Reading:* no sign that the starts stay apart, and no proof either: 900 steps are too short for a rule of this kind. More steps with a rule tested on synthetic chains beforehand would decide it.

**Third run (H67): 3 000 more steps with the learned direction.** Agreed with the theory session (theory/NEXT_EXPERIMENTS.md, "X17, third run"), rule and predictions before the data. Both starts go on from H62's last states. In place of the sum of gas the direction with a width of its own is the first principal direction of the force in units of the widths (`stiff_direction` in `barrier/src/longstep.jl`, `capacity_direction.jl`), learned from H57 (steps 167 to 500) and H62 (101 to 1 000), all four runs together, each about its own mean, the noise of the prices taken off; its width ρ = √(spread / frequency). No unit type is named in it. The widths D stay those of H62 (they still have one common value for gas).

What the 2 468 steps say: first frequency 13.4, the next 4.2; ρ = 0.115 (by hand 0.090); overlap with the sum of gas 0.959, share of gas 0.924; every single run gives the direction to 0.995 or better.

| direction | steepest frequency | softest spread | product |
|---|---|---|---|
| none | 13.4 | 3.3 | 44 |
| sum of gas by hand | 5.0 | 3.9 | 20 |
| learned | 4.2 | 3.3 | 14 |
| learned, every gas unit with its own width | 4.2 | 4.0 | 17 |

The steepest frequency is 0.83 of that by hand (1.1 allowed), so ε stays 0.1. The learned direction beats the one by hand on the record it was learned from. *Tests* (`runtests.jl`, "moving capacities"): a planted direction is found from noisy forces; the step with a given direction is that of the named one.

*Rule*, errors from 10 batches of 300 steps. Tested before the run on faultless synthetic pairs (`campaigns/H67/rule_check.jl`, 400 pairs each, times 25, 40, 60 and mixed): the first thresholds, in brackets, passed points 2 to 4 together in only 58 to 84 % of cases, those here in 96 to 100 %.
1. squared velocity 1.00 ± 0.03 in both runs;
2. over the 219 capacities the rms of difference / error at most 1.3 (1.25), none beyond 6 (5);
3. 90 % quantile of the times of gas at most 120 steps (100); median time over all capacities from 3 000 steps at most 1.35 times that from 1 500 (1.25);
4. the sums of all kinds within 5 errors of H62 (3); median time of gas in windows of 900 steps at most 1.35 times H62's (1.3).

*Predictions* (theory session, for its first thresholds): overlap at least 0.97 (75 %; it is 0.959: wrong); points 1 to 4: 85, 75, 70, 75 %; all four 45 %; median time of gas from all steps 25 to 50 (65 %). Evaluation: `campaigns/H67/judge.jl`.

**Result of H67 (22:20): the rule is met in all four points; the capacities mix at a fixed weather year, 40 nodes, daily steps.** Two starts, 3 000 steps each, 11.8 and 11.3 h on 8 threads, `campaigns/H67/judge.jl`.

| | found | rule |
|---|---|---|
| 1. mean squared velocity | 0.992, 1.007 | 1.00 ± 0.03 |
| 2. difference of the starts in errors, 219 capacities: rms; largest | 1.08; 3.6 (offshore wind, node 21) | 1.3; 6 |
| 3. gas, 90 % quantile of the times, steps; growth of the median from 1 500 to 3 000 steps | 83, 64; 1.09, 1.22 | 120; 1.35 |
| 4. sums against H62, largest in errors; gas time in windows of 900 steps against H62's | 2.7 (battery); 0.97 | 5; 1.35 |

- Median time of single capacities 19 to 35 steps in every kind, gas 34 and 31. So the gas units are no longer the slow ones; the slowest sum is that of the batteries (40 steps, some 2 000 rounds, in one run).
- With the integrated times as errors 2 of 219 capacities are more than 3 errors apart (largest 3.1). Prices right in both side checks (at most 1 % of the capital cost).
- A step takes 28 rounds of the drag and 23 rounds, 13 s together.
- *Predictions:* all four points 45 %: came true; median gas time 25 to 50: right.
- *What it does not show:* other sizes, finer steps, other temperatures. The thresholds are the loosened ones, set on synthetic chains before the run. The widths still hold one common value for all gas units, found by name (X33).

### 1 730 nodes: the capacities arrive (E76, campaigns H59 and H61, 05:40)
H59 stopped at its 500 steps without arriving (73 min, 122 GB); from its last state 49 more suffice (1 744 s on 32 cores, 153 GB, 15 223 iterations in 98 solves).

| | 40 nodes | 256 nodes | 1 730 nodes |
|---|---|---|---|
| n/β, share of the cost | 1.493 % | 1.440 % | 1.402 % |
| cost above the lower bound of the prices, in n/β | 2.85 | 2.82 | 2.70 |
| wind on land, solar, gas, batteries, hydrogen, GW | | 145, 540, 65, 16 | 138, 546, 71, 16, 2.0 |

The fixed problem has 3 362 380 coordinates, 11 969 445 limits, β = 1.35e-3 (the coldness of the smaller sizes). Its smallest capacities are small: 1 020 of 1 721 gas units below 10 MW, 316 hydrogen stores below 1 MW. Start A runs (H61, line 2; k = 39, 2 500 rounds).

**Rule for the 1 730 nodes** (X29, unchanged): with 20.4 rounds at 40 nodes, a 90 % quantile of at most 51 rounds is compatible with logarithmic growth, above 82 it fails.

### Result of H60: 40 to 256 nodes, both mix, the rounds hardly grow (E76, 06:05)
Tables `campaigns/H60/scores_n40_t24.txt`, `scores_n256_t24.txt` (states every 5 rounds from round 300, window 5); the slow contrasts by `slow.py` from the logs (every 10 rounds).

| | 40 nodes | 256 nodes |
|---|---|---|
| coordinates | 106 945 | 560 275 |
| correlation time of the scores, rounds: median | 13.3 | 15.8 |
| the same, 90 % quantile | 20.4 ± 2.6 | 24.2 ± 2.3 |
| scores beyond 3 errors between the starts | 0 of 209 | 0 of 1 143 |
| contrasts beyond 3 errors | 0 of 22 | 0 of 26 |
| start B, spreads from A's mean: hydro, pumped storage, gas | all contrasts 8.9 to 20.2 | 7.8, 11.2, 9.6 to 18.7 |
| settling rounds accepted; rounds accepted, A and B | 49 of 50; 0.94, 0.93 | 48 of 50; 0.91, 0.91 |
| iterations per solve, A and B | 33.6, 34.9 | 46.7, 45.2 |
| seconds per round (threads), memory | 0.31 (8), 2.1 GB | 1.08 (16), 6.3 GB |
| pumped storage pattern, correlation time in rounds, A and B | 61, 90 | 104, 54 |
| yearly hydrogen pattern | 127, 64 | 47, 132 |

- **By the rule: compatible with logarithmic growth.** Ratio of the quantiles 1.19 ± 0.19 (limit 1.7) at 5.2 times the coordinates. Both starts agree at both sizes: mixing shown.
- *Iterations* grow by 1.35 (*prediction* 33 to 50 right; the predicted ratio 1.2 to 1.7 is met at its lower end). So the time of a round per coordinate grows by the solves, not by the number of rounds.
- *No slow plants* (theory session, `theory/scripts/check_slow_scores.jl`): the largest correlation times by the estimate above (399 and 335 rounds) come from single spikes of a score in the first or last states of a run, where two distances to a limit are small at once; the mean square of lag differences counts such a spike once instead of twice. With `tau=ends` of `scores_c.jl` (products about the pooled mean over the mean square of the stretches that enter; table `scores_ends.txt`): 90 % quantile 19.1 ± 1.6 and 23.6 ± 0.9 rounds, ratio 1.24 ± 0.11, largest 41.5 and 61.9; the same verdicts. Larger sizes report both.
- *Flat valleys* (the second goal): the seasonal patterns of pumped storage and hydrogen relax within about 50 to 130 rounds at both sizes; the starts agree within 2.3 errors.

**Predictions for 1 730 nodes, before its first round** (theory session): 90 % quantile 25 to 40 rounds (60 %; earlier 50 to 80), 50 to 75 iterations (55 %). The seasonal patterns need the full 2 500 rounds.

**Limits for 1 730 nodes, fixed before its first round** (theory session; replaces 51 and 82 as the deciding pair): with `tau=ends` and 19.1 rounds at 40 nodes, at most 48 rounds compatible, above 76 fails. `tau=lag` is reported beside it with 51 and 82; if the two verdicts differ, the result is open.

### 1 730 nodes, the first 100 rounds: right, but 274 iterations per solve (E76, campaign H61, 07:40)
| | 256 nodes (H60) | 1 730 nodes, rounds 1 to 100 |
|---|---|---|
| start: Newton steps, solves, seconds | 144, 352, 252 | 260, 584, 3 139 |
| settling rounds accepted | 48 of 50 | 42 of 50 |
| blocks for the stores | 562 | 3 528 for 3 684 stores, nearly all single |
| iterations per round | 46 | 274 (150 to 400; 5 solves given up at the limit of 400) |
| seconds per round | 1.1 (16 threads) | 25 (57 threads) |
| accepted | 0.91 | 0.88 |
| memory of the process | 6 GB | 137 GB |

The prediction of 50 to 75 iterations is wrong. Rounds whose solve is given up are refused by the exact test: they cost time, the law is unharmed. At 25 s the 2 500 rounds take some 17 hours, within the limit, so the run goes on. *Guess:* with thousands of stores of a few MW each pair is coupled below the threshold of 0.02, but a zone of the grid with open lines shares one price, and all its stores together make a strong mode that no block of 16 can hold.

**Test (campaign H63, `store_modes.jl`), expectations of the theory session before the data:** outliers of (blocks)⁻¹F at the upper end (75 %), at most 40 per step above 3 (60 %), one sign within a zone (70 %). If blocks with the threshold 0.002 and groups of 16, 32, 64 only bring 274 down to about 200, the modes are collective. The cure would then be a few vectors per step for whole zones on top of the blocks (used as deflation); nothing is built before the theory session has tried it on the exported matrices. At 40 nodes the lower threshold brings 36 to 27 iterations, groups of 32 to 23.

**Result of H63 (07:52): collective modes, few per step** (`campaigns/H63/summary.py`; steps 250 to 297, state of H61 near round 100).

| | 256 nodes | 1 730 nodes |
|---|---|---|
| stores; blocks | 631; 557 | 3 664; 3 528 |
| the round as the run makes it, iterations | 46 | 258 |
| spectrum of the whole system (Lanczos), ends | 0.074 to 6.0 | 0.0062 to 36.5 |
| eigenvalues of (blocks)⁻¹F above 3, per step: median, largest; extreme | 2, 4; 28.7 | 4, 10; 42.9 |
| the same below 1/3; extreme | 2, 10; 0.040 | 7, 26; 0.0075 |
| stores that carry 90 % of a vector, median: upper end; lower end | 41; 4 | 159; 5 |
| share of one sign, median: upper; lower | 0.83; 0.77 | 0.78; 0.68 |
| iterations with threshold 0.002, groups of 16, 32, 64 | 41, 46, 25 | 177, 161, 136 |

- *Expected:* outliers at the upper end: they are there, but so are more at the lower end, down to 0.0075. At most 40 per step above 3: right, by far (10). One sign: only partly (above 0.9 in 18 % of the upper vectors at 1 730 nodes).
- *Two kinds:* the upper ones are collective, some 160 stores each, up to 380; the lower ones sit on some 5 stores, mostly large reservoirs and pumped storage next to each other, where a block is too small or in the wrong place.
- *Larger groups help, not enough:* 136 iterations with groups of 64 and the lower threshold, half of the present number at nearly the same cost per iteration; the set-up takes 5 s of a round.

### X32: zones of the grid as a coarse space on top of the blocks (E76, theory/18 §18.7, 08:15)
Built in `barrier/src/cg.jl` (`Coarse`, `zones=` of `CG` and `Cheap`): the grid in r parts by hops; one vector per part and step with the weights 1/(F_ii(t) + F_ii(t−1) + Λ_i(t)) on its stores, new in every round; the exact answer of these r·T directions (a ring in time with r × r blocks) corrects the blocks' answer and the start. It depends on the round's variables ρ and fixed data only, so the accept test and the law stay as they are. Cost per round: 2r solves per step and T·r³; per iteration 4r numbers per store and step.

*Tests* (`runtests.jl`, "blocks of stores by coupling"): against dense matrices what the start leaves in steps and zones 5e-9, asymmetry 1e-13, the same draw as without zones to 4e-9, the same with any number of threads.

*One saved state, one round* (tol 0.03, 4 threads on the login node; `store_modes.jl steps=none groups= zones=`), iterations and seconds of set-up and solve:

| groups; zones | 40 nodes | 256 nodes |
|---|---|---|
| as the run has it (16, 0.02; none) | 36 | 46 |
| 16, 0.002; none, 16 | 27, 0.31 s; 15, 0.26 s | 41, 2.1 s; 30, 1.9 s |
| 64, 0.002; none, 16, 32 | 17, 0.90 s; 12, 0.83 s; 11, 0.89 s | 25, 2.1 s; 16, 1.8 s; 15, 2.0 s |

**Rule and predictions for 1 730 nodes** (theory session, before the data; campaign H64): 25 to 60 iterations with 16 zones and groups of 64 (60 %), 32 zones at most 1.3 times fewer (70 %), seconds per round at most half of today's (70 %). *Use it* if a round takes at most 0.6 of the time with groups of 64 alone; above 80 iterations: export what is left and stop. (14 to 22 iterations at 256 nodes were predicted as well: 16.)

**Result of H64 (1 730 nodes, one state near round 100 of H61, tol 0.03, 32 threads):** iterations, and seconds of set-up and solve.

| groups (threshold 0.002) | no zones | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| at most 16 | 177, 22.6 s | 179, 24.1 s | 189, 25.7 s | 140, 21.3 s | 114, 20.4 s |
| at most 64 | 136, 20.2 s | 112, 18.9 s | 107, 18.0 s | 90, 16.8 s | 87, 18.1 s |
| at most 128 | 68, 15.6 s | 49, 13.9 s | 45, 13.4 s | see `campaigns/H64` | |

The run itself: 258. With groups of 64 the rule is missed (0.89 of the time instead of 0.6; above 80 iterations), so what is left is exported (H65) and nothing more built before the theory session has seen it. Groups of 128 with 16 zones do what was hoped for. The size of the groups decides at this size, the zones add a factor of 1.5.

**Result of H65 (the same state; which steps choose the blocks, and what is left):** iterations, seconds of set-up and solve; blocks of 48 stores and more still factored on one thread.

| groups at most | steps that choose | no zones | 16 zones | 32 zones |
|---|---|---|---|---|
| 64 | the run's 22 | 136, 19.2 s | 107, 17.5 s | 90, 16.3 s |
| 64 | 41 (with those the solver points to) | 77, 20.8 s | 74, 21.0 s | 65, 19.6 s |
| 64 | all 365 | 69, 18.1 s | 67, 18.4 s | 73, 19.8 s |
| 128 | 22 | 68, 15.2 s | 45, 13.0 s | 45, 13.2 s |
| 128 | 45 | 53, 26.0 s | 45, 25.1 s | 44, 25.1 s |
| 128 | all | 48, 26.9 s | 42, 26.0 s | 43, 26.8 s |
| 256 | 22 | 60, 33.5 s | 43, 31.2 s | 41, 31.1 s |
| 256 | 45 | 41, 71.1 s | 34, 68.7 s | 33, 69.7 s |
| 256 | all | 38, 70.6 s | 30, 70.2 s | 29, 67.5 s |

- More steps in the choice help the groups of 64 most (136 → 69); for groups of 128 with 16 zones they hardly count (45 → 42), and the additional blocks cost more than they save.
- What is left: at the low end a few large reservoirs and pumped stores in one or two steps (n1043, n1047, n1708, n1428, n950), which sit in different blocks; at the high end two or three steps (131, 238, 17) with one reservoir and up to some 100 stores, above 3 but few of them. Matrices and vectors: `runs/E76/modes/left64`, `left128`.
- For the groups of 128 with 45 steps and the groups of 256 the set-up takes more than half of the time: one large chain in time on one thread.

### X32: reservoirs and pumped storage in one block, a dense factor for large blocks (E76, 09:00)
Proposal of the theory session after H64: all reservoirs and pumped stores (222 of 3 664 stores at 1 730 nodes) in one block, the others in groups (`large=hydro,PHS` of `store_modes.jl` and `stage_c.jl`, "H" in the file name). Blocks of 48 stores and more are now factored by cyclic reduction in time with dense blocks on all threads (`DenseRing` in `barrier/src/cg.jl`, about 6 b³T operations, one factor of 222 × 365 in 0.33 s and one solve in 0.017 s with 4 threads). P stays the same matrix: the iterations below are equal with the old factor. *Tests* (`runtests.jl`): the factor against dense algebra for 5 to 33 steps, the preconditioner equal to that of the trees with and without zones, the same bits with any number of threads.

*One saved state* (4 threads, last states of H60; iterations, seconds of set-up and solve; with the old factor in brackets):

| others in groups of at most | 40 nodes, no zones | 40, 16 zones | 256 nodes, no zones | 256, 16 zones |
|---|---|---|---|---|
| 16 | 29, 0.38 s (0.63) | 17, 0.33 s (0.53) | 28, 1.7 s (4.2) | 20, 1.4 s (3.9) |
| 64 | 28, 0.44 s (1.02) | 14, 0.32 s (0.68) | 28, 1.9 s (4.3) | 20, 1.7 s (3.8) |

**1 730 nodes: H66** (submitted; the same state as H63 to H65). *Candidates:* groups of 128 and 256 by coupling with the new factor, each with 0 and 16 zones, blocks from the run's steps and from all. *Yardstick only:* one block of all reservoirs and pumped stores and groups of 16 (d) or 64 (e). A block picked by the names of unit types is no setting for a run: nothing in the sampler may depend on a unit type's name (theory/30 §30.11, the user's words as passed on by the theory session: "if someone changes the model by adding another unit type. We don't want things to be fragile. So learned tuning is also okay."). *Predictions* (theory session, before the data): (d) with 16 zones 25 to 50 iterations (60 %), within 1.3 times those of the best groups of 128 (65 %); groups of 128 from all steps better than the 45 iterations from the run's (75 %; right, 42, seen in H65 after the prediction). *Rule for start B at 1 730 nodes:* groups of 128 or 256 by coupling with 16 zones, whichever takes the fewest seconds per round, set-up included; after that no further tuning of the solver.

**Result of H66 (1 730 nodes, the same state, tol 0.03, 32 threads, second of two runs):** iterations, seconds of set-up and solve.

| groups at most | blocks from | no zones | 16 zones |
|---|---|---|---|
| 128 by coupling | the run's 22 steps | 68, 13.6 s | 45, 11.5 s |
| 128 by coupling | all 365 | 48, 13.1 s | 42, 13.0 s |
| 256 by coupling | 22 | 63, 12.8 s | 43, 11.1 s |
| **256 by coupling** | **all** | 38, 11.2 s | **30, 10.3 s** |
| yardstick: one block by kind, others 16 | 22 | 69, 11.9 s | 50, 10.5 s |
| the same | all | 61, 11.2 s | 47, 10.1 s |
| yardstick: one block by kind, others 64 | 22 | 69, 11.8 s | 50, 10.6 s |
| the same | all | 58, 12.7 s | 52, 13.0 s |

- *Start B:* groups of at most 256 by coupling from all steps, 16 zones. The choice of the blocks takes 28 s once. It is as fast as the block by kind (within 3 %) without naming a type.
- *Predictions:* (d) 50 iterations with the run's steps, 47 with all: right (25 to 50, at the edge); 1.11 times the best groups of 128: right (within 1.3).
- The new factor takes the groups of 256 from 70.2 s to 10.3 s. What is left of the set-up is the stores' answers in the steps (4.1 to 4.6 s of some 5 s), nearly the same in every setting.
- The run itself with its first setting needs 258 iterations on this state.

### Refused rounds in a row (`barrier/scripts/refusals.jl`, 2026-12-25)
Refusal is a little more likely after a refusal; long rows are rare.

| run | rounds | refused | after a refusal | longest row |
|---|---|---|---|---|
| H60, 40 nodes, A, B | 2 500 each | 0.062, 0.071 | 0.147, 0.113 (± 0.019) | 6, 3 |
| H60, 256 nodes, A, B | 2 500 each | 0.088, 0.095 | 0.113, 0.071 | 5, 3 |
| H53 A, H56 B, 256 nodes × 3 h | 2 500 each | 0.098, 0.098 | 0.135, 0.119 | 5, 10 |
| H61, 1 730 nodes, A, still running | 738 | 0.099 | 0.192 ± 0.035 | 8 |

Rows of five or more: none to two per run; 0.00 to 0.02 per run would be expected if rounds were independent. So there are single states from which several draws are refused.

### Memory and speed of the rounds on the CPU (2026-12-25)
The large arrays per thread are gone (per thread: answers of one step to all stores, vectors over all limits), the matrix of the year is read from one step (`Year` in `core.jl`), the work of a step with dense answers is shared by all threads, and small blocks do without calls of BLAS, which queue for one lock. The states are the same to the last bit, checked at 40, 256 and 1 730 nodes (`same.jl` of the runs folder; the last: 5 rounds from a state of H61).

| groups of up to 256, 16 zones | before | now |
|---|---|---|
| 1 730 nodes, 57 threads, seconds per round | 9.1 | 4.4 |
| 1 730 nodes, 32 threads | 9.7 | 4.5 |
| 256 nodes, 1 and 4 threads | 5.6, 2.1 | 4.9, 1.6 |
| 40 nodes, 1 and 4 threads | 0.85, 0.33 | 0.77, 0.29 |
| 1 730 nodes, 57 threads, largest memory with the choice of the blocks from all steps | 156 GB | 25 GB |

- *Hourly steps at 1 730 nodes, by proportion, not measured:* about 285 GB living, of which 113 GB dense answers of the steps with lost digits (`Cheap.Y`), 163 MB each. Their factor in twice the digits instead would take about 1 MB per step; not built.
- *A block of a ring that does not factor* got 1e-8 on its diagonal and stopped the run if that was not enough (256 nodes, groups of 256, round 17 from a state of H60). Now it gets as much as it takes. The solve of that round is given up at 400 iterations and the draw refused; the next round is normal.
- *The weight of the accept test* was added up in a variable that all threads shared. No wrong value: 6 rounds at 1 730 nodes on 57 threads and 300 repeats of the loop on 8, 32 and 57 threads equal the serial sum exactly. The runs before stand; the variable now belongs to each task.

### X34: levels of the hydrogen stores at 3-hour steps, with and without implied level limits (E77, campaign H68; stated before the data, 2026-12-25)
**Why.** The capacity scores do not see that the levels of the hydrogen stores slow down with finer steps without the random pairs: median 120 rounds at daily steps (H45), 300 at 3 hours and the same coldness per coordinate (H51), 860 at 3 hours and β (H45); with `thin=5 kw=50` 44 instead of 860 (H47) (theory/31 §31.4, from the saved runs). H45 lines 17, 18 and H47 lines 9, 10 differ only in these two options (checked: list files, and no change of `barrier/src` or `stage_c.jl` between the two commits).

**Set-up.** 40 nodes × 2 920 steps of `model40_series.h5`, near-optimal capacities solved at these steps (factor 31.8, 1.5 % of the cost), β × n / 99 645 (some 8 times colder), k 36, no pairs, two starts (centre; tilted centre from the states of A of the same arm), 2 500 rounds, every 2nd state (relaxation below 20 rounds would be missed by every 5th), blocks at most 16 with threshold 0.002 and 16 zones; without and with `thin=5 kw=50`.

**Rule** (theory/NEXT_EXPERIMENTS.md, X34). *Taken for hourly runs* if the median relaxation of the hydrogen directions (`theory/scripts/check_crowding.jl stores` with the problem file of these runs) falls at least 3 times and the 90 % quantile of the capacity scores, in seconds, rises at most 1.5 times. Then 40 × 8 760, only the better arm.

**Predictions** (theory session). Without: hydrogen median 200 to 500 rounds (70 %); with: below 80 (70 %); capacity scores within 1.3 times of each other (75 %); time per round at most 1.4 times (60 %).

**The margin of the skipping rule (after start A, 18:20; rule and predictions: theory/NEXT_EXPERIMENTS.md, end of X34).** With skipping 0.213 of the draws of start A were refused, without 0.108. 300 rounds from the last state of the arm with skipping (`barrier/scripts/thin_check.jl`, `campaigns/H68/thin_check.sbatch`):

| | `thin=5 kw=50` | `thin=6 kw=72` | predicted |
|---|---|---|---|
| solve finished, 1 to 5 limits missed | 0.143 | 0.060 | 0.10 to 0.17; 0.04 to 0.08 |
| refused in all | 0.180 | 0.097 | second at most 0.13 |
| iterations of finished solves | 166 | 164 | within 5 % |
| level limits with a variable | 0.180 | 0.198 | |

*Next margin to try:* `thin=6 kw=72` (below 0.09); it is used for hourly runs only if its capacity scores pass the rule of X34 (campaign H69, below). All four predictions hold. The runs of X34 itself keep 5 and 50.

**Solves that break off.** Start A: 43 of 2 500 without skipping, 158 with it (150 of them recognisable in the record: 51 after at most 5 iterations, 96 at the limit of 400). The larger part of these draws is refused, as the error of the solve enters the accept test. In the 600 rounds above there was one, at 400 iterations; it repeats from its kept state (`broke_z6_235.jls` in the run folder, `replay3.jl`):
- It is a matter of digits, not of patience: after 2 562 iterations the solver reports convergence, yet the log of the residual's factor is still −15.
- A move of the whole state by 1e-5 towards another state cures it (137 iterations). The smallest room of all, unserved load of 5.5e-7 MW, is not the cause: raised to 1e-3 nothing changes.
- Five steps have so few digits left that they need dense answers; in four of them the smallest room is that of a `dump_branch` limit (1.5e-5 to 3e-4 MW). *Guess, not shown:* these limits are the cause, and leaving out the implied ones (X35) would help here as well.
- The solves that end after 1 to 5 iterations did not come up again and are not explained.
- 1 730 nodes, daily steps, first 1 450 rounds of H61: 64 solves at the limit of 400; none in H60 at 40 and 256 nodes.

### Result of X34 (H68, 22:20): skipping frees the hydrogen levels, but the capacity scores pay too much
Kept states, every 2nd round; the first fifth (levels) or none (scores) left out as in the scripts; both starts together (`campaigns/H68/judge.sbatch`).

| | without | with `thin=5 kw=50` | ratio |
|---|---|---|---|
| hydrogen levels, median relaxation, rounds | 181 | 50 | 3.6 times faster (3 needed) |
| the same, 90 % | 416 | 74 | |
| capacity scores, 90 % quantile, rounds (`ends`; `lag`) | 22.8 ± 1.3; 23.2 ± 2.6 | 34.3 ± 3.9; 38.9 ± 8.4 | 1.50; 1.68 |
| seconds per round, start A; B | 4.58; 4.59 | 4.76; 6.11 | 1.04; 1.33 |
| scores, 90 % quantile, in seconds (`ends`) | 105 | 163 to 210 | **1.56 to 2.0** (1.5 allowed) |
| draws accepted, A; B | 0.892; 0.886 | 0.787; 0.779 | |

- **Not taken** with 5 and 50: the first condition holds, the second is missed, narrowly with the time of start A. The ratio of the rounds has an error of about 0.2.
- Both arms mix in the capacity scores: 1 of 209 beyond 3 errors, no contrast, from both starts. So 40 nodes at 3-hour steps and constant coldness mix with and without skipping.
- *Predictions:* hydrogen without 200 to 500 rounds: just missed (181); with below 80: right (50); scores within 1.3 times: wrong; time per round at most 1.4 times: right.
- *Next:* H69, at the end of this document.
- *Guess:* much of the loss comes from the refusals, which turn the reflected motion back; with `thin=6 kw=72` they fall from 0.18 to 0.10 (below). Whether its scores stay within 1.5 times has not been measured.

### X36: tiny rooms as a correction in the step's factor (`cg=(; tiny=true)`; theory/31 §31.17, Lemma 55; 2026-12-25, 21:00)
In a step with a pivot below 1e-9 of its diagonal the limits with several coordinates at the lost pivots, and at small pivots before them in the elimination tree, are capped until no pivot is below 1e-9; they come back exactly by Lemma 55, and the capped matrix is factored with twice the digits. **Taken after the second test (below):** `stage_c.jl tiny=auto` is on from 1 000 nodes on, `on` and `off` set it by hand; in the library it is off by default. The first test missed its rule by the letter. Off, the states are those of before to the last bit (40 and 256 nodes).

| | without | with | predicted |
|---|---|---|---|
| (a) kept solve of H68: iterations; steps with dense answers | 400, broken off; 5 | 136, finished; 0 | 130 to 160; 0: right |
| (b) 300 rounds, 3 h: solves at 400; mean iterations; refused | 1; 164.4; 0.097 | 0; 164.1; 0.063 | none; within 3 %: right |
| (c) 1 730 nodes, 100 rounds: solves at 400 | 2 | 2 | at most a quarter: wrong |
| (c) mean iterations | 39.1 | 45.2 | rule: at most +5 %; **+15 %** |
| (c) seconds per round, mean; median | 5.43; 4.17 | 3.93; 2.79 | not longer: right |
| (c) dense answers; largest memory | 6.8 GB; 19.2 GB | none; 13.7 GB | gone: right |

- The arms of (c) are separate chains, and the iterations depend on the states they pass (17 to 400 in one run). *Added after seeing them, so no part of the rule:* each of 100 rounds solved both ways from the same state: 45.2 iterations with, 46.6 without; 2 solves broken off against 9.
- Seven of the nine end after one iteration, all in rounds 69 to 80, and finish in 28 to 32 with the option. So at 1 730 nodes the class "ends after 1 to 5 iterations" comes from the old preconditioner; for H68 not checked.
- The two at 400 iterations break off with both preconditioners at the same factor: another cause, open (states `broke_on_30.jls`, `broke_on_33.jls` in the folder of X36). *Guess:* round-off in the residual; the smallest rooms there are 6e-7 MW.
- Not Lemma 55 as first planned: one ceiling for the whole step caps some 390 limits per bad step at 1 730 nodes and takes 20 s per round. Capped now: about 9 per bad step.
- Not on this path: the centres (`volumetric.jl`). Free capacities (`capacity.jl`): option `tiny` since 2026-12-26, off by default (below).
- The step with twice the digits rests on one run each (1 broken solve with it, 6 without).

**Second and last test** (rule in theory/NEXT_EXPERIMENTS.md, X36, before the data; `x36_test2.sbatch`, job 4163413): 1 730 nodes, every one of 150 rounds solved both ways from the same state; run 0 goes on with the option, run 1 without.

| | run 0: without; with | run 1: without; with | both, ratio | rule |
|---|---|---|---|---|
| iterations of all rounds / accepted rounds | 45.2; 42.5 | 46.8; 29.5 | 45.9; 36.0: **0.78** | at most 1.05: holds |
| solves not finished | 4; 3 | 42; 0 | 46; 3 | not more: holds |
| seconds / accepted round | 5.26; 3.59 | 5.89; 2.76 | 5.52; 3.17: **0.57** | at most 1.05: holds |
| separate stretches with broken solves | 3; 2 | 2; 0 | 5; 2 | reported |

- **All three points hold**, so the option is the default from 1 000 nodes on (confirmed by the theory session, theory/NEXT_EXPERIMENTS.md, X36). The threshold has no reason in the mathematics; 100 paired rounds at 40 nodes and 3 hours are to show whether it can go.
- The size of the gain comes largely from one stretch: in run 1 the chain without the option stays from round 75 on where most of its solves break off, 42 in 76 rounds; 26 of these 76 draws are accepted, 67 with the option from the same states. Run 0 alone gives 0.94 in iterations and 0.68 in seconds, and holds as well.
- Three solves of run 0 break off both ways (two at 400 iterations, one after 5): the open cause.
- *Predictions:* ratio of the iterations 0.85 to 1.00: wrong (0.78, better); unfinished at most half: right; solves at 400 the same within 1: wrong (5 without, 2 with); all three points: right.

### X34, next runs (campaign H69, E78): hourly steps, and a second margin at 3 hours; written before the data
Fixed by the theory session (theory/NEXT_EXPERIMENTS.md, X34, "Next, fixed before the data").

- **(i) 40 nodes, hourly, no skipping:** near-optimal capacities at constant coldness (`factor=95.28`, three times that of 3 hours), two starts, 2 500 rounds. Time estimated before the start: 3 times the 4.6 s per round of 3 hours, at most 1.5 times the iterations, so about 21 s per round and 15 h on 32 cores, plus some hours for the centre; far below the 7 days above which it would not be started.
- **(ii) 3 hours with `thin=6 kw=72`:** two starts, 2 500 rounds, against the runs of H68 without skipping. Rule of X34 unchanged: median relaxation of the hydrogen levels at least 3 times faster in rounds, 90 % quantile of the capacity scores at most 1.5 times slower in seconds. Seconds per round from one job on one node that runs both arms in turn, 50 rounds each (`thin_time.jl`). Second margin tried; no third at 3 hours. If the rule is met, (i) is repeated with it.
- **Mixing:** as before: at most 2 % of the scores beyond 3 errors, no contrast beyond 3, none beyond 5.
- **Predictions** (theory session): (i) refused 0.10 to 0.20 (60 %), scores 90 % quantile 20 to 40 rounds (60 %), hydrogen median 250 to 600 rounds (60 %). (ii) Refused 0.09 to 0.13 (75 %), hydrogen median 45 to 80 (70 %), scores at most 1.3 times in rounds (60 %), rule met (60 %).

### The hourly run, first attempt stopped; second attempt (campaign H71, 2026-12-26, 04:35; written before its data)
**First attempt** (H69, line 5; start A, 297 rounds, 14.5 s each; stopped, not joined with later runs):
- 0.394 of the rounds refused: 0.24 in rounds 1 to 200, 0.72 after that. No solve broke off in rounds 1 to 125, 6 in 126 to 200, 75 of 97 after that.
- *Two causes.* **k = 36 was a mistake:** taken over from 3 hours, while the formula $0.25\,m\sqrt k\,e^{-k/2}\le 0.1$, which gave every earlier k, asks for 38 at the 10.04 million limits here (0.14 at 37, 0.087 at 38). In finished solves 0.163 of the rounds had a limit below 0 (theory session). And the solves that break off: a stretch like that of run 1 of X36.
- `stage_c.jl` now warns if k is below the formula.

**Second attempt:** both starts from the beginning with k = 38 and `tiny=on`; nothing else changed (tol 0.03, no skipping).
- *Rule for `tiny=on`* (theory/NEXT_EXPERIMENTS.md, X34, commit 8ab561f, before the pair job had printed anything): 60 rounds from round 297 solved both ways, both runs together (`campaigns/H69/pair.sbatch`): solves not finished at most a quarter of those without, and seconds per accepted round at most 1.05 times. If the first fails, H71 is stopped and the check with twice the digits comes first. H71 is submitted before this is known, because its starting point takes 2.7 hours.
- *Predictions* (theory session): refused 0.09 to 0.15 (65 %); broken in at most 2 % of the rounds (55 %); scores and hydrogen as for the first attempt.

### Results of 2026-12-26, 05:10: the margin 6/72 passes at 3 hours, and `tiny=on` holds for the hourly runs
**(ii) 3 hours, `thin=6 kw=72`** (H69 lines 3 and 4, `campaigns/H69/judge.sbatch`) against the runs of H68 without skipping:

| | without | `thin=6 kw=72` | ratio | rule |
|---|---|---|---|---|
| hydrogen levels, median relaxation, rounds | 181 | 58 | 3.1 times faster | at least 3: holds, narrowly |
| the same, 90 % | 416 | 126 | 3.3 times faster | |
| capacity scores, 90 % quantile, rounds (`ends`; `lag`) | 22.8 ± 1.3; 23.2 ± 2.6 | 26.3 ± 3.4; 27.2 ± 5.1 | 1.15; 1.17 | |
| seconds per round, one node, in turn, 50 rounds each | 3.20 | 3.48 | 1.09 | |
| scores in seconds (`ends`; `lag`) | | | **1.26; 1.28** | at most 1.5: holds |
| refused, A; B | 0.108; 0.114 | 0.102; 0.107 | | |

- **Taken for hourly runs**, by the rule of X34. It mixes: 2 of 209 scores beyond 3 errors (1.0 %), none beyond 5, no contrast.
- The hydrogen ratio of 3.1 carries no error estimate; with 40 stores and two starts it could as well lie a little below 3. The seconds scattered by a third from turn to turn.
- *Predictions:* refused 0.09 to 0.13, hydrogen median 45 to 80 rounds, scores at most 1.3 times in rounds, rule met: all four right.

**`tiny=on` for the hourly runs** (`campaigns/H69/pair.sbatch`, job 4165126; two runs of 60 rounds from round 297 of the stopped run, k = 36, every round solved both ways):

| both runs together | without | with | rule |
|---|---|---|---|
| solves not finished | 46 | 0 | at most a quarter: holds |
| seconds per accepted round | 33.7 | 20.2 | ratio 0.60, at most 1.05: holds |
| accepted, of 120 | 63 | 93 | |

- So H71 goes on. The iterations stay high, 292 to 355 per accepted round.

**Next, by the plan fixed before the data:** the hourly run again with `thin=6 kw=72` (campaign H72): as H71 with k = 38 and `tiny=on`, two starts, 2 500 rounds; rule of X34 against H71.

### Result at hourly steps: the full year mixes, and the rounds hardly grow with finer steps (E78, X34 (i), H71, 2026-12-27)
40 nodes × 8 760 hours, fixed weather year, fixed near-optimal capacities, constant coldness, k = 38, no skipping, 2.57 million coordinates and 10.04 million limits; 2 500 rounds from each of two starts, A the centre, B the centre of a cost tilted along the slow contrasts. One seed per start. `campaigns/H72/judge.sbatch`, line 71.

| capacity scores, 90 % quantile of the correlation time, rounds | daily (365) | 3 hours (2 920) | hourly (8 760) |
|---|---|---|---|
| `tau=ends` | 19.1 ± 1.6 | 22.8 ± 1.3 | **24.4 ± 1.2** |
| `tau=lag` | 20.4 ± 2.6 | 23.2 ± 2.6 | **25.4 ± 4.6** |
| k | 32 | 36 | 38 |

- **Mixing shown:** `ends`: none of 209 scores beyond 3 errors, none of 22 contrasts (largest 2.1); `lag`: 1 of 209, no contrast; none beyond 5.
- **24 times the steps cost 1.28 ± 0.12 times the rounds**, as little as the grid from 40 to 1 730 nodes did (1.38 ± 0.12). As a power of T about 0.08; what is left of it, k alone may explain (theory/NEXT_EXPERIMENTS.md, X34).
- *Flat valleys* (second goal): levels of the hydrogen stores relax in a median of 272 rounds, 90 % 422 (3 hours: 181, 416): the slowest thing in the run. More likely too low than too high: a run holds about eight such times, and in H72 a record cut to eight times gives half the time (theory/NEXT_EXPERIMENTS.md, X34).
- *Cost:* 14.5 to 17.7 s per round on 32 cores, by node; 265 iterations per solve. This solver has none of `anew`, `soft`, `sums`, `split`, `zsums`, `forces`: 21 of 5 000 solves unfinished, 33 with a log factor beyond 1. Refused in all 0.124 and 0.125.
- *Predictions* (theory session): refused 0.09 to 0.15: right; scores 20 to 40 rounds: right; hydrogen 250 to 600: right; broken in at most 2 % of the rounds: right (at most 1.1 %); a limit below 0 in 0.05 to 0.09 of the rounds: right (0.073, 0.074).
- *Not shown by this:* both sizes large at once (for that X39, last section: 256 nodes × 3 h), moving capacities, other weather years.

### Skipping implied level limits at hourly steps: the rule of X34 is met (E78, H72, 2026-12-27)
As H71, with `thin=6 kw=72`; two starts, 2 500 rounds. `campaigns/H72/judge.sbatch`, line 72; seconds from `campaigns/H72/time.sbatch`. The thresholds were written down after H71 and before the judgement of H72.

| | without (H71) | `thin=6 kw=72` (H72) | ratio | rule |
|---|---|---|---|---|
| hydrogen levels, median relaxation, rounds | 272 | **42** | 6.4 times faster | at least 3: holds |
| the same, 90 % | 422 | 78 | 5.4 times faster | |
| capacity scores, 90 % quantile, rounds (`ends`; `lag`) | 24.4 ± 1.2; 25.4 ± 4.6 | 28.4 ± 2.4; 28.9 ± 3.2 | 1.16; 1.14 | |
| seconds per round, one node, in turn, 50 rounds each | 17.73 | 18.98 | 1.07 | |
| scores in seconds (`ends`; `lag`) | | | **1.25; 1.22** | at most 1.5: holds |
| refused, A; B | 0.124; 0.125 | 0.111; 0.108 | | |

- **Rule met** (with the old solver; for the present one see below). It mixes: none of 209 scores beyond 3 errors, no contrast, with both estimates.
- With skipping the hydrogen levels get no slower with finer steps: 58 rounds at 3 hours, 42 hourly; without, 181 and 272.
- *Other stores,* median, without; with: batteries 78; 58 rounds, reservoirs 57; 17, pumped storage 105; 125.
- 36 of 5 000 solves unfinished, 5 with a log factor beyond 1 (old solver, as H71).
- *Predictions* (theory session): refused 0.09 to 0.16: right; hydrogen 50 to 130 rounds: wrong, it was faster (42); at least 3 times faster: right; scores in seconds at most 1.5 times: right; rule met: right.
- *With the present solver* (`anew`, `soft`, `sums`, `split`, `zsums`, `forces`; `time.sbatch solver=now`, 50 rounds each in turn on one node): without skipping 7.67 s and 73.7 iterations per round, with 9.89 s and 82.7; ratio **1.29**. So the hourly rounds take about half the time of H71 and H72 (another node), but skipping gains less from the new solver. The scores in seconds would be 1.50 (`ends`) and 1.47 (`lag`) times those without, with an error of about 0.12: at the limit of 1.5, neither held nor missed. The verdict above stands for the solver it was measured with. Blocks chosen with the old solver were part of it, so both arms were timed again with blocks chosen anew (next point).
- *Decided* by a rule of the theory session written before that timing (ratio of the seconds per round at most 1.20: default at hourly steps; to 1.37: choice of the run): 7.50 s without, 8.21 s with, ratio **1.09** (70.6 and 66.7 iterations; 50 rounds each in turn, `time.sbatch solver=now blocks=new`). So `thin=6 kw=72` is **on by itself in `stage_c.jl` at steps of at most an hour** (`thin=auto`, with `solver=cg`). The scores in seconds are then 1.27 (`ends`) and 1.25 (`lag`) times those without.
- *Where the extra went:* 1.04 s per round to find the limits to skip (0.04 without), all else the same or less. The search walked through the year step by step, and large stores keep one or two of 17 520 limits. It now looks only at the steps with a variable, with sums over the year (`needed!` in `src/thin.jl`): 0.39 instead of 16.2 core-seconds at an hourly state, none of 10.04 million decisions different. The old way cost $T^2$ per large store, so it matters more for longer years.
- *With it, for the record* (`time_fast.txt`, same rounds): 7.50 s without, 7.23 s with, ratio **0.96**; the scores in seconds 1.12 (`ends`) times those without. The hydrogen levels cost nothing extra per round any more.

### Result of X29: the grid without clusters mixes, and the rounds hardly grow (E76, H61 and H70, 2026-12-26, 06:30)
1 730 nodes × 365 days, fixed weather year, fixed near-optimal capacities, 3.36 million coordinates, constant coldness, 2 500 rounds from each of two starts: A the centre, B the centre of a cost tilted along the slow contrasts, 12 to 28 spreads from A's mean in the seven tilted directions. One seed per start. `campaigns/H70/judge.sbatch`.

| capacity scores, 90 % quantile of the correlation time, rounds | 40 nodes | 256 nodes | 1 730 nodes | limits at 1 730 |
|---|---|---|---|---|
| `tau=ends` (decides) | 19.1 ± 1.6 | 23.6 ± 0.9 | **26.4 ± 0.5** | at most 48 compatible, above 76 fails |
| `tau=lag` (beside it) | 20.4 ± 2.6 | 24.2 ± 2.3 | **27.8 ± 2.1** | 51; 82 |
| k | 32 | 35 | 39 | |

- **Mixing shown:** 0.1 % of 7 106 scores more than 3 errors apart, none of 26 contrasts, none beyond 5 (largest 3.6).
- **Growth compatible with logarithmic growth**, both estimates: 1.38 ± 0.12 times the rounds at 43 times the nodes and 31 times the coordinates. As a power of the coordinates about 0.09.
- *Each start singly* (another solver setting, the same law): `ends` 28.3 ± 0.6 and 26.2 ± 0.6, `lag` 30.1 ± 2.5 and 28.0 ± 3.2 rounds.
- *Slowest:* the largest single time is 97 rounds with `ends` (a node price). With `lag` one hydrogen score reaches 441, the known effect of single spikes at an end of a run.
- *Flat valleys* (second goal): the slow storage patterns take 48 to 227 rounds after round 300; at 256 nodes 47 to 132. The starts agree within 1.7 errors, but B holds only some ten independent values of the two slowest.
- *Rounds:* refused 0.096 (A) and 0.079 (B); after a refusal 0.142 ± 0.019 and 0.107 ± 0.019, so k stays.
- *Time per round:* A 28.8 s with 276 iterations and 155 GB; B 3.14 s with 29 iterations and 31 GB (groups of 256, 16 zones, `tiny=on`). B: 44 minutes for the start, 2.2 hours for the rounds, on 32 cores.
- *Predictions* (theory session): 90 % quantile 25 to 40 rounds: right (26.4). Iterations 50 to 75: wrong for A (276), better for B (29).
- *Checked by the theory session* with other estimators (theory/scripts/check_x29.jl; X29 in theory/NEXT_EXPERIMENTS.md): ratio 1.34 and 1.27, distances between the starts as expected by chance. Three sizes cannot tell a logarithm from a power of about 0.09; up to N = T = 10 000 that power would add a factor of about 1.6.
- **Not shown by this:** steps finer than a day at this size, moving capacities at this size, other weather years.

### X38: coarse vectors per block and zone, against the iterations at fine steps (theory/18 §18.8; 2026-12-26, 07:15; written before the paired test)
- **Option `cg=(; split=true)`**, `stage_c.jl split=on` ("S" in the name), off by default; off, the states are the same to the last bit (40 and 256 nodes, `tiny` and `thin` on and off, 1 and 3 threads). Suite 2 879 of 2 879, then the new testset again with `thin` (295).
- One coarse vector per pair (block with at least `few` = 16 stores, zone) and step, one per zone for the stores of smaller blocks. Labels come from blocks and zones only, so the law stays. From 24 vectors on their chain is factored by `DenseRing`; the products with the steps' energies are not kept, one more solve per step and iteration replaces them.
- *First look* on the login node (8 threads, 4 to 8 rounds each, not a judgement): iterations 141 → 45 at 40 nodes and 3 hours, 241 → 70 hourly, 32 → 23 at 1 730 nodes daily; seconds per accepted round 6.4 → 3.5, 32.6 → 15.9, 8.5 → 8.2. On another state of 1 730 nodes 151 → 135 and slightly slower.
- *Test* (campaign H73, `x38.sbatch`; predictions and rule in theory/NEXT_EXPERIMENTS.md, X38): two runs each at 40 nodes hourly (50 rounds, from start A of H71) and 1 730 nodes daily (100 rounds, from the end of H70), `tiny=on` both ways. **Default** if seconds per accepted round are at most 0.8 times in the first and 1.05 in the second, with no more unfinished solves; if only the first holds, default at steps of 3 hours and finer.

**Result** (H73, 08:10; two runs together, every round solved both ways, 32 threads):

| | 40 nodes, hourly (100 rounds): without; with; ratio | 1 730 nodes, daily (200 rounds): without; with; ratio |
|---|---|---|
| iterations per accepted round | 273.9; 86.6; 0.32 | 30.9; 23.7; 0.77 |
| seconds per accepted round | 16.2; 9.76; **0.60** (0.8 allowed) | 3.42; 3.28; **0.96** (1.05 allowed) |
| solves not finished | 0; 0 | 0; **1** (not more allowed) |
| accepted | 94; 95 | 189; 189 |

- **Hourly: holds. Daily at 1 730 nodes: holds in time, missed by the letter because of one solve.** So by the rule the option is the default at steps of 3 hours and finer: `stage_c.jl split=auto`. Whether it also becomes the default at daily steps is for the theory session to judge.
- *The one solve* (run 0, round 79, 6 iterations; `runs/X38/replay.txt`): the same with the sparse factor instead of the ring, so the ring is not the cause. The solve without the option ends after 18 iterations and counts as finished, but the log of its residual's factor is −1 990 and its draw is refused too. Neither way solves that round.
- *Where the time goes, hourly with the option:* 6.8 of 9.3 s per round in the preconditioner, 4.5 of these in the coarse space.
- *Predictions* (theory session): (a) iterations 0.25 to 0.38 and seconds 0.45 to 0.75: right; (b) iterations 0.68 to 0.85 and seconds 0.85 to 1.05: right; unfinished not more: right in (a), wrong in (b).

### Memory of the capacity solver (2026-12-26)
The 122 to 153 GB of H59 and H61 are not dense answers, as we had assumed, but temporary arrays that were not yet collected: at the arrived state of 1 730 nodes daily the living data are 8.6 GB, and 83 GB were allocated and dropped per matrix, some 65 GB of them the full answers of 12 337 joint blocks (`runs/cap_tiny/count_1730.log`). No step had dense answers there. The arrays now belong to the task; results are bit-identical (40 nodes to the end, 1 730 nodes two steps). *For 3-hour steps at 1 730 nodes, by proportion, not measured:* about 70 GB living, instead of the 1 TB we had extrapolated.

`near_optimal.jl tiny=on`: the correction of X36 with columns for the capacities too, exact to 1e-6 against BigFloat in the tests. Tried on real problems: 40 nodes at factor 100, 41 265 iterations against 41 494, no solve given up against 2 (one run each); 1 730 nodes, two steps: 374 against 358; at 256 nodes daily no limit needed it. It saves no memory where no step has dense answers, so it stays off by default.

### Solves that end at a wrong answer: X40, X41 and the ring (2026-12-26)
The count of solves that break off at 400 iterations misses solves that end by their own measure at a wrong f. They show in the log factor of the accept test, which is then far from 0, and the draw is refused. The law is not touched. Start A of H71 (hourly) had 26 refusals in rounds 176 to 225 for this reason. The causes, told apart on kept states:

| cause | seen in | cure | state |
|---|---|---|---|
| what the solver carries along (A f) parts from f by round-off; one limit with a room of 1.5e-8 MW and flows of 3e5 MW was enough | H71 A, rounds 186 to 215; replayed exactly (`runs/H71/stretch`) | at the stop make it of f again, go on if it matters (`anew`) | taken (X41) |
| the threshold for `tiny` too low for large weights: the preconditioner does not see a direction | 1 730 nodes daily: `pair_on_79`, `pair_on_129` | threshold by weight (`soft`) | taken (X40) |
| the ring of a block adds the stores' own energies (1e-6) to those of a stiff step (5e13) and loses them; ends at 400 iterations | 1 730 nodes daily, rounds 113 to 120 of X40 | elimination with row sums (`sums` in `DenseRing`, theory/31 par. 31.22) | taken (X42); kept rounds: 21 to 26 iterations instead of 400 |
| the same in the chain of the coarse vectors | 40 nodes hourly: `pair_off_45` | row sums there, equal weights across stiff steps (`zsums`) | taken (X43) |

**X41** (rule and predictions of the theory session, fixed before the data; H76): every round solved both ways.

| | 40 nodes hourly, 100 rounds: without; with | 1 730 nodes daily, 300 rounds: without; with |
|---|---|---|
| log factor beyond 1 | 7; **1** (at most half allowed) | 0; **0** (not more allowed) |
| seconds per accepted round | 10.06; 9.38; **0.93** (1.05 allowed) | 3.58; 3.60; **1.006** (1.05 allowed) |
| accepted | 84; 91 | 281; 281 |

The rule holds: `stage_c.jl` has it on wherever `tiny` is on. *Predictions:* without at least 10 of 100: wrong (7); with at most 2: right; seconds at most 0.9: wrong; daily counts within 1 and seconds within 3 %: right. The one round left (`X41/dump_3/pair_off_45.jls`) breaks off with every option above alike: cause open.

**X40 (b)**, 1 730 nodes daily, 300 rounds, without; with the threshold by weight: log factor beyond 1 in 13; 8, iterations per accepted round 0.86 times, seconds 0.92 times: holds. **X40 (a)**, 40 nodes hourly, 100 rounds from round 191 of H71 A, both ways with `anew`: none; none, accepted 93; 93, seconds per accepted round 10.77; 10.72 (0.995). The rule holds in both parts: `soft` is on wherever `tiny` is. In (a) it shows only that the threshold does no harm: nothing was left to cure.

**X42** (H77), 1 730 nodes daily, both ways with `anew` and `soft`, without; with row sums:

| | 100 rounds from `pair_on_113`, inside the stretch | 300 rounds from the end of H70 |
|---|---|---|
| log factor beyond 1 | 31; **0** | 1; **0** |
| unfinished at 400 iterations | 26; **0** | 1; **0** |
| accepted | 65; 95 | 279; 280 |
| iterations | 12 397; 2 506 | 8 013; 7 631 |
| seconds per accepted round | 16.43; 3.35 | 3.38; 3.36 (**0.99**, 1.05 allowed) |

The rule holds: `sums` is always on in `stage_c.jl` (it concerns blocks of 48 stores and more). The predictions on both counts and on the seconds were right.

**X43**, the chain of the coarse vectors (`split`). `pair_off_45` (40 nodes, hourly: a hydrogen store with 1.1e-6 MW of room at one step, weight 4e13) broke off with every cure above. The chain of the coarse vectors lost the stores' own energies as the ring had. Row sums help there only if the weights of the coarse vectors are equal at both ends of a stiff step; so they are made equal there (`even!`, 10 to 14 of 8 760 steps), and the energies are made from the differences of the weights (`zsums`; theory/31 par. 31.22). That round: 60 iterations instead of 400 and a wrong answer. The small blocks stay as they are. Paired test (H78), `split` and all cures on both ways, without; with:

| | 40 nodes hourly, 100 rounds from `pair_off_45` | 1 730 nodes daily, 100 rounds from `pair_on_113` |
|---|---|---|
| unfinished or log factor beyond 1 | 3 (rounds 1, 4, 19 of the second run); **0** | 0; **0** |
| accepted | 91; 93 | 94; 94 |
| iterations | 8 478; 7 439 | 1 950; 1 950 |
| seconds per accepted round | 10.76; 9.49 (**0.88**, 1.05 allowed) | 3.20; 3.23 (**1.01**) |

The rule holds: `zsums` is on in `stage_c.jl` wherever `split` is. *Predictions:* without at least 5 hourly and at least 10 daily: wrong (3 and 0); with at most 1 and none: right; the same iterations in ordinary rounds and the seconds: right.

**X44**, a cheaper set-up of the same chain (`forces`; no cure, but it builds on `zsums`). The energies Z'FZ of a step are the changes Z asks for times the forces that are left on them after the step's answer, (gZ)'W U, in place of U'W U: gZ has a few numbers per label, U one per limit. In exact arithmetic both are the same. Every step compares the two for each label alone, U_j'W U_j against (gZ_j)'W U_j; where they differ by more than 1/(2r) of the label's own energy (r labels, median of the year; at most 0.01), it has the full products. This check is the theory session's (theory/NEXT_EXPERIMENTS.md, X44): the bound eps/2 (gZ)'W(gZ) used first does not hold the error of the step's answer. Only the preconditioner depends on it, not the law. Paired test (H81), without; with:

| | 256 nodes × 3 h, `first`, 20 rounds, 64 zones | the same from round 119 of X39 | 40 nodes hourly, 50 rounds | 1 730 nodes daily, 50 rounds |
|---|---|---|---|---|
| lost rounds | 0; 0 | 0; 0 | 0; 0 | 0; 0 |
| iterations per round | 109.9; 109.8 | 86.8; 86.8 | 73.9; 74.0 | 18.9; 18.9 |
| seconds per round | 13.65; 12.76 (**0.93**) | 11.72; 10.68 (**0.91**) | 6.07; 6.02 (**0.99**) | 2.92; 2.90 (**0.99**) |
| set-up of the chain, seconds | 3.14; 2.29 | 3.22; 2.20 | 0.34; 0.29 | 0.30; 0.26 |
| steps with the full products, last round | 1 155 of 2 920 | 705 of 2 920 | 325 of 8 760 | 19 of 365 |

The rule holds: `forces` is on in `stage_c.jl` wherever `split` is. The zones stay as X39b chose them: the two states together take 23.4 s with 64 zones, 27.7 with 128, 49.7 with 256 (`forces` on in all). The time per round of 128 zones is now the set-up (5 s, half of it for the steps that fall back) and the solves with the larger chain. *Predictions* (theory session): rule met: right; iterations within 1 %: right; 128 zones faster than 64: wrong; 256 not faster than 128: right.

*With `thin=6 kw=72` this set-up was never used* (256 nodes × 3 h, 20 rounds per arm, 32 cores): the reference energy of a chain vector was the median over the year, and with the implied limits left out most steps have none, so it was 0 and every step took the full product. Now it is the median over the steps that have energy, times their share (`usual` in `cg.jl`; the same number without `thin`). Before / after, against the arm without `thin`: steps with full products 2 920 / 913 (841), set-up 3.69 / 2.86 s (2.60), iterations 131 / 132 (99), stiff steps 95 / 95 (4.5), a round 1.34 / 1.28 times as long (14.5 against 11.3 s). What is left comes from the iterations. The law is not touched; H83 runs with the older version.

### The capacity solver at 1 730 nodes × 3 hours: trial, and ways to fewer iterations late (H82, 2026-12-27)
**Trial** (4170171, 32 cores, factor 1016, 8 steps): 74.6 GB alive, the process at most 90.8 GB; 9 to 10 iterations per solve, 0.58 s per iteration (limit set by the theory session 1.4 s), 7.5 s per step for the matrices; no solve given up, no pivot lost. With an estimate of 210 000 iterations (from H74) the whole solve takes some 40 h.

**Late solves.** At 256 nodes × 3 h (H74) the last steps take 300 to 2 000 iterations per solve, the cap. Tried: the coarse space of `cg.jl` for the levels, added to the blocks (`zones`, with labels of their own for blocks of 4 stores and more), and larger joint blocks. A sum of two positive parts, so the preconditioner stays symmetric and positive (tested). At 256 nodes × 3 h two steps from the arrived state of H74 (4170175), iterations of the first solve and seconds of the first step: | none 2 000 (cap), 530 | `zones=16` 1 380, 440 | `zones=64` 1 242, 554 | `region=8` 2 000 (cap), 637 |. At 40 nodes daily, whole runs: 4 716 iterations; `zones=16` 4 627; `region=8` 3 481. So the two sizes point to different couplings: at 40 nodes daily that of capacities between regions, at 3-hour steps that of the levels. The arrived state is the hardest one, not the bulk of a run; which options pay in the middle of the solve is still open. `zones` is off by default; a saved state goes on with other `region`, `zones`, `few`, so the long run can change over.

**What is slow there** (`slow_vectors.jl`, `runs/H82/slow`; arrived states, random right-hand side, solver's rule at 1e-3; theory/28 par. 28.7). "Held": every coordinate of the kind gets a limit 1e6 times as stiff as itself.

| | 40 nodes daily | 256 nodes × 3 h | 256 × 3 h, `zones=16` added |
|---|---|---|---|
| iterations: all free; capacities held; levels held | 76; 57; 43 | 298; 298; 22 | 178; –; – |
| Ritz values below 0.001, 0.01, 0.1 | 3, 8, 33 | 6, 21, 67 | 5, 20, 66 |
| largest Ritz value | 9.5 | 63.4 | 64.4 |
| slowest vectors | exchanges of capacity (gas) between 1 to 3 regions | levels, for some 4 days, stores against each other inside a label (one number per label and step gives 1 % of the median vector) | the same |
| another right-hand side; without the 10 slowest of a long solve; without what the stopped solve knows of them | 109; 34; 109 | 315; 315; 313 | 183; 182; 182 |

So vectors of the solve before are of no use (tried, not built). At 3 hours the slow end is not what costs: it is the large eigenvalues, up to the number of blocks, because all blocks answer one common change at once.

**Vectors from one eigenproblem per block** (Prop. 83, `local_vectors.jl`, 40 nodes daily): not passed (asked: at most 45 iterations with at most 3 vectors per block). Capacities only, energies summed over the steps: 34 vectors, 68 instead of 108 iterations. Over the whole year: 8 173 vectors below 0.01. Dropped.

**Accuracy of the solves** (`tol`, 40 nodes daily, whole runs, 56 steps and the same cost in all): 1e-5 8 973 iterations, 1e-4 6 823, 1e-3 4 716, 1e-2 2 528, 3e-2 1 759. Better solves save no steps. At 256 nodes × 3 h (`campaigns/H82/tol.sbatch`, 4170620) 1e-1 stalls near the end and 3e-2 creeps; **1e-2 arrives** at the same cost to 8 digits in the same 307 steps, with 37 003 instead of 82 642 iterations and in 5 487 instead of 11 698 s.

**The coarse space projected** (`way=projected`, `project` of `Joint`): z = y + Q (b - S y) after the blocks' answer y, as the rounds do, S y by one more solve per step with the capacities in it; solves start from Q b. Against dense matrices to 1e-12, symmetric on what the start leaves, same centre. At the arrived state of H74, iterations to an error of 0.1, 1e-2, 1e-3 (`coarse_ways.jl`; for the projected row relative to what the start leaves over): blocks 6, 172, 1 226; one label per block added 7, 81, 511; projected 2, 24, 152, largest eigenvalue 38; more labels hardly more (99: 20, 127, 37; 128: 18, 117, 37). At 40 nodes daily, whole runs at `tol=1e-2`: 2 528 iterations without, 1 728 with one label per block, 2 187 with one label for the whole grid. An application takes 8.2 ms with, 5.5 ms without (40 nodes daily, 4 threads). With the capacities held the largest eigenvalue under projection is 6.4 instead of 38 (Lemma 87: the capacities are missing in the coarse space), but the iterations fall only from 152 to 117 and by the rule from 80 to 69, so they are left out for now. Found on the way: `zones` with capped limits read past the stores (would have ended with an error; no run had met it).

Whole runs at 256 nodes × 3 h from the same start (32 cores; all at the cost 6.947218e10; `campaigns/H82/tol.sbatch`, `project.sbatch`):

| solves | coarse space | steps | iterations | seconds |
|---|---|---|---|---|
| 1e-3 (H74) | none | 307 | 82 642 | 11 698 |
| 1e-2 | none | 307 | 37 003 | 5 487 |
| 3e-2 | none | 337 | 41 643 | 7 860 |
| 1e-1 | none | 378 | 50 690 | 7 851 |
| 3e-2 | 99 labels, added | 340 | 31 730 | 6 086 |
| **1e-2** | **64 labels (one per block), projected** | **306** | **12 868** | **3 382** |
| 1e-2 | 99 labels, projected | 306 | 12 231 | 3 259 |
| 3e-2 | 64 labels, projected | 319 | 11 430 | 3 721 |
| 1e-2 | one label in all, projected | 303 | 25 690 | 6 170 |

(Several of these runs shared a node; how much that changes the seconds was not measured.) The long run at 1 730 nodes changed over to `tol=1e-2 way=projected zones=1` at its state saved at 14:27, step 290 to 295 (H82b, 4170949).

**Factors kept over several steps** (tried, not built; 40 nodes daily, `tol=1e-2 way=projected zones=1`, three runs side by side): new factors only once the solves since the last ones had taken 15 or 40 iterations more in all, products always with the present weights, flexible conjugate gradients. Same cost to 7 digits, but a step on old factors takes at least 10 iterations more (its two solves together), 24 on average:

| allowed extra iterations | steps | steps with new factors | iterations | s for matrices | s for solves |
|---|---|---|---|---|---|
| 0 | 55 | 55 | 1 728 | 8.7 | 26.1 |
| 15 | 58 | 21 | 2 611 | 3.9 | 39.6 |
| 40 | 57 | 16 | 3 109 | 3.2 | 51.6 |

New factors cost as much as 12 iterations at 256 nodes × 3 h and 13 at 1 730 nodes × 3 h, so there is nothing to gain at those sizes either (an estimate: not run there).

**Steps grow with the size**: 55, 145 and 556 at 40, 256 and 1 730 nodes daily. Tried against it, all with `tol=1e-2 way=projected zones=1` and the same cost to 7 digits (steps / iterations / seconds):

| | 40 nodes | 256 nodes | 1 730 nodes |
|---|---|---|---|
| present solver | 55 / 1 728 / 65 | 145 / 6 815 / 273 | 556 / 21 161 / 9 202 (4171185_20) |
| cooling from products 1e2 (`cool.jl`) | over 60 | 164 / 12 583 / 466 | 406 / 40 396 / 11 887 (4170956_2) |
| cooling from 1e4 | over 80 | 185 / 12 751 / 657 | 352 / 39 619 / 12 354 (4170956_3) |
| up to 3 more correctors per matrix while a solve takes at most 25 iterations, matched prices, less shedding at the start (`theory/scripts/check_steps.jl`, theory/28 par. 28.8) | can stall | 100 / 11 084 / 369 | 192 / 29 216 / 8 336 (4171185_21) |
| the same, a corrector only if it lengthens the step (draft) | 51 / 3 282 / 80 | 107 / 10 614 / 373 | 193 / 28 643 / 8 136 (4171709_2) |

(16 cores from 256 nodes on; nodes shared to different degrees, so seconds only within some 20 %.) Cooling is out. **The stall:** the second-order term of the corrector, up to -10 times the aim, makes the aim at a limit with a tiny product negative; its price then falls by a factor 20 per step and both step lengths stay 0 (40 nodes: weights down to 1e-77 after 109 steps). `weighted_centre` never takes a corrector that shortens the step. Rule for building, set before the data: fewer than 275 steps and fewer seconds than the present solver at 1 730 nodes, a difference below about 20 % is undecided and repeated on equal nodes; the last row decides. Its steps are few enough, its seconds 12 % fewer: undecided. Repeat: both side by side on one node, 16 cores each, same script (4172201, `runs/H82/draft/pair_{plain,pulled}.txt`). Rule for it, set before the data: at least 5 % fewer seconds = passed, within 5 % = no gain, more = failed. **Result: no gain, not built.**

| side by side on csp14c13 | steps | solves | iterations | seconds | matrices | solves, s |
|---|---|---|---|---|---|---|
| present solver | 556 | 1 112 | 21 161 | 8 154 | 3 773 | 3 684 |
| corrected version | 193 | 561 | 28 643 | 7 852 (3.7 % fewer) | 2 517 | 5 206 |

Same cost to 8 digits, no solve given up. A third of the steps, but the solves of the late steps take the time that the matrices save. Steps are therefore not what limits the solver at this size; cheaper late solves would be (up to 400 iterations each). The corrected version meets the costs at step 38 (699 s) and has a mean product below 10 at step 75 (1 535 s); the rest of the time goes into the last 118 steps with up to 260 iterations per solve.

**H82b, first steps** (one label per block, 430 labels): 11 instead of 23 to 24 iterations per solve, but 50 instead of 42 s per step; 95.8 GB alive. At these early steps the coarse space costs more than it saves; it is meant for the late ones.

### X39: 256 nodes × 3 hours, near-optimal capacities (H80, judged 2026-12-27)
4 482 200 coordinates, 16.7 million limits, k 39, 64 zones, two far-apart starts of 2 500 rounds (300 burn-in), a state kept every 5 rounds. **The starts agree** and the capacity scores relax as fast as with daily steps:

| | daily (256 nodes) | 3 hours |
|---|---|---|
| scores, 90 % quantile of tau, rounds, `ends` | 23.6 | **23.4 ± 0.5** |
| the same, `lag` | | 24.3 ± 1.8 |
| scores beyond 3 errors; contrasts beyond 3; any beyond 5 | | 0.2 % of 1 143; 0 of 26; 0 |

Median 15.5 rounds, largest 58 (battery n52). `lag` gives 409 for one hydrogen rating (n34) that `ends` does not single out. Hydrogen levels along their slowest direction: median 226 rounds, 90 % 430; they are the slowest thing measured. Refused 0.094 (A) and 0.106 (B); in B once 11 in a row, no other run longer than 4. Iterations per round 89 and 116, 12.6 and 16.2 s per round on 32 cores; no solve given up. Predicted were 24 to 32 rounds and 100 to 400 for hydrogen.
*Not shown:* moving capacities, 1 730 nodes at 3 hours (H82), other weather years. Verdict of the theory session by the written rule: compatible with no growth from daily to 3-hour steps (theory/NEXT_EXPERIMENTS.md, X39).

### X39c: the same with implied level limits left out, `thin=6 kw=72` (H83, judged 2026-12-28)
As X39 (H80) in everything else; rule, before the data: theory/NEXT_EXPERIMENTS.md, X39c.

| | without (H80) | with `thin` (H83) | rule |
|---|---|---|---|
| hydrogen levels along their slowest direction, median, rounds | 226 | **72** (3.1 times faster) | at most 75; between 2.7 and 3.3 times faster: undecided |
| scores, 90 % quantile of tau, rounds, `ends` (`lag`) | 23.4 ± 0.5 (24.3 ± 1.8) | **29.0 ± 0.5** (30.2 ± 2.3) | at most 28.1 at the measured 1.25 times the seconds per round; above 30.5 missed; between: time again |
| scores beyond 3 errors; contrasts beyond 3; any beyond 5 | 0.2 %; 0; 0 | 0.2 % of 1 143; 0 of 26; 0 | **met** |
| refused rounds | 0.094, 0.106 | 0.120, 0.114 | reported |
| levels, 90 % quantile: hydrogen; median: battery, pumped storage, rounds | 430 | 133; 39, 84 | reported |

- **It mixes, both starts agree.** Points 1 and 2 are both in their undecided bands.
- **`thin` stays off at 3-hour steps** (`thin=auto` acts at hourly steps only). With (1) undecided the rule asks for scores at most 1.2 times slower in seconds; 29.0 / 23.4 × 1.25 = 1.55. A new timing would have to give 0.97 seconds per round against 1 without, which no measurement was near (1.25 to 1.34), so it was not repeated. With the solve on the levels (E80) the seconds are measured anew anyway, with and without `thin`.
- Refused with a limit *without* a variable below 0: 25 and 20 of 2 500 rounds, in 17 and 13 of them only such limits. So 0.6 % of the rounds are lost through the option; the rest of the higher refusals has another cause, not looked into.
- Iterations 114 and 127 per round (89 and 116 without), no solve given up; 15.6 and 17.4 s per round.

### Capacity steps at 256 nodes: seconds (2026-12-27, trial only)
`capacity_steps.jl E68 12 data=free_256_t24.jls near=near_n256_T365_b20.9.jls factor=20.9 k=35 coordinate=mixed eps=0.05` (new option `factor`, on beta as in `near_optimal.jl`): 1 344 capacities, 560 275 coordinates; set-up 222 s; on 16 cores 25 to 29 s per step (20 + 3 rounds of 56 to 106 iterations), the jump of the centre 1 to 2 s; 3 GB. 3 000 steps with side checks every 25 are then about a day per start. Widths and stiff direction from the curvature at the centre (theory/27 par. 27.11) are awaited.

### X17 at 256 nodes: capacity steps without a learning run (H84, settings and rule, stated before the data, commit a261387 of 2026-12-27, 23:58)
**Question.** At 40 nodes (H67) the capacities mix at a fixed weather year in 12 (median) to 37 steps (90 % quantile). Does the number of steps stay the same with 1 344 capacities in place of 219, with widths and stiff direction from the solver's centre alone?

**Set-up.** 256 nodes × 365 days, k = 35, β = 8.36e-4 (factor 20.9). r = 2.93e-4 rather than 1e-3: then the capacities may waste the same energy k/β_κ = 5.5e9 EUR as in H67; with r = 1e-3 it would be 1.6e9, which on the model law runs hot (theory/27 §27.11, "256 nodes"). *That choice belongs to the ensemble and is the owner's to change.* Widths, direction and its width ρ = 0.051 from the curvature at the centre (`widths_from_curvature.jl` reads theory's file; no unit type named, no run needed). As H67 otherwise: mixed coordinate, friction 0.5, 20 + 3 rounds per step, side check every 25 steps. New: `slow=100:0.05`, the first 100 steps with ε 0.05, then 0.1. 1 500 steps from the near-optimal capacities and from 1.5 times these. A trial of 12 steps (4174576): 25 to 29 s per step on 16 cores, 84 s per side check, 0.92 of the rounds accepted, 3.4 GB. It hardly moved the capacities, so the new centre took 1 solver step; at 40 nodes with full widths it takes 27. Expected therefore 60 to 90 s per step on 32 cores, 25 to 40 h per start.

**Rule** (`campaigns/H84/judge.jl`), steps 201 to 1 500, errors from 10 batches of 130 steps:
1. squared velocity at most 1.15 in both runs (hot above);
2. difference of the starts over all capacities: rms at most 1.3 errors, at most 3 % of them beyond 3, none beyond 7;
3. the sum of each kind: the starts within 4 errors;
4. times of log κ: 90 % quantile over all capacities at most 78 steps, twice the 39 of H67 in theory's table (the growth allowed for 6 times the capacities); median from all steps at most 1.35 times that from the first half.

Three stretches of 1 300 steps out of H67 pass all four points (rms 1.13 to 1.16, 0.9 % beyond 3, largest 3.5, growth at most 1.19). *If (1) fails* after step 200: stop, and new widths from the run's own record; theory names the onshore wind widths and the second stiffest direction as the first suspects. If (2) or (4) fails with (1) right, the run goes on before anything is concluded.

*Predictions* (theory/27 §27.11): squared velocity below 1.15 (65 %); 90 % quantile 20 to 45 steps (65 %); largest contrast of gas units below 200 steps (60 %); onshore wind widths more than 1.5 times too wide (60 %).

**Stopped at step 7 (00:14), nothing judged; again as H85 with other widths, step and rule.** Theory session, from its model law and the first steps: a few wind units that visit zero have widths of up to 170 w, while the wall at zero is only about w thick. They carry nearly all the heat (v² of single capacities up to 59 with a mean of 1.12, so point 1 would have passed), and the sums of wind shift by up to 1.8 of their spreads, *in both starts alike*. In H84 the mean was 2.1 at step 6, one capacity at 87. H67 is not affected: no capacity above 1.5.

*Changes, before any data of H85:*
- Widths shortened until the spread of a capacity's own force times its width is at most 3, the stiffest direction taken out (no unit type named; some 70 of 1 344 widths, ρ 0.0489, same direction to 0.996): `curvature_256_widths_1_r0.000293_cap3.txt`.
- ε 0.07 after the 100 steps at 0.05 (0.1 before). On the model law: largest v² of a capacity 1.4, sums as with ε 0.03; times 16 (typical), 29 (90 %), 68 (99 %), sums of wind 100 to 130. Because of these slow sums 2 500 steps in place of 1 500, steps 201 to 2 500 judged, batches of 230.
- `acc=5e-2` for the solves on the way to a new centre (1e-3 before). That way is most of a step: the centre is only where the 20 discarded rounds start. First step from the same state:

| acc | solver steps | iterations | s (32 cores) | capital, steps 1 and 2 |
|---|---|---|---|---|
| 1e-3 (H84) | 63 | 5 314 | 85.8 | 4.4786e10, 4.4967e10 |
| 1e-2 | 63 | 2 600 | 48.4 | 4.4786e10, 4.4967e10 |
| 5e-2 | 65 | 1 463 | 34.9 | 4.4786e10, 4.4966e10 |

- Rule, points 1, 2 and 4 as above. Point 3: the error of a sum at least its spread times √(time / steps). New: (5) squared velocity of every capacity at most 3, at most 1 % of them above 2; (6) prices too high by at most 2 % of the capital cost in every kind and run (side checks from step 201 on): an error both starts share is invisible to points 1 to 4. A pass in (4) means "at most doubled", not "no growth". H67 passes all six (`campaigns/H85/judge.jl`, steps 701 to 3 000: largest v² of a capacity 1.5, prices at most 1.1 %).

**H85 stopped too (step 103, 02:00), before any judged step; again as H86.** The mean squared velocity settled at 1.14 and 1.16, but five onshore wind units (1, 11, 29, 33, 142) stayed at 16 to 40 in both runs. *Cause* (theory session, from the records): away from zero the pull on them (force times width) is constant at −61 to −72, spread 1, just −D/w. They earn 1 to 5 % of their capital cost, so their law is an exponential of mean w = 34 MW, and their widths of 2 200 to 2 500 MW were 35 times too large. The model law had taken the net cost of every capacity as zero at the solver's centre; wrong where a capacity is held there by its own lower wall. The centre knows the missing part, so no learning run is needed.

*New widths* (`curvature_256_widths_1_r0.000293_net.txt`, ρ 0.0511). Against the real spreads of H67 at 40 nodes the same recipe is within a factor of 1.5 for 98 % of the capacities, within 2 for all. New before every such campaign: `check_widths.jl`, the widths against recorded forces.

| widths | records | largest spread of the pull | capacities with mean or spread above 5 |
|---|---|---|---|
| H67 | H67 | 3.1 | 0 of 219 |
| H84 | H85 | 100 | 88 of 1 344 |
| H85 | H85 | 47 | 81 |
| **H86** | H85 | 8.8 | 14 |

(The records of H85 are from hot runs, so the last line is rather too high.) *H86:* ε 0.05 for 100 steps, then 0.1, 1 500 steps, the two starts of H84, solves at 5e-2, rule in all six points as for H85 with steps 201 to 1 500 judged. A look at the single capacities at about step 150, outside the rule.

*Predictions* (theory session, before the data): no capacity above 3 (85 %); mean squared velocity 0.95 to 1.05 (80 %); 90 % quantile 15 to 40 steps (70 %); widths within a factor of 2 of the run's spreads for at least 90 % of the capacities (75 %); all six points (60 %).

*Fallback, fixed before any data of H86* (theory session): on the model law ε 0.1 is calm (largest v² of a capacity 1.08) but 0.13 is too hot, so there is little margin. If a capacity stays above about 3 around steps 150 to 200: on with ε 0.07 from there, same widths (`go=`), judged from 200 steps after the change; the model then gives a 90 % quantile of 27 steps in place of 19. First suspects: solar 247, 165, 29 and 8, onshore wind 242, gas units near zero.

**Result (H86, 2026-12-29): all six points hold. At a fixed weather year the capacities mix at 256 nodes, in no more steps than at 40.** Steps 201 to 1 500 of two starts, the near-optimal capacities and 1.5 times these; `campaigns/H86/judge.jl`.

| point | seen (two starts) | allowed |
|---|---|---|
| 1. squared velocity | 0.995, 0.997 | 1.15 |
| 2. starts, all 1 344 capacities | rms 1.14; 0.82 % beyond 3 errors; largest 3.8 | 1.3; 3 %; 7 |
| 3. sums per kind, in errors | −1.7 to 2.5 | 4 |
| 4. times of log κ, 90 % quantile; growth of the median | 27.9, 26.6 steps; 1.08, 1.07 | 78; 1.35 |
| 5. squared velocity of a capacity | largest 1.71, none above 2 | 3; 1 % above 2 |
| 6. prices too high, % of the capital cost | at most 0.46 (gas), others 0.31 | 2 |

Median time 11.6 steps (H67 at 40 nodes: 12; 90 % quantile 39). Slowest sums: gas 94 steps in one start and 11 in the other, batteries 26 and 39. Widths 0.84 to 1.05 of the run's own spreads (median per kind), from the solver's centre alone. Cost: 65 s per step on 32 cores (34 to 39 s for the centre, 25 s for 23 rounds). All of theory's predictions hold. *Not shown:* full time resolution (daily steps here), sizes beyond 256, and point 4 says "at most doubled", not "no growth".

### One iteration of the round's solver on a GPU (E79, X45, 2026-12-28)
**Question, rule and theory's predictions:** theory/NEXT_EXPERIMENTS.md, X45. Libraries before own kernels (the user). Code: `gpu_trial/` with a project of its own (CUDA.jl 6.5.1, CUDSS.jl 1.0.0), nothing else touched. State: 256 nodes × 3 h (last record of H80 A), 2 920 steps, 240 coarse vectors, without `thin`, 1 739 steps with capped limits (`tiny`). One H100 (job 4179672) against 32 cores (4179597).

| version | product + vectors | steps | blocks | coarse chain | whole iteration, ms | factor |
|---|---|---|---|---|---|---|
| CPU, 32 cores | 26.8 | – | – | 46.4 with the second step solve | 95.1 | 1 |
| own kernels, triangular solves | 1.50 | 5.59 | 1.07 | 7.60 | 15.6 | 6.1 |
| **libraries for every part**: cuSPARSE, cuDSS, cuBLAS gemv with inverses | 1.65 | 6.60 | 1.08 | 3.00 | 12.0 | **7.9** |
| cuDSS and cuBLAS (coarse chain), the rest own | 1.50 | 6.56 | 0.61 | 2.99 | 11.5 | 8.3 |
| cuBLAS (coarse chain), the rest own | 1.53 | 5.60 | 0.62 | 3.00 | 10.6 | **9.0** |

(cuBLAS trsm for the chains: 5.8; own kernels with inverses: 7.8.) The CPU's node was shared; with its earlier time of 87 ms the factors are 7.3 and 8.2. **Verdict: between 5 and 10 either way, so name the slowest part, then decide.**

- **Slowest: the three solves with the steps' factors**, half of an iteration. Probably the sequential depth of the triangular solves (tree of height 75), not measured on its own. The coarse chain (3 ms) is at the limit of the card's memory traffic.
- **Checks.** Product equal to round-off. Preconditioner: z·R agrees to 1e-11 to 3e-8; the differences sit in soft stores and in steps with small pivots, where the CPU itself is off (stores compared at 256 bits: GPU 1e-8 to 3e-7, CPU 1e-3). *88 iterations on the CPU and in every version.*
- **cuDSS holds up:** all 2 920 steps in one batch, no NaN in 200 repeats, 1.66 ms per solve; batches of 128 take 9.8 ms. The capped matrices with the correction around the solve needed nothing more; twice the digits were not missed. New factors for all steps in 6.8 ms (CPU 160 ms).
- **Whole solve:** 0.95 to 1.07 s against about 8.4 s. But the set-up is still made on the CPU: 2.75 s, 2.5 of it for the coarse chain, plus 6 s for the inverses. *A round gains only once the set-up runs on the GPU too.*
- **Memory:** 7.7 GB, with libraries 9.5. Extrapolated to 1 730 nodes hourly: about 63 GB with groups of 16 stores and 240 coarse vectors, so just within one card of 80 GB; groups of 256 stores would take some 200 GB for the blocks alone. Not measured.

*Predictions.* Theory: product 20 to 60 times (18, just wrong), preconditioner 8 to 25 (7.3, just wrong), at least 10 in all (wrong), slowest part, memory and iterations right. Implementing session: product wrong, preconditioner 5 to 12 right, slowest part right, at least 10 (40 %) wrong, iterations right.

### The solve on the levels alone as an option of the sampler (E80, X46; rule stated before the build, 2026-12-28)
**Source.** Lemma 112 (theory/NEXT_EXPERIMENTS.md, X46): after the coarse start the residual in the steps' own coordinates is zero and stays so; the conjugate gradients can run on the levels, with two solves per step and iteration instead of three and no product with M. In theory's test (one round, 256 nodes × 3 h) 88 iterations as before and 5.2 s in place of 9.4 s, with the coarse chain's factors in single precision and one repair step at the end.

**Build.** An option `levels` in `cg.jl`; everything else in the round stays, above all its test, which uses the true residual of the answer: the law does not depend on how exact the solve is. Today's solver stays and takes over where the option does not apply or does not finish.

**Runs.** Pairs from the same saved states with the same random numbers, the two solvers in turn on one node: 40 nodes hourly (with `thin=6 kw=72`), 256 nodes daily and × 3 h (with and without `thin`), 1 730 nodes daily; at least 30 rounds each, 100 at 40 nodes.

**Rule.** The option becomes the default of `stage_c.jl` where, at every size: mean iterations at most 5 % above today's; refused rounds at most 2 percentage points more, or within 2 standard errors; no round lost for want of an answer that today's solver finds; time per round at most 0.85 of today's. A size that misses only the time keeps today's solver. Beforehand the full test suite, and on small problems the same answer as today's solver within the tolerance. Running campaigns keep the code they started with.

**Result of the first build** (ea67bfe, 2026-12-28; jobs 4179849, 4179866; levels against today, same rounds):

| task | rounds | iterations | seconds per round | refused, today / levels | started again, rounds | left to today's solver |
|---|---|---|---|---|---|---|
| 0: 40 nodes hourly, `thin`, H72 A | 100 | **1.091** | 0.824 | 3 / 3 | 6 | 1 |
| 1: the same, hard state pair_off_45 | 100 | 1.031 | 0.775 | 10 / 10 | 17 | 0 |
| 2: 256 daily, solver as recorded (no coarse chain) | 100 | 1.046 | 0.496 | 15 / 14 | 24 further starts in all | 0 |
| 3: 256 daily, all present options | 100 | 1.001 | 0.674 | 10 / 10 | 0 | 0 |
| 4: 256 × 3 h | 60 | 1.002 | 0.591 | 3 / 4 | 1 | 0 |
| 5: 256 × 3 h, `thin` | 60 | 1.009 | 0.592 | 8 / 6 | 2 | 0 |
| 7: 1 730 daily, all present options, hard state | 40 | 1.022 | 0.851 | same | – | 0 |
| 8: 1 730 daily, present defaults, H70 B | 40 | 1.014 | 0.812 | 3 / 3 | 5 | 0 |
| 9: 1 730 daily, present defaults, hard state | 40 | 1.011 | 0.840 | 2 / 2 | 4 | 0 |
| 6: 1 730 daily, solver as recorded in H70 (no `soft`, `anew`, row sums; no longer in use) | 40 | 1.844 | 1.440 | one fewer with levels | 41 further starts in all | 18 |

Tasks 8 and 9 were added after the first rounds of 6, which has a solver setting no longer in use. A test job of the theory session shared the node of 6 and 7 for their first minutes.

**Verdict as the rule stands: not the default yet.** At 40 nodes hourly the iterations are 9.1 % above today's (5 % allowed). Nearly all of it comes from rounds 79 (96 → 282) and 81 (92 → 492, left to today's solver). No round was lost in any task. Every other point is met at every size in use, except the time of task 7 (0.851 against 0.85). The theory session first suspected the recursion for S times the direction; making the product anew did not help (1.098 against 1.043 times today's iterations over 20 rounds). Now the coarse chain in single precision is the main suspect: put into today's solver alone it breaks rounds at 40 nodes hourly too (theory/33 §33.4 to 33.6). It stays out of today's solver. When a cure is built, all tasks in use are run again **with new seeds** and judged by the same rule.

**Cause and second build** (2026-12-28). Only the coarse chain in single precision broke the rounds: on the state of round 81, four runs with the noise changed by 1e-13, today's solver took 91, 92, 92, 91 iterations, the first build 97, 174, 191, 96, the same with that chain in double 91, 92, 91, 91 (theory session, job 4180772). The chain is now solved in the *difference form* (`DiffRing` in `cg.jl`; theory/33 §33.4): matrices in single, vectors in double, no triangular solves. Built from the factors in double, no second copy of the matrices. Against BigFloat with ties of 1e8 to 1e12 beside own energies of 1e-6 its error is of the size of the factors in double. On the seeds of the first pairs (theory's prototype): iterations 1.001 to 1.028, seconds 0.42 to 0.86 of today's.

**Second pairs, stated before the data:** all tasks with new seeds (`B=900`), the same rule. Tasks 0 to 5, 8 and 9 decide; 6 (a setting no longer in use) and 7 (`split` at daily steps, not the default) are run for information. A size whose time alone misses keeps today's solver, as the rule says: with 1 730 nodes daily at 0.86 in the prototype that may happen there.

**Result of the second pairs** (c02b9f4, 2026-12-28, job 4181451; levels against today, same rounds):

| task | rounds | iterations | seconds per round | refused, today / levels | started again |
|---|---|---|---|---|---|
| 0: 40 nodes hourly, `thin`, H72 A | 100 | 1.019 | 0.494 | 10 / 10 | 20 |
| 1: the same, hard state | 100 | 1.027 | 0.510 | 10 / 10 | 34 |
| 2: 256 daily, solver as recorded | 100 | 1.036 | 0.478 | 9 / 9 | 20 |
| 3: 256 daily, all present options | 100 | 1.000 | 0.636 | 10 / 10 | 0 |
| 4: 256 × 3 h | 60 | 1.000 | 0.581 | 6 / 5 | 0 |
| 5: 256 × 3 h, `thin` | 60 | 1.006 | 0.613 | 2 / 2 | 4 |
| 8: 1 730 daily, H70 B | 40 | 1.012 | 0.815 | 2 / 2 | 3 |
| 9: 1 730 daily, hard state | 40 | 1.021 | 0.836 | 2 / 2 | 7 |
| 7 (information): 1 730 daily with `split`, hard state | 40 | 1.009 | 0.869 | same | – |
| 6 (information): 1 730 daily, a setting no longer in use | 40 | 1.357 | 1.055 | same | – |

In the deciding tasks no round was left to today's solver and none had a log factor beyond 1. **The rule is met at every size: `levels` is the default of `stage_c.jl`** (`levels=auto`: on wherever `tiny` is on, an error without it). At 40 nodes hourly a round takes half the time. Not covered: 1 730 nodes at steps of 3 hours or finer, where no state exists yet (H87b).
Seen on the way: single answers lie up to 10 tol from today's (task 0: 9.6, one round's log factor −0.63 against 0.02); such rounds are judged by the test like any other.

### Labels of their own for a few stores in the solver's coarse space (E82, X48; rule stated before the data, 2026-12-28)
**Source.** Theory session (theory/33 §33.7): the slow directions of the solve always need the same few stores, though at changing steps. A label of their own in the coarse space for the first $M$ of them took 0.63 ($M=16$) and 0.26 ($M=32$) of the iterations at 40 nodes hourly, 0.79 and 0.69 at 256 nodes × 3 h, in rounds of one state each; with them a quarter of the zones was enough.

**Build.** `alone` in `cg.jl` (which stores), `slow_stores` (learns them in 4 rounds with the blocks chosen: shares of the stores in the slow Ritz vectors), option `single=M` in `stage_c.jl`: learned once in the settling, saved in the record, then fixed. Off by default. No unit type is named. The law does not depend on it: the coarse space is part of the preconditioner and made of the variables rho and fixed data.

**Runs** (H89, `scripts/pair_own.jl`): the same 60 rounds, with the same random numbers, by today's coarse space, $M=16$, $M=32$ and a quarter of the zones with $M=64$; 40 nodes hourly from the last states of H72 A and B, 256 nodes × 3 h from those of H80 A (blocks chosen anew) and B (blocks as recorded). Then the first state of 1 730 nodes × 3 h (H87b), 20 rounds.

**Rule** (X48). A way becomes the default if in all four tasks: seconds per round at most 0.85 of today's; refused rounds at most 2 points more, or within 2 standard errors; no answer lost (no round more left to the solver on all coordinates). Seconds count on 32 cores here; the card is timed separately. If several ways pass: the one with the smallest mean of the four ratios of seconds. Whether the list still serves after 1 000 rounds is checked in the first long run with it (iterations of the last 100 rounds at most 1.15 times those of the first 100).
*Predictions of the theory session:* 40 hourly $M=16$ 0.55 to 0.75, $M=32$ 0.2 to 0.4 of the iterations; 256 × 3 h $M=32$ 0.6 to 0.8.

**Correction, 2026-12-28, 15:10.** The first submission of H89 (4182285) ran with `tiny=off`, the default of `stage_c.jl` below 1 000 nodes; the chains at 3 hours and finer (H72, H80, H83) and all pairs of E80 at these steps had `tiny=on`. It is replaced by a second one with `tiny=on` and new seeds, same rule; the first is information only. By then its first rounds had been seen (40 hourly: 83 iterations, 44 with $M=16$, 29 with $M=32$ in one round). It also showed that `levels` without `tiny` at 256 nodes × 3 h starts again in every round and, with blocks chosen anew, kept no round of four to learn from (probably all left to today's solver). E80 had not tested that combination, but the default set there allowed it: `levels` now needs `tiny`. *Reason* (theory/33 §33.5, Lemma 113; for this case not measured): on the levels a step's factor is the matrix itself and not only a preconditioner, so a limit with a far too heavy weight, which `tiny` takes out and carries exactly, spoils the product with S. No campaign had started with that default.

**Result** (4182358, 5661a68 with `tiny=on`, 60 rounds each; iterations and seconds per round over today's):

| | today (zones), iterations, s | $M=16$ | $M=32$ | a quarter of the zones, $M=64$ | refused: today, 16, 32, quarter |
|---|---|---|---|---|---|
| 40 hourly, H72 A | 16; 81.0; 3.57 | 0.54, 0.73 | 0.32, 0.60 | 0.26, **0.52** | 10, 9, 10, 9 |
| 40 hourly, H72 B | 16; 73.5; 3.32 | 0.59, 0.78 | 0.28, 0.61 | 0.25, **0.56** | 1, 2, 1, 1 |
| 256 × 3 h, H80 A, new blocks | 64; 124.3; 7.42 | 0.39, 0.76 | 0.32, 0.74 | 0.43, **0.52** | 6, 5, 4, 4 |
| 256 × 3 h, H80 B, recorded blocks | 64; 119.9; 7.39 | 0.47, 0.83 | 0.33, 0.78 | 0.60, **0.57** | 4, 4, 4, 5 |
| mean of the seconds | | 0.78 | 0.68 | **0.54** | |

No round was left to today's solver, no log factor beyond 1; further starts not more than today's. **All three ways meet the rule; the smallest mean has a quarter of the zones with $M=64$: this is the default** (`single=auto`: 64 with `blocks=coupling`, `split` and `levels`; `zones` stays an argument: 4 at 40 nodes, 16 at 256). At 256 nodes the gain is in the set-up and in the coarse chain (163 vectors in place of 228 or 240).
*Theory's predictions:* 40 hourly $M=16$ 0.54 and 0.59 (0.55 to 0.75: one just below, one right), $M=32$ 0.32 and 0.28 (right); 256 × 3 h $M=32$ 0.32 and 0.33 (0.6 to 0.8: better).
Together with E80 a round at 40 nodes hourly takes about a quarter of the time of this morning (0.49 × 0.54), at 256 × 3 h about a third (0.58 × 0.54), products of ratios from different states. *Open:* does the list still serve after 1 000 rounds; the count at 1 730 × 3 h; the card.

### A coarse space in the solves of the search for the centre (E83, theory/33 §33.10; 2026-12-28)
**Occasion.** The first start at 1 730 nodes × 3 hours (H87b) spends hours in the last steps before the plain centre, 300 s per step: the solves had blocks of four neighbouring nodes and no coarse space.

**Build** (`Picking` in `volumetric.jl`, `centre_start(...; zones)`; `stage_c.jl` uses the zones of the rounds where `split` is on, `search=hops` is the old way). Zones from the first step on; the first time that a solve needs more than 30 iterations, and once more at the plain centre for the passes, blocks by coupling (at most 100 steps of the year, a stride that meets every hour of the day) and 64 labels of their own from the slow directions of one solve with a random right side. A solve ends after 2 quiet iterations in place of 5. The preconditioner does not change the centre, and the start is no part of the chain's law.

**Check.** The slowest direction equals that of the dense matrix at the small system; the same centre to 1e-5 there; threads change nothing. Suite 28 of 28.

**Result** (`scripts/search_test.jl`, job 4183558, 32 cores, whole search with 8 passes, 5 % solves; this run looked at strides that miss some hours of the day, changed since):

| | steps | iterations | largest solve in the passes | seconds |
|---|---|---|---|---|
| 256 nodes daily, before | 94 | 4 115 | 95 | 80 |
| 16 zones | 83 | **710** | 5 | 54 |
| 40 nodes hourly, before | 122 | 36 511 | 1 000 | 3 616 |
| 4 zones | 101 | **999** | 8 | 315 |
| 1 730 nodes daily, before | 168 | 14 779 | 382 | 1 240 |
| 16 zones | 148 | **1 538** | 18 | 502 |
| 64 zones | 146 | 1 405 | 15 | 586 |
| 256 nodes × 3 h, before | 148 | 44 939 | 1 000 | 3 567 |
| 16 zones | 123 | **2 095** | 50 | 634 |

The choice made at the plain centre serves to the end of the passes, so it is not repeated there. The centres of both ways agree to 0.3 % in the distances to the limits (1 % to 99 % of them, 256 nodes daily). At 1 730 nodes daily they agree to 0.3 %, too; at 40 nodes hourly the ratios are 0.9924 to 1.0075, at 256 × 3 h 0.9896 to 1.0102. The old way gave up 7 and 4 solves there. With one pass the theory session measured 230 instead of 1 700 s at 40 nodes hourly and 371 instead of 1 911 s at 256 × 3 h, distances within 2 % (theory/33 §33.10). Now the matrices take longer than the solves; more solves per matrix halve the steps of the first pass, but save nothing on 32 cores (theory/33 §33.13), so they are an option for the card only.
