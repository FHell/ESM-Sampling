# Theory: can the dispatch be sampled in $TN\log TN$?

**New here? Start with [HANDOVER.md](HANDOVER.md)**: how firm the results are, the open problems by importance, ideas that failed. **To set up experiments: [NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md)**: approaches ranked, what to measure, predictions and rules.

Running notes, started 2026-12-22. Question of the project owner: there are proofs of $n\log n$ sampling for other systems; can they be extended to this one, or can another approach show that kind of scaling?
Working notes, not a description of the system (that is `docs/system/`). Papers: [../literature/](../literature/README.md).

| note | content |
|---|---|
| [01_subspace_gibbs.md](01_subspace_gibbs.md) | **Theorem 1** (new, proved here): entropy contraction of Gibbs steps along arbitrary overlapping directions, with the constant of a multilevel preconditioner. Corollaries for exchanges in space and time. A bound from below that also holds with hard walls |
| [02_hard_walls.md](02_hard_walls.md) | hard walls without a condition number: one conservation law by coupling; **Theorem 2** (a combination of known results): loss-free transport networks with storage, by strongly log-concave distributions. Where it fails |
| [03_certificate.md](03_certificate.md) | Theorem 1 as a computation: predicts the mixing of a move set before it is built. Comparison with the measured arms, scaling of the families, and **the loop flows** |
| [04_open.md](04_open.md) | what stands between these results and the real target, and other open problems |
| [05_joint_exchanges.md](05_joint_exchanges.md) | Kirchhoff's voltage law: when pair exchanges are slow (a formula), joint exchanges that hold the binding lines, **Theorem 3** ($n\log n$ at low temperature with hard walls, voltage law and losses), **Theorem 6** (the choice of basis that removes the network from the bound), a test on the extracted grids |
| [06_near_degenerate.md](06_near_degenerate.md) | steps near a change of basis: a counterexample for the simplex basis; **Theorem 5** (one balance with hard walls, any capacities, at the limit: four sweeps); **adaptive bases** |
| [07_dump_exchange.md](07_dump_exchange.md) | a prediction for the slow cost at 76 nodes (links behind tight lines, few steps), and the definition of the joint exchange to build |
| [08_full_model.md](08_full_model.md) | **the full dispatch as one linear program**: **Theorems 7, 8** ($n\log^2n$ draws with hard limits, voltage law, links, lossy stores, if the density vanishes at the limits), **Theorem 9** (without that, $n^{3/2}$ draws are needed for some linear programs), cost per round |
| [09_stores.md](09_stores.md) | why pairs in time stall at 76 nodes (**a prediction, written before the measurement**), the joint move with the stores, how often condition (M) holds |
| [10_beyond_lines.md](10_beyond_lines.md) | is the counterexample sparse (**Prop. 7**), do larger blocks help (**Theorem 10**), whole levels of directions at once along an elimination tree (**Theorem 11**), everything at once; $b$, $\beta$ and the counts on the real networks; what the factor means for capacities and weather |
| [11_weights.md](11_weights.md) | **is the factor at the limits needed? (not shown; at 40 nodes only for the level of the hydro stores)**; why $b=2$ on level limits pins the stores, one weight per limit (**corollary of Theorem 7**), prediction for and objections to the test E51 |
| [12_sparsity.md](12_sparsity.md) | **capacities as variables**: each is a hub over all time steps, so the structure is not a plain space-time grid; what survives (**Prop. 9**, elimination) and what the hub does to mixing (**Prop. 10**, following with weights) |
| [13_line_expansion.md](13_line_expansion.md) | **line expansion**: with fixed impedances as in 12; with impedances that follow the capacity the dispatch keeps its structure, the capacities can have several optima (**Prop. 11**, a triangle), on the 40-node grid only one was found; where PyPSA's iteration stops; what freezing the impedances costs |
| [14_capacity_chain.md](14_capacity_chain.md) | **mixing of the capacities' Langevin step**: two temperatures, one cost; relaxation time without $T$ for a convex cost (**Theorem 12**); the lag of the dispatch exactly (**Prop. 12**), why it has to follow; scores with less noise |
| [15_lag_theorem.md](15_lag_theorem.md) | **how many sweeps per capacity step** (**Theorem 13**: discrete steps, kinks, explicit constants) and **the score along the response** (**Prop. 14**: unbiased, never noisier, a by-product of exact line draws); its noise at 40 nodes |
| [16_optimiser.md](16_optimiser.md) | **the same machinery as an optimiser for capacity expansion**: proven gap $n/\beta$ (**Prop. 15**), check on one node, operations against a factorisation, existing specialised solvers |
| [17_choice_of_k.md](17_choice_of_k.md) | **how large must $k$ be**: for linear observables a fixed $k>8$ is enough at every size (**Prop. 16**), $k\le4$ can cost a power; how to tell this from slowness of the grid itself |
| [18_reach.md](18_reach.md) | **far followers**: a preconditioner for the whole year with a proved bound (**Prop. 17**), 45 iterations at 256 nodes; the far part of the directions has small rank per region; sketch of cheap exact draws; groups by coupling, zones, and for fine time steps **one coarse vector per group and zone** (**Prop. 61**: 244 → 41 iterations at hourly steps) |
| [19_solver_ideas.md](19_solver_ideas.md) | **what interior-point solvers teach the sampler**: one trajectory for all coordinates per round (**Prop. 18**: exact, with bounded frequencies), number of solves like $n^{1/4}$, toy grid up to 1 024 nodes; starting states, capacities, cuts; what theory can do next |
| [20_trajectory_theorem.md](20_trajectory_theorem.md) | **Theorem 14**: a round by one trajectory in $\tilde O(n^{1/4})$ solves, for every polytope; with $b>0$ $\tilde O(n^{1/4}\max(1,1/b))$ solves per independent sample. **What a solve costs; which moves suit a GPU** |
| [21_one_store.md](21_one_store.md) | **Theorem 15**: one store at the present density ($b=0$), rounds independent of $T$ and of the store's size (constant price, free ends; other prices computed; the cyclic year is open); uniform pairs are not always enough; a draw of a store's whole path |
| [22_gaussian_rounds.md](22_gaussian_rounds.md) | **Theorem 16**: another law for the auxiliary variables makes the second step of a round exactly Gaussian: **one solve per round** for the present density, no trajectory, no directions; reflections; inexact solves kept exact (Prop. 19); the kink of the form without burning (Prop. 18); tests on networks over time and of the cheap solver up to 4 096 nodes; the budget at $N=T=10\,000$. Refereed: reviews/06 |
| [23_prices.md](23_prices.md) | **Prop. 20**: the solve of a round gives a price for every limit; their sums are quiet scores for all capacities at once, also scarce ones; a bound on the distance to the optimum for free; the capacity step with momentum |
| [24_memory.md](24_memory.md) | **Theorem 21**: at the present density the number of rounds is bounded independently of $T$ if the stores forget within a window; memory of one store computed |
| [25_same_numbers.md](25_same_numbers.md) | two chains with the same random numbers meet in every coordinate, by $e$ in 30 to 50 rounds on the toy networks; a test of mixing without statistics; on the real 40 nodes they meet (H46). **Prop. 25:** the same pairs give the correlations of every quantity, whether they meet or not; growth with size from a few hundred rounds (X20) |
| [26_skipping_walls.md](26_skipping_walls.md) | **Prop. 22**: walls of the stores that the other auxiliary variables imply need no variable; exact, never slower. The last quantity that grew with the length of the year no longer does. **Prop. 23**: a bound without $T$ and $E$ for a store with a fixed pattern |
| [27_long_capacity_steps.md](27_long_capacity_steps.md) | **capacities at their own temperature by few long steps**: 100 to 500 rounds per independent state on toys, independent of the ratio of the temperatures; checked against a known law; the steep wall that limits the step, and a free alarm for it; on the real grid the prices need some 20 discarded rounds, and a constant price error, which no check inside the chain sees, equals wrong capital costs (Prop. 33); near zero the law goes like $\kappa^{rT}$ (Prop. 34), so the steps go in $\log\kappa$ |
| [28_capacity_solver.md](28_capacity_solver.md) | **free capacities without a dense border**: a tile's capacities and store levels in one block, 11 to 16 iterations per solve on toys up to 256 nodes (Prop. 24: a bound without $T$); near-optimal capacities in minutes instead of a linear program (X19); dearer the colder |
| [29_price_function.md](29_price_function.md) | **the dispatch without mixing**: one convex problem gives means, spreads and prices of the dispatch to a few percent on toys (**Prop. 26**: two-sided bound, convex), and centres with random weights give independent draws with a known density (**Prop. 27**) in 4 to 7 solver steps; also of capacities and dispatch together, 100 to 160 solver iterations each from 25 to 256 nodes. **Prop. 28** (§29.8): a family of weights between volumetric centre and largest ellipsoid; exponent 0.35 removes most of the error of the total cost, exponent 1 gives the averages of capacities much hotter than the dispatch. **Prop. 29** (§29.9): the mean *is* a centre, with weights price × mean distance; mean cost minus dual value is exactly $n$. On the real 40 nodes the centre is a good start (0.1 to 1.6 spreads off in slow contrasts), no check; the draws there have store contrasts and spreads right but need about 50 rounds for the total cost (X22): starts, not a replacement of mixing. §29.10: the same for stores that cannot charge and release at once |
| [30_current_sampler.md](30_current_sampler.md) | **the theory of the sampler as it runs, in one place**: target, one round, proof that it is exact (**Theorem 30**), what is proved and what is measured about its speed, cost, size of the full European grid by count, and why $\beta$ has to grow with the size (**Prop. 31**) |
| [31_crowding.md](31_crowding.md) | **how many limits move together**: rounds at the flat density bounded by one number, the crowding of the limits (Theorems 35 to 37: one balance, trees, one store with any prices); measured on the real runs, where it tells slow from fast; hydrogen levels slow down at finer steps, and the cure; on grids with loops it can grow with the size (**Prop. 40**), on ours it does not; **Theorems 41, 43**: the law splits in one step into Gaussians cut by the limits, and small groups of near limits suffice, no tilted laws (refereed, [reviews/13](reviews/13_near_limits.md)); §31.17, **Lemma 55**: limits with almost no room cost no digits if they come in as a small correction; §31.18, **Props. 56, 57**: one store followed along the year, no groups or rare states, one computable number per scale; §31.19, **Props. 58, 59**: for all stores and the grid an exact balance along the year without any factor per step; what it pays for is proved for special shapes only; a first conjecture for the rest was refuted (free metric); §31.23, **Props. 63, 64**: in a metric that fades at the walls the wall terms and the linear costs are gone; what is left is an inequality in one variable and the crowding in the local metric at rare states; **Lemma 65, Prop. 66**: the same without curvature, one computable condition per limit, sharp (4) for intervals, simplices and products |

## Verdict (2026-12-23)

**Can the $n\log n$ proofs be extended to the full dispatch? In the number of draws yes, up to one more logarithm, if the ensemble is changed slightly: its density has to vanish at the limits. For the present ensemble, flat up to the limits, only partly.** Fixed weather and capacities throughout (capacities as variables: 12).

| system | result | status |
|---|---|---|
| **the whole dispatch as a linear program**: hard limits, voltage law, links, stores with losses, any temperature; density $e^{-\beta C}\prod(\text{distance to limit})^b$, $b>0$ | $O\big(TN\log^2TN\cdot\max(1,1/b)\big)$ line draws until the correlation with the last sample is small, after a first sample of $\tilde O((TN)^{3/2})$ draws; constant without network, temperature or condition number, but far too large to use | **proved** (08, Theorems 7 and 8; the first rests on a method of Gu, Shi, Tian, Yang 2026). With one weight per limit the *smallest* one counts: $2/T$ on level limits costs a factor $T$ in the bound (11 §11.3). An auxiliary ensemble: the project keeps the flat density |
| the same, order and cost: levels of an elimination tree instead of single lines | $O(N_s\log T\,\log^2TN)$ parallel steps, $O(TN\cdot N_s\log T\,\log^2TN+T N_s^3\log TN)$ operations, $N_s$ stores; the second term is the factorisation of every round | **proved** (10, Theorem 11). Within the scaling rule in time, a factor of about $N_s^2$ outside it in space |
| the same system, **no chain**: independent draws at fixed prices plus one convex solve ([reviews/03](reviews/03_new_samplers.md), Theorem A) | one independent sample per solve; density $e^{-\beta C}J$, $J$ explicit | **proved.** Not the flat density: on single steps cost and gas agree with it, line flows are 10 to 30 % narrower; the level of long stores is pinned like $1/\sqrt T$ |
| capacities as well, in that ensemble (reviews/03, Theorem B1) | free energy in closed form, convex for fixed impedances; no lag, no noise | **proved**; the number of solves only with a curvature number not bounded in $N$ |
| **sizes where generic solvers fail on the whole linear program** ([reviews/04](reviews/04_beyond_optimisation.md)) | a sample of the whole dispatch is a solution to the gap $n/\beta$, so no easier; the *capacities* only need a coarse model plus one correction per block, error an explicit sum of covariances | both **proved**; no useful bound on that sum. One node: errors at most 5 % (once 12 %) with coarse prices; a real year untested |
| the same with $b=0$ | $O(TN\log TN)$ *rounds* of $O(\log)$ sweeps each; and for some linear programs, not shown for the dispatch, at least $n^{3/2}/16$ draws with line moves | proved (08 §8.5) |
| dispatch with rounded kinks *and a small quadratic cost*: AC grid with Kirchhoff's laws (planar, similar lines), a fixed number of DC links with loop draws, loss-free stores with gas at their node | exchanges at all distances in space and at dyadic distances in time relax in $O(\log T+\kappa+\frac\Lambda h\log N)$ sweeps of $O(TN)$ draws | **proved** (01, Theorem 1 with corollaries a, c, d, f; the regularity step only sketched). The scaling is proved, the constant is not useful: $\kappa\sim10^5$ for realistic walls |
| hard walls, loss-free transport network with storage, in equal blocks | $O(TN\log TN)$ steps at every temperature and for all limits | **follows from known theorems** (02, Theorem 2) |
| any linear program at low temperature (hard walls, voltage law, losses), no price-setting unit or further line near a limit | joint exchanges from the simplex tableau: $O(n\log n)$ draws; pair exchanges can be arbitrarily slow on the same target | proved (05, Theorem 3 and Prop. 1). At the real temperature the condition fails for part of the steps |
| hard walls, one balance, a partner unit that all exchanges go through: the partner at its limit and all others pressing on it, or equal costs with the largest unit as partner | relaxation in at most 4 sweeps for all capacities, costs and temperatures | proved (06, Theorem 5) |
| hard walls, one conservation law, equal boxes, random pairs | $O(n\log n)$ draws, the rate of the simplex | proved on paper (02 §2.1) |
| smooth terms, any network and losses | joint exchanges in the basis of largest volume: the bound contains only the condition number of the compensating coordinates | proved (05, Theorem 6) |
| **the whole dispatch, rounds with a Gaussian second step** | one solve per round at any $b\ge0$, exact; for $b>0$ $\tilde O(1/b)$ solves per independent sample, from a warm start | **proved** (22, Theorem 16; refereed, reviews/06). For $b=0$ the number of rounds stays open |
| **the whole dispatch, step 2 of a round as one trajectory** | $\tilde O(n^{1/4})$ solves per round at any $b\ge0$; $\tilde O(n^{1/4}\max(1,1/b))$ solves per independent sample for $b>0$, from a warm start; linear in $T$ only up to $T^{1/4}$ | **proved** (20, Theorem 14; refereed, reviews/05). For $b=0$ the number of rounds stays open |
| **one store with given prices at $b=0$** | rounds with an exact second step: number independent of $T$ and store size | **proved** for a constant price and free ends (21, Theorem 15; refereed, reviews/05), computed for other prices, open for the cyclic year |
| **grid with stores over $T$ steps at $b=0$, stores with finite memory** | rounds bounded by a constant of one window of $2L$ steps, no $T$ | **proved** (24, Theorem 21; refereed, reviews/07). The constant is useless as a number; seasonal stores are not covered |
| **the present ensemble** ($b=0$): hard walls *and* Kirchhoff's voltage law on a mesh *and* storage losses | $n\log n$ is not excluded for the dispatch, but cannot follow from linearity alone (08, Theorem 9); not covered by Theorems 2, 3 and 5. At 40 nodes harmless for six of seven observables (11 §11.5) | **open** |

*Draws are not operations.* The theorems count draws; a long exchange that re-routes every line costs $O(N)$. With single pairs, a budget of $O(N\log N)$ per step cannot relax the coarse modes, for any partner law (01 §1.6, a bound that holds for the true
target). Staying inside the scaling rule therefore needs collective, response-shaped cells whose halo grows with the cell (03 §3.3), or cheaper long exchanges (04 §4.4). That is a statement about design, not yet a proof. The rounds of 08 need one linear solve each, the same as a step of an interior-point solver: near-linear cost is known without the voltage law, with it, or with stores at every node, elimination costs at least $T\,N^{5/2}$ (08 §8.6; [reviews/02](reviews/02_sparsity.md)).

**The coupling of time and space is not the obstacle**: a store followed by the gas unit of its own node changes no flow, so the two parts separate with a constant that contains neither $T$ nor $N$.

**What the theory is good for now.** Its constant can be computed for a given move set before the move is built. It ranked the eleven measured arms at 76 nodes (rank correlation 0.95) and pointed to a missing direction, loop flows through the DC links, which a test on the real model confirmed (03 §3.4).

## Scripts
`PY=/p/projects/coen/esm/env/venv/bin/python`, `OPENBLAS_NUM_THREADS=1 nice -n 19`; outputs in `results/theory/` (not versioned).

| script | what | time |
|---|---|---|
| `scripts/check_theorem1.py` | Theorem 1: 4 060 cases, exact or by quadrature | < 1 min |
| `scripts/check_blocks.py [procs]` | Theorem 2: exact gaps of small networks, and outside its hypotheses | ~ 1 min |
| `scripts/check_corner.py` | 05, Prop. 1: exact gaps of pairs and joint exchanges at a sharp corner | 4 s |
| `scripts/check_onewall.py` | 06, Theorem 5 with controls outside its hypotheses, Prop. 3 | 12 s |
| `scripts/check_barrier.py [procs]` | 08: rate of a round on 30 small polytopes, on 16 with one weight per limit (11), Prop. 5, the numbers of Theorem 9 | 13 s |
| `scripts/check_pairs.py 76\|40\|76late` | 09: what limits a time pair, on the sampled states | 1 s |
| `scripts/check_fall.py 76\|40\|76late [procs]` | 09: bound on what the timing of the stores can still gain | 3 s |
| `scripts/check_margin.py` | 09: binding lines, price setters, margins in the one-step optima | 2 s |
| `scripts/check_beyond.py` | 10: sparse form, cut, tree directions, the Gaussian shortcut | 23 s |
| `scripts/check_capacity.py` | 10 §10.6: powers of the capacity, score identity, unserved load integrated out | 1 s |
| `scripts/check_needed.py [chains]` | 11 §11.5: spread against room to the limits at 40 nodes | 3 s |
| `scripts/check_hub.py` | 12: one capacity over $T$ steps, held and followed; two competing capacities | 10 s |
| `scripts/check_lines.py` | 13: expansion of one line of a triangle: optima, slope formula, PyPSA's iteration, convex cases | 2 s |
| `scripts/line_landscape.py 12 4 8 25 OUT.json [--rating=0.7] [--sites] [--freeze=FILE]` | 13 §13.6: descents over the line capacities of the 40-node grid, humps, frozen impedances | 4 min on 8 cores; `--freeze` 1 min |
| `scripts/check_store_chains.py 40\|76\|76late STEPS FIRST HOPS STRIDE` | reviews/02: loss factor of store chains with followers within a few hops | 8 s |
| `scripts/check_solve_sampler.py n40_last DAYS SAMPLES SWEEPS 1` | reviews/03: independent draws plus one solve against the flat law, single steps at 40 nodes | 11 s a day |
| `scripts/check_zoom.py DAYS STORE_HOURS scarce\|ample COARSE_HOURS [BETA]` | reviews/04: values of the capacities of one node from a coarse model plus one correction per day | 1–10 s |
| `scripts/check_optimiser.py DAYS STORE_HOURS` | 16: gap to the linear program along the temperatures, capacities fixed and free | 1 s at 7 days, 35 s at 120 |
| `scripts/check_k.py` | 17: loss from small Gamma variables against its bounds, random systems and one limit | 20 s |
| `scripts/check_reach.py solve\|common STATE` | 18: iterations with exact steps and one chain per store node; loss factor with common far responses (uses `barrier/scripts/local_dirs.py` and the states of E53) | 7–96 s |
| `scripts/check_hmc.py count\|grid N K STEPS ROUNDS [SEED] [rot]` | 19: steps per trajectory against the number of limits; one step of a random grid, acceptance and passes | 20 s; up to 60 s |
| `scripts/check_trajectory.py` | 20, Theorem 14: change of curvature against its bound | 1 s |
| `scripts/check_store_bound.py E T CELLS PRICES SIZE [WEIGHT] [SEED]` | 21: upper bound of the constant for all functions of a store's path | 1–80 s |
| `scripts/check_store_exact.py E STEPS CELLS SIZE` | 21: the constant itself for 2 to 4 levels | s |
| `scripts/check_gauss_rounds.py wall\|grid\|store\|node ...` | 22: rounds with a Gaussian second step, acceptance and passes | 5–30 s |
| `scripts/check_gauss_network.py M T E K ROUNDS A [seg\|shift\|none] [SEED] [scarce] [cold=Q] [thin=Z kw=K] [left\|right]` | 22: the same on a grid with voltage law, stores and time | 5–300 s |
| `scripts/check_kink.py A B0 K [ALPHA]` | 22 §22.8: the kink as a mixture of walls, against quadrature | 5 s |
| `scripts/check_cheap_solver.py M T E K ROUNDS A [SEED] [scarce] [tight] [few] [tol=0.1] [region=W] [cold=Q] [thin=Z kw=K]` | 22 §22.9: iterations with the cheap matrix, no factor of the year; with `tol` inexact solves and Prop. 19 | 5–300 s |
| `scripts/check_dual_score.py M T E K ROUNDS A [SEED] [scarce] [lp]` | 23: prices of the solve against line draws and the linear program | 30 s |
| `scripts/check_price_chain.py exact` / `chain WAY J T R K` | 23: price score against quadrature; capacity step with momentum | 100 s |
| `scripts/check_memory.py` | 24: how long a store remembers its level | 60 s |
| `scripts/check_walls.py E T K KW Z A ROUNDS all\|skip FORCE CHAINS [shift]` | 26: one store, variables for all walls or only those not implied, against quadrature | 5 s to 5 min |
| `scripts/check_capacity_network.py joint 1 0 M T E K ROUNDS A [SEED] [cold=Q] [damped] [high\|low]` | 23 §23.5: capacities as further coordinates of the draw, against the linear program; far starts | 10–110 s |
| `scripts/check_coupling.py M T E K ROUNDS A shift SEED [scarce] [cold=Q]` | 25: distance of two chains with the same random numbers | 5–100 s |
| `scripts/check_coupled_kink.py` | 25 §25.5: two chains with equal numbers, one store with and without the kink of the form without burning | 2 min |
| `scripts/count_selected.py` | 18 §18.1: operations for the joint blocks of the stores: half solves, selected inversion, regions along the dissection | 10 s |
| `scripts/check_links.py M NLINKS ROOM K A [Z]` | 26 §26.6: flows over DC links, rounds alone, with a fixed list of limits, with one exact draw per link | 1–3 min |
| `scripts/check_memory_bound.py M T E K LONG A PAIRS LEN [...]` | 25 §25.6: correlations of all quantities from pairs of chains with equal random numbers, against a long chain | 1–10 min |
| `scripts/check_capacity_solver.py M T E K ROUNDS A [cold=Q] [region=W] [cap=...] [apart] [few] [lp] [spec] [draws]` | 28: capacities and dispatch in one draw by conjugate gradients; optimum by HiGHS; spectrum of the preconditioned matrix; `draws`: 29 §29.4, independent joint draws | 1 s to 5 min |
| `scripts/check_long_steps.py R EPS [relax=3] [steps=3000] ...` | 27: long capacity steps of two units against quadrature | 1–5 min |
| `scripts/check_width_bound.py` | 27 §27.1: width of a capacity that sits at a bound, one coordinate with a known law | 10 s |
| `scripts/check_capacity_network.py long R EPS M T E K ROUNDS A [SEED] [relax=3] [cold=Q] [wide=10] [fcap=2] [high\|low]` | 27: the same on a network; `pd`: primal–dual jump instead of the drag; `pd centreprice [vol] [exact]`: 29 §29.5 | 1–10 min |
| `scripts/check_price_function.py small \| network M T E K ROUNDS A SEED [...] \| steps M T E K 1 A SEED` | 29: price function against exact volumes and long runs, independent draws, steps per draw | 1–5 min |
| `scripts/check_weight_exponent.py exact \| polytopes N M \| walls N M CASES \| hinge \| hot M T E K 1 A SEED r=R ref=GLOB` | 29 §29.8: which weights; response on balls, cubes, simplices, random polytopes, capacities hotter than the dispatch | 10 s to 5 min |
| `scripts/check_weights_network.py sums \| walls M T E K 1 A SEED e=E tl=SECONDS` | 29 §§29.8, 29.9: draws and exact weights on the toy grids against exact rounds | tl |
| `scripts/check_momentum_gain.py T CHAINS CV CG EM ROUNDS K [ALPHAS]` | 22 §22.11: what the reflections gain for a slow store, by $k$ and $\alpha$ | 1–3 min |
| `scripts/check_round_exact.py [CHAINS] [ROUNDS] [CASE]` | 30, Theorem 30: the round as it runs (noise per limit, solver stopped early, kink as walls) against quadrature, with two wrong variants as controls | 0.5 min per case |
| `scripts/check_full_network.py` | 30 §30.6: the real grids of 256, 1 730, 2 810 and 6 863 nodes: factor of a step, memory of a round | seconds |
| `scripts/check_coldness.jl [SIZE ...]` | 30 §30.7: money per variable in units of the temperature on the real problem files | 0.5 min per size |
| `scripts/check_path.jl DATA FACTOR Q` | 28 §28.3: near-optimal capacities of the real 40 nodes with the temperature lowered in stages (does not help) | 2–8 min, 4 threads |
| `scripts/check_centre_start.jl DATA FACTOR [REL] [LAG] [old] [shed=MW]` | 28 §28.5: does a better start save Newton steps? (hardly, at 40 nodes) | 1–2 min, 4 threads |
| `scripts/check_slow_scores.jl PROBLEM RUN_A RUN_B [DATA_DIR]` | 30 §30.4: are the slowest single scores slow, or spikes? three estimates of $\tau$ | 1–2 min |
| `scripts/score_window.jl SIZE` | 22 §22.12: relaxation of the recorded capacity scores with a window that is long enough | 0.5–1.5 min |
| `scripts/extract_levels.jl RUN DATA OUTDIR` | 18 §18.5: what the preconditioner has to solve, taken from the end state of a run | 1–2.5 min, 4 threads, up to 17 GB |
| `scripts/check_far_start.jl "((D, eps, side), …)"` | 29 §29.11: far-apart starts by a mild tilt on the real 40 nodes; reads the states of H51 | 2 min per start, 4 threads |
| `scripts/check_small_capacity.py` | 27 §27.9: exponent of the law near zero; steps in $\kappa$ and in $\log\kappa$ against an exact law | 30 s |
| `scripts/check_exchange.py COORD SIG EPS GAMMA [N]` | 27 §27.10: free exchange between capacities, the sum at a wall; one width per capacity against a width for the sum | 1 to 5 min |
| `scripts/extract_capacity_record.jl`, `scripts/check_stiff_directions.py DIR` | 27 §27.10: stiff directions in the records of H57 | 1 min |
| `scripts/check_learned_direction.py DIR` | 30 §30.11: the stiff direction of the capacities learned from a run, without names | 10 s |
| `scripts/check_crowding_toys.py wall\|balance\|store` | 31: one flat limit, units under one balance, one store, all exact on a grid | 2 s, 2 s, 25 s |
| `scripts/check_crowding.jl grid\|stores PROBLEM A B` | 31 §31.4: crowding number and relaxation of its direction from two saved runs; `near=0.1`: limits that bind together (§31.6); the problem file must be the one of the runs | 25 to 50 s |
| `scripts/check_typical_tilts.py T E PRICE SAMPLES s1 s2 ..` | 31 §31.6: norm of the crowding operator of one store at the tilts that occur, against the worst one | 2 to 10 s |
| `scripts/check_mesh_step.py L F kvl\|transport SPREAD SWEEPS [SEED]` | 31 §31.7: crowding of one step on an L × L grid, exact line draws, against the formula | L = 16: 15 to 25 s, L = 24: 55 to 75 s |
| `scripts/check_mesh_real.jl PROBLEM..` | 31 §31.7: the formula on the real grids | 1 min |
| `scripts/check_local_walls.py one\|two\|two_off\|soft` | 31 §31.8: exact constants near one and two walls, Theorem 41 on an interval and a triangle | 1 to 3 s |
| `scripts/check_near_limits.jl PROBLEM STATES [W=8] [windows=6] [states=3]` | 31 §31.8: do the limits near in a saved state fall into small, weakly coupled groups; `year state=0.5`: the whole year at 40 nodes; `thin`: with thinned levels, counting limits with a variable (§31.10) | 30 to 60 s |
| `scripts/check_rule_counts.jl PROBLEM STATES [far=1]` | 31 §31.11: how often the implemented rule of 26 names each level limit in saved states; crowding numbers with these weights; `far=1`: the far and near conditions of Theorem 47 | 40 nodes, 40 to 60 s |
| `scripts/check_inexact.py` | 31 §31.14: acceptance of rounds with solves stopped early against the formula, fixed polynomial and conjugate gradients | 45 s |
| `scripts/check_refusal_rows.jl RECORD.jls …` | 31 §31.12: rows of refused rounds in finished runs: does the state or the last variables carry them | 10 s |
| `scripts/check_kink_rule.py [R=3] [z=5] [alpha=0.85] …` | 31 §31.13: one node with three stores, the skipping rule applied to the $2^s$ dump limits; relaxation times and exactness against independent draws | 20 to 30 s |
| `scripts/check_rule_theorem.jl PROBLEM A B save=FILE` | 31 §31.11: the hypotheses of Theorem 47 with one set of weights from the other run; then `check_crowding_bands.jl … pbar=FILE` (year and grid) and `check_near_limits.jl PROBLEM STATES rule=FILE g=1 state=0` (limits really named per group) | 40 nodes: 45 s, 40 s, 55 s |
| `scripts/check_unseen_walls.jl PROBLEM STATES [draws=0] [z=5] [kw=50]` | 31 §31.12: how far away the limits without a variable really are, and how often a store's own Gaussian misses one | daily 25 s, 3 hours 40 s (`draws=8 states=44`: 85 s) |
| `scripts/check_clock.jl [search [cells]]` | 31 §31.16: one store exactly: crowding number of its levels with the weights by cells, $s^2/\bar u^2$, $1/\bar u$ and 1; `search`: the worst prices | 40 s |
| `scripts/check_clock_step.py [seconds=35] [seed=1]` | 31 §31.16: Lemma 52, maximal correlation of one step for random and searched log-concave pairs | 35 s |
| `scripts/check_plain_rounds.py [cases=300]` | 31 §31.15: Prop. 51 and its form with small errors, exactly on small random chains | 1 s |
| `scripts/check_adaptive_rule.py [cells]` | 31 §31.11: Theorem 45 exactly, an interval with rules that skip implied limits | 2 to 4 s |
| `scripts/check_crowding_bands.jl PROBLEM A B [weights=1 or 2] [km=1] [steps=1] [pbar=FILE] [skip=1]` | 31 §31.9: crowding number of the whole year and grid by time scale, neighbouring frequencies pooled; `weights=2`: with the rule at the dump limits (§31.13), `km=1`: the other two conditions of Theorem 47 for them, `steps=1`: single steps | 40 nodes 25 to 40 s, 256 nodes 35 to 70 s |
| `scripts/check_tilt_store.py` | 29 §29.11: why a push towards full or empty is no far start for the seasonal contrast | 1 s |
| `scripts/check_regions.py DIR [CHOSEN_ON] [soft] [bound] [few]` | 18 §18.5: iterations with regions by hops and by coupling; what the slow directions are; how few steps the choice needs | 10 s to 10 min |
| `scripts/check_hard_steps.py DIR [CHOSEN_ON]` | 18 §18.6: groups of stores plus an exact solve for all stores in the few hard steps | 1 to 6 min |
| `scripts/check_coarse.py year DIR`, `window DIR SERIES.h5` | 18 §18.7: zones as a coarse space on top of the groups of stores, 40 and 256 nodes for a year, 1 730 nodes for 48 steps | 1–4 min, 8 threads |
| `scripts/check_slow_solve.jl PROBLEM RECORD` | X37: the slowest directions a solve leaves at a saved state: which stores, which steps | 1 min |
| `scripts/check_group_coarse.jl PROBLEM RECORD CASE...` | 18 §18.8, X37, X38: iterations with one coarse vector per zone, group, or pair of the two; other weights, other sizes of groups | 1 min at 40 nodes, 3 to 5 at 1 730; 8 threads |
| `scripts/check_time_windows.jl PROBLEM RECORD` | 18 §18.8: two-step windows over the whole grid as a second set of blocks (not pursued) | 1 min |
| `scripts/check_bad_round.jl PROBLEM RECORD STATE` | 31 §31.20: a round no solve gets right: which limits, round-off or not | 3 min, 25 GB at 1 730 nodes |
| `scripts/check_weight_threshold.jl PROBLEM RECORD STATE...` | 31 §31.20, X40: kept rounds solved with the old and the new threshold | 3 min and 15 s per state |
| `scripts/check_correction_digits.py` | 31 §31.20: how deep a cap may go before the correction loses digits, against exact fractions | 1 s |
| `scripts/check_drift.py` | 31 §31.21, X41: how far the solver's running product may drift from its own answer, and going on from the answer | 5 s |
| `scripts/check_row_sums.jl PROBLEM RECORD [STATE...]` | 31 §31.22, X42: a round solved with the levels' ring as built and with row sums carried along | 2 min at 40 nodes, 3 min and up to 2 per round at 1 730 |
| `scripts/check_coarse_sums.jl PROBLEM RECORD STATE...` | 31 §31.22, X43: the chain of the coarse vectors with row sums, on kept hourly rounds | 1 min and 30 s per case |
| `scripts/check_curvature.py identity / explicit / formula / plane / line / store / trial` | 31 §31.23: the identity of Lemma 65 and the explicit bound of Prop. 66; curvature of a metric that fades at the walls; averaged inequality in the plane; the inequality (H); crowding in the local metric and trial functions for one store | under 1 min each |
| `scripts/check_row_sums.py` | 31 Prop. 62: the same on small rings with one stiff step | 2 s |
| `scripts/check_x29.jl` | X29: correlation times at 40, 256, 1 730 nodes with other estimators, from the cached scores | 20 s |
| `scripts/check_group_vectors.py` | 18 Prop. 61 on 24 stores, 12 steps | 2 s |
| `scripts/check_kink_draws.py T CHAINS CV CG EM E ROUNDS [own \| own1 \| sharedN]` | 29 §29.10: draws for a store that cannot charge and release at once, against a transfer matrix | 0.5–2 min |
| `scripts/check_langevin.py` | 14: variance with a lagging dispatch, noise, one gas unit | 3 s |
| `scripts/check_lag_theorem.py` | 15, Theorem 13: both sides of all inequalities on a grid, 34 cases | 35 s on 8 cores |
| `scripts/check_response_score.py` | 15, Prop. 14: four scores by quadrature; noise of the gas units' scores on recorded 40-node states | 2 s |
| `scripts/count_factor.py MODEL.h5 [all] [local]` | 10: cost of a factorisation on the real networks; `local`: single steps only (20 §20.5) | 1–20 s |
| `scripts/joint_check.py GRID.h5 [steps] [procs]` | 05 §5.7: joint exchanges against pairs in the proxy of the certificate | 10 s |
| `scripts/dump_check.py GRID.h5 [steps] [procs]` | 07: the same with the dump as a coordinate and the plain families; `STEPS=out.csv` step by step | 10 s; 40 s for the year |
| `scripts/proxy_scaling.py space\|time`, `scripts/proxy_local.py`, `scripts/proxy_spacetime.py` | scaling of move families on synthetic grids; the last: storage and grid together | 1–2 min |
| `scripts/extract_grid.sh` | templates, limits, tree and states of the 40- and 76-node model for the certificate (Julia; reads `results/gcomb/`) | 3 min |
| `scripts/certificate.py GRID.h5 LAGS.log [steps] [procs]` | the certificate against the measured arms; `NEW=1` arms not built, `OBS=net` the net export | 1 min at 23 steps |
| `scripts/slow_modes.py GRID.h5 LAGS.log` | what the slow part of the export contrast consists of | 1 min |
| `scripts/loop_check.sh`, `scripts/loop_check.jl` | the loop-flow draw on the real model (kernels of `device/src`, unchanged) | 25 min, 4 threads |
| `scripts/loop_table.py SKIP DIR... [-- OLD_DIR...]` | $\tau_{100}$ of those runs | s |
