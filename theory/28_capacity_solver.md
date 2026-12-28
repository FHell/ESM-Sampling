# 28. Capacities in the cheap solver

2026-12-24. Status: Prop. 24 is a short extension of Prop. 17, proved here, refereed ([reviews/09](reviews/09_price_function.md)). Everything else measured on toy networks (`scripts/check_capacity_solver.py`), checked against the linear program. Nothing on the real system.

## In short
- A capacity touches every step of the year. That was the open worry for everything with free capacities: the joint draw of [23](23_prices.md) §23.5 and the optimiser of [16](16_optimiser.md). A border of all capacities is dense: 42 000 columns at 10 000 nodes of the toy.
- **It can be iterated like the stores.** The cheap solver of [18](18_reach.md) (steps exact, chains over the year per tile of nodes) takes the capacities of a tile into the same block as the levels of its stores. **Iterations: 12, 11, 11, 13, 16 at 36, 64, 100, 144, 256 nodes, and no growth from 24 to 384 steps.** No factor of the year, no dense matrix of all capacities.
- **Together is what counts.** Separate blocks for levels and for capacities are each good alone, but not for both: 19, 39, 55, 98, 154 iterations from 16 to 144 nodes. The coupling of a store's level to its own power, and to the units around it, must be inside the block.
- **Limit: the cold.** Iterations grow faster the colder: 11, 47, 160 at 64 nodes for gaps to the optimum of about 12, 1 and 0.1 %. At 1 % they stay between 38 and 63 from 36 to 256 nodes. About one direction per node resists; no cheap cure found.
- *Use:* near-optimal capacities, dispatch and prices for a whole year with a known gap, from some 40 to 60 solves; and the joint draw at one temperature (tried to 256 nodes). The wide capacity ensemble at two temperatures still needs [27](27_long_capacity_steps.md).

## 28.1 The block
After elimination of the inside of every step (angles, units, dumps) the unknowns are the levels $e$ and the capacities $c$ (gas, wind, store power, lines):
$$A=\sum_tR_t^\top F_tR_t+\Lambda,\qquad R_t(e,c)=(e_{t+1}-e_t,\,c).$$
$F_t$ is the energy of a step for a given level change and given capacities, $\Lambda$ holds the level limits $0\le e\le Ep$ and the bounds of the capacities. Divide the nodes into tiles; stores and units belong to the tile of their node, a line to that of one end. $\hat F_t$: the part of $F_t$ inside the tiles. $\hat A$: the same for $A$.

**Proposition 24.** *Let $A$ be positive definite and all $F_t\ge0$. $\hat A=\sum_tR_t^\top\hat F_tR_t+\Lambda$. It is positive definite, and if $\hat F_t\le K_tF_t$ and $F_t\le p_t\hat F_t$ for every step, all eigenvalues of $\hat A^{-1}A$ lie in $[1/K,p]$, with $K=\max_tK_t$, $p=\max_tp_t\le$ the number of tiles. $T$ does not appear* (only through the worst step)*.*

*Proof.* $R_t$ takes the variables of a tile to variables of the same tile, so taking the part inside the tiles commutes with $R_t^\top\cdot R_t$ and with the sum. $\Lambda$ couples a level only with the power of its own store, so it lies inside. The blocks of $\hat A$ are principal blocks of $A$, hence positive definite. The inequalities add up; $K,p\ge1$ takes care of $\Lambda$. A form is at most the number of blocks times its block part (Cauchy–Schwarz). $\square$

- *One block* is a chain over the year with a border: for $s$ stores and $d$ capacities of a tile factor $\hat C$ (levels), solve $\hat C^{-1}\hat K$ ($d$ right-hand sides), factor $\hat P-\hat K^\top\hat C^{-1}\hat K$.
- **Take whole blocks only.** Leaving out some couplings inside a tile, or using more of the capacities' matrix than of the levels', gives a matrix that need not be positive definite. Both were tried, both broke down.
- *The bound is loose.* 64 nodes, 24 steps: single steps give $K_t$ around 80, the year has 9. At $\beta\times10$ 3 000 against 240. What is soft in one step is stiff in another, and the capacities feel the sum. A bound that uses the sum is missing.

## 28.2 Iterations
Square grid with voltage law, cyclic time, stores at a quarter of the nodes; gas, wind, store power and lines free; tiles of 4 × 4 nodes; $k=28$ to 34, $\alpha=0.8$, 60 to 400 rounds from the centre. Iterations until the error is 0.1 in the energy norm, a tenth of the spread of one coordinate (22, Prop. 19); median over the last two thirds.

| nodes (capacities), 24 steps | together | apart | apart, capacities diagonal |
|---|---|---|---|
| 16 (60) | 1 (one tile) | 19 | 28 |
| 36 (141) | **12** | 39 | 55 |
| 64 (256) | **11** | 55 | 70 |
| 100 (405) | **11** | 98 | |
| 144 (588) | **13** | 154 | |
| 256 (1 056) | **16** | | |

- *More steps, 36 nodes:* 12, 9, 13 at 24, 96, 384 steps.
- *Larger grids, few steps:* 8, 15, 17, 21 to 26, 17 at 64, 144, 256, 400, 576 nodes × 6 steps; 17, 15, 19 at 144, 256, 400 × 12. So **a slow growth remains,** perhaps ending at some hundred nodes. For 10 000 nodes I would expect 20 to 35.
- *Tiles of 2 × 2* (one store each), 12 steps: 9, 16, 22, 19 at 16, 64, 144, 256 nodes.
- *Gas mostly at an eighth of the nodes:* 10, 9, 12 at 36, 64, 100.
- *With the other part frozen:* levels alone 6, capacities alone 9 at 64 nodes. So neither part is hard, only what links them.
- *Right answer:* all variants give the same chain. Optimum by HiGHS 640.91 million € (36 × 24); mean cost of the sampler 716.9 at $\beta$, 648.2 at $10\beta$, 641.8 at $100\beta$: 11.9, 1.1, 0.14 % above, near (variables)/$\beta$.
- **Short runs mislead:** in the first rounds from the centre "apart" needed only half as many. Count iterations on states that have arrived.
- **Round-off:** a distance of $10^{-6}$ MW has a weight of $10^{12}$; the blocks, differences of such numbers, then lose all digits and the factorisation breaks (once in 150 to 250 rounds). Cure: cap the weights at $10^6$ *inside the preconditioner only*. The matrix itself is applied with the true weights, so the draw stays right; it costs a few iterations in those rounds.

## 28.3 The cold
| factor on $\beta$ | gap | iterations at 64 nodes × 24 | the same at other sizes | smallest eigenvalue | eigenvalues below 0.1 (of 640) |
|---|---|---|---|---|---|
| 1 | 12 % | 11 | see above | 0.11 | 0 |
| 10 | 1.1 % | 47 | 47, 38, 63 at 36, 100, 144 nodes; 62 at 256 × 12; 40, 61 at 36 × 96, × 384 | $4\cdot10^{-3}$ | 24 |
| 100 | 0.14 % | 160 | about 140 at 36 | $4\cdot10^{-4}$ | 44 |
| 1 000 | | about 400 | | $4\cdot10^{-5}$ | 52 |

- The smallest eigenvalue falls like $1/\beta$, but **the number of small ones levels off**, at about one per node, a little more with more steps (62 instead of 46 for four times as many).
- *Which directions?* Capacities exchanged between tiles, with the levels of all tiles following. A second level for all capacities of the grid (Galerkin, so always positive definite) brings the square root of the condition number from 102 to 8 at $100\beta$ if **all** levels follow exactly, but only to 76 if just those of the own tile do. With 96 steps even the exact version leaves 43, from the levels alone. One extra unknown per tile and step: no effect.
- So a solve at a gap of 1 % costs about 4 times that at 12 %, one at 0.1 % about 14 times. An optimiser that wants 0.01 % needs something else for the last stretch (a crossover to a vertex, or a direct solver for the few limits still undecided).

**Where is the real system on this scale?** What counts is $\beta$ times money per variable, and the toy has only 100 to 2 000 MW of load per node. One comparison: with fixed capacities the toy needs 6, 19, 36 iterations at factors 1, 10, 100, the real system 12 to 22 at 40 to 256 nodes (E64). **So the real 40 to 256 nodes are near factor 10;** at 10 000 nodes the load per node is that of the toy, factor 1. *A rough reading.* Expect 40 to 70 iterations with free capacities at 40 to 256 nodes.

**How accurate must a solve be?** (added 2026-12-24, after E68 at $100\beta$ stood still for 300 steps.) In a primal–dual step with distances $s$, prices $p$ and $M=A^\top\mathrm{diag}(p/s)A$, an error $\delta$ of the solve changes distance and price of *every single* limit by
$$\frac{|a_a\cdot\delta|}{s_a}\le\frac{\|\delta\|_M}{\sqrt{s_ap_a}} .$$
(One term of the sum $\|\delta\|_M^2$.) Near the centre $s_ap_a\approx1$, so an *absolute* error of 0.3 is harmless. A *relative* one of 0.1 is not: the step itself can have the length $\sqrt m$, 600 at 40 nodes, and one limit may get all of the error and cut the step to nothing. Besides, the rule "the last five iterations moved little" stops on a plateau: at $10\beta$ after 8, 31, 175 iterations where 41, 358, 453 were needed for a true 0.1.

The real 40 nodes with E68's solver, unchanged but for the relative accuracy asked (4 threads):

| | 0.1 (E68) | $10^{-3}$ | $10^{-5}$ |
|---|---|---|---|
| $\beta$: steps / iterations | 57 / 1 253 | 53 / 3 281 | 53 / 5 801 |
| $10\beta$ | 110 / 5 074 | 96 / 12 615 | 96 / 27 061 |
| $100\beta$ | does not arrive in 500 steps | **146 / 45 007, 8 minutes** | – |

- With $10^{-3}$ the last steps are full and all products settle. At $100\beta$ the cost is 0.06 % above the optimum of the same polytope (1.7 $n/\beta$).
- *My predictions:* 25 to 40 steps at $\beta$ and 35 to 65 at $10\beta$ with accurate solves: wrong. The long way in short steps (the first two thirds) has another cause.
- *Tried against it, without success* (`scripts/check_path.jl`): lowering the temperature in stages. 113 steps instead of 53 at $\beta$, 125 and 177 instead of 96 at $10\beta$ (stages of 4 and of 10).
- **The set-up of the preconditioner need not be accurate either.** E68 computes a block of a step a second time, the dear way, when a pivot falls below `LOSS` $=10^{-6}$ of its diagonal; in the cold that is most blocks (2 136 of 3 650 per step at 40 nodes, some 19 000 of 23 360 at 256 nodes and $100\beta$, where this part took 1 031 of 1 704 s). A pivot of $10^{-9}$ of the diagonal still has about six digits, and a preconditioner needs one or two. Tried on a copy of the code (40 nodes, $10\beta$, accuracy $10^{-3}$), `LOSS` $=10^{-6}$ / $10^{-9}$ / $10^{-12}$: 2 136 / 10 / 0 blocks in the last step, 12 615 / 12 636 / 12 553 iterations, 24.8 / 6.5 / 6.2 s for this part, same steps, same cost, no pivot lost. *Predicted before:* fewer than 300 blocks, iterations within 5 %, at least 3 times faster. Not tried at $100\beta$ or at 256 nodes.

## 28.4 Cost at $N=T=10\,000$
Stores at a quarter of the nodes, 4.2 capacities per node, tiles of 16 nodes (4 stores, 68 capacities), 625 tiles.

| per round | operations | |
|---|---|---|
| parts of $F_t$ inside the tiles, all steps | $\sim2\cdot10^{13}$ | as in 18 §18.1: a capacity touches only its own node (a line two), so the same entries of the inverse as for a store at every node |
| $\hat C^{-1}\hat K$ and the borders | $\sim1.5\cdot10^{11}$ | |
| 30 iterations | $\sim10^{12}$ | |
| stored, single precision | 14 GB | $\hat K$ and $\hat C^{-1}\hat K$, $2T\,s\,d$ numbers per tile |

- Compared with a border of all capacities: 42 000 solves of the year, $\sim10^{15}$ operations.
- **Linear in $T$; $N^{1.5}$ in space from the factor of the steps,** as before. *GPU:* tiles and steps side by side; the chains in time by cyclic reduction (18).
- Memory grows with stores × capacities per tile. With several stores per node, as in the real system, smaller tiles are needed; they cost up to 1.7 times the iterations.

## 28.5 What it is good for
1. **Near-optimal capacities at sizes where the linear program is out of reach.** The centre needs 24 to 62 Newton steps here (more with more steps of the year: 24, 34, 49 at 24, 96, 384), each one solve. On the real 256 nodes × 365 steps a solve with 22 iterations takes 0.6 s on 16 threads (E64). With 60 iterations and 60 steps that is **a few minutes** for a gap that is typically near $n/\beta$ (proved: $m/\beta$, $m$ limits); HiGHS took 10 to 13 hours for the optimum of PyPSA's own program, 1.1 to 1.9 hours for ours (corrected 28 December, 16 §16.3). An estimate from toys: X19 in [NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md). **Done on the real system (X28, 2026-12-25):** 256 × 365 with free capacities, 3.0 % above the reference in 411 s on 16 threads (136 steps, 16 257 iterations); 76 × 365, 2.8 % in 101 s.
2. *Joint draws at one temperature* (tried to 256 nodes; independent ones without mixing: [29](29_price_function.md) §29.5), 20 to 35 rounds per independent capacity state (23 §23.5).
3. *For the long steps* (27): the block of a tile contains the stiffness of its capacities with the dispatch following. That could replace the widths learned in the first third of a run. Not tried.
4. *What it does not do:* the wide ensemble at $\beta_k=10^{-3}\beta_v$. There the capacities move much further than one Gaussian reaches.

**Steps on the larger grids** (added 2026-12-25; check `scripts/check_centre_start.jl`). The same recipe took 56, 146 and 549 Newton steps at 40, 256 and 1 730 nodes × 365 (E76), and most of them went less than 1 % of the way. Two causes tried on the real 40 nodes, one run each:

| start at 40 nodes | prices at their target from step 1 (as now) | larger prices, falling target |
|---|---|---|
| 100 MW per node not served beyond need | 56 steps | 54 |
| 1 000 MW (as now) | 56 | 58 |
| 43 000 MW: the start cost of 1 730 nodes | 115 | 96 |

- *Prices that violate $A^{\mathsf T}p=\beta c$ by 100 % at the start* are the textbook reason. **Not the cause:** the violation is gone after 14 steps, and the number of steps stays.
- *The start's cost:* `free_system` leaves 1 000 MW per node unserved whatever the size of the node, so the start costs 26, 106 and 640 times the end. That explains a factor of 2 of the 10. A share of the node's load would avoid it.
- *The rest is not explained.* The time is spent in the last steps anyway (1 740 of 6 100 s in the last 49), so it does not limit what we need now.

## 28.6 Open
- Why the steps of the solver get so short at 1 730 nodes (§28.5).
- A bound for $K$ that uses the sum over the year.
- The cold: a second level whose levels follow cheaply across tiles.
- Does the growth with the grid end? And a real grid with its few strong corridors.

## 28.7 Coarse vectors for levels and capacities, chosen by the matrix
Added 2026-12-27, not refereed. *Question of the implementing session (H82):* late solves with free capacities need 500 to 2 000 iterations; zone labels for the levels help at 3-hourly steps, larger joint blocks at 40 nodes daily. Is there one coarse space for both, without classes by carrier? ***Outcome, the same day: Prop. 83 is right and of no use here;** at a real state it asks for thousands of vectors per region (end of this section).* *Answer in theory:* yes, the standard one of domain decomposition (spectral coarse spaces, "GenEO"; named from memory, not looked up), and here the splitting it needs is there for free, because the matrix is a sum over limits.

**Setting.** $S$: the matrix on levels and capacities after the steps' own coordinates are eliminated, $J$ the regions, $S_{JJ}$ the blocks in use, $D$ their block diagonal, $c=\lambda_{\max}(D^{-1}S)$. Give every limit to one region. $\tilde S_J$: the matrix of the limits of $J$ alone, minimised over all coordinates that are not levels or capacities of $J$ (own units, lines out of the region with their limits, everything outside free).

**Proposition 83.** *(a) $\sum_J x_J^\top\tilde S_Jx_J\le x^\top Sx$. (b) Let $Z$ contain, for each $J$, the eigenvectors of $\tilde S_Jv=\lambda S_{JJ}v$ with $\lambda<\theta$. Then the preconditioner $\sum_JS_{JJ}^{-1}+Z(Z^\top SZ)^{-1}Z^\top$ has condition number at most $(c+1)\big(2+\frac{2c+1}\theta\big)$.*

*Proof.* (a) $x^\top Sx$ is a minimum over hidden coordinates of a sum over $J$; each term alone can only become smaller. (b) Largest eigenvalue: at most $c+1$. Smallest: take $x_J'=(1-\Pi_J)x_J$, $\Pi_J$ the projection on the chosen vectors; it is orthogonal for both forms, so $x_J'^\top S_{JJ}x_J'\le\theta^{-1}x_J^\top\tilde S_Jx_J$, in sum at most $\theta^{-1}x^\top Sx$. The rest $x-\sum x_J'$ lies in the span of $Z$ and has energy at most $2(1+c/\theta)x^\top Sx$. So $x$ splits into parts of total energy $\big(2+\frac{2c+1}\theta\big)x^\top Sx$, which bounds the smallest eigenvalue from below. $\square$

- **What a chosen vector is:** a change that costs $J$ much if all others keep still, and little if they may take the difference. Those are the exchanges between regions. Whether it is a level, a capacity or a mixture comes out of the eigenproblem; no names, and a new unit type needs nothing.
- **Cheap form.** For patterns constant in time the pencil is small: per region the joint energies of its stores and capacities ($F_t$ of §28.1, already computed), summed over the steps, against the same with the region's own limits. At most some 70 × 70. A pattern with a part on stores gets its own chain (a label with weights), a capacity part goes into the border of the coarse chain, exactly like the capacities in a block.
- $c$ can be as large as the number of regions, if all of them act on one pool. That is one or a few large eigenvalues, which conjugate gradients take care of; used as deflation instead of a sum the coarse part removes them.

**Toy** (`scripts/check_spectral_coarse.py`; ring of regions with 3 stores and 4 capacities each, 24 steps, weights spread over $10^4$, lines and own limits $10^{-4}$ softer than the units: exchange cheap, net change expensive; exploratory). Iterations to $10^{-6}$ and condition number:

| | 8 regions | 16 regions |
|---|---|---|
| blocks alone | 144; 7 750 | 132; 3 479 |
| + one label per region, levels only | 156; 7 948 | 144; 3 495 |
| + one label per region, levels and capacities | 131; 5 441 | 133; 3 148 |
| **+ local pencil, $\theta=0.1$** | **18; 20** (32 vectors) | **15; 25** (64 vectors) |
| + its cheap form | 18; 16 | 16; 23 |

Here the chosen vectors are just the capacities, four per region: labels for levels do nothing, and a single label for all capacities of a region hardly anything, since the exchange is between columns of the same kind. At softness $10^{-2}$ (45 and 55 iterations with blocks alone) the pencil gives 23 and 34, the labels 48 to 58. *A toy:* it shows that the choice works without names, not how many vectors the real system needs. That number is one small eigenproblem per region away.

**If the capacities are the problem,** the plainest coarse space is all of them as one dense block. My estimate of the cost, from sizes only: at 256 nodes ($k=1\,344$) some $10^{13}$ operations per matrix at 2 920 steps, at 1 730 nodes ($k=8\,688$) near $10^{15}$, too many per step. The pencil says which few combinations per region are needed instead.

**First measurement** (implementing session, `barrier/scripts/slow_vectors.jl`; 40 nodes daily, arrived state, 10 blocks; their numbers, not recomputed here): 3 values below 0.001, 8 below 0.01, 33 below 0.1. The slowest four are exchanges of capacity between one to three regions, the fifth is levels, further up mostly levels. Taking vectors out (same matrix, another right-hand side): 109 iterations, then 53, 34, 33, 32 with 5, 10, 20, 40 vectors.

*Prediction, before the same at 256 nodes × 3 hours was read* (64 blocks): the number of slow vectors goes with the number of regions. (1) 30 to 90 values below 0.01 (60 %). (2) Ten vectors save less than a third of the iterations there (60 %). *What it would mean:* vectors of the whole system are enough at 256 nodes (60 of them, with their images, some 6 GB), but not at 1 730 nodes with 430 blocks (some 350 vectors of 37 million coordinates, near 200 GB). There they have to be local, from the pencil or as the local parts of Ritz vectors.

**Vectors from a solve that stops as usual save nothing** (the same session, the same state and right-hand side, 109 iterations without any): 5, 10, 20, 40, 71 vectors from its first 76 iterations give 109, 109, 109, 107, 89. Such a solve has not seen the slow directions: its smallest Ritz value is 0.0031, against 0.00039 in the long one. *So my proposal to take them from the first solve of a step for the second is wrong at this size.* What remains is to build them region by region. *A side effect to look at:* the rule stopped that solve at 76 iterations, where a relative error of $10^{-3}$ in the energy norm needs 139. What is then missing in the step are mostly exchanges of capacity between regions. *Conjecture, not tested:* that is one reason why the steps get short when the capacities are nearly right (§28.6, first point).

**Two tests of the same day** (the same session, 40 nodes daily; its numbers).
- *Better solves do not save steps: the conjecture above is wrong there.* 56 steps and the same cost to 7 digits at every accuracy; iterations in total 8 973, 6 823, 4 716, 2 528, 1 759 at $10^{-5}$, $10^{-4}$, $10^{-3}$ (as used), $10^{-2}$, $3\cdot10^{-2}$. So looser solves are the larger gain, 2.7 times, if they hold in colder and larger cases (an earlier run at 0.1 stalled in the cold); to be tested at 256 nodes × 3 hours.
- *The pencil in its cheap form did not pass* (at most 3 vectors per block and 45 iterations were asked, from 108): capacities only, up to 5 per block, 34 vectors: 68 taken out, 86 added. With the levels following inside the block almost nothing is below 0.1. So at a real state the cheap form finds a part of the slow directions, not all as in the toy. The pencil over the whole year (Prop. 83 as it stands): see below.
- *At 256 nodes × 3 hours the levels are the slow part, not the capacities:* 298 iterations with everything free, 298 with the capacities held, 22 with the levels held.
- **The pencil over the whole year fails, dropped.** One block of 27 stores and 35 capacities has 2 470 vectors below 0.03 and 2 535 below 0.1, of some 9 900. *Probable reason:* in $\tilde S_J$ the lines out of a region cost only their own limits and the outside takes any difference for free, so in every single step a region's stores may do much as they like. That is a quarter of all time patterns, not a few exchanges. In the toy the levels had no such freedom, so the toy said nothing about it.
- *What the true slow vectors look like there:* the slowest ten live on about 2 % of the year each, some 7 days, and one free number per zone and step gives almost none of them (medians 0 to 0.05, up to 64 zones). So within a zone stores move against each other for a week. The labels of the coarse space are free in every step, so the short time is no obstacle, the common sign within a label is.

**256 nodes × 3 hours, arrived state** (the same session, `runs/H82/slow`; its numbers).
- *My predictions:* (1) wrong: 21 values below 0.01, not 30 to 90 (6 below 0.001, 67 below 0.1). (2) right: ten vectors save nothing (315 iterations with and without), 80 hardly anything (309).
- *The slow vectors are levels* (share 0.997), some 4 days long, stores against each other within a label; one free number per label and step gives 1 % of them, also with 64 zones.
- **The trouble is the upper end.** The largest eigenvalue is 63 with 64 blocks, and half of 2 500 Ritz values are above 5. That is $c$ of Prop. 83: all blocks answer one common change at once, and the sum of their answers is too large by their number. A coarse part that is *added* leaves this as it is (64); one that is *projected*, $z=y+Q(b-Sy)$ after the blocks' answer $y$, takes it away, as the solver of the rounds does (`cg.jl`, from the sums $F_tZ_t$ it stores, without a further product with $S$). At 40 nodes daily, one label per block: largest eigenvalue 9.5 → 4.3, iterations to an error of $10^{-3}$ 139 alone, 130 added, 72 projected.
- *Estimate for 256 nodes, before the data:* if the largest eigenvalue falls from 63 to 5 or so and the lower end stays, iterations fall by up to $\sqrt{63/5}\approx3.5$; and a single label for the whole grid should already do most of that, since what is counted 64 times is one change common to all blocks. (Largest eigenvalue below 15 with one label and projection: 60 %.)
- *Looser solves:* $10^{-1}$ has stalled late and $3\cdot10^{-2}$ is creeping; $10^{-2}$ goes the way of the old run with a third of its iterations so far.


**Projection at 256 nodes × 3 hours: the outcome** (the same session, `runs/H82/slow/ways.txt`, commit 6cee54d; its numbers). Arrived state, 64 blocks, random right-hand side, 1 500 iterations; "one label per block" is one more for all stores of small blocks.

| | iterations by the rule at $10^{-2}$; $10^{-3}$ | to a true error of $10^{-1}$; $10^{-2}$; $10^{-3}$ | eigenvalues | Ritz values above 5 |
|---|---|---|---|---|
| blocks alone | 64; 301 | 6; 172; 1 226 | $8.5\cdot10^{-5}$ to 63.4 | 1 210 |
| one label per block, added | 39; 191 | 7; 81; 511 | $1.4\cdot10^{-4}$ to 64.4 | 1 213 |
| **one label per block, projected** | **20; 80** | **2; 24; 152** | $1.5\cdot10^{-4}$ to 37.9 | 404 |
| 16 zones (99 labels), added | 38; 178 | 8; 71; 446 | $2.1\cdot10^{-4}$ to 64.4 | 1 213 |

It is in the solver now (`way=projected`). Whole runs at 40 nodes daily, tolerance $10^{-2}$, same cost: 56 steps and 2 528 iterations without, 55 and 1 728 with one label per block, 57 and 2 187 with one label for all.

**Lemma 86 (more vectors never hurt, if projected).** *$S$, $B$ symmetric positive definite, $Q_Z=Z(Z^\top SZ)^{-1}Z^\top$, $P_Z=Q_Z+(1-Q_ZS)B(1-SQ_Z)$. If $\mathrm{span}Z\subset\mathrm{span}Z'$, then apart from the value 1 on the coarse space all eigenvalues of $P_{Z'}S$ lie between the smallest and the largest eigenvalue of $P_ZS$ outside its coarse space.* *Proof.* With $X=S^{1/2}BS^{1/2}$ and $\Pi$ the orthogonal projection onto $S^{1/2}\mathrm{span}Z$, $P_ZS$ is similar to $\Pi+(1-\Pi)X(1-\Pi)$. A larger $Z$ restricts the form $X$ to a smaller space; its extreme values move inwards. $\square$ (Known for deflation, from memory. Checked: `scripts/check_nested.py`, 300 random systems. For *added* vectors it is false.)

- **My prediction is wrong** (largest eigenvalue below 15 with one label for the whole grid, 60 %). Every label has a free factor in every step, so the single label lies in the span of the labels per block (up to steps in which `even!` equalises weights). These give 37.9, a Ritz value and so a lower bound; so the single label has at least 37.9. No run is needed for that. It also explains why the single label needs more iterations at 40 nodes.
- *The estimate of iterations* (up to 3.5 times fewer): 3.8 by the rule at $10^{-3}$, 7 to 8 to a true error. The reasoning behind it was wrong as well: the largest eigenvalue fell by 1.7 only. What fell is *how many* are large, 1 210 → 404 of 1 500, and the lower end rose by 1.8.
- *The table understates the gain:* in the projected rows the errors are relative to what the start $Q_Zb$ leaves over, in the others to the whole solution. The rule is also more honest there: at $10^{-2}$ it stops after 20 iterations where 24 are needed; without the projection after 64 where 172 are needed. So the same tolerance means a more accurate solve with projection.
- **What the 404 are, open.** The best vector for a common change is the block's own answer to it, $S_{JJ}^{-1}b_J$, which reaches over several steps; the label has its diagonal part only, step by step. And the common changes may differ from region to region. The second is tested by 16 zones, projected (nested, so its largest eigenvalue is at most that of one label per block): if the 404 hardly fall, it is the shape.
- *Size at 1 730 nodes* (430 blocks, from sizes only): a chain of 430 labels over 2 920 steps is about 13 GB for its three arrays and of the order $10^{12}$ operations per step of the interior point; affordable, and there the number to beat is 430 instead of 64.

*Predictions for the four runs at H74 from its start* (`runs/H82/project`; written before I have seen anything of them). (1) One label for all needs more iterations in total than one per block (95 %), 1.3 to 3 times as many (60 %). (2) 16 zones save less than a quarter of the iterations against one per block and lose in seconds (65 %). (3) $3\cdot10^{-2}$ with projection arrives, with at most 10 % more steps than $10^{-2}$ with projection (60 %), although it crept without.

**What stays large under projection: probably the capacities, which are not in the coarse space.** *16 zones, projected (the other session's numbers, arrived state of H74):* largest eigenvalue 37.2 against 37.9, 376 Ritz values above 5 against 404; 18 and 79 iterations by the rule at $10^{-2}$ and $10^{-3}$ (20; 80), 20 and 127 to an error of $10^{-2}$ and $10^{-3}$ (24; 152). I had written that this would mean the shape of the label. *That was one possibility too few.*

**Lemma 87 (what the coarse space has to hold).** *Let $S=\mathrm{diag}(S^0_J)+A^\top CA$, $A=(A_J)$ the net changes that the coordinates of the blocks make in the common system, $C$ symmetric, $S_{JJ}=S^0_J+A_J^\top CA_J$, $B=\mathrm{diag}(S_{JJ}^{-1})$. If the coarse space contains the blocks' answers to common prices, all columns of $S_{JJ}^{-1}A_J^\top$ for every $J$, then the projected preconditioner is exact, $P=S^{-1}$.* *Proof.* What is left of a residual $f$ after the coarse part has $A_JS_{JJ}^{-1}f_J=0$ for every $J$: the blocks' answers $y=Bf$ make no net change, $A_Jy_J=0$. So $Sy$ has the blocks $S_{JJ}y_J+A_J^\top C\sum_{K\ne J}A_Ky_K=f_J$. $\square$ So only answers *with a net change that the coarse space misses* cost anything. A block answers with its levels **and with its capacities**; a label for levels can shift energy between steps, but cannot add any over the year.

*Toy* (`scripts/check_label_shape.py`: one pool, dense, all eigenvalues; stores that follow a price and stand at limits for hours; exploratory). Largest eigenvalue; iterations to $10^{-3}$ (not run past 1 200):

| blocks × stores, capacities per block; steps; stiffness of the pool | 10 × 6, **0**; 36; 1 000 | 10 × 6, 4; 36; 1 000 | 10 × 5, 2; 48; 1 000 | 10 × 5, 2; 48; 30 000 | 14 × 4, 2; 48; 5 000 |
|---|---|---|---|---|---|
| blocks alone | 9.96; 201 | 9.96; 1 176 | 9.95; 675 | 10.0; 1 053 | 13.97; 1 195 |
| one label per block, levels | 3.4; 34 | 8.6; 537 | 7.5; 303 | 9.8; 787 | 10.9; 780 |
| two labels per block (by behaviour) | 2.7; 30 | 8.6; 475 | 7.5; 272 | 9.8; 657 | 10.8; 622 |
| **one label and one vector for the block's capacities** | | **1.8**; 279 | **2.2**; 156 | **2.1**; 325 | **1.4**; 324 |
| one label and every capacity by itself | | 1.0; 30 | 1.7; 44 | 1.3; 97 | 1.1; 62 |
| the block's full answers (Lemma 87) | 1.0; 1 | 1.0; 1 | 1.0; 1 | 1.0; 1 | 1.0; 1 |

- *Without* capacities the level labels take the top down to 3, with them they leave it near the number of blocks, and more labels change nothing: that is the picture at H74.
- *Does not help, in the toy:* the full answers cut off a few steps away; the pool's stiffness raised in the blocks by their number (largest eigenvalue then at most 1 by Cauchy and Schwarz, but the lower end falls by as much).
- *Against it speaks:* with blocks alone the iterations at H74 were the same with the capacities held and free (298), and in the toy they are not. The toy exaggerates the capacities at the lower end. Toys have misled here before (Prop. 83).
- *The number of Ritz values above 5 is not a number of eigenvalues.* Without reorthogonalisation large ones come back as copies; in the toy one or two eigenvalues above 3 are left, dense count.

*The deciding test:* one label per block, projected, with the capacities held (as in `slow_vectors.jl`), at the same state. *Prediction, before the data:* the largest eigenvalue falls from 38 to below 10 (60 %). If so, one vector per block for its capacities belongs into the coarse space, weighted like the labels ($1/$ own stiffness); 64 columns more at 256 nodes. If not, it is the shape after all.

**Outcome of the test and of the runs at H74** (the other session's numbers, 2026-12-27, about 14:00).
- *Capacities held, one label per block, projected:* largest eigenvalue **6.4** against 38 with them free. **The prediction (below 10) is right;** Lemma 87 names the cause. Iterations fall much less: 152 → 117 to an error of $10^{-3}$, 80 → 69 by the rule. So the large eigenvalue belongs to a few directions, which conjugate gradients deal with quickly; the remaining work is in the levels. *The toy was right about the cause and far off about the gain* (it had about half the iterations).
- *Consequence, their decision, and I agree:* no capacity vectors for now. Solves are 2 213 of 3 382 s; a gain of 1.2 to 1.3 there is 10 to 15 % of the time. Holding the capacities is a stand-in for having them all in the coarse space, not a bound: held, the levels are stiffer than when the capacities follow. *When it may matter:* at 1 730 nodes the largest eigenvalue can grow with the 430 blocks. The same test at a kept state of H82b would show it.

| from the start of H74 | steps | iterations | seconds |
|---|---|---|---|
| no coarse part, $10^{-3}$ (as before) | 307 | 82 642 | 11 698 |
| no coarse part, $10^{-2}$ / $3\cdot10^{-2}$ / $10^{-1}$ | 307 / 337 / 378 | 37 003 / 41 643 / 50 690 | 5 487 / 7 860 / 7 851 |
| 16 zones added, $3\cdot10^{-2}$ | 340 | 31 730 | 6 086 |
| **one label per block, projected, $10^{-2}$** | **306** | **12 868** | **3 382** |
| 16 zones, projected, $10^{-2}$ | 306 | 12 231 | 3 259 |
| one label per block, projected, $3\cdot10^{-2}$ | 319 | 11 430 | 3 721 |
| one label for the grid, projected, $10^{-2}$ | 303 | 25 690 | 6 170 |

Same cost to 8 digits, 6.4 times fewer iterations and 3.5 times less time than before. Some runs shared a node. H82 goes on with one label per block (H82b).
- *Predictions:* (1) one label for all needs more iterations: right; 2.0 times as many, inside the 1.3 to 3 predicted. (2) 16 zones save less than a quarter: right (5 %); lose in seconds: **not shown**, 4 % faster, within what sharing a node does. (3) $3\cdot10^{-2}$ projected arrives with 4 % more steps: right (at most 10 % predicted); but it is not faster than $10^{-2}$.
- *Looser solves without the coarse part cost more in the end:* $3\cdot10^{-2}$ and $10^{-1}$ need more steps and more iterations than $10^{-2}$.

## 28.8 How many steps: the start, the target, more correctors per matrix
Added 2026-12-27. *Question:* the solver needs 55, 145, 549 steps at 40, 256, 1 730 nodes (daily). At 1 730 nodes × 3 hours it had still not met the costs after 300 steps. Why, and what helps? *Answer so far:* more correctors per matrix halve the steps, but at 40 and 256 nodes they cost more seconds than they save. The large shedding at the start, which I had suspected, is not the cause.

**The solver** (`weighted_centre`): all products price × room aim at 1 from the first step on; predictor and one corrector; 95 % of the way to the wall. **Suspected causes, from the first steps:** (1) the start has 1 000 MW of shedding more than needed at every node and step, cost $7.8\cdot10^{12}$ against $6\cdot10^{10}$ at the end (256 nodes); (2) prices $1/u$ are too low for the costs by the factor $\beta\cdot$cost$/$number of limits (694 at 40, 3 020 at 256 nodes), and until $A^\top p=\beta c$ holds the steps are short; (3) the target falls too timidly, the steps taken after the corrector are much longer than the predictor's.

**Tried** (`scripts/check_steps.jl`: own loop with the solver's own matrix and solve, projected, $10^{-2}$, 16 threads; exploratory, no predictions written before the first 16). All arrive at the same cost to 7 digits. Steps / iterations / seconds:

| | 40 nodes | 256 nodes |
|---|---|---|
| **as it is** | 55 / 1 728 / 30 | **145 / 6 815 / 273** |
| start with shedding of 10 % of the mean load | 57 / 1 975 / 32 | 137 / 7 428 / 284 |
| products that match the costs at the start; no more correctors | 62 / 3 077 / 46 (other target rule) | 146 / 9 246 / 327 |
| the same, up to 3 more correctors | 45 / 3 543 / 46 | 98 / 14 037 / 457 |
| the same, target fitted to the last step length | 52 / 3 995 / 51 | 93 / 14 374 / 463 |
| and less shedding | 48 / 3 780 / 48 | 86 / 14 144 / 457 |
| and up to 6 more correctors | 40 / 4 346 / 53 | **73** / 16 108 / 495 |
| 3 or 6 more, only while a solve takes ≤ 15 iterations | – | 116 / 9 984 / 347; 113 / 10 849 / 452 |
| 6 more, only while ≤ 25 | – | 100 / 11 084 / 369 |
| the target with the best step, 3 more correctors | not within 400 steps | 99 / 17 964 / 586 |

- *Cause (1) is refuted:* 137 against 145 steps. *Cause (2) by itself also:* the costs are met after 15 instead of some 100 steps, but then the products have to come down from 3 000, and that takes as long. This is what the other session found with cooling (164 and 185 steps). *Cause (3)* is real: correctors save a third to a half.
- **When it pays.** 72 steps fewer cost 9 300 iterations more: a gain only if a matrix costs more than about 125 iterations. In the other session's runs it costs 12 to 13. So not worth building at these sizes.
- *Where it might:* solves take 8 to 12 iterations early and 60 to 100 late. Down to a mean product of 10 the matched start needs 38 to 51 steps and 25 to 30 % of the iterations. The more of all steps are early ones, the better for it, and with the size their share seems to grow.
- *Keeping an old preconditioner for several steps,* which I had suggested, was tried by the other session: 58 and 57 steps instead of 55, but 1.5 to 1.8 times the iterations. No.
- *My predictions for the four runs with correctors only while solves are cheap* (before their data; the fourth, 6 more while ≤ 15 with the start as it is: 115 / 11 002 / 492): 85 to 110 steps: right for one of four; 7 500 to 10 500 iterations: right for one of four; not faster than 273 s: right for all.

**One test at 1 730 nodes daily, agreed with the other session** (present solver and matched start with 3 correctors while solves take ≤ 25 iterations, same script, same cores: `check_steps.sbatch`, tasks 20, 21). *Rule, before any data:* worth building only with fewer than 275 steps **and** fewer seconds than the present solver. *Predictions:* 140 to 240 steps (60 %); fewer seconds (55 %). *And for their cooling run there from 10⁴* (seen so far: step 80, mean product 698): 235 to 335 steps (65 %).

*Seen by 2026-12-27, 17:50* (the present solver, task 20, still runs): matched start with correctors (`start=0.5,0.1 0,3,0.95,fit,25`, so also with less shedding at the start and the fitted target) **192 steps**, 565 solves, 29 216 iterations, 8 336 s, on a node shared with two other runs; the costs are met at step 38, mean product below 10 at step 74 after 1 590 s. The prediction for the steps is right and the first condition holds; the second, the seconds, waits for task 20. *Cooling:* not finished at step 320 (mean product 1.52, from $10^4$) and 380 (1.37, from $10^2$); the second run alone already rules out 275 steps, and my 235 to 335 is about to fail.

**A stall in this version, found by the other session** (2026-12-27, about 17:55, in its draft at 40 nodes). Both step lengths go to 0 and one price falls by a factor of 20 per step, for good. *Cause:* the second-order term, up to $10M$, is always taken in. At a limit whose product is tiny the aim $M-sp-10M$ is negative, the price is pushed towards 0, and the limit blocks every step by itself. *Its guess that my greedy target failed in the same way is right:* in that log (40 nodes, best $M$, 3 correctors) everything else had arrived by step 50, mean product 1, while one product is $7\cdot10^{-37}$, at step 100 $6\cdot10^{-102}$. So "not within 400 steps" in the table says nothing about the greedy target. *Cure of the other session:* take the corrector only if it does not shorten the two steps together, as `weighted_centre` does: 51 steps, 3 282 iterations at 40 nodes. *At the root:* the aim of a product should never be below a fraction of $M$, as in the later correctors ($0.1M$); not tried.

*Consequence.* Task 21 did not stall, but a version that can is not one to build. The other session judges the corrected version, one run at 1 730 nodes daily started at 17:53, by the same two conditions; that is a second try and is to be reported as one, beside task 21. *My predictions, written before I saw any output of it:* 180 to 230 steps (65 %); fewer seconds than task 20 (65 %); no stall (85 %).

*The seconds of task 21:* 8 336 s; at 17:56 task 20 had run 9 322 s including some two minutes of start-up and was not done. So the second condition holds for task 21 as well, by how much is still open.

**The pair is complete (2026-12-27).** 1 730 nodes, daily, same cost to 7 digits:

| | steps | iterations | seconds |
|---|---|---|---|
| present solver (task 20) | 556 | 21 161 | 9 202 |
| matched start, 3 correctors, fitted target (task 21) | **192** | 29 216 | 8 336 |
| *second try:* the same with the corrector only where it does not shorten the step (the other session's version, 4171709_2) | **193** | 28 643 | 8 136 |
| cooling from $10^2$ (4170956_2) | 406 | 40 396 | 11 887 |
| cooling from $10^4$ (4170956_3) | 352 | 39 619 | 12 354 |

*The rule as written* (fewer than 275 steps and fewer seconds) is met by task 21. But it is 9.4 % faster, on a node shared with two other runs, and we had agreed later that less than 20 % decides nothing. So: **the steps are settled, the seconds are not**, and this version can stall. *Predictions:* 140 to 240 steps right, fewer seconds right; cooling 235 to 335 steps **wrong**, both runs need more. **Cooling is out:** more iterations than either.

**The corrected version (2026-12-27, 20:15), a second try after task 21.** It arrives after 193 steps, without a stall, no solve given up, same cost. Both conditions as written are met; it is 11.6 % faster than the present solver, on another node, so by the agreed limit of 20 % *the seconds stay undecided*, as for task 21. My three predictions (180 to 230 steps, fewer seconds, no stall) are right. Two versions of the matched start now save 9 and 12 % of the time and two thirds of the steps; a solve costs more there (28 600 iterations against 21 200). What decides is a pair on equal nodes.

**The pair on one node (2026-12-27, 22:32, 4172201): no gain, not built.** Rule agreed before the data: at least 5 % fewer seconds passes, within 5 % is no gain. Side by side, 16 cores each, same cost to 8 digits, no solve given up:

| | steps | solves | iterations | seconds | matrices | solves, s |
|---|---|---|---|---|---|---|
| present solver | 556 | 1 112 | 21 161 | 8 154 | 3 773 | 3 684 |
| corrected version | 193 | 561 | 28 643 | 7 852 | 2 517 | 5 206 |

3.7 % fewer. The 9 and 12 % of the single runs were mostly the nodes. *Where the time goes* (read from the logs afterwards): the corrected version has met the costs after 645 s, and 5 550 s, 71 % of all, bring the sum of the products (in units of variables$/\beta$) from 10 to its end at 2.70, in 82 steps of 45, 83 and 130 s, with 84, 156 and 239 iterations per solve. The present solver has no such stretch: it keeps the products at their end value and meets the costs last.
*So the two differ in what they have on the way.* Cost above the end, and seconds:

| | +7 to 9 % | +2 % | end |
|---|---|---|---|
| corrected version (costs met to 0.6 % and better) | 2 330 | 4 320 | 7 852 |
| present solver (costs met to 7 % and 4 %) | 6 100 | 6 560 | 8 154 |

*For later, not a reason to build now:* where capacities a few percent above the optimum are enough, for example as a start of a chain at $\beta_k\ll\beta_v$, the matched start stopped early takes about a third to two thirds of the time. A new question with a rule of its own, if it comes up.

