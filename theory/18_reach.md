# 18. Far followers without far work

2026-12-24. Experiment E53 (`docs/barrier_test.md`, last section) refuted the plan of [reviews/02](reviews/02_sparsity.md): one chain over the year per store node, with followers within *two hops*, loses too much from 76 nodes on, and joint blocks of stores do not repair it. What is missing is reach: the unit that answers a store can be far away. With followers *anywhere* the loss factor $K_t$ stays small (90 % of the steps below 4.4 at 256 nodes), but then every direction touches the whole grid.

## In short
- **For a solver, reach costs nothing.** Eliminate each step exactly, and approximate only what is left, the coupling of the store levels, by one chain per store node. Iterations to $10^{-6}$: **20, 44, 45 at 40, 76, 256 nodes** instead of 323 to 375 at 256. One solve of the steps per iteration. A bound without $T$ is proved (Prop. 17).
- That passes the rule of X4 (at most 100 at 256 nodes, growth at most 2.5 from 40), with a different preconditioner from the one named there. It is good news for the optimiser (16) and for the closed capacity scores (X8).
- **For the sampler,** the far part of the directions is nearly the same for all stores of a region: four common responses per region bring $K_t$ from 47 / 177 (median, 90 %) with two hops to 2.7 / 9 at 256 nodes, against 2.2 / 4.6 with followers anywhere. One common response is not enough. How that could be turned into cheap exact draws is sketched in 18.3; nothing of it is built.
- *Limits:* the states at 256 nodes have not arrived; everything is at $\beta=4\cdot10^{-5}$ and with given capacities.

## 18.1 The solver
Let $x_t$ be the inside coordinates of step $t$ (units, angles, links), $e$ the store levels, $d_t=e_{t+1}-e_t$. $F_t$ is the energy of a level change $d_t$ when everything inside the step follows optimally (the Schur complement of step $t$). After elimination of all $x_t$ the matrix of the year is
$$S=D^\top\mathrm{diag}(F_t)\,D+\Lambda,$$
$D$ the difference in time, $\Lambda$ the level limits (diagonal). Replace every $F_t$ by its diagonal blocks $\hat F_t$ per store node. The result $\hat S$ consists of separate chains over the year, one per store node.

**Proposition 17.** *Let $\hat F_t\le K_tF_t$ and $F_t\le p_t\hat F_t$, $K=\max K_t$, $p=\max p_t$. Then the year's matrix, preconditioned by exact steps and the chains $\hat S$, has all eigenvalues in $[1/K,\,p]$. Conjugate gradients reach the relative error $\epsilon$ in the energy norm after at most $\tfrac12\sqrt{Kp}\,\ln\tfrac2\epsilon$ iterations.*

*Proof.* Block elimination is exact in $x$: there the eigenvalues are 1, the others are those of $\hat S^{-1}S$. $D^\top\cdot D$ and adding $\Lambda\ge0$ keep the inequalities, since $K,p\ge1$: $S/p\le\hat S\le KS$. The rest is the usual bound. $\square$

$K_t$ is the number of E53 with followers anywhere. $T$ does not appear, and both numbers come from single steps.

| | 40 nodes | 76 | 256 (every 6th step for $K_t,p_t$) |
|---|---|---|---|
| $K_t$, median / 90 % / largest | 1.03 / 1.4 / 8.7 | 1.6 / 4.3 / 31 | 1.8 / 4.5 / 13 |
| $p_t$ | 1.04 / 1.6 / 6.2 | 1.6 / 2.9 / 12 | 2.2 / 3.9 / 6.7 |
| iterations to $10^{-2}$ (largest of three right-hand sides) | 5 | 6 | 10 |
| to $10^{-4}$ | 13 | 28 | 29 |
| to $10^{-6}$ | 21 | 44 | 45 |
| bound for $10^{-6}$ | 53 | 137 | 68 (from the sampled steps) |
| the same with two hops (E53), to $10^{-6}$ | 116 | 206 | 375 |

(`scripts/check_reach.py solve STATE`, 7 to 57 s; states of H32 and H31.)
- **Cost of an iteration:** one solve of all steps, if one iterates on the levels only (the script makes two), plus the chains: $O(TN\log N)$ entries on near-planar grids. The steps are independent of each other.
- **Set-up per matrix:** a sparse factor of every step and the entries of its inverse at the store nodes. Selected inversion gives those at about the cost of the factorisation, $O(TN^{3/2})$. (The script uses dense algebra.)
- **Joint blocks for a region, without $N^2$** (added 2026-12-24; `scripts/count_selected.py`, square grids, a store at every node). $F_{ij}=g_i^\top Wg_j-(A^\top Wg_i)^\top M^{-1}(A^\top Wg_j)$ needs $M^{-1}$ only between the neighbourhoods of the two nodes. Operations per step beside the factor:

  | nodes | factor | half solves, dense | half solves along the elimination tree | selected inversion, regions along the dissection | square tiles 2 × 2 |
  |---|---|---|---|---|---|
  | 256 | $1.9\cdot10^5$ | $3.2\cdot10^6$ | $8.9\cdot10^5$ | $5.4\cdot10^5$ | $7.6\cdot10^5$ |
  | 1 024 | $2.4\cdot10^6$ | $8.6\cdot10^7$ | $1.7\cdot10^7$ | $6.1\cdot10^6$ | $1.4\cdot10^7$ |
  | 10 000 | $1.1\cdot10^8$ | $1.6\cdot10^{10}$ | $1.8\cdot10^9$ | $2.5\cdot10^8$ | $1.4\cdot10^9$ |

  Regions along the dissection are its leaves (about 3 × 3 nodes) and pieces of three nodes along one line of a separator; then nearly all entries needed lie in the pattern of the factor; the rest is supplied by one extra clique per region (the nodes around it), which makes the factor 12 to 47 % dearer, less on larger grids, and is counted in the table. (Corrected after [reviews/08](reviews/08_skipping_long_steps.md): only for a single leaf no extra clique is needed.) A region across a separator needs far more. *Price:* iterations to $10^{-6}$ with one chain per store / regions along the dissection / tiles of 4 × 4: 26 / 23 / 15 (256 × 16), 50 / 29 / 25 (256 × 64), 24 / 20 / 16 (1 024 × 16), gas at 1/8 of the nodes. At $N=T=10\,000$ one round then costs about $5\cdot10^{12}$ operations (factor 1.2, blocks 2.4, 34 iterations 1.1) against $2\cdot10^{13}$ with tiles and half solves along the tree. Below 1 000 nodes the latter are simpler and as good.
- *Compared with the direct factorisation* at 256 × 365 (16 §16.3: $6\cdot10^{11}$ operations): about $10^9$ to $10^{10}$ for 45 iterations plus the set-up.

## 18.2 How different are the far responses?
Test: a store has its own followers near by, plus $q$ common responses per region, the same for all stores of the region: the leading $q$ singular vectors, in the energy of the step, of the responses of its nodes.

| 256 nodes, 12 steps: $K_t$, median / 90 % / largest | |
|---|---|
| followers anywhere | 2.2 / 4.6 / 10 |
| within 2 hops only | 47 / 177 / 202 |
| 2 hops of the store + 1, 2, 4 common (32 regions) | 44 / 172, 27 / 95, 14 / 24 |
| **the region and 2 hops around it (78 coordinates)**, no common one | 26 / 113 / 159 |
| the same + 1 common | 20 / 52 / 68 |
| the same + 2 common | 7.9 / 23 / 49 |
| **the same + 4 common** | **2.7 / 9.0 / 13** |
| 8 large regions (183 coordinates) + 4 common | 2.4 / 11 / 12 |

At 76 nodes regions of at most 16 store nodes with 2 common responses already reach the median and 90 % of "anywhere" (2.2 / 4.9), with a worst step of 30.
- The far field of a region has a small rank, but not rank one. The same four are enough for regions of 15 and of 61 nodes: that is what a hierarchy of regions needs.
- 24 steps at 40 and 76 nodes, 12 at 256: a first look, not a measurement of the worst case.

## 18.3 Sketch: exact draws with four far numbers
All directions are computed from $r$ alone, also the regions' common responses $\varphi_1,\dots,\varphi_q$: leading vectors of solves with $M(r)$. So the sampler stays exact, whatever the regions are. What is left is the cost of a line draw, which needs the sum over all limits it moves.
1. For a store of region $A$ the far limits move by $y\,c\cdot\varphi_a$, $c\in\mathbb R^q$ its coefficients. Once per region and step, compute the first and second moments of the far limits: $g=\sum_a(k/u_a-r_a)\varphi_a$ and $h=k\sum_a\varphi_a\varphi_a^\top/u_a^2$; keep the few limits with a large share in a list.
2. They give the far part of the line's log density up to third order, with an explicit bound on the remainder. While the stores of $A$ are drawn, the far limits change only through the sum $C$ of the coefficients drawn so far, so the same moments serve all of them.
3. Decide each draw with these bounds (upper and lower envelope of a rejection sampler). Only if the random number falls between them, evaluate all far limits.

*Exact*, because the moments only speed up the evaluation of the true density; the decision is the same as without them. **What is not allowed:** to split the acceptance into factors that depend on the state at which the moments were taken. An expansion around $k/r_a$, which depends on $r$ only, would be allowed.
*Cost per pass:* per store and step the near limits plus $O(q^2)$; per region and step $O(Nq^2)$ for the moments. With regions of about $\sqrt N$ nodes $O(TN^{3/2}\log T)$; with nested regions, each responsible for the ring between itself and its parent, $O(TN\log N\log T)$. Open: how often step 3 needs the full sum, and whether $q=4$ holds at larger sizes.

**Order of work.** Directions with followers anywhere first, as planned in X5: they show whether the passes behave. (Another way to far followers, without any direction: a trajectory for all coordinates, [19](19_solver_ideas.md).) The far moments are an acceleration of the same sampler with nearly the same directions and can come later.
**Prediction for X5 with followers anywhere** (2026-12-24, before its data): at most twice the passes of the full elimination tree at every size tested (65 %).
**Outcome** (E53, H35): right. 1.0 to 1.2 times on the synthetic grids up to 256 × 64, without growth; 0.45 instead of 5.1 s per round on the real 40 nodes.

## 18.4 What it means for the optimiser
Note 16 assumed 200 iterations per Newton step. At the sampler's temperature 10 to 45 are enough, with a proved bound. Two things are still missing, and they are the ones named there: **much colder** $\beta$ (does $K$ stay bounded?), and **free capacities**. Both are X10; its preconditioner is now this one.
