# 18. Far followers without far work

2026-12-24. Experiment E53 (`docs/barrier_test.md`, last section) refuted the plan of [reviews/02](reviews/02_sparsity.md): one chain over the year per store node, with followers within *two hops*, loses too much from 76 nodes on, and joint blocks of stores do not repair it. What is missing is reach: the unit that answers a store can be far away. With followers *anywhere* the loss factor $K_t$ stays small (90 % of the steps below 4.4 at 256 nodes), but then every direction touches the whole grid.

## In short
- **For a solver, reach costs nothing.** Eliminate each step exactly, and approximate only what is left, the coupling of the store levels, by one chain per store node. Iterations to $10^{-6}$: **20, 44, 45 at 40, 76, 256 nodes** instead of 323 to 375 at 256. One solve of the steps per iteration. A bound without $T$ is proved (Prop. 17).
- That passes the rule of X4 (at most 100 at 256 nodes, growth at most 2.5 from 40), with a different preconditioner from the one named there. It is good news for the optimiser (16) and for the closed capacity scores (X8).
- **For the sampler,** the far part of the directions is nearly the same for all stores of a region: four common responses per region bring $K_t$ from 47 / 177 (median, 90 %) with two hops to 2.7 / 9 at 256 nodes, against 2.2 / 4.6 with followers anywhere. One common response is not enough. How that could be turned into cheap exact draws is sketched in 18.3; nothing of it is built.
- *Limits:* the states at 256 nodes have not arrived; everything is at $\beta=4\cdot10^{-5}$ and with given capacities.
- **In the cold (§18.5, added later the same day):** choose the regions by coupling instead of by hops. 256 nodes at $5.6\beta$: 24 instead of 68 iterations, with smaller blocks; 19, 17, 24 at 40, 76, 256 nodes, no growth like $N$.

- **Finer steps (§18.8, 2026-12-26):** one coarse vector per *group and zone* instead of per zone: 41 instead of 244 iterations at hourly steps and 40 nodes, 21 instead of 28 at 1 730 nodes daily. Why: Prop. 61.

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

## 18.5 Regions by coupling, not by distance
2026-12-24, night. **Why:** at constant coldness the iterations of the real system rose to 26, 26, 65 at 40 nodes × $4\beta$, 76 × $2\beta$, 256 × $5.6\beta$ (X25), and larger regions did not help. *How:* $F_t$ of all stores and steps, the level limits and one right-hand side taken from end states of those runs (`scripts/extract_levels.jl`), conjugate gradients on the levels alone (`scripts/check_regions.py`). With the regions as built this gives the prototype's counts exactly (26, 21, 68 on these states). One right-hand side per state. *Confirmed in the sampler the same night (E70, X26; 6 to 8 rounds per state, largest group 16):* 17.2, 16.8, 21.9 iterations at 40, 76, 256 nodes instead of 26.9, 21.7, 56.8, and 18.1 instead of 19.4 at 40 × 2 920 ($8\beta$); half the seconds per round at 256 nodes.

**What the slow directions are.** At 256 nodes 11 eigenvalues lie below 0.1, the smallest is 0.0115. The eight smallest have 90 % of their energy in one to twelve steps of the year and in two to four regions, nearly always the same four, and 0.87 to 1.0 of it in reservoirs (both chains). (40 nodes: pumped stores of the same few regions, one to four steps.) So nothing in them spans the grid or the year: *in a few steps water of one reservoir replaces that of another for next to nothing, while more water in all of them together is dear.* The regions, made by hops, cut such groups apart.

**Proposition 32.** *Let $F>0$ have blocks $F_{ab}$, $\hat F$ its diagonal blocks, $\sigma_{ab}=\lVert F_{aa}^{-1/2}F_{ab}F_{bb}^{-1/2}\rVert$ for $a\ne b$, $\sigma_{aa}=0$, and $\varrho$ the largest eigenvalue of the matrix $(\sigma_{ab})$. Then $(1-\varrho)\hat F\le F\le(1+\varrho)\hat F$. For two blocks both ends are attained.*

*Proof.* With $w_a=F_{aa}^{1/2}v_a$: $|v^\top Fv-\sum_a|w_a|^2|\le\sum_{a\ne b}\sigma_{ab}|w_a||w_b|\le\varrho\sum_a|w_a|^2$. For two blocks take the singular vectors of $\sigma_{12}$ with either sign. $\square$

With Prop. 17 the year's eigenvalues lie in $[1-\max_t\varrho_t,\,1+\max_t\varrho_t]$. So **what a region must contain is the pairs with $\sigma$ near 1 in any step**, wherever they are; everything else may stay apart. As a bound it is weak (40 nodes: $\varrho_t$ median 0.02, but up to 3.3, where the lower end says nothing; no violation in 219 checked cases). It is used as a rule for the choice:

1. Per step $c_{ij}=F_{ij}/\sqrt{(F_{ii}+\lambda_i)(F_{jj}+\lambda_j)}$, $\lambda$ the level limits.
2. $A_{ij}=\max_t-\frac12\log(1-c_{ij}^2)$. The worst step counts: with the mean over the steps 39 instead of 24 iterations.
3. Join greedily the two groups of *stores* (not of nodes) with the largest $\sum A_{ij}/\sqrt{|a||b|}$, up to a largest size, until nothing above 0.02 is left.

| iterations, rule of the prototype | hops, 4 nodes (as built) | one store each | by coupling, at most 8 stores | **at most 16** | at most 32 |
|---|---|---|---|---|---|
| 40 × 365, $4\beta$ | 26 | 33 | 21 | **19** | 15 |
| 76 × 365, $2\beta$ | 21 | 63 | 21 | **17** | 16 |
| 256 × 365, $5.6\beta$ | 68 | | 39 | **24** | 22 |
| 256, other chain, groups from the first | 71 | 103 | 49 | **25** | 22 |

- **No growth like $N$ is left:** 19, 17, 24 at constant coldness. And it is cheaper: at 256 nodes 521 groups, most of them single stores, $\sum b^2=1\,518$ instead of 7 536 entries per step, $\sum b^3$ an eighth.
- The groups carry over to an independent chain.
- *Larger regions by hops:* 68, 64, 56, 52 at 4, 8, 16, 32 nodes. My prediction (16 halves the iterations of 4), taken from toys, was wrong: toy grids have no such group.
- *A second level* with one unknown per region and step, added to the chains: 71 (all stores), 69 (reservoirs and pumped stores), 60 (the two apart). Useless, as in 28 §28.3 on toys: the slow directions are exchanges *between* regions, not sums over them. *(Overtaken by 18.8.)*
- *Whole nodes* by the same rule, at most 8 nodes (needed when capacities sit in the blocks): 26 and 29.
- **Exact as before:** any symmetric positive definite matrix made from $\rho$ and fixed data will do. Choose the groups in the warm-up, then keep them.
- *Open:* does a largest size of 16 stores suffice at 1 730 nodes, where one reservoir region has many more nodes? If a group must grow with the grid, groups may overlap or be split by a second pass of the same rule.

**How many steps does the choice need?** It takes $F_t$ between all stores, so $N_s^2$ numbers and the dearest dense product of the method. Largest group 16; iterations on the same state / on the other chain:

| steps used | 40 nodes | 76 | 256 |
|---|---|---|---|
| all 365 | 19 | 17 | 24 / 25 |
| 92, evenly spaced | | | 24 / 26 |
| 46, evenly spaced, three different offsets | 19 | 17 | 24 / 27, 28 / 29, **42 / 42** |
| 23, evenly spaced | 33 | 21 | **67 / 57** |
| **picked by the solver**: 12 | 19 | 27 | 40 |
| **after a second pass: 14 to 24** | **19** | **17** | **25 / 26** |

- Evenly spaced steps are a matter of luck below some 90: a direction that sits in one step is seen only if that step is among them.
- *Picked by the solver* (`place` in the script): run the solve once with any groups, keep the vectors $z$ of its iterations, form the approximate eigenvectors (Lanczos) with values below 0.5, and take the 12 steps that hold most of their energy, each weighted by one over its value. Choose groups from the coupling in these steps only; repeat once with the new groups and add the 12 new steps. Costs two solves and some 24 dense $F_t$, **whatever the number of steps of the year.** One state per size, single stores as first groups.
- *Cost at 1 730 nodes, counted:* some 4 300 stores and 6 000 coordinates per step. By the half solves ($F=G-B^\top B$) about $10^{11}$ multiplications per step, seconds; 24 steps are a minute or two, once per run. So no sparse form is needed there. The digits lost in $G-B^\top B$ do not matter for a choice.

## 18.6 Near-optimal capacities are harder; an extra solve in the hard steps
Added 2026-12-25. Check: `scripts/check_hard_steps.py`, on level systems taken by `extract_levels.jl` from single states of runs.

**The new series (X29) at 40 nodes needs 33 iterations at accuracy 0.03, where X25's 40 nodes took about 20.** Like for like, at 0.1 and by the prototype's rule:

| | single stores | groups up to 8 | up to 16 | up to 32 |
|---|---|---|---|---|
| new series, 40 nodes, near-optimal capacities | 143 | 35 | **25** | 20 |
| the same, half of the batteries and hydrogen stores made tiny | 126 | 19 | 14 | 11 |
| X25, 40 nodes, ample capacities | | 21 | 19 | 15 |
| X25, 256 nodes, two states | | 39 / 49 | 24 / 25 | 22 / 22 |

So 1.3 times harder, and of the same kind: exchanges in 1 to 2 steps between neighbouring groups; batteries now take part. *Reading, not shown:* where generation is scarce, stores set the balance of single steps, and so they couple more strongly.

**Tried: in the 12 to 48 steps where the soft directions sit, one exact solve for the levels of all stores, before and after the groups.** With groups up to 16: new series 25 → 20, X25's systems 19 → 18 and 24 → 23. 12 steps do as much as 48. In all steps 25 → 13 and 19 → 11, but such an iteration costs an estimated two to three times as much. *Not worth a new part:* groups up to 32 reach the same 20, and whether they pay is a question of seconds, not of iterations.

## 18.7 Many small stores and one price: zones as a coarse space
Added 2026-12-25, after the first rounds at 1 730 nodes needed 274 iterations instead of the 50 to 75 I had predicted. Check: `scripts/check_coarse.py`. Tests on single states; no proposition.

**What was missed.** Seen from the stores a step is $F_t=D_t+W^\top K_tW$: $D_t$ the stiffness of each store by itself, $K_t$ that of the node prices. Where the lines are open a whole region has one price, $K_t\approx g\,11^\top$ there. Two stores then couple by $g/(d+g)$, which for a store of a few MW is below any threshold, but all together they have the value $1+\sum_ig/d_i$. *The more stores share a price, the larger it gets, and no group of 16 or 64 can hold it.* Measured by the other session on 48 steps (campaign H63): per step 4 values above 3 (at most 10, up to 43), each carried by some 160 stores; and 7 below $\tfrac13$, each on about 5 large stores. The second kind is the exchange of §18.5 and wants larger groups. The first wants something else.

**The coarse space.** The grid is cut into $r$ zones by hops. Per zone $z$ and step $t$ one vector on the levels:
$$Z_{i,(t,z)}=\frac{1}{F_{t,ii}+F_{t-1,ii}+\Lambda_{t,ii}}\ \text{ for the stores }i\text{ of }z,\qquad 0\text{ else.}$$
That is how far each store gives way to a common price; stores at a limit do not move. With $E=Z^\top SZ$, $Q=ZE^{-1}Z^\top$ and the groups' chains $M$: preconditioner $(1-QS)M^{-1}$, start $Qb$ (deflation). Adding $Q$ to $M^{-1}$ instead would leave large values where they are. $E$ is a chain in time with $r\times r$ blocks, so $O(Tr^3)$.

**Iterations at accuracy 0.1** (0 / 8 / 16 / 32 zones):

| groups | 40 nodes, year | 256 nodes, year | 1 730 nodes, 48 steps |
|---|---|---|---|
| at most 16, threshold 0.02, from 24 steps | 42 / 23 / 20 / 18 | 41 / 29 / 25 / 25 | 51 / 38 / 37 / 31 |
| at most 64, 0.002, from 24 steps | 31 / 16 / 15 / 12 | 25 / 16 / 14 / 14 | 22 / 17 / **15** / 15 |
| at most 64, 0.002, from all steps | 18 / 13 / 12 / 11 | 20 / 14 / **13** / 13 | 21 / 18 / 15 / 15 |

- **Both parts are needed, and 16 zones are enough at every size.** With them no value above 3 is left anywhere. 12, 13, 15 iterations at 40, 256 and 1 730 nodes: *hardly any growth.*
- *The 48 steps are easier than the year:* with the blocks of the run they take 40 iterations, the year 258. So the last column shows that it works, not what the year will need.
- *Vectors that do not work:* the same amount or the same typical softness for a store in all steps. They push stores that stand at a limit, and the coarse matrix becomes nearly singular; the iterations go up.
- *Cost.* Per iteration $S$ is applied once more, unless $F_tZ_t$ and $F_tZ_{t+1}$ are kept (at 1 730 × 365 and 16 zones 0.3 GB, for the hourly year 8 GB, or half in single precision). Once per round $2r$ more solves in every step, all at once. Counted for $N,T=10^4$ and fixed $r$ it is $O(NTr)$; if $r$ has to grow with $N$, a second level of zones is needed.
- *GPU:* dense blocks of one size, a chain in time; the same kernels as the groups'.
- *Open:* how $r$ has to grow; a bound. For the last: what is left after the zones are price differences inside a zone, and those are soft where lines are open.

**The whole year at 1 730 nodes** (built by the other session, X32, 2026-12-25; one state, accuracy 0.03; 0 / 8 / 16 / 32 zones): groups of 64: 136 / 112 / **107** / 90; groups of 128: 68 / 49 / **45**. At 256 nodes 25 / 17 / 16 / 15. So the zones do their part, a factor of 1.3 to 1.5, and what is left at 1 730 nodes are *large stores that the groups separate*. The 48 steps had not shown it: there 64 and 128 differ by 15 against 9.

**All large stores in one group.** The 1 730 nodes have 163 reservoirs and 59 pumped stores. That is the number of plants, not of nodes, and it stays when the grid gets finer. One joint chain of 222 stores costs some $10^{10}$ operations for 365 steps. No choice of steps is needed for it. Iterations at 0.1, without / with 16 zones (`check_coarse.py … large`):

| | 1 730 nodes, 48 steps | 256 nodes, year |
|---|---|---|
| at most 64, from 24 steps | 22 / 15 | 25 / 14 |
| at most 128, from 24 steps | 11 / 9 | 23 / 13 |
| reservoirs and pumped stores together, the others single | 12 / 11 | 26 / 16 |
| the same, the others in groups of at most 16 | 13 / 10 | 26 / 16 |

A little worse at 256 nodes, where single batteries are large too. *Whether it holds for the year at 1 730 nodes is being tested* (H65).

*Not to be used as a rule* (added the same day, 30 §30.11): it names unit types. Groups by coupling with at most 128 or 256 stores do as well and know no names: 9 and 8 iterations on the 48 steps with 16 zones, 13 and 14 for the year at 256 nodes from 24 steps, 11 and 10 from all steps. The test of the named group stays useful as a yardstick.

## 18.8 Finer steps: one coarse vector per group and zone
Added 2026-12-26 (X37). Scripts: `check_slow_solve.jl` (what is left), `check_time_windows.jl` and `check_group_coarse.jl` (two cures), `check_group_vectors.py` (Prop. 61). One saved state per case, near-optimal capacities. **Not refereed.**

**What was wrong.** At finer steps the solver of the prototype (groups by coupling, 16 zones) needs 17, 166, 244 iterations at 40 nodes with 24, 3, 1 hours per step. The large end of the spectrum stays (1.8 to 3); the small end falls from 0.19 to 0.002 and 0.0008. The slow directions are *swaps of energy between two stores in different groups*, at one node or at neighbouring nodes, for 1 to 4 steps: one store empties, the other fills, the price does not notice. The groups' solver sees each half alone and thinks it expensive.

**Why.** Let stores $i$ share one price in a step: $F=D+g\,11^\top$, $D$ their own stiffness, $g$ that of the price. Group $k$ has the softness $s_k=1^\top D_k^{-1}1$.

> **Proposition 61.** Let $S$ be symmetric positive definite, $M$ its block diagonal over groups, $E=S-M$, $Z$ a matrix of coarse vectors, $P=1-Z(Z^\top SZ)^{-1}Z^\top S$.
> (a) If the span of $Z$ contains the range of $M^{-1}E$, then $PM^{-1}S$ has only the eigenvalues 0 and 1: deflated conjugate gradients end after one iteration.
> (b) If this holds for $E_1$ in place of $E$, $S_1=M+E_1$ is positive definite and $(1-\epsilon)S_1\preceq S\preceq(1+\epsilon)S_1$, all other eigenvalues lie in $[1-\epsilon,1+\epsilon]$.
> (c) In a step with one common price, with two groups $k,l$ and *one* vector $D^{-1}1$ for all stores, an eigenvalue is at most $1/(1+g\min(s_k,s_l))$, as without any coarse vector.

*Proof.* The nonzero eigenvalues of $PM^{-1}S$ are the stationary values of $r^\top M^{-1}r/r^\top S^{-1}r$ over residuals $r$ with $Z^\top r=0$. (b) For such $r$: $E_1M^{-1}r=(M^{-1}E_1)^\top r=0$, since the columns of $M^{-1}E_1$ are in the span of $Z$. So $S_1M^{-1}r=r$, that is $r^\top M^{-1}r=r^\top S_1^{-1}r$, and $r^\top S^{-1}r$ lies between $r^\top S_1^{-1}r/(1+\epsilon)$ and $/(1-\epsilon)$. (a) is $\epsilon=0$. (c) Take $x=D_k^{-1}1/s_k$ on group $k$, $-D_l^{-1}1/s_l$ on $l$, 0 else, and $r=Sx$. As $1^\top x=0$, $r=Dx$: $1/s_k$ on $k$, $-1/s_l$ on $l$; and $r^\top D^{-1}1=1^\top x=0$, so $r$ is allowed. $r^\top S^{-1}r=r^\top x=1/s_k+1/s_l$. In a group $(D_k+g11^\top)^{-1}1=D_k^{-1}1/(1+gs_k)$, so $r^\top M^{-1}r=\frac{1/s_k}{1+gs_k}+\frac{1/s_l}{1+gs_l}$. The quotient is a weighted mean of $1/(1+gs_k)$ and $1/(1+gs_l)$, and the smallest eigenvalue is at most that. $\square$

*For the stores.* If groups meet in every step only through the prices of the nodes they touch, $E$ asks of group $k$ one pattern per such price and step, and (a) wants the group's own answer to each. So the number of coarse vectors per step is the number of pairs (group, price), **not** the number of prices (the zones of 18.7) and not the number of groups alone. Checked: 24 stores, 12 steps, 4 groups, 2 prices: smallest eigenvalue 0.0003 for the groups alone and with one vector per price, **1.0000** with the answers; with a disturbance $\epsilon=0.1$ values in $[0.95,1.05]$.
*Why finer steps make it worse:* in (c) the value is set by $g\,s_k$, the ratio of the price's stiffness to that of the stores. Finer steps have more moments where every plant of a node stands at a limit ($g$ large) while two stores are in the middle of their range ($D$ small).

**In the code nothing new is needed but another label.** The answers are long in time; the local stand-in is what the coarse space has now, $1/(F_{t,ii}+F_{t-1,ii}+\Lambda_{t,ii})$. Labels: every pair (group with several stores, zone) one label; all other stores one label per zone.

**Iterations at accuracy 0.03** (vectors per step in brackets; 129 stores at 40 nodes, 3 664 at 1 730; "1 730" with labels only for groups of at least 16 stores):

| state | 16 zones, as now | pairs, 16 zones | pairs, finer zones | smallest eigenvalue |
|---|---|---|---|---|
| 40 nodes, daily | 17 (16) | 12 (50) | 11 (79; one zone per node) | 0.19 → 0.32 → 0.32 |
| 40 nodes, 3 hours | 166 (16) | 47 (64) | 36 (108; per node) | 0.0017 → 0.017 → 0.017 |
| 40 nodes, hourly | 244 (16) | 71 (62) | **41** (105; per node) | 0.0008 → 0.0044 → 0.020 |
| 1 730 nodes, daily, groups up to 256 | 28 (16) | 21 (53) | 19 (157; 64 zones) | 0.046 → 0.24 → 0.24 |
| 1 730 nodes, daily, groups up to 64 | 73 (16) | 56 (45) | 37 (141; 64 zones) | 0.019 → 0.023 → 0.045 |

- **The growth with finer steps nearly stops** when the zones are fine enough: 11, 36, 41 iterations instead of 17, 166, 244.
- *Both cuts are needed:* one vector per group without zones 191 at 3 hours; 64 zones without the groups 25 and 57 at 1 730 nodes.
- *The weights matter little:* with the group's own answer to what the others ask ($S_{kk,tt}^{-1}$) 42 instead of 47 at 3 hours.
- *The size of the groups no longer matters at 3 hours, 40 nodes:* at most 16, 32, 64 stores need 47, 48, 53 with pairs, 166, 150, 96 with zones alone. At 1 730 nodes large groups still pay. Small groups with many labels need less memory: the groups' chains take $\sum b^2$ numbers per step.
- *Fewer zones at 3 hours:* 100 with 8 (44 vectors), 151 with 4 (26). So the zones must be so small that a zone has one price.
- *Windows* (the whole grid over two neighbouring steps, added to the groups; without zones): 36 → 31 daily, more than 400 → 281 at 3 hours. They hold one level per store, that is the one-step solve of 18.6, and miss swaps of 2 to 3 steps. **Not to be pursued.**
- 18.5 calls a second level with one unknown per region useless. That was with other vectors (not recorded which) and regions by hops, and no longer holds.

**Cost.** Iterations are not seconds. In this test nothing is gained in time at 40 nodes yet (hourly: 35 s with 16 zones, 30 s and 8 s of set-up with pairs): the prototype factors the coarse chain on one thread as a sparse matrix and keeps $F_tZ_t$ in full, stores × vectors × steps. Counted, with $r$ vectors: chain $r^2$ per step and iteration, $r^3$ per step and round, both dense blocks like the groups'; $F_tZ_t$ by one more pass through the steps' factors instead of the full matrices. At 1 730 nodes and $r=150$ that is some $8760\cdot4r^3\approx10^{11}$ operations per round for the hourly year: nothing.

**Open.** *How $r$ grows with the grid.* If every price needs its own labels, $r$ grows like $N$, and one exact coarse chain costs $TN^3$. But $E=Z^\top SZ$ is again a chain in time whose blocks couple through prices, so groups of labels and coarser zones can solve it in turn (a hierarchy; cost $O(NT)$ up to logarithms if every level shrinks by a fixed factor). Not tried. (a) of the proposition is for exact prices; a bound for zones of *nearly* one price needs $\epsilon$ in (b) relative to $S_1$, which is a strong demand: disturbances must be small also along the softest swaps. *One state per case.*
