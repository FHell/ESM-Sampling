# Review 2: how to use the sparsity

2026-12-23, by a reviewer with fresh eyes. Marks: **[T]** published theorem, **[D]** derived here, read by nobody else, **[M]** measured here on sampled states, **[G]** guess.

## The answer in five lines
1. The factor $N_s$ (number of stores) comes from *one* elimination tree for grid and stores together. It is not needed: exact network directions inside each step, plus one chain over the year per node with stores, whose followers lie within two hops, span everything with a bounded loss.
2. That loss is a constant $K$ read off **single steps; $T$ drops out** (Proposition S, [D]). On states of the 40- and 76-node runs $K$ is 1.4 to 4 in the median step and up to 229 in the worst [M].
3. A pass then costs about $3\cdot10^{10}$ entries at 1 000 × 8 760 and $4\cdot10^{11}$ at 10 000 × 10 000 instead of $3\cdot10^{12}$ and $4\cdot10^{14}$, and no large factor is stored [D, extrapolated].
4. The voltage law is not the obstacle: it lives inside one step, where the grid is nearly planar. What makes elimination expensive, in every order, is grid × time with stores everywhere [D].
5. Open: a bound on $K$ in $N$, and the number of rounds at the flat density (problem A), which nothing here touches.

## 1. The structure

Per node about 5.7 coordinates inside a step and 2.5 stores (256-node model, all stores). A store touches its step through the *change* of its level only.

| cut | variables in it | |
|---|---|---|
| in time | $N_s$ levels; with capacities $+N_K$ | long links do not cross it |
| in space, one step | $O(\sqrt N)$ plus the links that cross | the voltage law stays inside the step |
| in space, whole year | $O(\sqrt N\,T)$ | |
| tree-width | $\Theta(\min(N_s,\sqrt N\,T))$, stores spread evenly | [D] |

- **Upper bound [D]:** cut time into windows of about $N_s/\sqrt N$ steps, then dissect each window in space: $O(TN_s^2\sqrt N)$ operations and $O(TN_s\sqrt N)$ memory, not $TN_s^3$ and $TN_s^2$ (for $N_s\ge\sqrt N$; constants not counted).
- **Lower bound [D from T]:** with a store at every node, step and level contract to a grid × path, which contains $T/\sqrt N$ disjoint cubes of side $\sqrt N$. Each has tree-width $\Omega(N)$, and any elimination order produces a clique of that size. So **every** order needs $\Omega(TN^{3/2})$ memory and $\Omega(TN^{5/2})$ operations.
- **Capacities [D]:** contract each step to a point; what remains contains $K_{N_K,T}$, so the tree-width is at least $\min(N_K,T)$. No ordering avoids the dense border.
- **Voltage law:** two incidence matrices (grid and, if planar, its dual) coupled where $1/(x_lu_l^2)$ varies over the lines ($x_l$ reactance, $u_l$ room). Not a Laplacian. General families of this kind are as hard as all linear systems ([Kyng, Zhang 2017](https://arxiv.org/abs/1705.02944) [T]), but one planar step costs $O(N^{3/2})$ by elimination, which is enough.

## 2. Ideas

"Exact": the target stays invariant. Memory at 1 000 × 8 760 / 10 000 × 10 000.

| idea | cost | memory | exact | provable | hope | test that refutes it |
|---|---|---|---|---|---|---|
| **A. Steps + store chains** (§3) | per pass $TN\,(c\sqrt N+c'\log T)$ | state only, 2 / 26 GB, step by step | yes | rate given $K$ | $K$ bounded in $N$ | $K_t$ at 256 nodes |
| **B. The same split as preconditioner**: conjugate gradients, perturb and solve | 25–62 iterations to $10^{-12}$ [M] | as A | solves only | rate given $K$ | few bad modes at large $N$ | iterations at 256 nodes |
| **C. Gaussian rounds for priced walls** (§4) | one solve per round, all coordinates at once | as A | **yes, at $b=0$, no accept test** | invariance; one wide coordinate needs $sW/4$ rounds | helps where many tight lines meet | 40 nodes, with and without |
| **D. Cycles of a low-stretch tree** (§4) | $O(m\log m\log\log m)$ cycle draws per contraction, no factorisation | $O(TN)$ | yes | draws proved without voltage law and losses | short cycles | mean cycle length on one state |
| E. Spectral coarse spaces (GenEO) | A plus local eigenproblems | as A | yes | $K$ replaced by a chosen threshold [T] | few modes per region | modes per region and step |
| F. Nested dissection in space-time | §1 | $\sim\sqrt N/N_s$ of today's, before constants | yes | all | – | symbolic count |
| G. Laplacian solver for the transport grid as preconditioner | $\tilde O(TN\sqrt\rho)$, $\rho$ = spread of $1/(x_lu_l^2)$ | $O(TN)$ | solves only | yes [D] | – | $\rho$ on states: likely $10^3$ and more |
| H. Dynamic trees (Sleator, Tarjan 1983) for long exchanges | $O(\log)$ per exchange, any length | $O(TN)$ | yes, flat density | transport grids, tree routes | – | none with the voltage law |

- *E:* [Spillane et al. 2014](https://strathprints.strath.ac.uk/44827/1/10.1007_s00211_013_0576_y.pdf), Theorem 3.22: condition number at most $(1+k_0)\big[2+k_0(2k_0+1)\max_j(1+1/\lambda^j_{m_j+1})\big]$, whatever the coefficients. Its main hypothesis, a matrix assembled from positive semidefinite elements, fits exactly: every limit is one element $a_aa_a^\top/u_a^2$. Its coercivity conditions (3.12, 3.13) have to be checked for the angles. It does *not* bound the size of the coarse space. With $L$ levels the proved constant grows like $C^L$ ([Bastian et al. 2021](https://arxiv.org/abs/2106.06404), Theorem 13).
- *G, proof [D]:* for given injections the voltage-law flow minimises $\sum x_lf_l^2$, so its energy in the weights $1/u_l^2$ is at most $\rho$ times the least one.

## 3. Proposal: steps and store chains

**Algorithm.** Rounds as in 08 §8.3, any $b\ge0$. After drawing $r$, set $v_a=(b+k)/r_a$ and $M=\sum_a\frac{b+k}{v_a^2}a_aa_a^\top$. Directions, from $r$ only:
1. *Steps.* For every step the tree directions (10, Theorem 11) of its inside coordinates, levels held. All steps in parallel.
2. *Chains.* For every node $n$ with stores: eliminate the inside coordinates within $h=2$ hops step by step. That leaves a tridiagonal system in time with blocks of size $r\le4$, the stores of the node. Bisect it; each column is a level path over an interval with its followers $F_t\,(e_{t+1}-e_t)$. Nodes whose regions share no limit are drawn in parallel.

**Invariance [D]:** exact for every $k>0$, $h$ and number of passes. The directions depend on $r$ alone and every draw is a heat bath for $\pi_r$.

**Proposition S [D].** Let $q_t(\delta)$ be the least $M$-energy of step $t$ when the levels change by $\delta$, and $q_t^n(\delta_n)$ the same with only the stores of $n$ and followers within $h$ hops. Let $K\ge1$ satisfy $\sum_nq_t^n(\delta_n)\le K\,q_t(\delta)$ for all $t$ and $\delta$, and let at most $\nu$ regions share a limit. Then the splitting constant is
$$C_0^2\le2+(2\nu+1)K,$$
and one draw of a class (one tree level of the steps, or of the chains of one colour), chosen uniformly from $q$ classes, contracts the relative entropy to $\tilde\pi$ of 08, Theorem 8 by $1-\frac1{9\,q\,C_0^2}$. Here $q=h_{\rm step}+\chi\,r(\lceil\log_2T\rceil+1)$, $\chi$ the number of colours.

*Proof.* $|x|_M^2=\sum_tg_t(X_t,e_{t+1}-e_t)+\sum\ell_{s,t}e_{s,t}^2$. Give chain $n$ its own levels with the best local followers: $x_n$. The level terms split exactly, so $\sum_n|x_n|_M^2\le K|x|_M^2$. By optimality $x_n$ is $M$-orthogonal to the local inside coordinates, hence in the span of the chain columns. The rest $x_0=x-\sum x_n$ has no levels, so it belongs to the steps, and $|x_0|_M^2\le2|x|_M^2+2\nu\sum|x_n|_M^2$. Lines of a class share no limit (Theorem 11 (2) within a block, the colouring between blocks). Theorem 1 with $H=\frac49M$, $L=4$ gives the rate. $\square$

It is as firm as Theorem 1 and step (1) of Theorem 8. $K_t$ is the largest eigenvalue of an $N_s\times N_s$ problem *of one step*. It can be computed before anything is built, and its eigenvector names the stores that need a joint move.

**Measured [M]** ($b=0$ states, weights as in `check_needed.py`, one chain, daily steps, all stores):

| | 40 nodes, 120 steps | 76 nodes, 40 steps |
|---|---|---|
| $K_t$, followers within 2 hops: median / 90 % / largest | 1.4 / 7.3 / 229 | 2.6 / 8.5 / 68 |
| $K_t$, followers anywhere | 1.0 / 1.1 / 12.5 | 2.1 / 4.9 / 68 |
| smallest eigenvalue of the chains, 2 hops ($\ge1/K$) | 0.0048, next 0.033 | 0.019, next 0.12 |
| the same, all stores of a 2-hop region in one block | 0.25 | 2.1 |

- 30 steps spread over the year at 76 nodes: 4.2 / 42 / 102 (2 hops).
- The bad modes are few. At 76 nodes the worst one is an exchange between stores: more hops do not help, joint blocks do.
- The 76-node run has not arrived, and two sizes are no scaling law.

**Repair for bad steps:** where $K_t$ (computed from $r$) exceeds about 30, put the stores of its eigenvector into one block. If they are many and far apart, coarse regions are needed (E).

**Cost per pass, entries** (all stores; $h_{\rm step}\propto\sqrt N$, 13 nodes per region):

| | today's tree | proposal |
|---|---|---|
| 1 000 × 8 760 | $3\cdot10^{12}$ | $3\cdot10^{10}$ |
| 10 000 × 10 000 | $4\cdot10^{14}$ | $4\cdot10^{11}$ |
| factorisation per round | $9\cdot10^{14}$ / $10^{18}$ | $\sim2\cdot10^{12}$ / $\sim4\cdot10^{13}$ |

What is left above $TN\log T$ is a factor of order $\sqrt N$ from the steps, about a third of the entries at $10^4$ nodes. The price is more passes, at most a factor of order $C_0^2$ and probably for a few modes only [G].

**To prove:** $K$ bounded in $N$. *Start:* one step, a grid, each region with one free price setter; then $q_t^n(\delta_n)\le c\,\delta_n^2$, and one needs $q_t(\delta)\ge c'\sum\delta_n^2$, which fails exactly for exchanges between stores over lines with room. So the statement needs joint blocks or a coarse space.

**First tests:** (1) $K_t$ over all steps and chains at 40 and 76 nodes, and at 256 as soon as a state exists (seconds). The idea needs coarse levels if the 90 % quantile grows like $N$. (2) In E51 replace the tree by this split at 40 nodes. It fails if an independent sample needs more than four times the passes of the full tree.

**Capacities [D, untested]:** the proof carries over with a capacity and its two-hop followers as one more block, $O(TN)$ entries for all of them. Competing capacities (12 §12.4) will show as a large $K_t$ and need joint blocks.

## 4. Two side results

**Gaussian rounds without an accept test.** `docs/system/ensemble.md` §6 *prices* every limit; no wall is hard. For a wall of slope $s$ with overshoot $z$ and $w=sz/2$ (Polson, Scott 2011, [Lemma 1 here](https://arxiv.org/abs/1512.07716)) [T]
$$e^{-2w_+}=\int_0^\infty N(w;-\gamma,\gamma)\,d\gamma,\qquad\gamma^{-1}|w\sim\mathrm{IG}(1/|w|,1).$$
Given all $\gamma$, the whole year is **exactly Gaussian** with precision $\sum_a\frac{s_a^2}{4\gamma_a}a_aa_a^\top$: one perturb-and-solve per round, flat density, any network. It needs convex costs, so charging and releasing as separate variables.
*The catch [D]:* at distance $d$ from a wall a step has variance $2d/s$, and no Gaussian mixture can do much better (its tail would stick out of the wall). A free coordinate of width $W$ needs $sW/4$ rounds (simulated for $sW=10,40,160$: 2.2, 9.5, 40.0). With $s=2.9$ per MW that is about 700 for 1 GW. So it complements other moves where tight lines block them; alone it is slow.

**Cycle draws.** Without voltage law and losses take the flows as coordinates (stores are arcs in time) and the fundamental cycles of a low-stretch tree for the weights $1/v_a^2$. With the cycle probabilities of [Kelner et al. 2013](https://arxiv.org/abs/1301.6628) Theorem 1 gives contraction $1-\frac1{9\tau}$, $\tau=O(m\log m\log\log m)$ [D from T]: near-linearly many draws per round, **no solve, no decay, no $N_s$, any range of rooms** (the bound on the rounds needs $b>0$). In effect the tree links every store to whoever sets the price, as in 09 §9.4. Open: the length of the cycles, losses, the voltage law.

## 5. Ranking (chance × gain)
1. **A**: 65 % that two-hop chains with a few joint blocks suffice at 256 nodes; gain 100 to 1 000 in operations.
2. **B**: 80 %; makes the response step (10 §10.6) and the leverages of Prop. 8 cheap.
3. **E**: 50 % that the coarse space stays small; the safety net if $K$ grows.
4. **C**: 30 % as a complement; little work once B exists.
5. **D**: 25 % in practice, but the cleanest theorem. F, G, H: little gain here.

## 6. Corrections to the notes
- *10 §10.3, 12 §12.3:* a cyclic year needs one extra cut, not two at every level: $h\le h_{\rm step}+N_s(\lceil\log_2T\rceil+1)$. Heights and entries in the tables are up to a factor 2 too large.
- *README, 08 §8.6:* $TN^3$ is not the cost "with the voltage law" but of one elimination order (§1), and the voltage law is not its cause.
- *10 §10.4:* "accept test or wrong density" leaves out the exact Gaussian rounds, since it takes the limits as hard.
- *08 §8.6:* Daitch and Spielman's Theorem 4.5 carries a factor $\log\kappa$ and covers losses, not gains above 1.

Checks: about 70 s in all on one thread, slightly over the minute allowed; scripts in the session's scratch folder `review2/` (`schwarz.py`, `schwarz_long.py`, `schwarz_single.py`, `onestep.py`, `ps1d.py`), not in the repository.

## Addendum: check by the author of the notes (2026-12-23)
- The proof of Proposition S holds as written, given Theorems 1 and 8 (so with $b>0$ and the large $k$ of [01](01_proof_check.md)). The identity of §4 and the corrections of §6 are right and are now in the notes.
- **$K_t$ over the whole year is larger than in §3, and it grows from 40 to 76 nodes** (`../scripts/check_store_chains.py`, first of four chains, 364 steps at 40 nodes, every fourth step at 76):

| followers within | 40 nodes: median / 90 % / largest | 76 nodes, state of sweep 2 000 | 76 nodes, state of sweep 562 |
|---|---|---|---|
| 1 hop | 4.8 / 71 / 1 490 | | |
| 2 hops | 1.7 / 10 / 682 | 4.1 / 41 / 231 | 3.4 / 65 / 490 |
| 3 hops | 1.1 / 2.5 / 38 | 2.6 / 14 / 98 | |
| anywhere | 1.0 / 1.4 / 13 | 1.5 / 5.3 / 20 | 1.5 / 6.4 / 28 |

- The bound uses the *worst* step. The 90 % quantile at 2 hops grows four- to sixfold for 1.9 times the nodes (2.1 times the stores). By the report's own criterion the plain version fails; joint blocks for the bad steps, or a coarse space, are part of the method, not a repair. The 76-node states have not arrived, so this too is an indication only.
- Even followers anywhere leave a factor 5 to 6 at 76 nodes: exchanges *between* stores are missing, as the report says.
