# 20. One trajectory per round: the theorem

2026-12-24. Item 2 of [19](19_solver_ideas.md) §19.5; the project owner: *"Go ahead with both."* The other half is [21](21_one_store.md).
Refereed the same day ([reviews/05](reviews/05_proof_check.md)): the theorem is correct; the statements around it are repaired here as proposed there. §20.4 and §20.5 were not refereed.

## In short
- **Proved (Theorem 14):** if the second step of a round is a Hamiltonian trajectory for all coordinates, $\tilde O(n^{1/4})$ linear solves per round are enough, for every polytope: voltage law, losses, stores, any prices, any temperature. With the factor in the density ($b>0$) that is $\tilde O(n^{1/4}\max(1,\frac1b))$ solves per independent sample of the whole year.
- **What is gained over Theorem 8** is space, not time: no draws along far directions, a cheap matrix, few steps in sequence. In $T$ it is *worse*: a pass of all $n$ line draws costs $T\log T$, a trajectory $T^{5/4}$.
- **The reason:** in the metric of the round's matrix the curvature changes by at most $O(1/\sqrt k)$ per unit length *in the Frobenius norm, however many limits there are*. That is exactly the condition of Chen and Gatmiry.
- **The step does not depend on $b$.** So it also settles the inner step for the present density ($b=0$). There the number of *rounds* remains problem A.
- *Limits:* $k$ must grow like $\log m$ and be at least so large at **every** limit, level limits included; constants are useless as in Theorem 8.

## 20.1 The algorithm
Notation of 08 §8.3: $\kappa=b+k$, $v_a=\kappa/r_a$, $s_a=u_a(x)/v_a$, $M=\kappa\sum_aa_aa_a^\top/v_a^2$. Then $\pi_r\propto e^{-U}$, $U=c\cdot x+\kappa\sum_a(s_a-\log s_a)$. Let $g$ be a smooth convex function on $\mathbb R$ with $g(s)=-\log s$ on $[0.45,1.6]$, $\frac13\le g''\le5$ and $|g'''|\le c_3$, and $\tilde U$ the same as $U$ with $g$ for $-\log$.

A round: draw $r$; then $J$ times, each with probability $\frac12$: velocity $q\sim N(0,M^{-1})$, $L$ leapfrog steps of size $h$ with the force of $\tilde U$, accept with the **true** energy $U+\frac12q^\top Mq$ ($+\infty$ outside the polytope).
*For every $k,J,L,h$ the density $\pi$ is exactly invariant* (Prop. 18: the force only makes the proposal).

## 20.2 The theorem
**Theorem 14.** *There are universal constants such that for $b\ge0$, $B\ge2$, $0<\delta<\frac12$, $k\ge C\log(mB/\delta)$ and $k\ge40b$ (for part 2: $k\ge C\log(mBR/\delta)$) the following holds with $\ell=C\log(nmB/\delta)$, $J=O(\ell)$, $L=O(n^{1/4}\ell)$, $h=c/L$.*
1. *Let $x$ have a density at most $B$ relative to $\pi$. Then the state after one round differs in total variation by at most $\delta$ from the state after a round with exact step 2.*
2. *If $b>0$: after $R=O\big((1+\frac kb)\log\frac B\delta\big)$ rounds (with $\delta/R$ for $\delta$ in 1) the law is within $2\delta$ of $\pi$. Together $\ \tilde O\big(n^{1/4}\max(1,\frac1b)\big)$ solves with $M$ and $\tilde O\big(\max(1,\frac1b)\big)$ factorisations.*

*Proof.* **(a) Shape of $\tilde U$.** Put $z=M^{1/2}x$ and let $W$ be the $n\times m$ matrix with columns $w_a=\sqrt\kappa\,M^{-1/2}a_a/v_a$. By the definition of $M$, $WW^\top=1$. The Hessian in $z$ is $W\,\mathrm{diag}(g''(s_a))\,W^\top$, between $\frac13$ and $5$. Its derivative in direction $h$ is $WDW^\top$ with $D_a=\kappa^{-1/2}g'''(s_a)\,w_a\cdot h$. Since $W^\top W$ is a projection,
$$\|WDW^\top\|_F\le\|D\|_F\le\frac{c_3}{\sqrt\kappa}\Big(\sum_a(w_a\cdot h)^2\Big)^{1/2}=\frac{c_3}{\sqrt\kappa}\,|h| .$$
So $\tilde\pi_r\propto e^{-\tilde U}$ fulfils the assumptions of Chen and Gatmiry (Theorem 1 and Corollary 1 there) with smoothness 5, constant $\gamma=O(1/\sqrt\kappa)$ and, being strongly log-concave, a Cheeger constant of order 1. Their result: from a start with density at most $B'$ relative to $\tilde\pi_r$, $O(\log\frac{B'}\delta)$ trajectories of $O(n^{1/4}\,\mathrm{polylog})$ steps reach $\delta$.

**(b) $\tilde\pi_r$ against $\pi_r$.** Step (2) in the proof of Theorem 8, with a point $\hat x$ at which all $s_a$ are within $\frac1{18}$ of 1 in place of $x$ (it exists for all $r$ outside a set of probability $\sqrt q$, $q=4me^{-ck}$, at stationarity, so at most $B\sqrt q$ now; $k\ge40b$ keeps $k/\kappa$ near 1). The two laws differ by $O(\sqrt q)$, and both give $S=\{|u_a-\hat u_a|\le\frac18\hat u_a\ \forall a\}$ all but $O(\sqrt q)$.

**(c) The present state is a warm start.** This is what makes the theorem possible: from a cold start $n^{1/4}$ is false. $(x,r)$ has a density at most $B$ relative to its stationary law, because $r$ given $x$ is drawn exactly. If $\nu,\bar\nu$ are the laws of $r$ now and at stationarity, $x$ given $r$ has a density at most $B\,\frac{\bar\nu(r)}{\nu(r)}$ relative to $\pi_r$, and $\nu\{\nu\le\delta\bar\nu\}\le\delta$. So outside a set of probability $\delta$ it is at most $B/\delta$. Restricted to $S$, which costs $\frac B\delta O(\sqrt q)\le\delta$, the same holds relative to $\tilde\pi_r$ up to a factor 2.

**(d) The true accept test.** The two tests differ only if a trajectory ends outside the region where $g=-\log$, which contains $S$. On the good set of Chen and Gatmiry's Lemma 3 the chain for $\tilde\pi_r$ accepts with probability at least $e^{-1/4}$; so such an end is at most $e^{1/4}$ times as likely as *being* outside $S$ after the step, that is $O(\frac B\delta\sqrt q)$. The complement of the good set has probability at most $\frac{2B}\delta$ times that at stationarity, as small as wanted by the choice of $\ell$. Summed over $O(\ell)$ trajectories: below $\delta$ for $C$ large. This proves 1 after a change of constants.

**(e) Rounds.** Exact rounds keep the bound $B$ and contract by Theorem 7; the errors of 1 add up. $\square$

- **"Independent sample"**: take the start with density $\frac{1+1_{A}}{1+\pi(A)}\le2$. The theorem then says $|P(x_0\in A,x_R\in A')-\pi(A)\pi(A')|\le O(\delta)$ for all events: mixing in the usual sense, without a cold start.
- **The first sample** as in 08 §8.4, through powers of $\pi$: $\tilde O(\sqrt n)$ stages, so $\tilde O(n^{3/4})$ solves, for $b>0$ only (the referee's estimate).
- **With the cheaper matrix** $\hat M$ of [18](18_reach.md), $M/p\le\hat M\le KM$: the same proof with $WW^\top\le p$ gives smoothness $5p$, the same $\gamma$, convexity $\frac1{3K}$, hence at most a factor $O(Kp)$ more solves, each with $\hat M$: no factor of the year at all. (Expected from the frequencies: $\sqrt{Kp}$.)
- *Check* (`scripts/check_trajectory.py`, 1 s): largest change of curvature on five kinds of random polytopes, up to 2 000 limits, copies of one limit included: at most the bound, and up to 100 % of it, for $k=8$ and 32.

## 20.3 What it does not give
- **For $b=0$ only part 1.** How many rounds are needed is problem A.
- **It needs a large $k$ at every limit.** For stores at $b=0$ exactly this slows the rounds down ([21](21_one_store.md)), so a trajectory needs a separate draw for the levels in every round.
- The factor $n^{1/4}$ belongs to one accept test for the whole system (19 §19.3).

## 20.4 Which moves suit a GPU
A GPU wants many equal, independent operations and few steps that wait for each other. (No move of the new rounds runs on a GPU today: `barrier/` is CPU code. This is a judgement from their structure, not a measurement.)

| move | what runs side by side | steps in sequence | verdict |
|---|---|---|---|
| Gamma variables, limits, chains (replicas) | everything | 1 | ideal |
| exact draws inside each step | all time steps, same sparsity pattern | the step's own coordinates, by levels of its elimination tree | good |
| **trajectory with $\hat M$** (19) | all steps, all stores, all limits, all replicas | about 30 to 200 leapfrog steps × (tree depth of one step + $\log T$) | **best of the new ones** |
| yearly chain per store node, followers *near* | nodes far apart, blocks of time | colours × $\log T$ | good |
| the same, followers *anywhere* (now the working version) | the limits of one draw, blocks of time | **store nodes one after the other** × $\log T$ | weak: some 10⁴ short kernels a pass at 256 nodes |
| whole path of one store on a lattice of levels (21 §21.5, idea) | levels, replicas, stores of nodes that share nothing | $T$ short steps, or $\log T$ with small dense matrices | fair to good |
| shift of a store's level | stores of nodes that share nothing; time by a scan | 1 | good |
| random pairs in time | short ones; long ones overlap | up to $T$ if drawn freely, $\log T$ if one scale at a time is laid out in disjoint blocks with a random offset | good after that change |
| factorisation of the whole year | parts of the tree | tree depth; irregular; 3.5 GB per replica at 256 × 365 | poor |
| random reach (E56) | little: every node another pattern each round | store nodes | poor |

- Rooms span many orders of magnitude, so double precision is needed for factors and solves.
- The compiled device code wants fixed patterns: directions that depend on $r$ in their *values* are fine, those that change their *shape* are not.

## 20.5 What a solve costs
Counted by symbolic elimination on the project's networks, 365 steps, all stores (`scripts/count_factor.py MODEL.h5 all [local]`). One solve is about 4 operations per entry of the factor.

| | 40 nodes | 76 | 256 | growth in $N$, counted | on planar grids in general | in $T$ |
|---|---|---|---|---|---|---|
| **cheap matrix $\hat M$**: entries | $8.4\cdot10^5$ | $1.7\cdot10^6$ | $4.8\cdot10^6$ | $N^{0.94}$ (9 per coordinate) | $N\log N$ | linear |
| its factor, once per round | $8\cdot10^6$ | $1.7\cdot10^7$ | $5\cdot10^7$ | $N^{1.0}$ | $N^{3/2}$ | linear |
| **exact matrix $M$**: entries | $1.8\cdot10^7$ | $7.3\cdot10^7$ | $4.7\cdot10^8$ | $N^{1.8}$ | $N^2$ | linear |
| its factor, once per round | $4\cdot10^9$ | $3.6\cdot10^{10}$ | $6\cdot10^{11}$ | $N^{2.7}$ | $N^3$ | linear |

**What theory guarantees** (planar grid in space, stores at all nodes, $T\gg\sqrt N$; a few DC links across the grid add a little):

| system | set-up per round | one solve | status |
|---|---|---|---|
| no voltage law, exact $M$, lossy stores and links | – | near-linear in $TN$ | known (Daitch and Spielman 2008) |
| voltage law, one step | $N^{3/2}$ | $N\log N$ | known (nested dissection) |
| voltage law, whole year, exact $M$, elimination | $TN^{5/2}$ | $TN^{3/2}$ | known; no order of elimination does better (reviews/02 §1) |
| **the same, cheap matrix $\hat M$** | $TN^{3/2}$ | $TN\log N$ | follows from row 2 |
| the same, exact $M$ by iteration with $\hat M$ | $TN^{3/2}$ | $\tfrac12\sqrt{Kp}\,\ln\frac2\epsilon$ times $TN\log N$ | proved in terms of $K,p$ (Prop. 17); that these stay bounded in $N$ is open |

A near-linear solve of the exact $M$ with the voltage law *and* stores is not known to me. The set-up $TN^{3/2}$ is formally above the rule by $\sqrt N/\log N$; in the counts above it does not show up to 256 nodes.

- The chains of the stores add $O(TN)$ to the first two rows and are not counted there. With a better order of elimination the exact matrix has $TN^{3/2}$ entries and $TN^{5/2}$ operations for $T\gg\sqrt N$ on a planar grid; still far outside the rule.
- **Solves per round:** the step count of 19 §19.2, for $k=8$ about 33 at $10^6$ limits and 101 at $10^8$, for independent limits. With $\hat M$ up to $\sqrt{Kp}$ times as many: 7, 19, 9 at 40, 76, 256 nodes by the worst step. That this stays bounded in $N$ is measured, not proved.
- **Together $(TN)^{5/4}$ up to logarithms and a factor of $K,p$**, times the number of rounds. Proved is the factor $Kp$, expected $\sqrt{Kp}$. The excess over $TN\log TN$ is the number of leapfrog steps, about a hundred at the target size. In $T$ that misses the scaling rule by $T^{1/4}$; the ways out (19 §19.3: windows in time, or no accept test) are not worked out.
