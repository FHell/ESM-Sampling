# 30. The current sampler: its theory in one place

2026-12-24. The project owner: *"Is the theory informing our current iteration of the sampler fully written up?"* Until now it was spread over notes 18 to 29. This note states what the sampler of `barrier/` does (rounds with a Gaussian second step, solved by conjugate gradients, form without burning, as in H45 and H48), why it is exact, what is known about its speed, what a round costs, and what changes on the way to the full grid. It can be read without the others; longer proofs and tests are linked.

Status: Theorem 30 puts together statements that were refereed one by one (22: Theorem 16, Props. 18, 19); the composition and the form per limit in step 4 are written down here for the first time: *not* refereed, but tested against quadrature (§30.3). Everything about speed is marked as proved, measured or estimated.

## In short
- **What is sampled:** the dispatch of one weather year at fixed capacities, density $e^{-\beta\,\text{cost}}$, flat up to hard limits.
- **What is proved:** every step of a round leaves that density exactly unchanged, whatever the solver does and wherever it stops (Theorem 30). The preconditioned solve has a bound without the length of the year (Prop. 17). The price sums are the right capacity scores, up to the refusals (Prop. 20).
- **What is not proved: that it mixes fast.** For the present density with stores there is no useful bound on the number of rounds. The evidence is measured: 31 to 52 rounds for the capacity scores without pairs in time, 15 to 33 with them, from 40 to 256 nodes and 365 to 2 920 steps (§30.4).
- **Temperature and size:** at a fixed *relative* distance to the optimum the average coldness per variable is the same at every size (Prop. 31). All growth runs so far kept $\beta$ fixed *per euro*. So 256 nodes, or 3 h steps, were 6 to 8 times warmer per variable than 40 nodes at daily steps. That is the first thing to repair (X25).
- **The full grid by count:** 1 730 nodes (the finest setting of PyPSA-Eur, `clusters: all`, and since 31 December 2026 the highest resolution we study) or 2 810 (the raw grid of our ten countries, for comparison only), 8 760 hours: $0.9$ to $1.5\cdot10^8$ coordinates, 40 to 76 GB for a round. One or two large GPU cards. The factors of the steps are the smallest part (2 GB).
- **Weather:** only the constants in the limits depend on it. Nothing in the round stands in the way of bringing it back (§30.9).

## 30.1 The target
Coordinates $x\in\mathbb R^n$ of a year, per step: voltage angles (less one per synchronous area), flows of DC links, outputs, shedding, store levels. Everything else is an affine function of them: line flows, store power, and the dump from the balance of the node. So Kirchhoff's laws, balances and the storage equation hold identically. Limits $u_a(x)=a_a\cdot x+a_{a0}\ge0$, $a=1..m$, each with the coordinates of one step and the levels at its two ends. About 6 coordinates and 22 limits per node and step at 256 nodes.

$$\pi(x)\propto 1_P(x)\;e^{-c\cdot x}\prod_ie^{\eta_i|d_i(x)|},\qquad c=\beta\times\text{prices}.$$

- *The last factor* belongs to the form **without burning**: charge and release at once are integrated out, one net variable $d_i$ (change of the level less inflow) is left per store and step. The node receives $\min(-\eta_{out}d,-d/\eta_{in})$, a concave function, so "dump $\ge0$" is $2^s$ linear limits at a node with $s$ stores that charge, and the cost keeps a kink at $d=0$ with $\eta_i>0$ (`barrier/src/real.jl`). $\pi$ is then not log-concave.
- *Flat up to the limits:* no factor $\prod u_a^b$. This is the linear density the project keeps. $b>0$ appears below in one theorem only.

## 30.2 One round
State: $x$, and one number $t_a>0$ per limit, kept between rounds. Constants: $k$ (32 to 39 so far), $\alpha=0.85$. One law for all $t_a$:
$$g(t)\propto t^{-1}e^{-k(1-t)^2/2}(1-e^{-2kt}).$$

| step | what happens | code |
|---|---|---|
| 1. pairs in time (optional) | for every store $T$ random pairs of times, uniform start, log-uniform length: energy moved from one to the other, balanced by gas or dump at the store's own node. Heat bath along the line, tested with the kinks at both ends | `pairs.jl` |
| 2. shift | the whole level path of every store up or down, heat bath | `core.jl` `shift!` |
| 3. auxiliary variables | every $t_a$ reflected: $z_a\to-\alpha z_a+\sqrt{1-\alpha^2}\,\xi_a$ in its normal score. $\rho_a=t_a/u_a(x)$. For every kink a *wall* $\pm d_i\ge s_i$ or none, with a fresh $t$ of its own | `gauss.jl` `auxiliaries!` |
| 4. one Gaussian draw of the whole year | noise per limit, one solve $f$ by conjugate gradients, $y=f-x$, one test | `cg.jl` `draw_cg!` |

**Step 4 in detail.** $\sigma_a=\sqrt k\,\rho_a$, $\kappa=\frac{1+\alpha}{1-\alpha}$, $A$ the matrix of the $a_a$ (walls included), $M=A^\top\mathrm{diag}(\sigma^2)A$.
$$s_a=\sigma_au_a(x)+\sqrt\kappa\,\xi_a,\qquad \text{solve }(1+\tfrac1\kappa)Mf=A^\top\big[\sigma(2\sqrt k+\tfrac{2s}\kappa)-(1+\tfrac1\kappa)2\sigma^2a_0\big]-2c\ \text{ approximately},\qquad y=f-x.$$
With $U_a=u_a(x)+u_a(y)=a_a\cdot f+2a_{a0}$ and $w(x)=1[\text{all }u_a>0]\prod_a(1-e^{-2k\rho_au_a(x)})$ accept with probability
$$\min\Big(1,\;e^{\frac12(y-x)\cdot r}\,\frac{w(y)}{w(x)}\Big),\qquad r=A^\top e-2c,\quad e_a=\sigma_a\big(2\sqrt k+\tfrac{2s_a}\kappa-(1+\tfrac1\kappa)\sigma_aU_a\big).$$
$r$ is the residual of the solve. If $y$ is taken, $t_a\to\rho_au_a(y)$.

## 30.3 Why it is exact
**Theorem 30.** *Let $f$ be any function of $(\rho,s)$ and fixed data, not of $x$. Then every step of the table, and so the round, leaves $\pi(x)\prod_ag(t_a)$ invariant: for every $k>0$, $0\le\alpha<1$, every preconditioner, every number of iterations, also where the solver fails (then: refuse).*

*Proof.* Under the joint law $t$ is independent of $x$.
*Steps 1, 2* move $x$ and keep $t$; it is enough that they keep $\pi$. The direction is chosen without looking at the state. On the line $x+hv$ the new point is drawn from the linear part of the density on the segment that the limits leave. For the shift no $d_i$ changes, so that is the law of $\pi$ on the line. For a pair the kinks remain; the draw does not depend on the old point, so the Metropolis ratio is the ratio of the kink factors.
*Step 3.* $z_a$ is standard normal, and so is $-\alpha z_a+\sqrt{1-\alpha^2}\xi_a$. For the kinks: $e^{\eta|d|}=1+\int_0^\infty\eta e^{\eta s}1[|d|\ge s]ds$. So $\pi$ is the marginal of a law with one more variable per kink: "none", or a sign and an $s$. Given $x$, with $U$ uniform and $v=Ue^{\eta|d|}$: none if $v<1$, else the sign of $d$ and $s=\log v/\eta$. Given these variables the density of $x$ is $e^{-c\cdot x}$ on $P$ cut by the walls (22, Prop. 18), a polytope with some more limits.
*Step 4.* Given $x$ the density of $\rho_a=t_a/u_a$ is $u_ag(\rho_au_a)=\text{const}\cdot\rho_a^{-1}e^{-k(1-\rho_au_a)^2/2}(1-e^{-2k\rho_au_a})$: the factor $u_a$ has cancelled. So given $\rho$ and the walls, $x$ has the density $e^{-c\cdot x-\frac12\sum(\sqrt k-\sigma_au_a(x))^2}w(x)$, a Gaussian times $w\le1$ (22, Theorem 16). Add $s$: the joint density in $x$ gets the factor $e^{-\sum(s_a-\sigma_au_a(x))^2/2\kappa}$. Now $\rho,s$ are fixed. $x\mapsto f-x$ is its own inverse and keeps volume, and it is the same map from both sides because $f$ does not contain $x$. So a Metropolis test with the ratio of the joint densities is exact. With $\delta_a=u_a(y)-u_a(x)$ and $u_a(y)^2-u_a(x)^2=\delta_aU_a$ the logarithm of that ratio, without $w$, is
$$-c\cdot(y-x)+\tfrac12\sum_a\delta_a\sigma_a\big[2\sqrt k-\sigma_aU_a+\tfrac1\kappa(2s_a-\sigma_aU_a)\big]=\tfrac12(y-x)\cdot r .$$
Going back from $(x,\rho)$ to $(x,t)$ gives $t_a=\rho_au_a(y)$. If the solver returns no number, that is a property of $(\rho,s)$, and staying is exact. $\square$

- *With an exact solve* $r=0$, and $y$ is Gaussian with mean $\hat x-\alpha(x-\hat x)$ and covariance $(1-\alpha^2)M^{-1}$, $\hat x$ the centre: insert $s$ and use $1+\frac1\kappa=\frac2{1+\alpha}$. So $\alpha$ reflects $x$ as step 3 reflects the $t$.
- *Test* (`scripts/check_round_exact.py`): a polytope in the plane with one kink, steps 3 and 4 as above, $f$ from 1, 2 or 12 steps of steepest descent, 100 000 chains started from exact draws. Six moments, four settings ($k=6,20$; $\alpha=0,0.6,0.85$; accepted 0.32 to 1.00): the 24 deviations are at most 2.1 standard errors. The two wrong variants are caught: solver started from the state (up to 26 standard errors), residual left out of the test (up to 106).
- *What must not happen:* a starting guess, a stopping rule or a preconditioner that looks at $x$. The code starts from a fixed state. A guess from the present state would save digits and would be wrong.
- *What the test costs:* refusals because some $u_a(y)\le0$. Their expected number is about $0.25\,m\sqrt k\,e^{-k/2}$ on the real system (E61). $k$ is chosen so that it is 0.1: 32, 33, 35 at 40, 76, 256 nodes, 39 at 256 × 3 h, and 45 to 46 on the full grid at hourly steps.
- *Not covered:* round-off (distances are held above $10^{-12}$ MW) and the warm-up, whose rounds are not counted.

## 30.4 How fast: what is proved and what is measured
**Proved, but not enough:**

| statement | gap to the sampler as run |
|---|---|
| Density with $b>0$: a round contracts every function by $\frac J{J+b}$, $J\approx k$, for every size, network, temperature (22, Theorem 16) | we have $b=0$; $\alpha=0$ in the proof |
| $b=0$: contraction by $\frac{c_*J}{1+c_*J}$, and $c_*\le16m$ (08 §8.5) | useless as a number |
| $b=0$: $c_*$ bounded by a *window* of time if the stores forget within it (24, Theorem 21) | seasonal stores remember the year; the kink is not log-concave; nothing about $N$ |
| one store at a flat price: rounds independent of $T$ and of its size (21, Theorem 15) | one store |

For *general* polytopes at $b=0$ there are counterexamples for line draws (08, Theorem 9). So a proof has to use what the dispatch is: short limits, gas or shedding near every node, stores with a price that varies. It does not exist.

**Measured** on the real system, rounds per independent value, 90 % quantile over all capacity scores, correlations summed over a window of at least five times the result (22 §22.12); ample capacities:

| | 40 × 365 | 76 × 365 | 256 × 365 | 40 × 2 920 |
|---|---|---|---|---|
| without pairs in time | 37 | 41 | 52 | 31 |
| with pairs | 17 | 18 | 33 | 15 |
| the same two by the measuring session (`scores_c.jl window=5`) | 34; 16 | 36; 16 | 46; 31 | 33; 15 |
| slowest single store, with pairs (H48) | 33 | 34 to 52 | 108 to 123 | 34 to 39 |

- **Added 2026-12-25 ([31](31_crowding.md) §31.4): "no growth in $T$" is true of the capacity scores, not of the levels of hydrogen stores,** which slow down from 120 to 300 rounds from daily to 3-hour steps at the same coldness per coordinate. Cure: implied level limits skipped (26), or pairs.
- No growth in $T$; a factor 1.37 ± 0.13 (mine: 1.41) in $N$ from 40 to 256 without pairs. Extrapolated as a logarithm or a power: 60 to 80 rounds at 2 810 nodes. With pairs the growth is larger (1.9) because fewer nodes have a big store of their own; the values stay below those without.
- *At scarce capacities* one pumped store needs about 130 rounds with pairs (H48), the scores of the others do not.
- **At near-optimal capacities and constant coldness** (H60, 2026-12-25; no pairs, two far starts per size, 2 500 rounds; 40 → 256 nodes × 365): 90 % quantile 20.4 ± 2.6 → 24.2 ± 2.3 rounds, ratio **1.19 ± 0.19**; iterations of the solver 34 → 46. The seasonal patterns of pumped storage and hydrogen need 50 to 130 rounds at both sizes. So the work per independent state grows by about 1.6 beyond the 5.2 times larger number of coordinates: some $N^{1.3}$ if it is a power, from two sizes only.
- **Single scores with 200 to 400 rounds there are spikes, not slow directions** (`scripts/check_slow_scores.jl`). The rating score of a store is one over the free way of a level between two rating limits. Two steps in a row at full charge leave almost no way; once it was $10^{-4}$ of the usual one, and this single step made the score 13 times its median. The free way is a sum of two distances, its density starts like $L$, so the variance of $1/L$ diverges like a logarithm. If the spike falls into the first or last states of a run, the estimate from lag differences counts it once instead of twice and sees a correlation near $\tfrac12$ that never ends. With the top 2 % of the states cut the largest $\tau$ at 40 nodes is 36 instead of 399, and the usual estimate about the mean gives 35 without any cut. At 256 nodes 57 instead of 335. The quantiles hardly move (24.5 against 24.8 and 22.2). With the estimate repaired (`scores_c.jl tau=ends`): 19.1 ± 1.6 → 23.6 ± 0.9 rounds, ratio **1.24 ± 0.11**, largest 42 and 62.
- **Why reflections:** without them the rounds grow like $k$, with $\alpha\approx1-0.85/\sqrt k$ like $\sqrt k$ (measured on a store, 22 §22.11; known for Gaussian pairs). From $k=32$ to 46 that is a factor 1.2.

## 30.5 The solve and its cost
**Preconditioner.** Eliminate the coordinates of every step exactly: a sparse factor per step, all alike in pattern. What is left is a matrix on the store levels, $S=D^\top\mathrm{diag}(F_t)D+\Lambda$: $D$ the difference of successive levels, $F_t$ the dense stiffness of step $t$ against level changes of all stores, $\Lambda$ the level limits. Replace $F_t$ by its blocks $\hat F_t$ for the stores of a region (4 store nodes): one cyclic chain per region, solved exactly.

**Proposition 17** (18 §18.1). *If $\hat F_t\le KF_t$ and $F_t\le p\hat F_t$ for every step, the eigenvalues of the preconditioned matrix lie in $[1/K,p]$, and conjugate gradients reach the relative error $\epsilon$ after at most $\frac12\sqrt{Kp}\ln\frac2\epsilon$ iterations.* The number of steps does not appear, except through the worst step. That $K,p$ stay bounded in $N$ is measured, not proved.

**Accuracy.** The test needs an error of about 0.1 in the energy norm, absolutely: of $\sqrt n$, the size of the noise, that is $3\cdot10^{-4}$ at 40 nodes and $10^{-5}$ on the full grid. The logarithm in Prop. 17 grows by a factor 1.4 from that alone.

**Iterations measured** ($\beta$ fixed; long runs of H45, trial of H49): 13 at 40 × 365, 22 at 256 × 365, 10 at 40 × 2 920, 14 at 256 × 2 920. Colder costs more: on toys 14 / 30 / 78 at 1, 10, 100 times $\beta$ (1 024 × 16; 22 §22.9), with free capacities on the real 40 nodes 60 to 65 at $\beta$ and 335 to 548 at $10\beta$, but 23 at 256 nodes and $\beta$ (E68). *Conjecture:* what counts is the coldness per variable (§30.7), not the size; the 256 nodes are 9 times warmer than the 40. **At constant coldness (X25):** 28 at 40 × 365 ($4\beta$), 26 at 76 ($2\beta$), 65 at 256 ($5.6\beta$), 22 at 40 × 2 920 ($8\beta$). The 65 come from the choice of the regions, not from the size: with stores grouped by their coupling instead of by hops, at most 16 in a group, it is **17, 17, 22** at 40, 76, 256 nodes and 18 at 40 × 2 920, in the sampler (X26; 18 §18.5).

**Seconds per round:** 0.23 (40 × 365, 4 threads), 0.42 (76, 8), 0.58 (256, 16), 0.87 (40 × 2 920, 8), all with pairs. Linear in $T$. One part, the blocks $\hat F_t$ by half solves, still has a term $N^2T$ with a small coefficient; 18 §18.1 says how to remove it, which pays above some 1 000 nodes.

## 30.6 The full grid, counted
`scripts/check_full_network.py` (seconds), from the networks PyPSA-Eur builds, hourly year. Coordinates, limits and stores per node as in the 256-node problem (6.0, 22.4, 2.5), so everything besides the factors is an estimate.

| | nodes | corridors | factor of a step, entries / operations per node | coordinates | limits | memory of a round, GB (double / factors and blocks in single) |
|---|---|---|---|---|---|---|
| today's finest | 256 | 480 | 18 / 390 | $1.3\cdot10^7$ | $5.0\cdot10^7$ | 7 / 6 |
| ten countries, not clustered (`all` in PyPSA-Eur: one voltage level, stubs removed) | 1 730 | 2 549 | 16 / 389 | $0.9\cdot10^8$ | $3.4\cdot10^8$ | 47 / 40 |
| ten countries, raw grid with transformers and stubs | 2 810 | 3 690 | 12 / 230 | $1.5\cdot10^8$ | $5.5\cdot10^8$ | 76 / 65 |
| all of the OSM table for Europe | 6 863 | 8 810 | 12 / 257 | $3.6\cdot10^8$ | $1.3\cdot10^9$ | 185 / 158 |

- **Real grids are much sparser than the square grids of our toys** (12 to 18 entries per node instead of 60 to 100). The factors are not the problem at any size; the vectors over the limits are most of the memory.
- The prototype is estimated to need 140 GB for 256 × 3 h (H49), about 60 times the count. That would be its storage of the year's pattern and of tasks, not the method.
- **Time, estimated:** by node-steps from 0.58 s, 150 s per round on 16 threads for 2 810 × 8 760, 100 s for 1 730; with 1.4 times the iterations some 200. On a GPU a round is bounded by memory traffic: some 50 GB per iteration, 30 to 60 iterations, so a few seconds at 1 to 2 TB/s. With 80 rounds: hours on a CPU node, minutes on a GPU per independent set of scores. *No part of this is measured.*
- **For a GPU** two parts of the prototype have to change. (1) Steps that lose digits are factored again with twice the digits, a branch that depends on the data. Factoring *all* steps with twice the digits costs some 20 times $6\cdot10^9$ operations, about a second: no branch needed. (2) The start by some hundred line draws, which go through the nodes one by one. The centre of the solver (28, 29) is the start that scales (X27).

## 30.7 Temperature and size
**Proposition 31.** *Let the running cost be a sum over priced quantities, $C(x)=\sum_ip_ix_i$ with $p_i,x_i\ge0$, $C^*$ its minimum, and $\beta=n/(\varepsilon C^*)$. Then for the density $e^{-\beta C}$ on a polytope of dimension $n$*
$$\frac1\varepsilon\;\le\;\frac1n\sum_i\beta p_i\,\mathbb Ex_i\;\le\;\frac1\varepsilon+1 .$$
*Proof.* The middle is $\beta\,\mathbb EC/n$, and $C^*\le\mathbb EC\le C^*+n/\beta$. For the upper bound shrink $P$ towards an optimal point $x^*$ by the factor $1-h$: the image lies in $P$, so $\int_Pe^{-\beta C}\ge(1-h)^n\int_Pe^{-\beta(C-h(C-C^*))}$; the derivative at $h=0$ gives $0\ge-n+\beta\,\mathbb E(C-C^*)$. $\square$

$\varepsilon$ is the relative distance to the optimum: the mean excess cost is at most $n/\beta=\varepsilon C^*$, and near that in practice. So **at a fixed relative distance the money per coordinate, in units of the temperature, is $1/\varepsilon$ at every size.** (For the form with kinks this is the leading behaviour, not a theorem.)

- *Refining the same countries* leaves $C^*$ about where it is; $n$ grows with $N\cdot T$, so $\beta$ has to grow with it. *Adding countries* lets $C^*$ and $n$ grow alike; $\beta$ stays.
- **What was run** (`scripts/check_coldness.jl`; median over the units or nodes of $\beta\times$ value of one step):

| at $\beta=4\cdot10^{-5}$ per € | 40 × 365 | 76 × 365 | 256 × 365 | 40 × 2 920 |
|---|---|---|---|---|
| $n/\beta$, billion € a year | 2.5 | 5.1 | 14 | 20 |
| as a share of the system's whole cost | 2.5 % | 4 to 5 % | **22 %** | **20 %** |
| a gas unit at full output | 625 | 681 | 91 | 78 |
| the net load of a node (at 50 €/MWh) | 118 | 124 | 20 | 21 |

  So the growth numbers compare a cold small system with warm large ones. *Seen directly* (E68): with free capacities the centre at 256 nodes costs 55 % more than the optimum at today's $\beta$ and builds 212 GW of batteries that the optimum does not have; at $10\beta$ 5.8 %. On the full grid today's $\beta$ would give $n/\beta=3.7\cdot10^{12}$ €, some fifty times the cost of the system: no near-optimal dispatch at all. For 2.5 % it takes $\beta\approx0.06$ to 0.1 per €, some 2 000 times today's; **per variable that is no colder than the 40 nodes at daily steps have been all along.**
- *Consequence for the plan:* there is no need to master temperatures 1 000 times colder than those seen. What was missing is the growth at *constant* coldness. In theory the rounds do not care (for $b>0$ the temperature does not appear in the bound; toys agree up to 1 000 times colder, 22 §22.10), the iterations do. **Measured (X25, one seed, two chains): the rounds do not.** 90 % quantile of the scores 33 ± 4 at 76 nodes and $2\beta$ (36 at $\beta$), 46 ± 7 at 256 and $5.6\beta$ (46), 28.5 ± 3.7 at 40 × 2 920 and $8\beta$ (32.5), against 34 at 40 × 365 and $\beta$: 1.37 in $N$, none in $T$, the same growth as at one $\beta$.
- *What does change at constant coldness:* a large store holds more money relative to the temperature, in proportion to $n$, and takes more steps to empty; and all sums get sharper: the spread of the total cost is about $\sqrt n/\beta=\varepsilon C^*/\sqrt n$. The dispatch explores the slack by many small deviations, not by few large ones.

## 30.8 Capacities
At the dispatch's $\beta$ each direction of the capacities would have a slack of about $1/\beta$, 10 to 17 € on the full grid: they would be pinned. So the capacities need their own temperature, $\beta_k=n_k/(\varepsilon_kC^*)$, $n_k$ their number. That is the two-temperature ensemble (docs/system/ensemble.md §3); on the full grid $r=\beta_k/\beta_v\approx n_k/n_v\cdot\varepsilon_v/\varepsilon_k\sim10^{-4}$.
- **Score.** The derivative of $\log Z$ with respect to a capacity is the mean of its price sum $\sum_a h_ak\rho_a(1-\rho_au_a(\hat x))$, up to a term of the order of the refusals (23, Prop. 20), or an average along a line through the state (15). The runs use the second.
- **Step** (27, tested on toys only): few long steps, the dispatch carried along to its new centre, then a few exact rounds for the prices. 100 to 500 rounds per independent state for $r$ from $10^{-2}$ to $10^{-4}$, which just includes the full grid's. Not exact: the error comes from the step length, with a free alarm. This is X17: decided for the real 40 nodes on 2026-12-24, not run yet.
- **Near-optimal capacities** come from the same solver with capacities as coordinates (28, Prop. 24; E68: 40 nodes in 35 s). On the full grid nothing else can supply them.

## 30.9 What keeps weather possible
At fixed capacities a weather year enters through availability, load and inflow: the constants $a_{a0}$ (and the inflow in $d_i$). $A$, $c$, the patterns, the tables, $k$, the regions of the preconditioner do not depend on it. Given the capacities, years are independent: one more batch index. To keep it so:
- no choice of steps, directions or superfluous limits made from *one* year and then taken as given (a step grid fitted to a year would be one; the implied walls of 26 are chosen anew in each round and would be harmless);
- anything learned from a year (widths of the capacities, starting states) goes in as data per year;
- memory per year is that of §30.6, so on the full grid years run one after the other or on several cards.

## 30.10 What is open
1. **A bound on the rounds at $b=0$ for the dispatch.** Problem A of the [handover](HANDOVER.md) §4. *Partly answered 2026-12-25 by [31](31_crowding.md):* at most $ek\Lambda$ rounds, $\Lambda$ the correlation of the limits among each other; bounded for one balance, trees, and one store with any prices if level limits get no variable (exact second step). Refereed. For the whole system the rounds from not too special starts would be bounded, up to logarithms, by two properties of the law itself, how rooms move together and how many limits bind together (31 §31.6), if one conjecture holds. *Later the same day (31 §31.8, refereed):* the conjecture is not needed; with linear costs the rounds are at most $k\lambda\ell/(\eta\delta^2)$ up to logarithms, $\ell$ the size of the groups of limits below $\delta$ of their mean room at the same moment, $\eta$ their weak coupling. In seven whole years at 40 nodes $\ell$ is at most 8 at $\delta=0.03$, except where one reservoir stays near empty for weeks (24, 125). $\lambda$ of the whole year and grid (§31.9): 4 to 6 at 40 nodes, 4 to 9 at 256, reservoirs 194; only limits with a variable count. In a group only limits with a variable count (§31.10): with thinned levels at most 8 in the states with long spells, and finer steps add nothing from the levels. Open: seasonal motions at 256 nodes, how rare bad states are, groups of units and lines at fine steps. *Variables chosen anew in each round are covered since §31.11:* with the implemented rule at 40 nodes the crowding number of year and grid is about 4 in every band and 8 at the worst single step, there from the dump limits (worst reservoir 234 → 0.9, hydrogen 8.0 → 1.2, judged), at most 8 limits of a group are really named, and far limits count no more than with a fixed set (refereed twice, reviews/14). The same rule at the dump limits (§31.13, X35, not built) would bring the worst step to about 2.6 and the bands below 2. For meshes (31 §31.7): with the voltage law, equal costs and wide lines the first number can grow like $N$, formula given; on our grids it stays at 0.2 to 1.6.
2. ~~Growth with both sizes large at constant coldness~~ none (X25b, 256 nodes × 3 h: 0.76 ± 0.16 times the rounds at daily steps). 1 730 nodes daily (X29, 2026-12-26): 1.38 ± 0.12 times the rounds of 40 nodes. Open: hourly steps (X31, H71).
3. $K,p$ on large real grids, cold: does a fixed largest group suffice (18 §18.5)?
4. Scarce capacities: one pumped store, 130 rounds.
5. The reference used so far for "optimal" capacities lets reservoirs burn energy (E68), 0.23 % below the optimum of our polytope.

The steps towards the full grid, with predictions: [NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md) §3b.

## 30.11 If someone adds a unit type
Added 2026-12-25. The project owner: *"what if someone changes the model by adding another unit type. We don't want things to be fragile. So learned tuning is also okay."* **Rule: nothing in a move, a solver or a width may depend on the name of a unit type. It is derived from the matrices of the model, or learned from the run.** Reports and tables may use names. State of the code, from a search for names in `barrier/src` and its scripts:

| part | names a type? | what happens with a new type |
|---|---|---|
| the round (Gaussian step, exact test), Theorem 30 | no | nothing to do: it sees limits, costs and links |
| elimination of a step, chains over the year | no | nothing; a new store is one more level |
| groups of stores by coupling, zones (18 §18.5, §18.7) | no: matrix and grid | nothing |
| "reservoirs and pumped stores in one group" (my proposal for H65) | **yes** | withdrawn as a rule; groups of up to 128 or 256 by coupling do the same |
| width for the sum of gas (27 §27.10, H62) | **yes** | a peaking plant beside gas breaks it; learned instead, see below |
| widths of single capacities | no, learned | nothing |
| random pairs in time | yes, gas at the store's node | off in all present runs |
| far starts, seasonal and gas contrasts | yes | a test tool; a new store type needs its contrast, or the slowest directions of a run |
| capacity scores (`scores_c.jl`) | yes, for gas | a report; new free units have no score there yet |
| data (`prepare_data.py`) | yes, a table of carriers | unknown generators, storage units, stores and links were left out without a message; since 2026-12-25 it stops and lists them for PyPSA-Eur networks (`--network`), and our three networks contain none |

**The stiff direction can be learned** (`scripts/check_learned_direction.py`, records of H57). The principal direction of the force, in units of the spreads, from steps 168 to 501 of one run: it is the sum of gas to 0.94 and 0.95 without being told, and agrees between the two runs to 0.87. Softest spread times steepest frequency on both runs together: 68 without it, 40 and 42 with the learned one, 31 with the sum put in by hand. *It needs a run that has arrived:* from steps 50 to 167 it is something else (0.44 and 0.12) and helps nothing; from steps 168 to 334 it is half as good. Second and third directions add nothing.
