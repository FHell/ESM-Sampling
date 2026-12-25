# 29. The dispatch without mixing: a price function and random weights

2026-12-24. Status: Propositions 26 and 27 proved here and refereed ([reviews/09](reviews/09_price_function.md)); its repairs are taken in, the lower bound in 26 (2) is the referee's. Propositions 28 and 29 (§§29.8, 29.9, added the same evening) are refereed as well ([reviews/10](reviews/10_weights.md)), repairs taken in. How close the results are to the flat law is measured on toys only (grids of 9 to 25 nodes with voltage law, stores, lines; `scripts/check_price_function.py`). **First data from the real 40 nodes in §29.9: a good start, not a check.**

## In short
- **One convex problem gives the averages of the dispatch without sampling.** Its solution, the *volumetric centre*, has the mean of every coordinate to within 0.01 to 0.15 spreads, slow stores included, and its curvature gives their spreads, mostly within 7 % (store levels at the cost optimum up to 27 % too wide). The prices of the capacities come out right to within 0 to 10 % of the capital cost on average per kind; worse only at a temperature five times above the base (lines 40 %).
- **Independent draws of the dispatch by solving, not by mixing.** Give every limit a random weight and go to the centre with these weights. With weights made from the leverages, 240 such draws have the means of long runs to about 0.1 spreads with a noise of 0.08, and spreads right within 7 % (levels up to 21 % too wide; total cost up to 0.6 spreads off). A few exact rounds repair the rest.
- **One draw takes 4 to 7 solver steps** (one matrix, two solves each), from 9 to 196 nodes and from 24 to 1 536 steps. Extrapolated to $N=T=10\,000$: about 10. With conjugate gradients 100 to 160 iterations in all, *without growth from 25 to 256 nodes*, as many as 12 rounds (§29.4).
- **It works for capacities and dispatch together** at one temperature: independent joint draws, cost right to 1 to 2 % of its excess over the optimum.
- **Better weights (§29.8, use these):** leverages taken in the metric $w^e/u^2$ instead of $1/u^2$, $e=0.35$ for the centre, $e=0.5$ for the draws. Same cost, one more factor in the code; the error of the total cost falls from up to 1.05 to at most 0.24 spreads, everything else stays or improves.
- **On the real 40 nodes (§29.9)** the centre is computed in 23 s, but its slow contrasts are off by 0.1 to 1.6 spreads and its total cost by 1 to 4. A small local error adds up coherently in sums over the year. So the convex problem gives *starts* near the law; exact rounds have to remove the rest. Draws have the slow store contrasts and all spreads right there, but their total cost needs about 50 rounds (X22): starts, not a replacement of mixing.
- **What is left of the idea:** a slow direction that the draws get right costs no rounds; the length of a start is set by the quantities the draws get wrong. The form without burning: §29.10. Two starts far apart in the cold: §29.11.
- *Limits:* no theorem says how close the draws are to the flat law. The joint density of a draw and its prices is known exactly, that of the draw alone only as an integral; the error of a large system can only be measured. Total cost is the worst quantity (up to 1 spread off with the plain leverages, 0.2 with the better weights). *Capacities much hotter than the dispatch:* the centre gives single capacities to 0.1–0.3 spreads, but random weights make sums over many capacities too narrow (§29.8).

## 29.1 The price function
Dispatch $x\in\mathbb R^n$, distances $u=Ax+b(\kappa)>0$ ($m$ limits, $b$ linear in the capacities $\kappa$, $A$ of full column rank), density $e^{-c\cdot x}$, $\beta$ inside $c$; $Z(\kappa)$ its integral, assumed finite. Leverages: $\sigma_i(u)=P_{ii}$, $P=U^{-1}A\,(A^\top U^{-2}A)^{-1}A^\top U^{-1}$, a projection, so $0\le\sigma_i\le1$, $\sum\sigma_i=n$.

$$V(\kappa)=\min_x\;c\cdot x+\tfrac12\log\det(A^\top U^{-2}A).$$

The second term is Vaidya's volumetric barrier. The plain centre has $-\sum\log u_i$ instead.

**Proposition 26.**
1. The minimum is attained; $V$ is convex in $\kappa$ (like $-\log Z$). At the minimum $x^*$ the prices $p_i=\sigma_i/u_i$ balance the costs, $A^\top p=c$, and $\nabla V=-(\partial b/\partial\kappa)^\top p$.
2. $n\log2\;\le\;\log Z+V\;\le\;n+\tfrac12\sum_i\sigma_i\log\tfrac1{\sigma_i}$, $\sigma$ at $x^*$.
3. $V$ and $-\log Z$ change alike under every affine map of $x$, under scaling of a single limit, and add up over independent parts. So $\log Z+V$ is constant in $\kappa$ whenever one affine map takes *every single limit* of one $\kappa$, up to a factor, into the same limit of another, and the cost into the cost: corners with as many limits as variables; intervals, simplices without cost; products of these.
4. $\partial V/\partial c=x^*$ and $\partial(-\log Z)/\partial c=E[x]$; $-\partial^2V/\partial c^2=\big(A^\top U^{-1}(3\Sigma-2P\circ P)U^{-1}A\big)^{-1}$, the counterpart of the covariance.

*Proof.* (1) $Z<\infty$ makes $c\cdot d>0$ in every direction $d$ in which the feasible set is unbounded; the determinant falls at most logarithmically there and grows without bound at the walls, so the minimum exists. Along a line in $(x,\kappa)$ put $z=\dot u/u$. Then $\frac{d}{dt}\frac12\log\det=-\sum\sigma_iz_i$ and the second derivative is $3\sum\sigma_iz_i^2-2z^\top(P\circ P)z$. The rows of $P\circ P$ sum to $\sigma_i$, so $P\circ P\preceq\Sigma$ and the second derivative is at least $\sum\sigma_iz_i^2$. Jointly convex, so the minimum over $x$ is convex; the gradient is the envelope theorem.
(2) Put $\delta=x-x^*=(A^\top U^{-2}A)^{-1/2}h$ and $Q=U^{-1}A(A^\top U^{-2}A)^{-1/2}$ with rows $Q_i$, $|Q_i|^2=\sigma_i$, $Q^\top Q=1$. *Below:* the set $|Q_i\cdot h|\le1$ for all $i$ is feasible and symmetric about $x^*$; it is a section of the cube $[-1,1]^m$ by an $n$-dimensional subspace, so its volume is at least $2^n$ (Vaaler 1979); Jensen for $e^{-c\cdot\delta}$. *Above:* by $A^\top p=c$, $c\cdot\delta=\sum\sigma_i\,Q_i\cdot h$, so $e^{V}Z=\int_{Q_i\cdot h\ge-1}e^{-\sum\sigma_iQ_i\cdot h}dh=\int\prod_if_i(\hat q_i\cdot h)^{\sigma_i}dh$ with $\hat q_i=Q_i/\sqrt{\sigma_i}$, $f_i(t)=e^{-\sqrt{\sigma_i}t}$ for $t\ge-1/\sqrt{\sigma_i}$. As $\sum\sigma_i\hat q_i\hat q_i^\top=1$, the Brascamp–Lieb inequality in Ball's form bounds it by $\prod(\int f_i)^{\sigma_i}=\prod(e/\sqrt{\sigma_i})^{\sigma_i}$.
(3), (4) by substitution. ∎

- *What (2) says:* the two differ by a number between $0.69\,n$ and a little above $n$. At a corner the upper bound is attained; it exceeds $n$ only through limits that are neither binding nor irrelevant. That is a statement about the sum over the whole system, not about how the difference changes with one capacity, which is what a price needs.
- *Limits that other limits imply do count in $V$*, though not in $Z$: on $[0,1]$ with the superfluous limit $x\le\kappa$, $V=1.18$, 1.07, 1.04 for $\kappa=1.1$, 2, 10. A close superfluous limit whose distance depends on a capacity gives that capacity a false price. Drop the implied ones where they are known (26).
- *Observed, not proved:* $\log Z+V\ge n$ in all 429 random polytopes tried (2 to 4 dimensions) and at most 0.59 of the way to the upper bound. On an interval with cost it stays between 1 and 1.04 for every length, on a simplex without cost between $n+0.04$ and $n+0.081$ for every $n$.
- *Relation to known work:* taking the plain centre in the formula instead of the minimum gives, up to a constant without $\kappa$, the maximum-entropy approximation of [Barvinok and Hartigan](https://arxiv.org/abs/0903.5223) (checked by algebra). The minimum is better here (interval: at most 0.04 instead of 0.055 off, and its derivative needs no further solve). I found no paper that uses $V$ as a price function, after two short searches.
- Why the plain centre is no substitute: a limit far away costs it $-\log u$, so it pays for spare capacity. On an interval without cost its price for the length is twice the true one.

## 29.2 How good it is
Fixed capacities; against 3 000 to 10 000 rounds. Off by, root mean square over the coordinates of a kind; noise of the long run in brackets. Temperature: "×10" is ten times colder than the base of the toys. (The nodes of the real 40-node grid are about ten times larger than those of the toys, which acts like a colder toy.)

| nodes × steps, temperature | prices of gas, stores, lines: average offset, in capital costs | angles, gas: mean off, in spreads | store levels: mean off / spread over the true one | contrast over the period |
|---|---|---|---|---|
| 9 × 24 | −0.02, −0.07, +0.02 | 0.12, 0.08 (0.04) | 0.05 / 1.01 | 0.09 (0.05) / 1.05 |
| 9 × 24, ×10 | 0.00, 0.00, +0.01 | 0.08, 0.05 (0.03) | 0.06 / 1.06 | 0.07 (0.06) / 1.01 |
| 9 × 96, large stores | −0.01, −0.08, +0.06 | 0.10, 0.09 (0.06) | 0.01 / 0.94 | 0.06 (0.06) / 1.00 |
| 9 × 96, large stores, ×10 | 0.00, 0.00, 0.00 | 0.07, 0.07 (0.05) | 0.02 / 1.00 | 0.08 (0.07) / 1.03 |
| 16 × 48, ×3 | 0.00, −0.02, +0.03 | 0.12, 0.08 (0.05) | 0.03 / 1.05 | 0.10 (0.08) / 1.06 |
| 16 × 48, ×3, capacities at 1.02 of the cost optimum | −0.08 of 10, 0.00, −0.02 | 0.11, 0.07 (0.05) | 0.03 / **1.26** | 0.09 (0.07) / 1.02 |
| 9 × 24, ×0.2 (hot) | **−0.13, −0.08, +0.42** | 0.11, 0.10 (0.05) | 0.04 / 0.99 | 0.08 (0.06) / 1.07 |
| 9 × 96, ×10, 1.02 of the optimum | +0.01, +0.01, 0.00 | 0.05, 0.04 (0.05) | 0.01 / 1.10 | 0.04 (0.05) / 1.06 |

- The plain centre is off by 0.3 to 8 capital costs in the prices of stores and lines, by 0.4 to 1.5 spreads in the contrasts, and gives store levels a fifth to a half of their spread.
- *Total cost* is the worst: low by about 0.013 per variable in units of $1/\beta$. In spreads this grows like the root of the size; against the excess over the optimum it stays near 1 %.
- *Prices near the optimum:* the clipped average of the rounds (23) was wrong by 33 capital costs for small gas units (78 instead of 44), the unclipped one and $V$ agree (44.4, 44.6). **Near a cost optimum check scores without clipping, or with $V$.**

## 29.3 Independent draws
For weights $g\in\mathbb R^m_{>0}$ let $x(g)$ be the minimum of $c\cdot x-\sum g_i\log u_i$, and $p=g/u$ its prices: $A^\top p=c$.

**Proposition 27.** Let $D=\{p>0:A^\top p=c\}$ be non-empty and the feasible set have an interior.
1. $(x,p)\mapsto g=(p_iu_i)$ is one-to-one from (feasible interior) $\times D$ onto $\mathbb R^m_{>0}$.
2. If the $g_i$ are independent with density $e^{-g}$, then $(x,p)$ has the density $e^{-c\cdot x}\,e^{-b\cdot p}\,J(x,p)$ with $J=\prod_iu_i\;\det(A^\top\mathrm{diag}(p/u)A)\,/\det(A^\top A)^{1/2}$ (volume on $D$).
3. So the draws follow the flat law in particular where $J$ depends on $p$ only: corners with $n$ limits, intervals and simplices without cost, products.

*Proof.* (1) The problem is strictly convex and has a minimum for every $g$, because $D$ is non-empty; its optimality condition is $A^\top(g/u)=c$. (2) $\sum g_i=p\cdot(Ax+b)=c\cdot x+b\cdot p$. The derivative of $g$ is $[\mathrm{diag}(p)A,\ \mathrm{diag}(u)N]$, $N$ an orthonormal basis of the kernel of $A^\top$. Take out $\prod u_i$ and multiply by the orthogonal matrix $[A(A^\top A)^{-1/2},N]^\top$: block triangular, with determinant $\det(A^\top\mathrm{diag}(p/u)A)\det(A^\top A)^{-1/2}$. (3) Corner: $D$ is a point, $J=\prod p_i|\det A|$. Simplex $x\ge0,\sum x\le W$ without cost: $p=q(1,\dots,1)$, $J\propto q^nW$. ∎

So a random weight per limit samples the flat law of the dispatch and the corresponding law of the prices at once, up to the factor $J$. On an interval of length $W$ with cost the density of $x$ is $e^{-x}(1+W-x)$ instead of $e^{-x}$; confirmed with $2\cdot10^7$ draws.

**Better weights.** Many almost equal limits (the 2 920 upper limits of one store) average their weights, and the draw stays near the middle: levels then had 0.16 to 0.7 of their spread. Remedy: **$g_i$ gamma distributed with shape $\min(1,2\sigma_i)$ and mean $\sigma_i$**, $\sigma$ from the volumetric centre. Exact for the $x$ of corners and of intervals without cost; the shapes of many near-equal limits add up to at most twice their total leverage, so they act like one or two limits instead of thousands; the centre with the mean weights is the volumetric centre itself. *A recipe chosen on toys, not derived.*

240 independent draws against long runs (mean off, rms in spreads / spread over the true one). Noise of the comparison 0.08 to 0.10:

| | angles | gas | levels | contrast over the period | total cost and sums |
|---|---|---|---|---|---|
| exponential weights | 0.37 to 0.66 / 0.9 to 1.04 | 0.25 to 0.4 / 0.95 | 0.03 to 0.28 / **0.16 to 0.72** | 0.21 to 0.65 / 0.72 to 0.90 | 0.27 to 1.5 / 0.9 to 1.1 |
| **leverage weights** | 0.09 to 0.17 / 0.93 to 0.99 | 0.08 to 0.13 / 0.96 to 1.00 | 0.03 to 0.10 / 0.98 to 1.21 | 0.02 to 0.19 / 0.94 to 1.03 | 0.08 to 0.60 / 0.9 to 1.08 |
| then 10 exact rounds | 0.07 to 0.12 / 0.98 to 1.02 | 0.07 to 0.11 / 0.99 to 1.01 | 0.06 to 0.18 / 0.96 to 1.01 | 0.05 to 0.14 / 0.93 to 1.03 | 0.02 to 0.18 / 0.93 to 1.08 |

(Leverage weights: ten cases, 9 to 25 nodes, 24 to 96 steps, three temperatures, four of them at the cost optimum. Exponential weights: seven cases away from the optimum.)

## 29.4 What a draw costs
Primal–dual steps with temporarily violated equations (the method of 27 §27.5): one matrix and two solves per step. Weights matched to 0.1; ten draws each.

| from the volumetric centre | 9 | 25 | 49 | 100 | 196 nodes | 9 nodes: 96 | 384 | 1 536 steps |
|---|---|---|---|---|---|---|---|---|
| steps per draw, mean | 4.3 | 5.1 | 4.9 | 5.5 | 5.8 | 4.7 | 5.7 | 6.5 |
| most | 6 | 7 | 6 | 6 | 7 | 6 | 8 | 7 |

- **About half a step more per factor 4 in size.** To $10^8$ node-steps that would be about 10. Ten times colder: the same (5.2 at 100 nodes). Starting from the last draw instead of the centre takes 7 to 24, so always start from the centre.
- *The centre itself:* 8 passes, each with 8 random solves for the leverages and 1 to 4 steps, 14 to 20 steps in all. **The leverages have to add up to the number of variables;** geometric means of noisy passes make them 7 % too small and the excess cost with them, so only the first three passes use them and the average starts afresh after those. Leverages from random solves: with $\delta=(A^\top U^{-2}A)^{-1}A^\top U^{-1}z$, $z$ normal, $E(U^{-1}A\delta)_i^2=\sigma_i$. Four of them already give the prices of gas to 0.05, of lines to 0.15 capital costs.
- *GPU:* nothing but the solves of a round. All draws are independent and start from the same centre, so they run as one batch with one preconditioner.
- *Conjugate gradients* (`check_capacity_solver.py ... draws`, capacities free, the tile blocks of 28). The weights $p/u$ are spread wider than in a round: 42 iterations to $10^{-4}$ instead of 15. But the steps correct themselves, so an accuracy of 0.1 is enough, with as many steps as at $10^{-7}$ and the same cost:

| capacities and dispatch together | 25 | 36 | 64 | 144 | 256 nodes × 24 | 36 × 96 | 36 × 384 | 25, ×10 | 64, ×10 | 144, ×10 |
|---|---|---|---|---|---|---|---|---|---|---|
| steps per draw | 4.7 | 5.0 | 5.2 | 5.6 | 6.0 | 5.8 | 6.8 | 4.5 | 5.0 | 5.5 |
| iterations per draw | 99 | 139 | 125 | 112 | 128 | 127 | 158 | 156 | 233 | 228 |
| iterations of one round, error 0.1 | | 10 | 10 | 11 | 10 | 9 | 16 | | 51 | 47 |

  So a draw costs the iterations of about 12 rounds (5 when colder), and 5 to 7 matrices.
- *Not known:* single precision, and the iterations on the real grid.

Compared: one independent state by rounds costs $2\tau\approx60$ to 300 solves on the real 40 nodes for the slow stores, and $\tau$ at larger sizes is the open question of the project. A draw costs about 10 to 12 solves, plus 10 to 20 rounds if the small error matters.

## 29.5 Capacities
1. **Law of the capacities with $V$ in place of $-\log Z$:** $e^{-r(\beta_vK+V)}$, convex, in some thousand to hundred thousand variables, no dispatch chain inside. Toys, long steps of 27, 9 × 48: total cost at $r=0.01$ 368.1 ± 1.2 (with three exact rounds: 368.2 ± 0.3), 372.0 ± 1.2 with the accept test of item 2; at $r=0.001$ 421.0 ± 2.5, 413 ± 3, 425 ± 3 (with exact rounds 424.0 ± 1.2, 420.9 ± 2.0). Compatible, single runs.
2. *The function is known, not only its slope,* so an accept test is possible. With the plain centre, whose function costs nothing extra: 0.85 to 0.98 accepted at $r=0.01$, 0.64 to 0.92 at $r=0.001$, and steps of 0.4 widths, which heat without the test, are right (law of the *plain* centre, not the flat one). With $V$ the test needs a determinant: free with a direct factorisation, not with conjugate gradients.
3. *As built, $V$ in the chain is no saving:* 18 to 30 solves per step instead of 10, because the leverages are chased to more accuracy than needed. The jump of 27 §27.5 with three exact rounds stays the cheapest. Weights frozen at capacities 40 % away give prices 3 to 10 times worse than fresh ones (still better than the plain centre).
4. **Capacities and dispatch in one independent draw**, at one temperature ($r=1$): the capacities are further coordinates, with their bounds as limits. Total cost against long exact runs: 172.6 ± 0.1 (172.82), 640.5 ± 0.1 (641.22), 845.8 ± 0.2 (847.72) at 9, 25, 49 nodes; ten times colder 158.4 (158.42), 599.8 (599.91). Low by 1 to 2 % of the excess over the optimum, 0.3 to 1.3 spreads.
5. **A sampler without slow modes, if all this holds at scale:** a chain for the capacities (27: about 10 solves per step, some tens of steps per independent state); for each state that is kept, a fresh independent dispatch. Changing weather years enters in the same way: a new year is a new centre, not a new mixing time.

## 29.6 What it is good for now
- **An independent check of any chain:** the mean of every slow coordinate from one convex problem. Long runs can be wrong by not having arrived; this cannot, but it has a bias of its own that is known on toys only.
- **Starting states** already close to the law, one per chain, instead of burn-in from far starts.
- **Scores near the optimum** without the clipping error.
- **Near-optimal alternatives:** once the centre with free capacities is known (28, X19: some 60 solves), every further independent near-optimal plan, capacities with their dispatch, costs about 10 solves. Generic solvers need a new linear program for each.

## 29.7 Open
- *A bound for local quantities.* (2) of Prop. 26 bounds a sum over the whole system. Wanted: the price of one capacity off by at most a constant times the leverages of its undecided neighbours.
- *$\log Z+V\ge n$* (proved: $n\log2$).
- *The form without burning* has a factor $e^{a|d|}$ per store and step (22 §22.8). No linear or convex extension can keep its law exactly (Prékopa). **Way round it: §29.10.** An approximation, the kink replaced by $a$ times the expected sign of $d$ under a normal law with the spread of the random solves, was tried on five toys with $a|d|$ around 1: better than ignoring the kink in two, worse in three. 
- *An exact sampler in the weights.* By Prop. 27 the flat law in the variables $g$ is a product of exponentials times $1/J$. If $1/J$ couples distant weights weakly, chains in $g$ mix in a time independent of size by standard perturbation arguments. The slow store directions are fast in $g$. One accept test for all weights at once would need tiny steps; a local test needs the change of $J$ under one weight.
- *Why the exponent is about 0.35 to 0.5* for so different polytopes, and a rule that finds it per limit (§29.8).
- The real system: X21, X22, X23 in [NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md).

## 29.8 Which weights: an exponent between two known centres
Added 2026-12-24, late. Checks: `scripts/check_weight_exponent.py`, option `e=` in the other two.

A limit that is listed ten times counts ten times when the volumetric centre forms its metric $A^\top U^{-2}A$. The largest inscribed ellipsoid does not. Between them lies a family: for $0\le e<1$ let $w=w(u)$ be the solution, positive on every limit with $a_i\ne0$ (limits with $a_i=0$ do not depend on $x$ and are dropped), of

$$w_i=\frac{w_i^e}{u_i^2}\;a_i^\top M^{-1}a_i,\qquad M=A^\top U^{-1}W^eU^{-1}A,\qquad V_e(\kappa)=\min_x\,c\cdot x+\tfrac12\log\det M .$$

These are the Lewis weights of $U^{-1}A$ with $p=2/(1-e)$, known from [interior point methods](https://arxiv.org/abs/1910.08033) as a barrier. $e=0$ is §29.1, $e\to1$ the ellipsoid.

**Proposition 28.** Let $P$ be the projection $W^{e/2}U^{-1}A\,M^{-1}A^\top U^{-1}W^{e/2}$, so $P_{ii}=w_i$, and $R=W^{-1}(P\circ P)$.
1. $w$ is unique, $\sum w_i=n$. $V_e$ is convex in $\kappa$, with prices $p=w/u$, $A^\top p=c$, $\nabla V_e=-(\partial b/\partial\kappa)^\top p$: all of 26 (1) holds. The curvature in $x$ is $A^\top U^{-1}W\big(1+2[(1-e)+eR]^{-1}(1-R)\big)U^{-1}A$.
2. $\log Z+V_e\le n+\frac{1-e}2\sum w_i\log\frac1{w_i}$.
3. *Response to a small cost* ($H^{-1}$, $H$ the curvature at $c=0$, against the covariance of the flat law): on cubes and simplices $H^{-1}$ equals the covariance for $e=0$, and otherwise is $\frac{3(1-e)}{3-e}$ and $\frac{(n-e)(n+2)}{n(n-e+2)}$ times it. On a ball (all tangent planes as limits, uniformly weighted: sums over limits become integrals) it equals the covariance for $e=\frac{n-1}{n+1}$, i.e. $p=n+1$, and is $\frac{n+2}3$ times it for $e=0$.

*Proof.* (1) For $e=0$ $w$ is explicit. For $0<e<1$, $F(w)=\log\det(\sum_iw_i^ea_ia_i^\top/u_i^2)-e\sum_iw_i$ is strictly concave on $w\ge0$ and falls to $-\infty$ at infinity, so it has one maximiser; there $w_i>0$, since $\partial F/\partial w_i\to+\infty$ as $w_i\to0$. Its stationarity is the equation of $w$, and every positive solution is stationary, hence the maximiser. Its value differs from $\log\det M$ at $w$ by the constant $en$. *The minimum over $x$ is attained:* comparing with $w_i=n/m$, $\log\det M\ge\log\det(A^\top U^{-2}A)+en\log(n/m)$, so the objective is at least that of $e=0$ minus a constant and grows at the walls and in unbounded directions. Trace of $P$ gives $\sum w_i=n$. Along a line in $(x,\kappa)$ put $\eta=\dot u/u$, $\omega=\dot w/w$. The envelope theorem gives $\frac{d}{dt}\frac12\log\det M=-\sum w_i\eta_i$. Differentiating the equation of $w$: $(1-e)\,\omega=-2\eta-R(e\,\omega-2\eta)$, so $\omega=-2[(1-e)+eR]^{-1}(1-R)\eta$, and the second derivative is $\sum w_i(\eta_i^2-\omega_i\eta_i)$. $R$ is similar to the symmetric $W^{-1/2}(P\circ P)W^{-1/2}\succeq0$ and has row sums 1, so its eigenvalues lie in $[0,1]$ and the second derivative is between $\sum w\eta^2$ and $\frac{3-e}{1-e}\sum w\eta^2$. Jointly convex, strictly in $x$; the rest as in 26.
(2) As in 26 (2) with $v_i=M^{-1/2}a_i/u_i$: now $|v_i|^2=w_i^{1-e}$, $\sum w_i\hat v_i\hat v_i^\top=1$, $c\cdot\delta=\sum w_iv_i\cdot h$, and each factor integrates to $e/|v_i|$ ($e$ here Euler's number).
(3) All $u_i=1$, all $w_i=n/m$. On $\eta=\delta\cdot a$: ball $R\eta=0$ by symmetry, cube likewise (opposite faces cancel), simplex $R\eta=\frac{n-1}n\eta$. Insert, and compare with the variances $\frac1{n+2}$, $\frac13$, and that of the Dirichlet law. ∎

So neither end is right in general: cubes and simplices want $e=0$, a ball in high dimension $e$ near 1; so do many copies of one limit, which $e=0$ counts too often.

**Measured on random polytopes** against long Gibbs runs (six per size; mean error of the cost per variable, in units of $1/\beta$; in brackets the coordinates, rms in spreads):

| dimensions, limits | $e=0$ | 0.2 | 0.35 | 0.5 | 0.7 |
|---|---|---|---|---|---|
| 3, 6 | −0.019 (0.03) | −0.004 (0.03) | +0.007 (0.05) | +0.018 (0.07) | +0.033 (0.11) |
| 5, 10 | −0.031 (0.06) | −0.013 (0.04) | +0.001 (0.04) | +0.016 (0.06) | +0.035 (0.09) |
| 10, 20 | −0.025 (0.07) | −0.014 (0.05) | −0.005 (0.04) | +0.004 (0.05) | +0.017 (0.08) |
| 20, 80 | −0.045 (0.09) | −0.025 (0.07) | −0.010 (0.05) | +0.005 (0.04) | +0.024 (0.07) |
| 10, 100 | −0.098 (0.16) | −0.060 (0.10) | −0.030 (0.07) | −0.002 (0.04) | +0.034 (0.07) |

The best exponent grows slowly with the dimension and with the number of limits per variable, from about 0.25 to 0.5. At the right one the *mean of a flat law on a polytope* comes out to 0.04 spreads from one convex problem (measured, random polytopes up to 20 dimensions).

**Measured on the toy grids** (about 2.4 limits per variable). $e=0.35$ was chosen on the first three, the last four are a test:

| | nodes × steps, temperature | cost of the centre minus long run, $1/\beta$: $e=0$ | $e=0.35$ | 240 draws, cost and sums off, spreads: $e=0$ | $e=0.35$ |
|---|---|---|---|---|---|
| chosen on | 9 × 24 | −8.0 | −0.2 | 0.30 | 0.08 |
| | 9 × 48, ×3, at the cost optimum | −8.8 | −0.5 | 0.44 | 0.20 |
| | 16 × 24, ×0.3 | −27.6 | +0.9 | 1.05 | 0.22 |
| test | 25 × 24 | −27.5 | −2.6 | 0.48 | 0.19 |
| | 9 × 96, large stores | −35.2 | +2.9 | 0.57 | 0.10 |
| | 9 × 24, ×10, at the cost optimum | **−1.2** | **+3.8** | | |
| | 16 × 24, ×0.1 | −17.5 | +5.1 | | |

- Off per variable: 0.007 to 0.023 before (0.002 in the coldest case), 0.0003 to 0.006 now. The coldest case at the optimum is the exception where $e=0$ was better, by 0.1 spreads.
- Angles, gas, contrasts and random directions improve or stay (angles 0.13 → 0.08 spreads); prices of lines at the two hot cases 0.46 → 0.15 and 0.98 → 0.19 capital costs. Spreads of store levels do not improve (still up to 35 % too wide in the curvature, 22 % in the draws, at the optimum).
- *Joint draws of capacities and dispatch* (29 §29.5 item 4) with $e=0.35$: total cost 172.8 ± 0.1 (long runs 172.82), 641.0 ± 0.2 (641.22), 847.0 ± 0.2 (847.72), ten times colder 599.9 (599.91). Same steps, about 10 % more iterations.

**What changes in the recipe:** probes $\delta=M^{-1}A^\top U^{-1}W^{e/2}z$, $w_i\leftarrow$ mean of $w_i^e(U^{-1}A\delta)_i^2$, with the current $w$ on the right. Averages over the passes, shapes $\min(1,2w_i)$ and everything else as before.

**Capacities hotter than the dispatch** ($r=\beta_k/\beta_v\ll1$). The law is $e^{-r(\beta_vK-\log Z)}$. The matching centre has weights $r\,\sigma_i+\tau_i$, $\sigma$ the leverages of the dispatch at fixed capacities, $\tau$ what the capacities add ($\sum\tau_i=$ number of capacities). The capacity of a unit meets a limit in *every* step, of which few matter: many nearly redundant limits. Accordingly $\tau$ needs an exponent near 1. Against three long chains of 27 (9 nodes × 48; two at 25 × 24), capacities off in spreads:

| | $r$ | single capacities, by kind: $\tau$ with $e=0$ | $e=1$ | sum of all lines: $e=0$ | $e=1$ |
|---|---|---|---|---|---|
| centre, 9 nodes | 0.01 | 0.4–1.0 | 0.1–0.2 | 3.4 | 0.6 |
| centre, 9 nodes | 0.001 | 0.3–1.1 | 0.1–0.3 | 3.8 | 0.2 |
| centre, 25 nodes | 0.001 | 0.3–1.0 | 0.1 | 7.0 | 0.4 |
| 300 draws | all three | 0.3–1.1 | 0.0–0.2 | 2.7–6.7 | 0.2–0.4 |

- **So on the toys the averages of the hot capacity law come from one convex problem too:** a start without burn-in for the capacity chain. Whether it serves as a check at size is open (§29.9). The weights $r\sigma+\tau$ are a recipe, not derived.
- **Independent weights do not give the whole law there.** Single capacities have 0.8 to 1.0 of their spread, but the sum of all wind 0.3 to 0.6 and the capital cost 0.4 to 0.6. *Why, in a model with one capacity and separate units:* along the valley (more wind, less fuel) the cost is a sum of very many small kinks, one per unit and step. Each kink can push with a force between 0 and its slope $a_j$, whatever its weight; independent weights so give a force with variance at most $\frac14\sum a_j^2$. With the total slope and the curvature fixed this vanishes when the slope is split into many kinks. Numerically, with $J$ kinks, the centre and its curvature are right (spread 0.8 to 1.0 of the true one at $e\le0.5$; at $e=1$ the iteration for the weights does not settle with 100 kinks and more), while the draws have 0.5, 0.13, 0.02 of it at $J=10$, 100, 1 000. That the same happens in a network, and that a common random force is the cure, is an inference. The capacity chain with momentum supplies such a force, and it is good at exactly such smooth directions.
- A matrix of masses from the curvature for that chain is not needed on the toys: relative to its own diagonal the covariance of the capacities has eigenvalues between 0.5 and 1.6 (0.08 and 2.1 at $r=0.01$).
- *Do random weights lose spread in the dispatch in the same way?* Not on toys up to 10 750 variables, next table. The place to look on the real grid is a valley with thousands of small kinks, e.g. a seasonal contrast shared by many stores.

**The draws want a larger exponent than the centre**, because random weights pull the cost below that of the centre. 200 draws against 27 000 to 120 000 rounds (`check_weights_network.py sums`; noise 0.07 in the means, 0.05 in the spreads of single sums):

| nodes × steps | total cost off, spreads: $e=0.35$ | $e=0.5$ | $e=0.6$ | $e=0.5$: contrasts of the stores over half the period, mean off / spread over the true one | other sums (gas, spill, waves), mean off |
|---|---|---|---|---|---|
| 9 × 96 | −0.38 | −0.09 | +0.10 | 0.02 / 1.05 | ≤ 0.21 |
| 25 × 96 | −0.38 | +0.02 | +0.15 | 0.02–0.18 / 1.05–1.11 | ≤ 0.13 |
| 49 × 48 | −0.82 | −0.19 | +0.15 | 0.01–0.10 / 1.07–1.11 | ≤ 0.33 |
| 9 × 384 | −0.41 | −0.03 | | 0.03 / 0.98–1.04 | ≤ 0.21 |
| 25 × 24, ×0.3 | | 0.00 | | 0.15 / 1.06–1.08 | ≤ 0.12 |
| 9 × 48, ×3, at the cost optimum | | −0.04 | | 0.02–0.11 / 1.00–1.05 | ≤ 0.16 |
| 25 × 96, ×10, at the cost optimum | −0.40 | −0.05 | | 0.01–0.08 / 0.97–1.05 | ≤ 0.28 |
| 25 × 96, ×3, uneven capacities | | −0.21 | | 0.13–0.17 / 1.01 | ≤ 0.25 |

Steps per draw 5 to 7.4 at all sizes. Mean level per store: spread 1.00 to 1.17 of the true one.

## 29.9 First data from the real grid, and the exact weights
Added 2026-12-24, late. Data: measuring session, E67 (`docs/barrier_test.md`). Real 40 nodes × 365 days, form that can burn, 136 510 variables, against four runs of 7 000 rounds that agree to 0.01–0.05 spreads. (Centre − mean)/spread:

| | $e=0$ | $e=0.35$ | $e=0.5$ | weights from 960 instead of 64 solves: $e=0$ | $e=0.35$ |
|---|---|---|---|---|---|
| pumped storage, hydro contrast | 0.78, 0.40 | 0.45, 0.23 | 0.33, 0.12 | 0.49, 0.66 | 0.16, 0.40 |
| hydrogen contrast | 1.44 | 0.82 | 0.37 | 1.57 | 1.01 |
| total cost | −3.7 | +1.1 | +3.2 | −3.2 | +1.4 |
| all coordinates, rms | 0.151 | 0.157 | 0.168 | 0.066 | 0.057 |

- **As a check of long runs it fails.** Single coordinates are right to 0.06 spreads, prices of gas, nuclear and lines to 1–2 %, but sums over the year are not.
- **The reason is size, and I should have seen it.** The cost is off by at most 0.010 per variable ($e=0$) and 0.003 ($e=0.35$; its spread is at most $\sqrt n$), as on the toys. A local error $\varepsilon$ of one sign is of order $\varepsilon\sqrt n$ spreads in a sum over the system (for the total cost at least that, because its variance is at most $n$): 3.7 at $n=136\,510$. No recipe with such an error can be a check at growing size.
- **As a start it is good:** the plain centre is 10 to 17 spreads off in the slow contrasts. If the error decays like one exponential, exact rounds need about $\ln(10\,\varepsilon\sqrt n)$ relaxation times to bring it from $\varepsilon\sqrt n$ to 0.1 spreads: about 3 here, 7 to 8 at $N=T=10\,000$ ($n\approx10^9$). An estimate; X22 tests it. The size then enters through a logarithm, *if* the relaxation time of the rounds does not grow.
- *The solver is not the obstacle:* 4 to 6 iterations of conjugate gradients per solve, 23 s for the centre, 1.5 s per draw on 4 threads. From 40 to 256 nodes the steps per draw grow from 11 to 17, from daily steps to 3 h to 14 (X22): more than on toys (5 to 7), still slow against the size.
- **Draws on the real system (X22):** contrasts of pumped, reservoir and battery storage within 0.5 spreads at once, all spreads right; the total cost needs about 50 rounds. Table in [NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md).

**What the weights should be.** Let $p_i$ be the limit at $0^+$ of the density of the distance $u_i$ under the flat law, the mean price of limit $i$, and $\bar u=u(E[x])$ the mean distances. $p_i=0$ for limits that cut no facet. Each facet is counted once: of several limits cutting the same one, one carries $p$ and the others 0.

**Proposition 29.** Let $Z<\infty$.
1. $A^\top p=c$, and $-\partial\log Z/\partial\kappa=-(\partial b/\partial\kappa)^\top p$ where no two limits with different $b$ cut the same facet.
2. The mean $E[x]$ is the centre with the weights $w^*_i=p_i\bar u_i$. These satisfy $0\le w^*_i\le1$ and $\sum w^*_i=n$, like leverages.
3. $p$ is a feasible point of the dual linear program, and mean cost minus dual value is exactly $n$ (in units of $1/\beta$): $c\cdot E[x]+p\cdot b=n$.

*Proof.* The divergence theorem for $e^{-c\cdot x}$ times a constant vector gives (1): the density integrated over wall $i$ is $p_i|a_i|$, the outward normal $-a_i/|a_i|$; the integrals over a large sphere vanish by the exponential decay. For the field $(x-x_0)e^{-c\cdot x}$ it gives $n-c\cdot(E[x]-x_0)=\sum_ip_iu_i(x_0)$, because $a_i\cdot(x-x_0)=-u_i(x_0)$ everywhere on wall $i$. With $x_0=E[x]$: $\sum w_i^*=n$. (2) $A^\top(w^*/\bar u)=A^\top p=c$ is the condition of the centre. The limits with $p_i>0$ are the facets; they describe the same set, which contains no line, so their rows have full column rank, $c\cdot x-\sum_{w^*_i>0}w^*_i\log u_i$ is strictly convex inside, and $E[x]$ is its one minimiser. For $p_i=0$ also $w_i^*=0$. For $p_i>0$, $u_i$ has a log-concave density $g$ on $[0,\infty)$ (Prékopa) with $g(0)=p_i$; $\log g(u)-\log(p_ie^{-p_iu})$ is concave and 0 at 0, so $g$ exceeds the exponential density first and is below it afterwards, and its mean is at most $1/p_i$. (3) Insert $\bar u=AE[x]+b$. ∎

- *So the centre is not an approximation; the weights are.* Every family of §29.8 is a guess of $w^*$ that satisfies the same bounds. To first order the error of a slow coordinate $v$ (an eigendirection of the curvature) is $\sum_i(w_i-w_i^*)\,(a_i\cdot v)/u_i$ over its stiffness: errors with changing sign add like the root of their number, errors of one sign like the number.
- **Why an exponent near 0.5.** Exact over model weight, by size of the model's (30 polytopes in 6 dimensions with 40 limits, `check_weight_exponent.py walls`):

| model weight | below 0.03 | –0.1 | –0.2 | –0.35 | –0.5 | –0.7 | –0.85 | –1 | rms difference |
|---|---|---|---|---|---|---|---|---|---|
| $e=0$ | 0.00 | 0.15 | 0.73 | 1.28 | 1.38 | 1.28 | 1.13 | 1.06 | 0.081 |
| $e=0.35$ | 0.08 | 0.48 | 0.97 | 1.18 | 1.15 | 1.09 | 1.05 | 1.00 | 0.042 |
| $e=0.5$ | 0.29 | 0.81 | 1.18 | 1.16 | 1.06 | 1.00 | 0.98 | 0.98 | 0.031 |

  Plain leverages give far too much to limits that hardly matter. On the toy grids the same: for lines with small weights 0.02–0.08 of the model at $e=0$, 0.5–1.0 at $e=0.5$; by kind of limit exact and model agree within 5 % at $e=0.5$ (stores' level limits, few, within 45 %).
- *Tried, not worth it:* correcting the model by a table (kind of limit × size) halves the error of single coordinates (0.10 → 0.06) but not that of the contrasts. *Not tried, because of an estimate:* measuring $w^*$ from short runs. The force on a slow coordinate has in every round a variance of about the stiffness of the round, a hundred times that of the coordinate; its mean to 0.1 spreads so needs of the order of a hundred relaxation times, far more than waiting for the start to be forgotten.
- *By-product:* an arrived run bounds the optimum of the problem it samples from below by its mean cost minus $n/\beta$, up to the noise of that mean and without a linear program; the mean prices are the dual solution that proves it. Before arrival the number is not a bound.

## 29.10 The form without burning: walls first, then the centre
Added 2026-12-24, night. Check: `scripts/check_kink_draws.py`, one store, toy; exact reference by a transfer matrix.

**The obstacle.** Without burning the law has a factor $e^{a|d|}$ per store and step (22 §22.8), so it is not log-concave, and Props. 26 to 29 do not apply to it. The rest of its limits are linear in level, charge and other units: "dump not negative" is one limit per sign pattern of the stores at a node.

**The way round it.** Prop. 18 writes the kink as a mixture of walls: given the state, each store and step has a wall $\sigma d\ge s$ or none. *Given the walls the law is flat on a polytope with a linear cost, which is exactly the case of this note.* So alternate:
1. walls given the state (exact, independent per store and step);
2. a draw given the walls from a centre with random weights (§29.3, $e=0.5$; every wall is one more limit with its own weight).

If step 2 were exact, this would be an exact two-block sampler of the target; only the error of a single draw enters. Slow store directions cost nothing in it, because step 2 redraws them all. What still has to relax is the sign of $d$ where $a|d|$ is large.

**Toy.** $T=365$, one store of 20 full hours of power (third row 40), one gas unit, dump; 200 chains. (Mean − exact)/spread, error 0.07; "project" is a draw of the form that can burn with the burning taken out:

| $a$ × power | start | seasonal contrast | mean level | total cost | sum of $\lvert d\rvert$ |
|---|---|---|---|---|---|
| 0.7 | project | −1.21 | 1.13 | 12.3 | −4.4 |
| | after 1 / 4 / 8 alternations | −0.67 / −0.33 / −0.36 | 0.35 / 0.10 / 0.02 | −0.26 / −0.31 / −0.06 | −0.35 / 0.23 / 0.24 |
| 2.8 | project | −1.48 | 0.81 | 19.2 | −5.7 |
| | 1 / 4 / 8 | −0.75 / −0.26 / −0.39 | 0.29 / −0.03 / 0.10 | 0.50 / −0.01 / −0.05 | −2.2 / −0.29 / −0.08 |
| 0.28 | project | −0.57 | 0.01 | 3.5 | −7.8 |
| | 1 / 4 / 8 | −0.35 / −0.24 / −0.18 | 0.03 / −0.09 / −0.19 | −0.34 / −0.36 / −0.33 | −0.13 / 0.51 / 0.55 |

Spreads 0.90 to 1.10 of the exact ones after the alternations, 8 to 9 steps per draw.
- **Two to four alternations are enough**; what remains, 0.2 to 0.5 spreads, is the error of the draws themselves. About 30 exact rounds take it to 0.17 or less, except the sum of $|d|$ (up to 0.24).
- **From projected draws the exact rounds need longer:** total cost and gas are repaired in 10 to 30 rounds, but the contrast is still 0.4 to 0.7 off after 30 and 0.1 to 0.3 after 100.
- **Price of the weights.** They must fit the walls. Exact ones per chain need many solves. One set for all chains, from a single random solve per chain and alternation, does nearly as well for the contrast (0.2 to 0.6 off after 4) and worse for the total cost (−0.5 to −1.2), which the first rounds repair: about 20 steps per alternation. In iterations of the cheap solver two to four alternations then cost what 40 to 80 rounds cost (estimate). *So it pays only where a store needs clearly more than that*, as the large pumped stores do at the optimal capacities (133 rounds).
- *Limits:* one store without a grid. That errors of one sign add up over a large system (§29.9) holds here as well.

## 29.11 Two starts far apart, in the cold
Added 2026-12-25. Checks: `scripts/check_tilt_store.py` (one store, toy), `scripts/check_far_start.jl` (real 40 nodes × 24 h at $4\beta$, one run per start).

**The need.** Two chains from one centre say nothing about the start (X27), and states far out from line draws are refused in the cold (X25b: 0 of 90 rounds). So the second chain starts at the centre of a *tilted* cost, $\beta c\cdot x-\theta\,g\cdot x$ with $g$ a slow quantity.

**Three facts that fix the tilt.**
1. *Tilt the quantity itself.* Let $x_\theta$ minimise $\beta c\cdot x-\theta g\cdot x-\sum_a w_a\log u_a(x)$. Then $\frac{d}{d\theta}\,g\cdot x_\theta=g^\top H^{-1}g>0$ with $H$ the Hessian there; for the mean under the tilted law it is $\mathrm{Var}_\theta(g\cdot x)\ge0$. So $\pm\theta$ put $g$ on opposite sides of the untilted value, always. For any other quantity nothing of the kind holds. *Example:* pushing a store towards full, or towards empty, all year shrinks its seasonal swing both times. One store: contrast −0.33 without tilt, +0.01 and −0.11 with the two signs; tilting the contrast itself: +0.24 and −0.59.
2. *Strength.* To first order the mean of $g$ moves by $\theta\,\mathrm{Var}(g)$. For $D$ spreads: $\theta=D/\mathrm{sd}(g)$, for several $g_j$ $\theta=C^{-1}(D\,\mathrm{sd})$.
3. *Why it is mild.* If $g$ is a sum over $T$ steps that are nearly independent, each step moves only $D/\sqrt T$ of its own spread: 0.26 for $D=5$, $T=365$. Such a state looks typical to every step, although the sum is far out.

**On the real grid** (distances from the long-run mean in its spreads; Khyd, Kphs: seasonal contrasts of reservoirs and pumped stores; gas of one part of the grid minus the other, cuts 2, 3, 4, 12):

| start | round 0 | round 50 | accepted, 1–50 |
|---|---|---|---|
| plain centre | 0.8, 0.0 / 0.2, −0.2, 0.0, −0.2 | 0.6, −0.1 / 0.6, −1.3, 0.7, −0.1 | 0.96 |
| $D=5$, + | 6.2, 6.4 / 4.6, 4.2, 4.4, 3.6 | 1.4, 2.4 / 0.7, −1.2, 0.7, −0.1 | 0.96 |
| $D=5$, − | −3.0, −5.9 / −4.1, −4.6, −4.3, −4.2 | −0.7, −2.3 / −0.2, −1.1, 1.0, −0.7 | 0.88 |
| $D=10$, + | 12.8, 13.1 / 9.1, 8.6, 8.9, 7.4 | 1.8, 4.9 / 0.9, −1.1, 0.8, 0.0 | 0.96 |
| $D=10$, − | −6.0, −11.0 / −8.1, −8.8, −8.4, −8.3 | −1.5, −5.3 / −0.4, −1.1, 0.8, −0.8 | 0.88 |

- **All contrasts on opposite sides, rounds accepted as from the plain centre.** *Predictions, written before the run:* 3 to 8 spreads out on opposite sides for $D=5$ (70 %), at least 0.85 accepted (80 %), prices moved by less than 1 spread against the plain centre (75 %): right. A surcharge of 3 % moves the price contrast of the top cut by 5 spreads (50 %): wrong, below 1.
- **The return from far away is as fast as the relaxation near the mean:** Kphs comes back with a time of 51 to 68 rounds ($D=10$, rounds 50 and 100, both sides); its correlation inside the long chains gives 56 to 64.
- *A second run* (measuring session, own build, $\theta_j=10/\mathrm{sd}_j$ without the covariances, cuts as above): Khyd, Kphs 15.7, 15.2 and gas 12.0, 3.2, 10.5, 8.0 spreads out; 47 of 50 and 91 of 100 rounds accepted. Kphs came back with 78 rounds, somewhat slower than above. Without the covariances linear response gives $D$ times the row sums of the correlation matrix: 12.0, 7.9 / 13.7, 4.8, 11.6, 10.8. So a contrast that is correlated the wrong way (cut 3 with cut 12: −0.39) starts too near; *cure:* choose the signs of the $\theta_j$ so that no row sum is small.
- *The strength is not critical at this size.* 1 % and 3 % of the gas price on the top cut move the gas by 105 to 113 spreads, and 0.84 to 0.96 of rounds 1–50 are accepted. The tilt refused before had 30 %. On the larger grid it matters more: at 256 nodes × 24 h, $5.6\beta$, the old tilt has 0.92 and 0.86 accepted with the stores alone, 0.50 and 0.80 with 5 % of the gas price added; at 40 nodes × 3 h, $8\beta$, 0.98 in all four cases (H55).
- **Prices cannot be started apart this way.** Every tilt, also with the gas 110 spreads out, left the price contrasts within 1.2 spreads of their mean. They are nearly uncorrelated with all six contrasts (at most 0.12 in size). Their variance comes from steps in which the price switches between the gas price and near zero: half of it from 17 or 18 of 365 steps at 40 nodes, 29 to 40 at 76, 41 to 55 at 256; no step with shedding matters. What decides there is local to the step. For prices the evidence is the correlation time inside the chains and the agreement of two chains.
- *Limits:* one size, one coldness, one run per start and side, the same random numbers in all runs (so the rows are not independent).
