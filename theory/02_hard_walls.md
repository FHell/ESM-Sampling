# 2. Hard walls: what survives without smoothness

[01_subspace_gibbs.md](01_subspace_gibbs.md) pays for every wall with its curvature. Two results do not. Both keep the walls exactly and
give rates that do not depend on the inverse temperature $\beta$ or on how tight the limits are.

## 2.1 One conservation law, equal boxes: a coupling proof

This is the direct extension of the simplex proofs (A. Smith, 1107.5829: the pair Gibbs sampler on the $n$-simplex mixes in at most a constant times $n\log n$ steps, and not
faster than $(1-C)n\log n$) to boxes.

**Proposition.** Let $\pi=\prod_i\pi_i$ restricted to $\sum_ix_i=S$, each $\pi_i$ log-concave on $[0,k_i]$. One step: a uniformly random pair, heat bath on
$x_i+x_j=s$. Couple two chains by the same pair and the same quantile. Then
$$\mathbb E\lVert\Delta'\rVert^2\le\Big(1-\frac{2a}n-\frac{2(1-a)}{n(n-1)}\Big)\lVert\Delta\rVert^2,\qquad a=\inf 2\,\mathbb E[\theta(1-\theta)],$$
where $\theta\in[0,1]$ is the share of the difference $s'-s$ that goes to $i$ under the quantile coupling, and the infimum is over pairs, sums and quantile laws met.

*Proof sketch.* For log-concave factors the conditional law of $x_i$ given $x_i+x_j=s$ is stochastically increasing in $s$, and so is that of $x_j$
(Efron). Under the quantile coupling both increments lie in $[0,s'-s]$, so $\Delta_i'=\theta(\Delta_i+\Delta_j)$, $\Delta_j'=(1-\theta)(\Delta_i+\Delta_j)$ and
$\Delta_i'^2+\Delta_j'^2=(1-2\theta(1-\theta))(\Delta_i+\Delta_j)^2$. Average over the pair and use $\sum\Delta_i=0$. $\square$

- Equal boxes and equal linear costs: $a=1/3$, the rate of the simplex. So $O(n\log n)$ draws with hard walls.
- $a\to0$ if boxes are very unequal: the small box saturates and all of the difference stays with the large one. The remedy is to split large units into blocks of the size of the
  small ones, or §1.4 (b)'s choice of the first node. For equal costs there is a better one: always exchange with the *largest* unit, then $n\log n$ holds for arbitrary boxes ([06_near_degenerate.md](06_near_degenerate.md), Theorem 5).
- Not scripted; worked out on paper.

## 2.2 Networks: strongly log-concave distributions

**Setting.** Slot $i$ (a unit in a step) can switch on $K_i$ equal blocks of $\delta$ MW; $\alpha_i$ of them are on; $D=\sum\alpha_i$ is fixed by the total demand. The blocks must be
carried to the loads through a network with convex arc costs and capacities. The network may have a time direction: storage without losses is an arc from step to step
with an energy limit. $F(\alpha)$ is the least routing cost ($\infty$ if infeasible).

**Theorem 2** (a combination of known results). Let the network be a loss-free transport network: conservation at the nodes, limits and convex costs on the arcs, nothing else; demands
and limits are whole numbers of blocks (integrality is used in step 1; it costs nothing as $\delta\to0$). Let
$\pi(\alpha)\propto\prod_i\binom{K_i}{\alpha_i}w_i^{\alpha_i}\,e^{-\beta F(\alpha)}$. One step: switch off a uniformly random block that is on, then switch on one of all the blocks
that are off, with probability proportional to the resulting weight. Then the modified log-Sobolev constant is at least $1/D$ and
$$t_{\rm mix}(\epsilon)\le D\Big(\log\log\frac1{\pi_{\min}}+\log\frac1{2\epsilon^2}\Big),$$
for every $\beta$, all line limits, storage limits and costs. With $D=O(TN)$ blocks that is $O(TN\log TN)$ steps.

*Proof.* (1) $F$ is M-convex: a separable convex function carried through a network stays M-convex (Murota, network induction). (2) For M-convex $F$ and $0<q\le1$,
$\sum_\alpha q^{F(\alpha)}w^\alpha/\alpha!$ is a Lorentzian polynomial (Brändén, Huh, 1902.03719, Theorem 3.14). (3) Replace $x_i$ by the sum of the $K_i$ variables of its blocks (a nonnegative linear substitution)
and keep the multi-affine part. Both operations preserve the Lorentzian property (loc. cit., Theorem 2.10 and Corollary 3.5), and the result is the generating polynomial of the law of the set
of blocks that are on; a homogeneous multi-affine Lorentzian polynomial is that of a strongly log-concave distribution. (4) For an $r$-homogeneous strongly log-concave distribution the bases-exchange walk has modified log-Sobolev constant at least $1/r$ (Cryan, Guo, Mousa, 1903.06081,
Theorem 1). $\square$

**Numerical check** (`scripts/check_blocks.py`, exact gaps of the full transition matrix, $\beta\in\{0,1,5,20\}$). $D\cdot$gap must be at least 1 (a modified log-Sobolev constant bounds the gap from below):

| network | cases | smallest | median |
|---|---|---|---|
| tree with line limits | 88 | 1.000 | 1.000 |
| mesh, transport model | 96 | 1.000 | 1.069 |
| grid × time with storage | 96 | 1.000 | 1.029 |
| **outside the theorem:** mesh with Kirchhoff's voltage law | 96 | **0.036** | 1.016 |
| **outside the theorem:** storage with losses | 84 | **0.511** | 1.000 |

All 280 cases inside the hypotheses satisfy the bound. Outside them it fails, for a few instances badly and for the typical one not at all.

**What the proof uses that our system has not.**
- *Kirchhoff's voltage law on a mesh.* The flows are not free but fixed by the injections; $F$ is then in general not M-convex. AC grids with loops are outside. Trees, DC-only networks and the transport model are inside.
- *Storage losses.* A block in at step $a$ is less than a block out at step $b$: not homogeneous.
- *The partner by heat bath over all blocks.* With a uniformly random partner and a heat bath on the pair (what `gpair` does) the same instances give $D\cdot$gap down to 0.10–0.125, medians
  0.38–0.55. Not covered by the theorem, not hopeless either.
- *Cost of a step.* The step needs the weights of all partners, i.e. the marginal routing costs. That is one shortest-path or price computation, near linear in $N$ done naively. $O(TN)$ steps at $O(N)$ or more are outside
  the scaling rule. Dynamic data structures for it are an open question here ([04_open.md](04_open.md)).

**Why it matters anyway.** It is a proof that hard limits as such, a hard energy box and a low temperature do not spoil $n\log n$: a transport network at any $\beta$ mixes like the simplex. What can spoil it is the combination of several laws
on the same variables (voltage law, losses). At $\beta\to\infty$ it is a randomised algorithm for the optimum of the transport problem.
