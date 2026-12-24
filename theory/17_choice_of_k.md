# 17. How large must $k$ be?

2026-12-24. $k$ is the parameter of the Gamma variables of a round (08 §8.3). Occasion: on one grid with 256 nodes the session that measures (campaign H33) found 528, 114, 53, 38, 51 passes for $k=1,2,3,4,8$. Its reading, stated as untested: among $n$ tight limits the smallest Gamma variable is of order $n^{-1/k}$ and cuts the step, so $k$ has to grow like $\log n$. Theorem 8 also asks for $k\sim\log m$, for a similar reason: it wants *every* limit under control at once.

## In short
- **Right in kind, but the maximum over the limits is too pessimistic.** For linear observables (gas, dump, cost, balances between regions) only an *average* over the Gamma variables counts. With $k>8$ the loss is bounded by a number, for every polytope, any size and any elimination order (**Prop. 16**). No $\log n$.
- **Small $k$ can cost a power.** For the single best direction the average is finite only for $k>4$. Below, the loss can grow with $q$, the room the rest of the system has where one limit has little: like $q$ for $k=1,2$ (up to a logarithm), $\sqrt q$ for $k=3$, $\log q$ for $k=4$.
- This suggests, but does not prove, that a fixed $k$ between about 5 and 10 does at every size. The best $k$ on a given grid can be smaller, because the bound without this loss grows like $k+1$.
- **Tested the same night (§17.4):** on grids of one step up to 1 024 nodes the loss at $k=8$ is at most 3.4 without a trend, at $k=2$ it reaches $10^5$. The slow grid is slow because of the small $k$. **In measured passes $k=4$ is best** at every size so far, and flat enough: 16 to 28 passes from 16 to 1 024 nodes. $k=8$ is the one with a stable loss, but slower.
- **What the proposition does not show:** that rounds are fast. It removes one possible reason for slowness. Conjecture A of the [handover](HANDOVER.md) does not contain $k$ and is not touched by the finding.

## 17.1 The statement
Density flat inside the limits ($b=0$), distances $u_a(x)$, $\Gamma_a=r_au_a$ independent $\mathrm{Gamma}(k)$ variables given $x$. The directions are computed from $M=\sum_a\frac{r_a^2}k\,a_aa_a^\top$. Let $w_1,\dots,w_n$ be conjugate ($w_i^\top Mw_j=\delta_{ij}$) from an elimination in any order that does not depend on $x$. $G=\sum_aa_aa_a^\top/u_a^2$.

**Proposition 16.** *For $k>8$ and every linear $f=g\cdot x$*
$$\sum_j\mathbb E\,\mathrm{Var}(f\,|\,\text{line }j)\ \ge\ \frac{1}{(k+1)\,C(k)}\ \mathbb E\,g^\top G^{-1}g,\qquad C(k)=\frac{k^2}{s(k-8)},$$
*$s(\kappa)$ the smaller node of the two-point Gauss rule for $\Gamma^2$, $\Gamma\sim\mathrm{Gamma}(\kappa)$. For the single direction $M^{-1}g$ the same holds for $k>4$ with $C_1(k)=\frac{k^2}{(k-3)(k-4)}$.*

| $k$ | 5 | 6 | 8 | 10 | 12 | 16 | 24 | 40 |
|---|---|---|---|---|---|---|---|---|
| $C_1$ | 12.5 | 6.0 | 3.2 | 2.4 | 2.0 | 1.6 | 1.4 | 1.2 |
| $C$ | – | – | – | 25 | 11 | 5.2 | 2.9 | 2.0 |
| $(k+1)C_1$ | 75 | 42 | 29 | 26 | 26 | 28 | 34 | 49 |

*Proof.* *(1) One line.* Along $w$ the line density is $e^{-\varphi}$ with $\varphi''=k\sum_a(a_a\cdot w)^2/u_a^2$. It vanishes at its ends, so $\mathrm{Cov}(t,\varphi')=1$ and $\mathrm{Var}(t)\ge1/\mathbb E\varphi''$. The $w_j$ depend on $r$ only, and a line draw keeps the joint law. With Cauchy–Schwarz over $j$ and $r$
$$\sum_j\mathbb E\,\mathrm{Var}(f|\text{line }j)\ \ge\ \frac{(\mathbb EA)^2}{\mathbb EN},\quad A=\sum_j(g\cdot w_j)^2=g^\top M^{-1}g,\quad N=\sum_j(g\cdot w_j)^2\,k\sum_a\frac{(a_a\cdot w_j)^2}{u_a^2}.$$
*(2) $A$.* $\mathbb E[M|x]=(k+1)G$, and the inverse is operator convex: $\mathbb E[A|x]\ge\frac1{k+1}g^\top G^{-1}g$.
*(3) $N$ against $A$, one limit at a time.* Because $w_j^\top Mw_j=1$, also $A=\sum_j(g\cdot w_j)^2\sum_a\frac{\Gamma_a^2}k\frac{(a_a\cdot w_j)^2}{u_a^2}$. So it is enough to show $\mathbb E[F]\le\frac1{s(k-8)}\mathbb E[F\,\Gamma_a^2]$ for $F=(g\cdot w_j)^2(a_a\cdot w_j)^2$, over $\Gamma_a$ alone, everything else fixed. $M$ depends on $\Gamma_a$ by a term of rank one, and $w_j$ is a multiple of the minimiser of $y^\top My$ with $y_j=1$ over the coordinates eliminated before $j$. With $z=c\,\Gamma_a^2$, $c\ge0$ the response of the others,
$$F\ \propto\ \frac{\ell(z)^2}{(1+z)^2(m_0+m_1z)^2},\qquad \ell\text{ linear},\ m_0,m_1\ge0 .$$
The smallest value of $\mathbb E[F\Gamma^2]/\mathbb E[F]$ over all linear $\ell$ is the smaller zero of the second orthogonal polynomial in $\Gamma^2$, for the Gamma law weighted with the rest of $F$. That weight times $\Gamma^8$ increases with $\Gamma$, so by Markov's theorem on zeros the zero is at least the one for the weight $\Gamma^{-8}$, that is, for $\mathrm{Gamma}(k-8)$.
*(4) Single direction.* Here $a_a\cdot d=\alpha/(1+z)$, so $F\propto(1+z)^{-2}$, and $\mathbb E[F\Gamma^2]/\mathbb E[F]\ge\mathbb E\Gamma^{-2}/\mathbb E\Gamma^{-4}=(k-3)(k-4)$. $\square$

**Why an average is enough.** A limit whose $\Gamma_a$ is small looks looser than it is, and directions lean on it. That is the real effect behind the reading above. But a direction that leans on many limits leans little on each, and the loss is a sum weighted with these shares. The shares are chosen after the Gamma variables are drawn; that choice costs four powers of $\Gamma$ (eight along an elimination, in the worst case) and hence the threshold, not a factor in $n$.

**Check** (`scripts/check_k.py`, 20 s): 18 random systems with 4 to 30 variables and distances over four orders of magnitude. Largest $\mathbb EN/\mathbb EA$ over all directions of an elimination: 318 at $k=2$, 13 at $k=4$, 4.0 at 5, 3.0 at 6, 2.4 at 8, 2.0 at 10. For $k=4$ to 8 the proof gives no bound for the full elimination, the values are harmless. For a single limit, by quadrature, $C_1$ is approached from below: it is sharp.

## 17.2 What is not shown
- **Only linear functions.** Prop. 16 bounds one test quantity from below. A slow function that is not linear is not excluded. For all functions Theorem 8 is still the only statement, with its $k\sim\log m$. Whether that can be replaced by an average as well is open.
- **The growth for $k\le4$ is that of a bound.** In the example with one limit the loss is real for the best direction; that a whole pass is slowed by a power of $n$ is not proved. So it is not yet a counterexample.
- **The five numbers are not explained.** A model with one dominating limit gives the order $k=2>3>4$, but wants $k=8$ better than 4 where 2 is much worse; measured is 51 against 38, and the one grid has errors of 10 to 25 %.

## 17.3 How to tell the two readings apart
On the kept states of a grid, for the slow linear observable $f$ and each $k$ (independent draws of the Gamma variables, one factorisation each, no new run):
1. $c_f=\mathrm{Var}f\,/\,\mathbb E\,g^\top G^{-1}g$, which does not contain $k$: what conjecture A is about;
2. the loss $L_k=\mathbb EN\,/\,\mathbb EA$ along the prototype's own directions.

A relaxation time is at least $\mathrm{Var}f/\sum_j\mathbb E\mathrm{Var}(f|\text{line }j)$, counted in passes of independent draws.
**Predictions** (2026-12-24, before looking at any state): $L_4\le10$ and $L_8\le3$ at all sizes from 16 to 1 024 nodes, without a trend in $n$ at $k=8$ (75 %). $L_2$ is at least 5 times $L_8$ on the slow grid (65 %). $c_f$ on the slow grid (seed 2) is at least twice that of the other three grids (60 %): then most of what is left at $k\ge4$ comes from the grid itself and no $k$ cures it.
**Rule.** If $L_8$ grows by more than 2 from 16 to 1 024 nodes, the average is not enough in practice and Prop. 16 is only of theoretical use. If $L_k$ is flat at $k\ge5$ and the passes still grow, the cause is $c_f$ or a function that is not linear.

## 17.4 Outcome (2026-12-24, the same night)
Computed by the session that measures (`barrier/scripts/loss_k.jl`, tables in `results/barrier/lossk/`, not versioned): one step, 16 nodes with four grids, 64 with two, 256 with the slow one, 200 to 400 states each. 1 024 nodes and the other grids of 256 were still running.

| largest over the grids | 16 nodes | 64 | 256, slow grid |
|---|---|---|---|
| $c_f$, six named observables | 1.4 | 1.5 | 1.1 |
| $c$ of the worst linear function, found on one start, judged on the other | 2 | 2 | 1 |
| $L_2$ | $2\cdot10^5$ | $4\cdot10^4$ | 1 550 |
| $L_4$ | 46 | 42 | 22 |
| $L_8$ | 3.4 | 3.2 | 3.0 |
| $L_{16}$ | 1.7 | 1.7 | 1.6 |

**Against the predictions**
- $L_4\le10$: **wrong.** It holds for the balances between regions (2 to 5) and fails for cost, gas, dump and shed (up to 46).
- $L_8\le3$: missed narrowly (3.4). No trend with the size: right so far, up to 256 nodes.
- $L_2\ge5L_8$ on the slow grid: right (37 times for the left–right balance).
- $c_f$ of the slow grid twice that of the others: **wrong** as far as can be seen. Its 1.1 lies within the 0.5 to 1.5 of the smaller grids. **The slowness was the small $k$, not the grid.** So the session's reading was right about the cause; the average instead of the maximum is what limits it at $k=8$.

**What it says about conjecture A.** For one step the worst linear function has a constant of 1 to 3, without growth from 16 to 256 nodes and *without any extra term*. That is the best evidence for it so far. It says nothing about functions that are not linear, nor about stores.

**How much is left to explain.** The measured $\tau$ is $1+2\sum\rho$, about *twice* a relaxation time, while $\mathrm{Var}f\,\mathbb EN/(\mathbb EA)^2$ is one relaxation time. In the same units, for a function with a single rate, the left–right balance on the slow grid:

| $k$ | 2 | 4 | 8 |
|---|---|---|---|
| $2\,\mathrm{Var}f\,\mathbb EN/(\mathbb EA)^2-1$ | 89 | 27 | 27 |
| measured, slowest observable | 114 | 38 | 51 ± 10 |

So the open factor is 1.3, 1.4 and 1.9, not 3 to 4. A mixture of fast and slow parts in the observable alone gives such a factor. (The two are no strict bounds on each other: step (1) of the proof estimates the room of a line from below, and a pass runs through the directions in order.)

**Consequence, as first written:** use $k=8$, because its worst case of $\mathrm{Var}f\,\mathbb EN/(\mathbb EA)^2$ over all observables is the smallest (7 to 16, against up to 30 at $k=4$). **Withdrawn the same night,** see below.

### All sizes (four grids each at 16 and 256 nodes, two at 64, one at 1 024 with 80 states)
| | 16 nodes | 64 | 256 | 1 024 |
|---|---|---|---|---|
| largest $L_8$ | 3.4 | 3.2 | 3.2 | 3.3 |
| largest $L_4$ | 46 | 42 | 214 | 20 |
| largest $c_f$, named observables | 1.4 | 1.5 | 2.0 | 1.7 |
| $c$ of the worst linear function, judged on the other start | 2 | 2 | 2 | 1 (weak test: 40 states a start) |
| **$k=4$:** passes measured (mean over four grids) / from the formula | 15.6 / 14 | 23.4 / 23 | 28.0 / 23 | 26.1 / 18 |
| **$k=8$:** the same | 30.5 / 21 | 31.5 / 28 | 43.7 / 27 | running / 24 |

Passes: slowest common observable; formula: $2\,\mathrm{Var}f\,\mathbb EN/(\mathbb EA)^2-1$ for the left–right balance, which is the slowest, over the grids for which it was computed. For comparison $k=2$: 10, 20, 43, 34; $k=1$: 10, 93, 300, 278.
- **$L_8$ has no trend over a factor 64.** By the rule of §17.3 the proposition is useful in practice.
- **$k=4$ passes the growth rule on one step** (1.7 over a factor 64) and beats $k=8$ at every size. My recommendation looked at the wrong observables: the heavy tail at $k=4$ sits in cost, gas, dump and shed, which are fast anyway. For the slow balance the formula itself puts $k=4$ at or below $k=8$ on nine of ten grids up to 256 nodes and on the one with 1 024.
- The formula gives the measured passes to within a factor 1.0 to 1.6 on average over the grids.
- One warning remains: $k=4$ is the edge of the theory (loss like $\log q$ for the best direction). If an observable with a heavy tail becomes the slowest at larger sizes or with stores, a slightly larger $k$ (5 or 6) is the first thing to try.
