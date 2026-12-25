# 8. The full dispatch: hard limits, voltage law, links, stores with losses

Written 2026-12-23. Fixed weather and capacities. Status: proved here unless marked, read by nobody else. Theorem 7 combines published results; what is new is where it is applied (§8.8).

**In short.**
- Written as a linear program, the whole dispatch is a polytope with a linear cost. **If the density also contains a factor that vanishes at every limit, $O(n\log^2n)$ line draws lead from one sample to a nearly uncorrelated one**, $n=O(TN)$; the first sample takes about $n^{3/2}$. The constant contains no network, no losses, no temperature and no condition number (Theorems 7 and 8).
- That factor changes the ensemble. It is a modelling choice of the kind ensemble.md §3.1 allows, except on one point: the density is then no longer a decreasing function of the cost alone (§8.2). **This needs a decision by the project owner.**
- Without the factor there is no such theorem for linear programs in general: there is one on which every sampler that picks exact line draws with fixed probabilities needs at least $n^{3/2}/16$ of them (Theorem 9). Whether the dispatch is a harmless case is open.
- These are counts of *draws*. A round costs about as much as one step of an interior-point solver; near-linear cost is known without the voltage law, open with it (§8.6).

## 8.1 One polytope

All results below are for
$$P=\{x\in\mathbb R^n:\ u_a(x)=a_a\cdot x+\text{const}\ge0,\ a=1,\dots,m\}$$
with a linear cost $c\cdot x$; $u_a$ is the distance to limit $a$. The dispatch of a year has this form with these variables per step:

| variable | limits |
|---|---|
| gas per node and vintage | 0 and capacity |
| dumped and shed power per node | 0 |
| store: charging, discharging, level | 0 and rating, twice; 0 and size |
| link flow (with losses: one variable per direction) | $\pm$ capacity |
| AC line flow, a linear function of the injections (voltage law) | $\pm$ rating |

The balances and $e_{t+1}=e_t+\eta^+p^+-p^-/\eta^-+\text{inflow}$ are equations; $x$ are coordinates on their solution set. Start-up costs, piecewise linear costs and line losses fit with one more variable each.

Three differences to the model as built: limits are hard, not priced at 3 000 EUR/MWh (with shedding as a variable a feasible point always exists); charging and discharging are separate, so a store can do both at once at the price of the losses; $C$ is exactly convex, so the wrong-way kink of 04 §4.3 is gone. Variables without room (capacity zero) must be taken out.

By my count from model.md, $n\approx8\,TN$ and $m\approx25\,TN$ with two to three stores per node, $m/n\approx3$. An estimate, not read off a data set.

## 8.2 The ensemble with a barrier

$$\pi(x)\ \propto\ e^{-\beta\,c\cdot x}\ \prod_{a=1}^mu_a(x)^{\,b},\qquad b>0 .$$

$b=0$ is the present ensemble with hard limits. For $b>0$ the density falls to zero at every limit. $-\log\pi$ is what an interior-point method minimises.

*What it changes.* A unit pressed against its limit by a reduced cost $\bar c$ has mean distance $(1+b)/(\beta\bar c)$ instead of $1/(\beta\bar c)$, if nothing else interferes. For the total, integrating $\mathrm{div}\big((x-x^*)\pi\big)$ gives
$$\mathbb E[c\cdot x]-c\cdot x^*=\frac1\beta\Big(n+b\sum_a\Big(1-u_a(x^*)\,\mathbb E\frac1{u_a}\Big)\Big)\ \le\ \frac{n+bm}\beta .$$
With $m/n\approx3$ and $b=1$ the bound on the excess cost is four times that of $b=0$; what to expect is a factor $1+b$, since limits that do not bind contribute nothing ([10](10_beyond_lines.md) §10.5). **Raising $\beta$ restores it, and costs nothing**: the theorems do not contain $\beta$.

*What is lost.* Two dispatches of equal cost are no longer equally likely: the one further from the limits is preferred, and the exact optimum, a corner, has density zero. The ensemble still concentrates near the optimum at a stated excess cost.
*What is gained besides mixing.* The capacity score of a limit $K$ becomes $\mathbb E[b/(K-g)]$, a smooth function of the state instead of a price paid in rare violations. Its variance is finite only for $b>1$.

## 8.3 Mixing in rounds

One **round** from $x$, with a parameter $k>0$:

1. for every limit draw $r_a\sim\mathrm{Gamma}(k,\ \text{rate }u_a(x))$, independently;
2. draw $x$ from $\pi_r(x)\propto e^{-(\beta c+\sum_ar_aa_a)\cdot x}\prod_au_a(x)^{b+k}$.

$k/r_a$ is a noisy copy of the distance $u_a$, with relative error $1/\sqrt k$. Step 2 is therefore a *local* problem: every distance keeps its size up to a factor near 1. Both steps are conditional draws of one joint law, so $\pi$ is invariant, exactly.

**Theorem 7.** For every polytope without lines and with interior points, every cost for which $\pi$ is integrable, $\beta$, $b>0$, $k>0$: on functions of mean zero a round has norm at most
$$\frac k{k+b},\qquad\text{i.e. it relaxes in at most }1+\frac kb\text{ rounds.}$$

*Proof.* The norm is $\sup_g\mathrm{Var}(f)/\mathrm{Var}(g)$ over functions $g(r)$ with $f(x)=\mathbb E[g|x]$. Given $x$ the scores $s_a=\partial_{u_a}\log p(r_a|u_a)=k/u_a-r_a$ are independent with variance $k/u_a^2$. Write $f(x)=F(u(x))$; then $\partial_aF=\mathrm{Cov}(g,s_a|x)$ and by Bessel's inequality
$$\mathrm{Var}(g|x)\ \ge\ \frac1k\sum_au_a^2(\partial_aF)^2\ \ge\ \frac1k\,\nabla f^\top G(x)^{-1}\nabla f,\qquad G=\sum_a\frac{a_aa_a^\top}{u_a^2}.$$
(The second step: $\nabla f=A^\top\partial F$, and $D^{1/2}A(A^\top DA)^{-1}A^\top D^{1/2}$ is a projection, $D=\mathrm{diag}(u_a^{-2})$.) The Hessian of $-\log\pi$ is $bG(x)$, so by Brascamp and Lieb $\mathrm{Var}_\pi f\le\frac1b\mathbb E\,\nabla f^\top G^{-1}\nabla f\le\frac kb\,\mathbb E\,\mathrm{Var}(g|x)$. Hence $\mathrm{Var}(g)=\mathrm{Var}(f)+\mathbb E\mathrm{Var}(g|x)\ge(1+\frac bk)\mathrm{Var}(f)$. $\square$

- **The whole model at once**: a year with stores, losses, links, voltage law, any number of critical limits moved by the same units. The case left open in 06 §6.4 is included.
- The constant is sharp: for one limit and $b>1$ the function $1/u$ is an eigenfunction with exactly $k/(k+b)$.
- *Check* (`scripts/check_barrier.py`, 11 s): largest eigenvalue by quadrature on half line, intervals, triangles and quadrilaterals with random costs, 30 cases, no violation, all between 87 and 100 % of the bound.

## 8.4 A round by line draws

Step 2 is nearly a Gaussian problem, which Theorem 1 handles.

**Theorem 8.** Let $x\sim\pi$, $v=u(x)$, $r$ as in step 1, $k=C\log(m/\delta)$, $M=(b+k)\,G(x)$. Let $\tilde\pi$ be $\pi_r$ with $-(b+k)\log u_a$ continued with constant second derivative outside $|u_a-v_a|\le v_a/2$. Start from $N(x,M^{-1})$ and make
$$N=9n\log\frac{C(n+(b+k)m)}{\delta^2}$$
exact line draws for $\tilde\pi$, each along a direction chosen uniformly from $n$ directions with $w_i^\top Mw_j=\delta_{ij}$. Except for a set of $(x,r)$ of probability $\delta$, the result has total variation distance at most $\delta$ from $\pi_r$. ($C$ is universal.)

*Proof.* *(1) Rate.* The second derivatives lie between $\frac49$ and $4$ times $(b+k)/v_a^2$, so Theorem 1 applies with $H=\frac49M$, $\ell_j=4$: contraction $1-\frac1{9n}$ of the relative entropy per draw.
*(2) $\tilde\pi$ against $\pi_r$.* Let $x'\sim\pi_r$ be a second, independent draw. $(x,r)$ and $(x',r)$ have the same law, so by the tails of the Gamma law all $r_au_a(x)/k$ and $r_au_a(x')/k$ lie in $1\pm\frac1{18}$ except with probability $q=4me^{-0.48k/18^2}$. Then $x'\in S=\{|u_a-v_a|\le v_a/8\ \forall a\}$. So $\pi_r(S^c)\le\sqrt q$ except for a set of
$(x,r)$ of probability $\sqrt q$. On $4S$ the two laws agree up to a factor, so $\tilde\pi(4S\setminus S)\le q'\tilde\pi(S)$ with $q'=\sqrt q/(1-\sqrt q)$. $\tilde\pi$ is log-concave and $S$ symmetric around $x$; for a shell $Y=RS'\setminus RS$, $R\ge4$, $S'=1.2S$, and $\lambda=2.5/R$ one has $\lambda Y+(1-\lambda)S\subset4S\setminus S$, so by Prékopa–Leindler
$\tilde\pi(Y)\le\tilde\pi(S)\,q'^{R/2.5}$. Summed over shells: $\tilde\pi$ and $\pi_r$ differ by $O(\sqrt q)$.
*(3) Start.* With $\tilde x$ the mode of $\tilde\pi$, $\mathrm{KL}(N(x,M^{-1})|\tilde\pi)\le2n+2|x-\tilde x|_M^2$. A point of $S$ has $|y-\tilde x|_M^2\le5n$ (strong convexity), and $|y-x|_M^2\le(b+k)m/64$ on $S$. So the entropy at the start is polynomial, and Pinsker's inequality ends the proof. $\square$

**What the proof needs** (reviewed, [reviews/01](reviews/01_proof_check.md)). Step (2) locates every distance by its own $r_a$, so $k\ge C\log(m/\delta)$ must hold at *every* limit, with $C\approx675$: about $2\cdot10^4$ at 76 nodes and 2 920 steps. The scaling is proved, the constant is useless. With weights $b_a$ (11 §11.3) the count gets the factor $\max(1,1/\min_ab_a)$.
*What "independent" means.* Rounds shrink the correlation of any two square-integrable functions. From a given previous sample to independence in total variation it takes one more logarithm on this route.

**Together.** From a start with bounded density relative to $\pi$, $R=(1+\frac kb)\log\frac C\epsilon$ rounds reach $\epsilon$ (take $\delta=\epsilon/(CR)$). With $m=O(n)$, $n=O(TN)$ and fixed $b,\epsilon$:
$$\boxed{\ O\big(TN\,\log^2(TN)\big)\ \text{line draws per independent sample of the full dispatch, up to factors }\log\log\ }$$

- *The first sample.* A cold start has a relative density exponential in $n$. Go through the powers $\pi^s$, with $s$ falling from a power of $n$ to 1. $\pi^s$ has barrier weight $sb$ and cost $s\beta c$, so Theorem 7 holds along the way, only better. At the top it is nearly a Gaussian around the maximum of $\pi$, which one interior-point solve finds. $s^n\int\pi^s$ is log-concave in $s$ (Kalai, Vempala 2006), so with factors $1-1/\sqrt n$ consecutive laws are warm starts for each other: $O(\sqrt{TN}\log)$ stages of $O(\log)$ rounds. Interior-point theory has the same $\sqrt n$, and practice needs far fewer steps. (Gu et al. §4 do the same with the barrier alone.)
- *In the sampler* one would not restart from a Gaussian but run heat baths for $\pi_r$ from $x$, along directions computed from $r$ alone. Then $\pi$ is exactly invariant for any $k$ and any number of draws; only the rate is then not covered for small $k$. With $b=2$, $k=8$ a relaxation time is 5 rounds.
- The line density is $e^{-st}\prod_a(u_a+t\,d_a)^{b+k}$, log-concave and smooth, not piecewise exponential: the present exact line sampler does not cover it.

## 8.5 Without the barrier

**Known upper bound.** For $b=0$, and any log-concave law on $P$, $\mathrm{Var}f\le16m\,\mathbb E\,\nabla f^\top G^{-1}\nabla f$ (Gu et al. 2026, Lemma 3 and Remark 2). In the proof above $\frac1b$ becomes $16m$: at most $1+16mk$ rounds. (They assume a bounded polytope; cut off shed and dump by one more limit.) So the present ensemble with hard limits mixes in $O(TN\log)$ *rounds* for every network: polynomial, but useless as a number.

**Theorem 9.** For $n=2^q\ge2$ there is a polytope of dimension $n$ with $4n$ limits such that every sampler of the uniform law made of exact line draws, with any directions and fixed probabilities, has $\mathrm{gap}\le16\,n^{-3/2}$.

*Proof.* $K=\{s\in\mathbb R^n:|s_i|\le1,\ |t_i|\le1\}$, $t=Hs/\sqrt n$, $H$ the Sylvester–Hadamard matrix. Shifting the index of $s$ by an element of $\mathbb F_2^q$ changes signs of $t$ and vice versa, and $s\leftrightarrow t$ is a symmetry: all $2n$ coordinates $x_i$ have the same law. *Walls.* Let $\rho$ be its density at $1$. Growing $K$ by $1+\epsilon$ gives $n=2\cdot2n\cdot\rho$, so
$\rho=\frac14$. The density is even and log-concave, so it is at least $\frac14$ everywhere and $\mathrm{Var}(x_i)\ge\frac16$. *Chords.* For a direction $d=(s,t)$ let $\ell_+$ be the distance to the boundary. $\mathbb P(\ell_+>\ell)=\mathbb P(x+\ell d\in K)$ is log-concave in $\ell$ (Prékopa) with slope $-\rho\lVert d\rVert_1$ at 0, hence at most $e^{-\ell\lVert d\rVert_1/4}$. So the variance of a draw is on average at most $\frac1{12}\cdot\frac{128}{\lVert d\rVert_1^2}$. *Spread.*
$\lVert t\rVert_\infty\le\lVert s\rVert_1/\sqrt n$ gives $\lVert s\rVert_1\lVert t\rVert_1\ge\sqrt n\lVert s\rVert_2^2$ and $\lVert d\rVert_1^2\ge2\sqrt n\lVert d\rVert_2^2$. *Sum* the Rayleigh quotients of the $x_i$: $\mathrm{gap}\le\max_d\frac{32\lVert d\rVert_2^2}{3\lVert d\rVert_1^2}\big/\frac{2n}6\le16n^{-3/2}$. $\square$

*What it means.* (Is it sparse, do larger blocks help: 10 §10.1, §10.2.) No argument that uses only "linear program" can give $n\log n$ for line draws at $b=0$; it must use the structure of the grid. *Why the barrier helps:* a flat density puts the state within about $1/n$ of its nearest limit, and a direction $d$ is stopped by the sum of its entries, $\lVert d\rVert_1$. With $b\ge1$ the nearest limit is about $n^{-1/2}$ away, and what counts is $\lVert d\rVert_2$ (up to logarithms). In 07 the same thing appears as "DC links of gigawatts behind lines with a few megawatts of room".

*For the dispatch at $b=0$* everything is in one number, the best constant $c_*$ in $\mathrm{Var}f\le c_*\mathbb E\nabla f^\top G^{-1}\nabla f$, between about 4 (independent units) and $16m$. For linear $f$ (total gas, total dump, one capacity score) the quotient can be computed from sampled states. Not done.

## 8.6 From draws to operations

A round needs one factorisation of $A^\top DA$, $D=\mathrm{diag}(u_a^{-2})$, for the directions. An interior-point solver for the dispatch factorises the same matrix in every step. So, in short: **an independent sample costs about as many interior-point steps as there are rounds in a relaxation time, not more than logarithmically many.**

| case | one solve | source |
|---|---|---|
| no voltage law; lossy stores and links allowed (flow network with losses, no gains above 1) | near-linear in $TN$, times $\log\kappa$ | Daitch, Spielman 2008, Theorem 4.5 |
| voltage law, one step, planar grid | $O(N^{3/2})$ to factorise, $O(N\log N)$ per solve | nested dissection |
| the full year with voltage law | $O(T\,S^3)$ by elimination in time, $S$ the number of stores | block elimination |

- The cube is the cost of *this order*, stores last, not of the voltage law. Dissection in space and time together gives $O(TN^{5/2})$ for $S\propto N$, and with a store at every node no order does better ([reviews/02](reviews/02_sparsity.md) §1).
- The last row is linear in $T$ and cubic in $N$. **Status: deviation** from the scaling rule. For $S=200$ and four-hour steps it is a few $10^{10}$ operations (an estimate), small for a GPU; for full Europe it is not.
- $n$ single line draws with dense directions cost $O(nm)$ if done one by one. Moving all directions at once (a Gaussian step with the factorised matrix) avoids that, but then the step is no longer exact; its error over many rounds is not bounded here.
- Open: a near-linear solver for grid and stores together with the voltage law. The splitting of 01 §1.4 (d) is a candidate, its constant degrades where the gas unit at a store's node is pinned.

## 8.7 By-products

**Adaptive bases, exactly.** 06 §6.3 did not cover a basis that follows the present state at every draw. Two ways do it without any correction:
- choose the basis from $r$. It follows the state through $k/r_a\approx u_a$, and line draws do not change $r$;
- choose the $n-1$ coordinates to hold *one after another*, each choice depending only on the values of those already held. The draw leaves these values unchanged, so the same choice has the same probability afterwards.

**Proposition 5 (volume-sampled exchanges).** Weights $h_i>0$, $H=A^\top\mathrm{diag}(h)A$. Draw a basis $J$ of $n$ coordinates with probability $\det(A_J)^2\prod_{i\in J}h_i/\det H$, release one of its coordinates, chosen uniformly, and hold the others. For the Gaussian law with precision $H$ the gap is exactly $\frac1n$; for smooth terms with $h_i\le\varphi_i''\le\kappa h_i$, $\frac1\lambda\le\kappa n$.

*Proof.* Let $J'$ be the $n-1$ held coordinates and $d$ spanning the kernel of $A_{J'}$. $\mathrm{adj}(A_{J'}^\top h_{J'}A_{J'})=\gamma_{J'}dd^\top$, and $J'$ has probability $\gamma_{J'}d^\top Hd/(n\det H)$. By Cauchy–Binet for minors $\sum_{J'}\gamma_{J'}dd^\top=\mathrm{adj}(H)$, so $\sum_{J'}p_{J'}\,dd^\top/d^\top Hd=H^{-1}/n$. Theorem 1. $\square$

This removes the factor $B$ (number of compensating coordinates) from Theorem 6. Any $H$-orthogonal set of directions has the same rate; the point is that these are *exchanges*, which hold $n-1$ coordinates still. By a matrix Chernoff bound $O(n\log n)$ of them, drawn once and kept, are enough up to a factor 2.

**Proposition 6 (no artificial quadratic cost).** Theorem 1 needs $\nabla^2U\succeq H>0$, which a piecewise linear cost with rounded kinks does not have. For every log-concave $\pi$ with covariance $\Sigma$ and any lines with fixed probabilities,
$$\mathrm{gap}(\pi)\ \ge\ \tfrac12\inf_y\mathrm{gap}(\pi_y),\qquad\pi_y(x)\propto\pi(x)\,e^{-|x-y|^2_{\Sigma^{-1}}/2\eta},\quad\eta=C\log n .$$
So the floor $H=\Sigma^{-1}/(C\log n)$ comes for free, at the price of a logarithm. (2026-12-25: without the logarithm if the reported proofs of the conjecture of Kannan, Lovász and Simonovits stand, 31 §31.6.) *Proof.* As Theorem 7 with $y|x\sim N(x,\eta\Sigma)$ in place of $r$ and Klartag's bound $\mathrm{Var}f\le C\log n\,\mathbb E|\nabla f|_\Sigma^2$ in place of Brascamp–Lieb: $\mathbb E\,\mathrm{Var}(f|y)\ge\frac12\mathrm{Var}f$. Apply the gap of $\pi_y$ inside, and
$\mathbb E\,\mathrm{Var}(f|\text{line},y)\le\mathbb E\,\mathrm{Var}(f|\text{line})$. $\square$ This settles the first point of 04 §4.3 for the relaxation time. The upper curvature (the walls) stays in the bound.

## 8.8 What is new, what is not, what is open

*Known:* the auxiliary variable of §8.3 and its rate are the "functional stochastic localization" of Gu, Shi, Tian (COLT 2026), specialised to the logarithmic barrier by Gu, Shi, Tian, Yang ([2610.23775](https://arxiv.org/abs/2610.23775), October 2026) for the uniform law, with $\tilde O(m)$ rounds, and with barrier-weighted laws as intermediate stages. I found it independently and then found the paper.
*Not found elsewhere:* taking the barrier into the target, which removes the factor $m$; the inner step by line draws (Theorem 8); Theorem 9; Prop. 5 for samplers. A search of a few queries does not prove there is nothing.

*Open.*
1. The barrier as part of the ensemble: **accepted by the project owner on 2026-12-23.** Open: the weights and $\beta$; not one $b$ for all limits ([11](11_weights.md) §11.2, §11.3).
2. $c_*$ of the dispatch at $b=0$ (§8.5): is the present ensemble a harmless case? At 40 nodes yes for six of seven observables ([11](11_weights.md) §11.5); in general open, conjecture in [HANDOVER.md](HANDOVER.md) §4 A.
3. The cost of a round with voltage law and stores (§8.6): answered in part by 10 §10.3 (levels of a tree, exact) and §10.4 (counts on the real networks).
4. The rate of the inner heat baths at moderate $k$, without $k\sim\log m$.
5. Capacities. At one temperature they are further coordinates of the same linear program (limits are jointly linear in dispatch and capacity), and Theorem 7 holds for dispatch and capacities together. The model uses two temperatures, for which there is no joint density; what remains true is that the capacity marginal is log-concave. The averaging argument of 04 §4.5 is still needed.
6. Weather: unchanged, 04 §4.5.
