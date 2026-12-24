# 22. Rounds with a Gaussian second step: one solve instead of a trajectory

2026-12-24. The project owner: *"explore the theory space for stuff like NT^1.25 as well. Keep in mind that the absolutely largest numbers we care about are maybe N = T = 10.000"*, and: *"sampling near optimal might be simpler and more robust than identifying an actual optimum. We also want to keep GPU compatibility in mind."*

## In short
- **At that size exponents rank wrongly:** $T^{1/4}=10$ is less than $\log_2T=13$. What counts is the number of solves per independent sample (§22.1).
- **A better round (Theorem 16).** Draw the auxiliary variable of each limit from another law than Gamma. Then all coordinates together are *exactly Gaussian* given these variables, up to an accept test that hardly ever refuses. **One solve per round (and new factors, as in every kind of round), no trajectory, no $n^{1/4}$, no directions**, for the present flat density and for every $b$. Exact for every choice of parameters.
- **Reflecting both draws** (over-relaxation, also exact) makes up for the larger $k$ this needs. On a toy grid up to 256 nodes cost and gas relax in 3 to 6 rounds of *one* solve, where the trajectories of 19 needed 12 to 19 rounds of 8 to 12 solves.
- **Store levels still need their own move.** With exact shifts of level segments between the rounds 2 to 22 rounds, without them 30 to 360.
- **Network with voltage law, stores and time** (up to 100 nodes or 384 steps, 50 000 limits): 5 to 50 rounds of one solve, no visible growth with either. One exact shift of each store's whole level per round is needed; segments add nothing there (§22.4).
- **The kink of the form without burning** can be written as a mixture of walls, so it becomes one more linear limit per store and step and costs nothing in the accept test (§22.8, exact).
- *Not shown:* the real system, the number of solves with the cheap matrix at $10^4$ nodes. *Not refereed yet.*

## 22.1 The budget at $N=T=10\,000$
$6\cdot10^8$ coordinates, some $10^9$ limits. Entries of the factors of all steps: about $10^{10}$ (square grid with 61 per node for the angles, counted, plus about 40 for the rest as on the real 256 nodes): 80 GB in double precision, 40 in single. One solve with the cheap matrix (20 §20.5): $4\cdot10^{10}$ operations. New factors: about $10^{12}$.

| second step of a round | solves per round | operations per round | in sequence |
|---|---|---|---|
| line draws, followers anywhere ($N^2T\log T$) | – | $\sim10^{15}$ to $10^{16}$ | store nodes one by one |
| elimination of the whole year ($TN^{2.5}$) | few, exact | $\sim10^{17}$, more than 1 TB | tree |
| trajectory, $k=8$ (20) | about 180, times up to $\sqrt{Kp}$ | $10^{13}$ to $10^{14}$ | 180 and more solves |
| the same, blocks of time by levels of a tree | $\log_2T\cdot$ about 15 | the same | the same: $T^{1/4}<\log_2T$ |
| the same, integrators of order 4 | $n^{1/8}=13$ instead of $n^{1/4}=170$, times 3 to 5 each | some $10^{12}$ to $10^{13}$ | – |
| **Gaussian draw (Theorem 16), $k\approx40$** | **1 exact, or about 50 with the cheap matrix** | $\mathbf{2}$ **to** $\mathbf{4\cdot10^{12}}$ | 50 solves |

Estimates, not measurements: 180 is extrapolated from 19 §19.2, 50 from the 45 iterations at 256 nodes (18), whose growth is open. The integrators' exponent is known for independent coordinates (Beskos et al. 1001.4460). At $10^{11}$ to $10^{12}$ useful operations a second a Gaussian round is some 4 to 40 s.

## 22.2 The round
As in 08 §8.2: $\pi\propto e^{-c\cdot x}\prod_au_a^b$ on the polytope $P=\{u_a\ge0\}$, $b\ge0$ ($b=0$: the present density). Choose $k>0$ and an integer $j>b$ ($j=1$ for $b<1$). Let $t$ have the density
$$g(t)=\frac1{c_g}\,t^{-1-b}\,e^{-k(1-t)^2/2}\,(1-e^{-2kt})^j,\qquad t>0$$
(integrable at 0 because $j>b$; one-dimensional, one table for all limits). A round:
1. for every limit $\rho_a=t_a/u_a(x)$, $t_a\sim g$ independent;
2. $M=k\sum_a\rho_a^2a_aa_a^\top$; draw $y\sim N(\hat x,M^{-1})$, $\hat x$ the minimum of $c\cdot x+\frac k2\sum_a(1-\rho_au_a(x))^2$. That is **one solve** with a right-hand side with noise;
3. accept $y$ with probability $\min\big(1,\frac{w(y)}{w(x)}\big)$, $w=1_P\prod_a(1-e^{-2k\rho_au_a})^j\le1$.

**Theorem 16.**
1. *$\pi$ is exactly invariant, for every $k,b,j$.*
2. *With an exact draw of $x$ given $\rho$, the variance of every function contracts per round by $\frac J{J+b}$ for $b>0$ and by $\frac{CJ}{1+CJ}$ for $b=0$, $C$ the constant of problem A. Here $J=\mathbb E_g\big[(1+t\,\partial_t\log g)^2\big]$.*
3. *There is a constant $c_0$, depending on $b$ only, such that for $k\ge c_0\log\frac{mB}\delta$ and a state with density at most $B$ relative to $\pi$, the round 1–3 differs from the round with exact draw by at most $\delta$ in total variation.*

*So for $b>0$ an independent sample costs $O\big(1+\frac Jb\big)\log\frac B\delta$ factors and as many solves: a power of $\log n$, nothing else.*

*Proof.* (1) Given $x$, $\rho_a$ has density $u_ag(\rho_au_a)=\frac1{c_g}\rho_a^{-1-b}u_a^{-b}\,e^{-k(1-\rho_au_a)^2/2}(1-e^{-2k\rho_au_a})^j$. The factor $u_a^{-b}$ cancels that of $\pi$, and $c_g$ does not depend on $x$. So $x$ given $\rho$ has the density $e^{-c\cdot x-\frac k2\sum(1-\rho_au_a)^2}\,w(x)$: a Gaussian $G_\rho$ times $w$. Step 3 is the Metropolis test for a proposal from $G_\rho$.
(2) As Theorem 7. The score of $\rho_a$ with respect to $u_a$ is $(1+t\,\partial_t\log g)/u_a$, of mean 0 and variance $J/u_a^2$, independent over $a$. For $h(x)=\mathbb E[\varphi(\rho)|x]$, Bessel gives $\nabla h=\sum_a\frac{\gamma_a}{u_a}a_a$ with $\sum\gamma_a^2\le J\,\mathrm{Var}(\varphi|x)$. Brascamp–Lieb with $\nabla^2(-\log\pi)=bG$, $G=\sum a_aa_a^\top/u_a^2$ (for $b=0$: the definition of $C$) gives $\mathrm{Var}h\le\frac Jb(\mathrm{Var}\varphi-\mathrm{Var}h)$. The adjoint has the same norm.
(3) As $w\le1$, the test accepts $y$ with probability at least $w(y)$, *from every $x$*. So one step is at least $Z\pi_\rho$, $Z=G_\rho(w)$, and its distance from $\pi_\rho$ at most $1-Z$. It remains to show $Z\approx1$. Let $\mathcal N(x)=\max_a8|\rho_au_a(x)-1|$, a convex function. At stationarity $P(\mathcal N>1)\le q=Cme^{-ck}$, so for all $\rho$ outside a set of probability $\sqrt q$ ($B\sqrt q$ now) $\pi_\rho(\mathcal N>1)\le\sqrt q$. Where $\mathcal N\le4$ we have $w\ge\frac12$, so $G_\rho(1<\mathcal N\le3)\le\varepsilon\,G_\rho(\mathcal N\le1)$, $\varepsilon=4\sqrt q$. If $\mathcal N(x)\le1$ and $z=\frac12(x+y)$, then $\frac12(\mathcal N(y)-1)\le\mathcal N(z)\le\frac12(\mathcal N(y)+1)$. By Prékopa and Leindler the shells $a_i=G_\rho(2^i+1<\mathcal N\le2^{i+1}+1)/G_\rho(\mathcal N\le1)$ for $i\ge0$, and $a_{-1}$ for $1<\mathcal N\le2$, satisfy $a_i\le(a_{i-1}+a_{i-2})^2$ for $i\ge1$, with $a_0,a_{-1}\le\varepsilon$. Their sum is at most $4\varepsilon$, so $1-Z\le C\sqrt q$. $\square$

- **Why this was missed:** Prop. 8 (10 §10.4) takes a Gaussian *in place of* the law given Gamma variables and loses one power of $u$ at every limit. Here the law of the auxiliary variable is chosen so that nothing is lost.
- **$k$ in practice:** refusal needs one $u_a<0$, about $m\,e^{-k/2}/\sqrt{2\pi k}$ of them. $k\approx20$ at $10^5$ limits, 40 at $10^9$. $J$ is a little below $k$: 6.7, 14.8, 30.9 at $k=8,16,32$.
- **With the cheap matrix $\hat M$** (18, Prop. 17): solve by Chebyshev iteration, a fixed linear map, so the proposal stays Gaussian; error $\delta/\sqrt n$ after $O\big(\sqrt{Kp}\,\log\frac n\delta\big)$ solves. No factor of the year. Whether $K,p$ stay bounded in $N$ is open as before.
- *New?* An auxiliary variable per limit is in Gu et al. (2610.23775). I have not seen the Gaussian version; I have not searched for it thoroughly.

## 22.3 Reflections: fewer rounds
A larger $k$ means more information in $\rho$ and shorter steps: rounds grow like $k$. Both draws can be reflected through their centre instead of made fresh, with weight $\alpha\in[0,1)$:
$$y=\hat x-\alpha(x-\hat x)+\sqrt{1-\alpha^2}\,\xi,\quad\xi\sim N(0,M^{-1}),\qquad\text{and for }t_a\text{ the same in its normal score.}$$
Each leaves its conditional law invariant, so the round stays exact (step 3 unchanged).

**Known for Gaussian pairs** (successive over-relaxation; Fox and Parker 2015): if a plain round contracts by $1-\gamma$, the best $\alpha=\frac{1-\sqrt\gamma}{1+\sqrt\gamma}$ contracts by $\alpha$. **So $\frac1\gamma$ rounds become about $\frac1{2\sqrt\gamma}$.** With $\gamma=\frac1{1+CJ}$: a constant $C$ of problem A costs $\sqrt{CJ}$, not $CJ$. For our law this is an analogy, tested below, not a theorem.

## 22.4 Tests
`scripts/check_gauss_rounds.py`, seconds each. $\tau$ in rounds, good to a third.

**One pressed limit:** mean and second moment 1 and 2 to within 1 % (exact), $\tau$ of $u$ at $k=32$: 31 plain, 6 at $\alpha=0.8$.

**One step of a grid** (that of 19 §19.3; flows, gas, dump, shed, no voltage law):

| nodes | round | accepted | cost | gas | left–right | solves per independent value of the cost |
|---|---|---|---|---|---|---|
| 16 | trajectory, $k=8$, 8 steps | 0.95 | 14 | 15 | 14 | 110 |
| | Gaussian, $k=24$, plain | 1.00 | 32 | 36 | 78 | 32 |
| | Gaussian, $k=24$, $\alpha=0.9$ | 1.00 | 3 | 3 | 4 | **3** |
| 256 | trajectory, $k=8$, 12 steps | 0.92 | 18 | 15 | 31 | 220 |
| | Gaussian, $k=24$, plain | 0.96 | 23 | 31 | 95 | 23 |
| | Gaussian, $k=24$, $\alpha=0.8$ | 0.96 | 4 | 4 | 15 | **4** |

*The law is right:* mean cost at 16 nodes 8 727.74 ± 0.08 and gas 0.9381 ± 0.0006, against 8 727.79 ± 0.12 and 0.9377 ± 0.0010 from line draws of the flat density. At $k=8$ only 5 % are accepted: too small.

**One store** over $T$ steps (21), flat price; $E$ its size in steps of full power:

| $E$, $T$ | plain | $\alpha=0.8$ to 0.97 | with exact shifts of $T/4$ random segments between the rounds |
|---|---|---|---|
| 4, 64 | 89 to 236 | 31 to 105 | 2 to 4 |
| 4, 256 | – | 37 to 93 | – |
| 10, 64 | – | 195 to 361 | 10 to 18 |
| 10, 256 | – | 109 to 289 | 4 to 8 |
| 20, 256 | – | 216 to 343 | 13 to 22 |

(Range over mean level, middle level, difference of the half years.)
- As in 21: slow because the level limits repeat in time, worse with the size of the store, not with $T$. Reflections help by 3 to 4, not by the square root.
- **Segments** contain the shift and the pairs of today. They are drawn from the density itself, so their speed does not suffer from the large $k$. The path draw of 21 §21.5 would take their place.
- A node with gas, dump, shed and a cyclic store over 64 steps: cost 2, gas 4 rounds, level 67 to 102 without segments.

**A network over time** (`scripts/check_gauss_network.py`): square grid with voltage law (angles as coordinates), gas, dump, shedding, stores at a quarter of the nodes, cyclic time, $E$ the store size in steps of full power. One solve and one shift of the whole level per store and round, $\alpha=0.8$ to $0.9$. $\tau$ in rounds:

| nodes, steps, $E$ (limits) | $k$ | cost | gas | left–right | mean level | half years | half years × left–right |
|---|---|---|---|---|---|---|---|
| 16, 24, 6 (3 072) | 24 | 5 | 8 | 7 | 2 | 12 | 15 |
| 16, 96, 20 (12 288) | 26 | 9 | 8 | 14 | 1 | 19 | 13 |
| 16, 384, 60 (49 152) | 30 | 9 | 8 | 18 | 1 | 27 | 28 |
| 49, 48, 12 (19 776) | 28 | 5 | 12 | 22 | 1 | 21 | 22 |
| 100, 48, 12 (41 280) | 30 | 6 | 5 | 13 | 2 | 20 | 19 |
| 16, 96, 20, gas scarce | 30 | 12 | 6 | 13 | 1 | 47 | 47 |
| 49, 48, 12, gas scarce | 28 | 8 | 12 | 6 | 1 | 17 | 18 |

- One run each, $\tau$ good to a third; accepted 0.87 to 1.00. Means agree between seeds, $k$, $\alpha$ and move sets, also with scarce gas.
- **No visible growth** over a factor 16 in time and 6 in nodes, although $k$ rises from 24 to 30. The slowest is the difference of the half years: 12, 19, 27 rounds at 24, 96, 384 steps, which could be a slow growth.
- Without the shift the mean level needs 80 to 160 rounds. Segments of $T/4$ in addition change nothing beyond the noise. So the store of the table above, slow at a *flat* price, is the harder case, not the typical one.
- $\alpha=0$ is 3 to 5 times slower.

## 22.5 Why near-optimal is easier than optimal
On the toy systems an independent sample costs a few to some tens of solves of the kind an interior-point method makes. An optimiser needs such solves too, and more of them, 30 to 100 (138 in 16 §16.2), each with a more extreme matrix than the last, and at the end the vertex. The sampler stays at one temperature, where the matrix is no worse than on the central path at the gap $n/\beta$. The structure enters at the same place in both: the cheap matrix (exact steps, one chain per store node).
*Limits:* a first state is needed, by the same solver at the sampler's temperature. And at the largest size "near-optimal" needs a colder $\beta$ (16 §16.3), whose effect on $K,p$ is not known.

## 22.6 For a GPU
The best fit so far. Per round: one independent number per limit from a table; one batch of equal small factorisations over the steps; about 50 times one batched solve, one scan over time and one product with the limits; one sum for the test. No directions, no order among stores, no data-dependent shapes. The matrix $\hat M$ is only a preconditioner, so its factors can be in single precision; the products with the limits need double.
Segments and path draws run store by store; stores at different nodes at once if their answers stay at the own node.

## 22.7 Next
1. **X13**: the real 40 nodes, one step, then 24 h × 365 ([NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md)). For the measuring session.
2. *Theory:* the rate with reflections for log-concave laws (in the limit of large $k$ the round becomes an underdamped Langevin motion in the metric $G$, for which square-root rates are known in other settings); one accept test per window of time, so that $k$ follows the window; levels with less information (21) in a form that stays Gaussian.
3. The rate of the round with walls (§22.8), for which only exactness is shown.
4. Capacities as further coordinates of the same Gaussian draw (12 §12.4): a dense border of a few hundred to some thousand columns, one solve each or iterated.

## 22.8 The kink of the form without burning
That form integrates simultaneous charge and release out of the model; what is left is a factor $e^{a|d|}$ per store and step, $d$ charge minus release, $a>0$ (about $1.5\cdot10^{-3}$ per MW for pumped storage at daily steps). It is log-*convex*. In the accept test, all stores and steps at once, it would refuse nearly everything. By Prékopa no log-concave enlargement of the space can have it as a marginal, so an auxiliary variable must allow two sides. This one does:
$$e^{a|d|}=1+\int_0^\infty ae^{as}\,1[\,|d|\ge s\,]\,ds .$$

**Proposition 18.** *Let $\pi\propto e^{-c\cdot x}\prod_ie^{a_i|d_i(x)|}$ on $P$. Per kink, given $x$: $v=Ue^{a|d|}$, $U$ uniform on $(0,1)$. If $v<1$: nothing. Else put the wall $\sigma d\ge s$, $\sigma=\mathrm{sign}\,d$, $s=\frac{\log v}a$. Then a round of §22.2 at $b=0$ for $e^{-c\cdot x}$ on $P$ with these walls as further limits leaves $\pi$ invariant.*

*Proof.* On $\{d>0\}$ take the joint density $e^{-c\cdot x}1_P\,\big(\delta_{\text{none}}+ae^{as}1[0<s\le d]\,ds\big)$, on $\{d<0\}$ the same with $-d$ and $\sigma=-1$. Its marginal is $e^{-c\cdot x}1_P(1+e^{a|d|}-1)$. Given $x$, "none" has probability $e^{-a|d|}=P(v<1)$ and $s$ the density $ae^{as-a|d|}$, that of $\frac{\log v}a$. Given "none" the density in $x$ is $e^{-c\cdot x}1_P$, on *both* sides of $d=0$; given $(\sigma,s)$ it is $e^{-c\cdot x}1_P1[\sigma d\ge s]$. Both are the case of Theorem 16 (1). $\square$

- $d$ changes sign in the rounds without a wall. With $a|d|\ll1$ walls are rare; with $a|d|\gg1$ the two signs are separate lumps, a barrier of the density, not of the method.
- **Tilt:** any fixed $b_0\in[-a,a]$ may go into the linear cost; the rest $e^{a|d|-b_0d}$ is layered with rates $a-b_0$ and $a+b_0$ on the two sides. With $b_0=\pm a$ a step that mostly charges (releases) never meets a wall. $b_0$ is fixed beforehand, not read off the state.
- Walls are drawn fresh each round, after all other moves; their $t$ is fresh, the reflection of §22.3 keeps its memory for the other limits only.
- The same works for every convex piecewise linear exponent, with one layer per breakpoint.
- *Test* (`scripts/check_kink.py`, $d$ uniform on $(-1,1)$ times the kink, against quadrature): $a=0,0.5,2,5$, $k=6,24$, $\alpha=0,0.8$, $b_0=0,1$. Second moment and the mass at $|d|<0.1$ and $|d|>0.9$ agree in all seven runs (28 comparisons, largest deviation 2.7 standard errors, in the run without kink). Accepted 1.00, at $k=6$ 0.93. $\tau$ of $d$: 8, 16, 53, 106 rounds at $a=0,0.5,2,5$.
