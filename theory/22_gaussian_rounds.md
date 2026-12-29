# 22. Rounds with a Gaussian second step: one solve instead of a trajectory

2026-12-24. The project owner: *"explore the theory space for stuff like NT^1.25 as well. Keep in mind that the absolutely largest numbers we care about are maybe N = T = 10.000"*, and: *"sampling near optimal might be simpler and more robust than identifying an actual optimum. We also want to keep GPU compatibility in mind."*

Status: Theorem 16 refereed and correct ([reviews/06](reviews/06_gaussian_rounds.md)); several statements around it were wrong and are corrected here. Props. 18 and 19 are correct too ([reviews/07](reviews/07_prices_memory.md)); that review's corrections to §§22.8 to 22.10 are worked in.

## In short
- **At that size exponents rank wrongly:** $T^{1/4}=10$ is less than $\log_2T=13$. What counts is the number of solves per independent sample (§22.1).
- **A better round (Theorem 16).** Draw the auxiliary variable of each limit from another law than Gamma. Then all coordinates together are *exactly Gaussian* given these variables, up to an accept test that hardly ever refuses. **One solve per round (and new factors, as in every kind of round), no trajectory, no $n^{1/4}$, no directions**, for the present flat density and for every $b$. Exact for every choice of parameters, also with inexact solves if their residual enters the test (Prop. 19). The *number of rounds* is bounded by the theorem for $b>0$ only; for the present density with stores there is no such bound, only measurements.
- **Reflecting both draws** (over-relaxation, also exact) makes up for the larger $k$ this needs. On a toy grid up to 256 nodes the means of cost and gas need 3 to 6 rounds of *one* solve per independent value, the left–right balance 4 to 15; the trajectories of 19, without reflections, 12 to 31 rounds of 8 to 12 solves.
- **Store levels:** one exact shift of the whole level per round, and no variables for walls that the others imply ([26](26_skipping_walls.md)). Then no quantity seen so far takes longer the longer the year is.
- **First real data** (E61, the measuring session, 40 nodes × 365 steps, 388 360 limits, before the runs are complete): at $k=34$, $\alpha=0.85$ 94 % accepted, and the slowest of five observables needs 14 to 23 **rounds of one solve**, as many as passes of line draws. The means agree.
- **Solves with the cheap matrix:** 20 to 35 iterations at 256 toy nodes and up to 64 steps, more with more steps (50 to 60 at 128) and with colder temperatures; joint blocks for the stores of a region halve that or better (§22.9).
- **Network with voltage law, stores and time** (up to 100 nodes or 384 steps, 50 000 limits): 4 to 30 rounds of one solve with the walls of 26 (up to 56 without), no visible growth with either (§22.4).
- **The kink of the form without burning** can be written as a mixture of walls, so it becomes one more linear limit per store and step and costs little in the accept test (§22.8, exact).
- **The price of a safe accept test is $\sqrt k$, not $k$**, with $\alpha\approx1-0.85/\sqrt k$ (§22.11, measured). A slow store bounces inside a cage after about three rounds; more memory does not help it.
- **Real grids, 40 to 256 nodes and 365 to 2 920 steps (H45, H48), at one fixed temperature:** the capacity scores need 37, 41, 52 rounds at 40, 76, 256 nodes and 31 at eight times the steps; with pairs in time 17, 18, 33 and 15 (§22.12, which corrects the lower numbers first reported).
- *Not shown:* the number of rounds at larger sizes and with both sizes large, the number of iterations at $10^4$ nodes and steps.

## 22.1 The budget at $N=T=10\,000$
$6\cdot10^8$ coordinates, some $10^9$ limits. Entries of the factors of all steps: about $10^{10}$ (square grid with 61 per node for the angles, counted, plus about 40 for the rest as on the real 256 nodes): 80 GB in double precision, 40 in single. One solve with the cheap matrix (20 §20.5): $4\cdot10^{10}$ operations. New factors: about $10^{12}$.

| second step of a round | solves per round | operations per round | in sequence |
|---|---|---|---|
| line draws, followers anywhere ($N^2T\log T$) | – | $\sim10^{15}$ to $10^{16}$ | store nodes one by one |
| elimination of the whole year ($TN^{2.5}$) | few, exact | $\sim10^{17}$, more than 1 TB | tree |
| trajectory, $k=8$ (20) | about 180, times up to $\sqrt{Kp}$ | $10^{13}$ to $10^{14}$ | 180 and more solves |
| the same, blocks of time by levels of a tree | $\log_2T\cdot$ about 15 | the same | the same: $T^{1/4}<\log_2T$ |
| the same, integrators of order 4 | $n^{1/8}=13$ instead of $n^{1/4}=170$, times 3 to 5 each | some $10^{12}$ to $10^{13}$ | – |
| **Gaussian draw (Theorem 16), $k\approx48$** | **1 exact, or some 50 to 200 with the cheap matrix** | $\mathbf{3\cdot10^{12}}$ **to** $\mathbf{10^{13}}$ | 50 to 200 solves |

Estimates, not measurements: 180 is extrapolated from 19 §19.2, 50 to 200 from §22.9 with joint blocks (one chain per store: rather several hundred). No run has both sizes large. **Per round, not per independent sample:** a round with $k=48$ moves a sixth as far (in variance) as one with $k=8$. So a plain Gaussian round gains little over the trajectory; the gain comes with the reflections (§22.3), which nobody has tried on trajectories. The integrators' exponent is known for independent coordinates (Beskos et al. 1001.4460). At $10^{11}$ to $10^{12}$ useful operations a second a Gaussian round is some 3 to 100 s.

## 22.2 The round
As in 08 §8.2: $\pi\propto e^{-c\cdot x}\prod_au_a^b$ on the polytope $P=\{u_a\ge0\}$, $b\ge0$ ($b=0$: the present density). Choose $k>0$ and an integer $j>b$ ($j=1$ for $b<1$). Let $t$ have the density
$$g(t)=\frac1{c_g}\,t^{-1-b}\,e^{-k(1-t)^2/2}\,(1-e^{-2kt})^j,\qquad t>0$$
(integrable at 0 because $j>b$; one-dimensional, one table for all limits). A round:
1. for every limit $\rho_a=t_a/u_a(x)$, $t_a\sim g$ independent;
2. $M=k\sum_a\rho_a^2a_aa_a^\top$; draw $y\sim N(\hat x,M^{-1})$, $\hat x$ the minimum of $c\cdot x+\frac k2\sum_a(1-\rho_au_a(x))^2$. That is **one solve** with a right-hand side with noise;
3. accept $y$ with probability $\min\big(1,\frac{w(y)}{w(x)}\big)$, $w=1_P\prod_a(1-e^{-2k\rho_au_a})^j\le1$.

**Theorem 16.**
1. *$\pi$ is exactly invariant, for every $k,b,j$.*
2. *With an exact draw of $x$ given $\rho$, the standard deviation of every function contracts per round by $\frac J{J+b}$ for $b>0$ and by $\frac{c_*J}{1+c_*J}$ for $b=0$, $c_*$ the constant of the plain inequality of problem A (HANDOVER §4), without shifts and pairs. Here $J=\mathbb E_g\big[(1+t\,\partial_t\log g)^2\big]$.*
3. *There is a constant $c_0$, depending on $b$ and $j$ only, such that for $\delta<\frac12$, $B\ge2$, $k\ge c_0\log\frac{mB}\delta$ and a state with density at most $B$ relative to $\pi$, the round 1–3 differs from the round with exact draw by at most $\delta$ in total variation.*

*So for $b>0$ an independent sample costs $R=O\big(1+\frac Jb\big)\log\frac B\delta$ factors and as many exact solves, with $k\ge c_0\log\frac{mBR}\delta$: a power of $\log n$, nothing else. For $b=0$ and stores this says nothing: $c_*\ge1.4\,T$ for the shift of a stiff store (11 §11.2).*

*Proof.* (1) Given $x$, $\rho_a$ has density $u_ag(\rho_au_a)=\frac1{c_g}\rho_a^{-1-b}u_a^{-b}\,e^{-k(1-\rho_au_a)^2/2}(1-e^{-2k\rho_au_a})^j$. The factor $u_a^{-b}$ cancels that of $\pi$, and $c_g$ does not depend on $x$. So $x$ given $\rho$ has the density $e^{-c\cdot x-\frac k2\sum(1-\rho_au_a)^2}\,w(x)$: a Gaussian $G_\rho$ times $w$. Step 3 is the Metropolis test for a proposal from $G_\rho$.
(2) As Theorem 7. The score of $\rho_a$ with respect to $u_a$ is $(1+t\,\partial_t\log g)/u_a$, of mean 0 and variance $J/u_a^2$, independent over $a$. For $h(x)=\mathbb E[\varphi(\rho)|x]$, Bessel gives $\nabla h=\sum_a\frac{\gamma_a}{u_a}a_a$ with $\sum\gamma_a^2\le J\,\mathrm{Var}(\varphi|x)$. Brascamp–Lieb with $\nabla^2(-\log\pi)=bG$, $G=\sum a_aa_a^\top/u_a^2$ (for $b=0$: the definition of $c_*$) gives $\mathrm{Var}h\le\frac Jb(\mathrm{Var}\varphi-\mathrm{Var}h)$. The adjoint has the same norm.
(3) As $w\le1$, the test accepts $y$ with probability at least $w(y)$, *from every $x$*. So one step is at least $Z\pi_\rho$, $Z=G_\rho(w)$, and its distance from $\pi_\rho$ at most $1-Z$. It remains to show $Z\approx1$. Let $\mathcal N(x)=\max_a8|\rho_au_a(x)-1|$, a convex function. At stationarity $P(\mathcal N>1)\le q=Cme^{-ck}$, so for all $\rho$ outside a set of probability $\sqrt q$ ($B\sqrt q$ now) $\pi_\rho(\mathcal N>1)\le\sqrt q$. Where $\mathcal N\le4$ we have $w\ge\frac12$, so $G_\rho(1<\mathcal N\le3)\le\varepsilon\,G_\rho(\mathcal N\le1)$, $\varepsilon=4\sqrt q$. If $\mathcal N(x)\le1$ and $z=\frac12(x+y)$, then $\frac12(\mathcal N(y)-1)\le\mathcal N(z)\le\frac12(\mathcal N(y)+1)$. By Prékopa and Leindler the shells $a_i=G_\rho(2^i+1<\mathcal N\le2^{i+1}+1)/G_\rho(\mathcal N\le1)$ for $i\ge0$, and $a_{-1}$ for $1<\mathcal N\le2$, satisfy $a_i\le(a_{i-1}+a_{i-2})^2$ for $i\ge1$, with $a_0,a_{-1}\le\varepsilon$. Their sum is at most $4\varepsilon$. On $\{\mathcal N\le1\}$ itself $1-w\le jm\,e^{-7k/4}\le C\sqrt q$. So $1-Z\le C\sqrt q$. $\square$

- **Why this was missed:** Prop. 8 (10 §10.4) takes a Gaussian *in place of* the law given Gamma variables and loses one power of $u$ at every limit. Here the law of the auxiliary variable is chosen so that nothing is lost.
- **$k$ in practice** (corrected by the review): a draw is refused when some $u_a<0$. Their expected number is
$$q\approx c\,m\,\sqrt k\,e^{-k/2}\quad(b=0),$$
  accepted $e^{-q}$. $c=0.66$ on the toy grids, 0.25 on the real 40 nodes (E61). For $q=0.3$ and $c=0.66$: $k=28$ at $10^5$ limits, 33 at $10^6$, **47 at $10^9$**. A small $t$ is likelier than a Gaussian tail says, because of the factor $t^{-1-b}$ in $g$; for $b>0$ replace $\sqrt k$ by $k^{b+1/2}$.
- $J$ is a little below $k$: 6.7, 14.8, 30.9 at $k=8,16,32$.
- *The theorem's constant is useless:* $c_0$ is of the order of 256. At $k=24$ to 50 no theorem covers the rate.
- **Inexact solves** are allowed, and stay exact, with one more factor in the test:

**Proposition 19** (Gilavert, Moussaoui and Idier 2015, 1409.0606, for a plain Gaussian; extended in the review). *Let $h=M\hat x$, $\kappa=\frac{1+\alpha}{1-\alpha}$. Draw $v\sim N(Mx,\kappa M)$. Let $f$ be any function of $\rho$ and $v$, $r=(1+\frac1\kappa)Mf-2(h+\frac v\kappa)$, $y=f-x$. Accept with probability $\min\big(1,e^{\frac12(x-y)\cdot r}\frac{w(y)}{w(x)}\big)$. This leaves $\pi$ invariant; for $r=0$ it is the round of §22.3.*

*Proof.* The joint density of $(x,v)$ given $\rho$ is $e^{-\frac12x\cdot Cx+q\cdot x}w(x)$ times a function of $v$, $C=(1+\frac1\kappa)M$, $q=h+\frac v\kappa$. Given $(\rho,v)$ the map $x\to f-x$ is its own inverse and keeps volume. With $Cf=2q+r$ the logarithm of the ratio of the densities is $\frac12(2x-f)\cdot r+\log\frac{w(y)}{w(x)}$. For $r=0$, $y=2C^{-1}q-x$ has the mean $\hat x-\alpha(x-\hat x)$ given $x$. $\square$

  So $f$ may come from conjugate gradients with the cheap matrix $\hat M$ (18, Prop. 17), started from a point that does not depend on $x$ and stopped by a rule that does not either. No factor of the year. Iterations: at most $O\big(\sqrt{Kp}\,\log\frac n\delta\big)$; whether $K,p$ stay bounded in $N$ is open as before. Test in §22.9.
- *New?* The review and a few searches found no such construction. Relatives: one Gamma variable per limit with a random walk (Gu et al. 2610.23775), one Pólya–Gamma variable per limit for *softened* limits (Souris, Bhattacharya and Pati 1807.09155).

## 22.3 Reflections: fewer rounds
A larger $k$ means more information in $\rho$ and shorter steps: rounds grow like $k$. Both draws can be reflected through their centre instead of made fresh, with weight $\alpha\in[0,1)$:
$$y=\hat x-\alpha(x-\hat x)+\sqrt{1-\alpha^2}\,\xi,\quad\xi\sim N(0,M^{-1}),\qquad\text{and for }t_a\text{ the same in its normal score.}$$
Each leaves its conditional law invariant, so the round stays exact (step 3 unchanged).

**Known for Gaussian pairs** (successive over-relaxation; Fox and Parker 2015): if a plain round contracts by $1-\gamma$, the best $\alpha=\frac{1-\sqrt\gamma}{1+\sqrt\gamma}$ contracts by $\alpha$. **So $\frac1\gamma$ rounds become about $\frac1{2\sqrt\gamma}$.** With $\gamma=\frac1{1+c_*J}$: $\sqrt{c_*J}$ instead of $c_*J$. For our law this is an analogy, tested below, not a theorem. (Contraction by $\alpha$ is the asymptotic rate.) A reflection makes successive values swing around the mean, so the *mean* of an observable converges faster than the state forgets: $\tau=3$ for the cost at $\alpha=0.9$, but 10 to 12 rounds to an independent state. A refusal turns the motion back, so refusals should stay well below $1-\alpha$.

## 22.4 Tests
`scripts/check_gauss_rounds.py`, seconds each. $\tau$ in rounds, good to a third.

**One pressed limit:** mean and second moment 1 and 2 to within 1 % (exact), $\tau$ of $u$ at $k=32$: 31 plain, 6 at $\alpha=0.8$.

**One step of a grid** (that of 19 §19.3; flows, gas, dump, shed, no voltage law):

| nodes | round | accepted | cost | gas | left–right | solves per independent value of the mean cost, besides one factorisation per round |
|---|---|---|---|---|---|---|
| 16 | trajectory, $k=8$, 8 steps | 0.95 | 14 | 15 | 14 | 110 |
| | Gaussian, $k=24$, plain | 1.00 | 32 | 36 | 78 | 32 |
| | Gaussian, $k=24$, $\alpha=0.9$ | 1.00 | 3 | 3 | 4 | **3** |
| 256 | trajectory, $k=8$, 12 steps | 0.92 | 18 | 15 | 31 | 220 |
| | Gaussian, $k=24$, plain | 0.96 | 23 | 31 | 95 | 23 |
| | Gaussian, $k=24$, $\alpha=0.8$ | 0.96 | 4 | 4 | 15 | **4** |

*The law is right:* mean cost at 16 nodes 8 727.74 ± 0.08 and gas 0.9381 ± 0.0006, against 8 727.79 ± 0.12 and 0.9377 ± 0.0010 from line draws of the flat density. At $k=8$ only 5 % are accepted: too small. *Not quite like for like:* only the Gaussian rounds were reflected.

**One store** over $T$ steps (21), flat price; $E$ its size in steps of full power (table replaced after the review, whose longer runs showed the first one to be too low):

| $E$, $T$ | rounds alone, $\alpha=0.9$ to 0.97 (30 000 rounds) | exact shifts of $T/4$ random segments alone | both |
|---|---|---|---|
| 10, 64 | 130 to 400 | 10 to 17 | 16 to 23 |
| 10, 256 | 230 to 860 | 3 to 5 | 3 to 6 |
| 20, 256 | 440 to 1 300 | 13 to 32 | 16 to 22 |

(Range over mean level, middle level, difference of the half years.)
- As in 21: slow because the level limits repeat in time. **The segments do the work here, not the rounds**; the rounds do not spoil it.
- Segments (at a flat price, alone) contain the pairs of today; with full length also the shift. The path draw of 21 §21.5 would take their place.
- A node with gas, dump, shed and a cyclic store over 64 steps, no segments: cost 2, gas 4 rounds, level 67 to 102.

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
- **No visible growth** over a factor 16 in time and 6 in nodes, although $k$ rises from 24 to 30, except perhaps the slowest, the difference of the half years: 12, 19, 27 rounds at 24, 96, 384 steps. Longer runs make this clearer (14, 31, 56), and without superfluous wall variables it is gone: 19, 12, 13 ([26](26_skipping_walls.md) §26.4).
- Without the shift the mean level needs 80 to 160 rounds. Segments of $T/4$ in addition change nothing beyond the noise. So the store of the table above, slow at a *flat* price, is the harder case, not the typical one.
- $\alpha=0$ is 3 to 5 times slower.

## 22.5 Why near-optimal is easier than optimal
On the toy networks over time the slowest observable needs 12 to 30 rounds of one solve each (15 to 47 with variables for all walls). An interior-point method makes as many or more (30 to 100; 138 in 16 §16.2), each with a more extreme matrix than the last, and at the end the vertex. The sampler stays at one temperature. The structure enters at the same place in both: the cheap matrix (exact steps, one chain per store node).
*Limits:*
- *The first state* is made with the same solver: the centre $\min c\cdot x-\sum_a\log u_a$ at the sampler's temperature, 14 to 32 Newton steps with a line search on the toys up to 4 096 nodes. That is not a warm start in the sense of the theorem. In practice the draws are accepted from the first round, because every distance has the right *scale* there.
- **Far starts, first way:** the centre for a *tilted* cost (stores full or empty, gas 30 % dearer on one side). From two such starts, 4 to 46 standard deviations from the mean on opposite sides, all six observables of the table above arrive within 33 rounds and agree (16 nodes × 96 steps, ample and scarce gas, 49 × 48; `check_gauss_network.py … left`). That is not safe: E61 found such a start on which every draw was refused.
- **Why starts get stuck:** a force $f$ that the state does not balance moves the Gaussian mean by $\frac{fu^2}k$ at a limit of distance $u$. If $fu>k$ the mean lies beyond the limit, and waiting does not help. Handmade starts have too large $u$, too strong tilts too large $f$ (a tilt per step on a level adds up over all later steps).
- **Far starts, the way that worked everywhere: a damped warm-up.** With $s=\max_a\frac{-a_a\cdot(\hat x-x)}{u_a}$ and $\theta=\min\big(1,\frac1{2(1+\alpha)s}\big)$ draw $y=x+\theta(1+\alpha)(\hat x-x)+\sqrt{1-\alpha^2}\,\xi$ and accept if $y\in P$, until 5 rounds running need no shortening (tested with 0.9 in place of $\frac12$). It is a damped Newton method with noise: a distance at most halves per round. These rounds are not exact and only make the start; all rounds after them are. Runs from capacities 1.6 and 0.5 times the usual ones in 23 §23.5, where nothing was accepted without it: at the mean after 18 to 150 rounds, 300 to 600 at colder temperatures.
- *The matrix:* at $b=0$ single limits come much closer than on the central path, one in $m$ about $m$ times closer. What that does to $K,p$ is measured in §22.9 only.
- At the largest size "near-optimal" needs a colder $\beta$ (16 §16.3), whose effect is not known.

## 22.6 For a GPU
The best fit so far. Per round: one independent number per limit from a table; one batch of equal small factorisations over the steps; some 50 to 200 times one batched solve, one scan over time and one product with the limits; one sum for the test. No directions, no order among stores, no data-dependent shapes. The matrix $\hat M$ is only a preconditioner, so its factors may be in single precision; the products with the limits need double (untested; 20 §20.4). Which walls need a variable: $\log_2T$ passes over a tree of steps (26 §26.2).
Segments and path draws run store by store; stores at different nodes at once if their answers stay at the own node.

## 22.7 Next
1. **X13**: the real 40 nodes, one step, then 24 h × 365 ([NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md)). For the measuring session.
2. *Theory:* the rate with reflections for log-concave laws (in the limit of large $k$ the round becomes an underdamped Langevin motion in the metric $G$, for which square-root rates are known in other settings); one accept test per window of time, so that $k$ follows the window; levels with less information (21) in a form that stays Gaussian: done, [26](26_skipping_walls.md).
3. The rate of the round with walls (§22.8), for which only exactness is shown.
4. Capacities as further coordinates of the same Gaussian draw (12 §12.4): a dense border of a few hundred to some thousand columns, one solve each or iterated.

## 22.8 The kink of the form without burning
That form integrates simultaneous charge and release out of the model; what is left is a factor $e^{a|d|}$ per store and step, $d$ charge minus release, $a>0$ (about $1.5\cdot10^{-3}$ per MW for pumped storage at daily steps). It is log-*convex*. In the accept test, all stores and steps at once, it would refuse nearly everything. By Prékopa no log-concave enlargement of the space can have it as a marginal, so an auxiliary variable must allow two sides. This one does:
$$e^{a|d|}=1+\int_0^\infty ae^{as}\,1[\,|d|\ge s\,]\,ds .$$

**Proposition 18.** *Let $\pi\propto e^{-c\cdot x}\prod_ie^{a_i|d_i(x)|}$ on $P$. Per kink, given $x$: $v=Ue^{a|d|}$, $U$ uniform on $(0,1)$. If $v<1$: nothing. Else put the wall $\sigma d\ge s$, $\sigma=\mathrm{sign}\,d$, $s=\frac{\log v}a$. Then a round of §22.2 at $b=0$ for $e^{-c\cdot x}$ on $P$ with these walls as further limits leaves $\pi$ invariant.*

*Proof.* On $\{d>0\}$ take the joint density $e^{-c\cdot x}1_P\,\big(\delta_{\text{none}}+ae^{as}1[0<s\le d]\,ds\big)$, on $\{d<0\}$ the same with $-d$ and $\sigma=-1$. Its marginal is $e^{-c\cdot x}1_P(1+e^{a|d|}-1)$. Given $x$, "none" has probability $e^{-a|d|}=P(v<1)$ and $s$ the density $ae^{as-a|d|}$, that of $\frac{\log v}a$. Given "none" the density in $x$ is $e^{-c\cdot x}1_P$, on *both* sides of $d=0$; given $(\sigma,s)$ it is $e^{-c\cdot x}1_P1[\sigma d\ge s]$. Both are the case of Theorem 16 (1). $\square$

- $d$ changes sign in the rounds without a wall. With $a|d|\ll1$ walls are rare; with $a|d|\gg1$ the two signs are separate lumps, a barrier of the density, not of the method.
- **Tilt:** any fixed $b_0\in[-a,a]$ may go into the linear cost; the rest $e^{a|d|-b_0d}$ is layered with rates $a-b_0$ and $a+b_0$ on the two sides. With $b_0=\pm a$ a step that mostly charges (releases) never meets a wall. $b_0$ is fixed beforehand, not read off the state.
- Walls are drawn fresh each round, after all other moves; their $t$ is fresh, the reflection of §22.3 keeps its memory for the other limits only. What is kept between rounds is always $t$, never $\rho$. Each wall is one more limit that can refuse.
- The same works for every convex piecewise linear exponent, with one layer per breakpoint.
- *Test* (`scripts/check_kink.py`, $d$ uniform on $(-1,1)$ times the kink, against quadrature): $a=0,0.5,2,5$, $k=6,24$, $\alpha=0,0.8$, $b_0=0,1$. Second moment and the mass at $|d|<0.1$ and $|d|>0.9$ agree in all seven runs (28 comparisons, largest deviation 2.7 standard errors, in the run without kink). Accepted 1.00, at $k=6$ 0.93. $\tau$ of $d$: 8, 16, 53, 106 rounds at $a=0,0.5,2,5$.

## 22.9 How many iterations with the cheap matrix?
`scripts/check_cheap_solver.py`: the network of §22.4 without any factor of the year. Exact factors of the steps; conjugate gradients on the store levels, one solve of all steps per iteration; preconditioner one cyclic chain per store. States of the sampler itself, $k=28$ to 32. Median iterations to the relative error $10^{-4}$ / $10^{-6}$ in the energy norm:

| nodes | steps | ample gas everywhere | scarce gas | gas at 1/8 of the nodes only |
|---|---|---|---|---|
| 64 | 16 | 6 / 9 | – | 11 / 15 |
| 256 | 16 | 5 / 8 | 10 / 15 | 16 / 23 |
| 1 024 | 16 | 7 / 10 | 9 / 14 | 19 / 28 to 30 |
| 4 096 | 8 | – | 15 / 22 | 27 / 40 |

| 256 nodes, gas at 1/8 of the nodes | 16 steps | 64 | 128 |
|---|---|---|---|
| stores of 5 steps | 15 / 20 | 25 / 35 | 33 / 49 |
| stores of 20 steps | – | 39 / 51 | 39 / 60 |

(States 4 to 30 rounds after the centre, medians over 4 to 15 rounds.)
- **Growth in $N$:** about 7 to 10 iterations per factor 4. A logarithm fits, $N^{1/4}$ as well. The real 256 nodes needed twice the toy's number (45, 18 §18.1).
- **Growth in $T$** although Prop. 17 has no $T$: more steps contain more bad ones. In 90 % of the steps $K_t\le13$, in the worst 60 to 110; there stores replace each other almost for free, far apart. The bound $\frac12\sqrt{Kp}\ln\frac2\epsilon$ is about 130 for these runs; it contains the worst of all steps, so it rises further with $T$.
- **Joint blocks for the stores of a small region** (`region=W`, all stores in tiles of $W\times W$ nodes, full entries of $F_t$) are the repair. Stores exchange cheaply mostly with their neighbours. Iterations to $10^{-6}$, gas at 1/8 of the nodes, $q$ the factor on $\beta$ of §22.10:

| system, $q$ | one chain per store | tiles of 4 × 4 nodes (4 stores) | 8 × 8 (16 stores) |
|---|---|---|---|
| 256 × 16, $q=1$ | 28 | 15 | **13** |
| 1 024 × 16, 1 | 28 to 30 | 17 | **14** |
| 256 × 128, 1 | 60 | – | **30** |
| 256 × 16, 10 | 53 | 25 | **21** |
| 1 024 × 16, 10 | 46 | – | **30** |
| 256 × 128, 10 | 196 | – | **88** |
| 256 × 16, 100 | 94 | 38 | **24** |
| 1 024 × 16, 100 | – | – | **78** |

  The time per round did not rise. 64 nodes × 256 steps, stores of 60 steps, tiles of 4 × 4: 13 / 19. With tiles there is hardly any growth from 256 to 1 024 nodes at $q=1$. (E53 found that joint blocks do not help when the *followers* stay within two hops; here they are anywhere.)
- **How accurate?** (Formula since 2026-12-25: accepted $\mathrm{erfc}(\varepsilon/2\sqrt{1+\alpha})$, 31 §31.14.) With Prop. 19 an *absolute* error of about 1 in the energy norm is enough, that of one coordinate out of $n$. At 256 nodes: 19 iterations with 16 steps (accepted 0.80; 0.97 with 22), 33 with 64 steps (0.93). At $n=6\cdot10^8$ that is a relative error of $4\cdot10^{-5}$ of the noise: hence the iterations in §22.1. (Prices need more: 23 §23.1.)
- **Skipping walls** (26) saves 5 to 20 % of the iterations: the worst $K_t$ fall, e.g. from 200 to 62 at 256 × 64.
- The logarithm of the test's residual factor keeps a scatter of 0.2 to 0.5 however long one iterates: round-off in the solves of the steps, I think. To watch at larger sizes; one step of refinement would cure it.
- Mean costs agree with those of the exact factor (16 nodes: $-1.6588\cdot10^5$ in both).

## 22.10 Colder temperatures
The excess cost of a typical state is at most $n/\beta$, and near that (23, Prop. 20). Relative to the total cost it does not depend on $N$ and $T$ but on the length of a step: at hourly steps the present $\beta$ is 24 times too warm for the relative gap it gives at daily steps, and a gap of 0.1 to 1 % needs 10 to 100 times more. So: the toy networks at a $\beta$ larger by a factor $q$ (`cold=q`).

**Rounds** (16 nodes × 48 steps, scarce gas, $k=28$, $\alpha=0.8$, three seeds of 1 200 rounds or one of 3 000):

| $q$ | accepted, plain factor | accepted, solves refined | $\tau$: cost | gas | left–right | half years |
|---|---|---|---|---|---|---|
| 1 | 0.98 | 0.98 | 5 to 7 | 5 to 9 | 11 to 16 | 11 to 13 |
| 10 | 0.97 | 0.98 | 4 to 6 | 6 to 10 | 8 to 15 | 12 to 17 |
| 100 | 0.79 to 0.92 | **0.98** | 5 | 9 | 11 | 15 |
| 1 000 | 0 | **0.96** | 7 | 10 | 10 | 13 |

- **The number of rounds does not depend on the temperature**, as far as seen, up to $q=1\,000$. For $b>0$ that is a theorem: the rate in Theorem 16 does not contain the cost at all.
- **What was lost was round-off, and it can be repaired.** A limit at the distance $10^{-8}$ has the weight $10^{16}$ in $M$ and hides the small stiffness of a store's whole level (about $k/E^2$) from the factor. Two things are needed: solve for the *change* $y-x$, and add one or two steps of conjugate gradients in which $M$ is applied as $A^\top WA$, with the factor as preconditioner. Then long years profit too (9 nodes × 1 536 steps: 0.99 accepted). If the factor breaks down altogether: refuse, which is exact, since it depends on $\rho$ only, or shift the diagonal a little and refine.

**Iterations with one chain per store** (256 × 16, gas at 1/8 of the nodes):

| $q$ | to $10^{-4}$ / $10^{-6}$ | $K_t$, median / 90 % |
|---|---|---|
| 1 | 18 / 26 | 1.9 / 11 |
| 10 | 45 / 53 | 1.9 / 150 |
| 100 | 65 / 72 | 5.5 / 3 700 |
| 1 000 | 133 / 178 | 130 / 170 000 |

- **The iterations do depend on it**, at 128 steps even more (60 to 196 from $q=1$ to 10): the stores exchange among each other for nearly nothing while their sum is stiff, and a chain per store does not know the difference. So one chain per store is not enough for colder runs; joint blocks for the stores of a region repair most of it (§22.9).
- Newton steps to the first state: 25, 31, 39, 44. At $q=1\,000$ it needed a warm-up of 12 to 21 rounds besides (§22.5).

## 22.11 What the reflections can gain, and what they cannot
Added 2026-12-24, night. Check: `scripts/check_momentum_gain.py` (one store of 29 §29.10, started from exact draws). Measured and explained by scaling, not proved.

$C$: variance of a slow coordinate $v$ in one Gaussian draw, $R=\mathrm{Var}(v)/C$. Without reflections $\tau\approx2R$ (random walk). $C$ is proportional to $1/k$, so $R$ grows like $k$, the price of a safe accept test.

**Toy, seasonal contrast of one store** (90 steps, 5 full hours of power):

| $k$ | $R$ | $\tau$, $\alpha=0$ | $\tau$ at the best $\alpha$ | best $\alpha$ | $(1-\alpha)\sqrt k$ |
|---|---|---|---|---|---|
| 34 | 140 | 377 | 60 | 0.80 to 0.85 | 0.9 to 1.2 |
| 136 | 585 | (longer than the run shows) | 117 | 0.93 | 0.8 |
| 544 | 2 360 | – | 226 | 0.97 | 0.7 |

- **With the right $\alpha$ the price of $k$ is $\sqrt k$, not $k$:** $\tau\approx c\,R/\sqrt k$, $c$ = 2.3 to 3 at 90 steps, 3 to 4.5 at 365 steps. Best $\alpha\approx1-0.85/\sqrt k$: 0.85 at $k=34$, as used; 0.88 at $k=48$.
- **Why.** For large $k$ a round is one time step of length $1/\sqrt k$ of a motion with velocity in the metric $A^\top U^{-2}A$ and friction $(1-\alpha)\sqrt k$ (formal limit). That motion has relaxation times of its own, set by the polytope alone.
- **Why not more.** The velocity does not live as long as $\alpha$ allows. Correlation of successive steps of the contrast at $k=34$, $\alpha=0.85$, lags 1, 2, 3, 5, 8: 0.69, 0.31, 0.04, −0.17, −0.10, while $\alpha^{\text{lag}}$ is 0.85, 0.72, 0.61, 0.44, 0.27. The store runs into the walls of its present cage after about $\sqrt k/2$ rounds and bounces back. The cage moves only as the other coordinates rearrange. More memory makes it swing, not travel.

**The real 40 nodes show the same** (my reading of the recorded series of H45, H47, H48; $k=32$, $\alpha=0.85$). $R$ from the steps (3.7 times spread²/step², the ratio found on the toy; for the largest store it gives 118 to 192, the measuring session's direct value is 123 and 162):

| store, without pairs in time | steps, correlation at lag 1, 2, 3, 5 | $2R$ | $\tau$, two seeds | $c$ |
|---|---|---|---|---|
| largest pumped store, ample | 0.50, 0.06, −0.06, −0.08 | 270, 240 | 140, 159 | 6, 8 |
| the same, optimal capacities | 0.43, −0.02, −0.07, −0.06 | 350, 380 | 159, 322 | 5, 9 |
| largest reservoir, ample | 0.64, 0.22, −0.03, −0.17 | 220, 250 | 114, 124 | 6, 6 |
| two more reservoirs, ample | 0.61, 0.18, −0.05, −0.15 | 100 to 200 | 28 to 64 | 2 to 4 |

- So the reflections help the large pumped store by a factor 1 to 2 only, the reservoirs by 2 to 5. Its velocity is lost sooner, and the backward steps last longer. No setting of $\alpha$ repairs that.
- *With pairs in time* its steps are ten times larger in variance (ample), but every step is followed by backward ones up to lag 8, so $\tau$ falls only by 4 to 5.

**What it means at $N=T=10\,000$.** $k$ must grow like the logarithm of the number of limits (§22.2): 48 instead of 32 costs a factor 1.2. How the capacity scores of the real grids grow: next section.

### 22.12 Growth on the real grids, with a window that is long enough
*Correction, 2026-12-24.* The first numbers for the capacity scores (25.7, 28.6, 31.8 rounds at 40, 76, 256 nodes and 26.5 at eight times the steps, growth 1.24 in $N$ and 1.03 in $T$, "about 50 rounds at $N=T=10\,000$") sum the correlations over the first 50 rounds only. I had taken them over without checking that. The correlations have a tail beyond it: for the node prices at 256 nodes without pairs 0.12, 0.06, 0.01 at 50, 100, 200 rounds. `scripts/score_window.jl` sums the same recorded scores up to at least five times the resulting time (ample capacities, 90 % quantile over all scores, four runs together; one pair of runs against the other: 1 to 13 %):

| rounds | 40 × 365 | 76 × 365 | 256 × 365 | 40 × 2 920 | growth in $N$ | in $T$ |
|---|---|---|---|---|---|---|
| without pairs in time, window 50 | 26.6 | 29.0 | 33.6 | 25.5 | 1.26 | 0.96 |
| **the same, window long enough** | **37.0** | **40.7** | **52.0** | **30.9** | **1.41** | **0.84** |
| with pairs, window 50 | 15.8 | 16.4 | 26.2 | 14.5 | 1.66 | 0.92 |
| **the same, window long enough** | **16.6** | **17.5** | **32.6** | **15.1** | **1.96** | **0.91** |

- **In $T$ nothing grows. In $N$ the rounds do**, by 1.4 over a factor 6.4. The measuring session's own estimate, made independently: 34, 36, 46 and 33 rounds, growth 1.37 ± 0.13 in $N$, 0.96 ± 0.07 in $T$ (with pairs 1.92 ± 0.13, 0.94 ± 0.06). Continued as a logarithm or as a power of $N$ that is 60 to 80 rounds at 2 810 nodes and 70 to 100 at 10 000, without pairs. *An extrapolation from three points over a factor 11 and 39.* $\sqrt k$ explains 1.05 of the 1.41.
- **With pairs the growth is larger, but its cause is known and harmless: which nodes have a store.** A pair moves energy between two times at the store's own node, so it helps the price of that node. Nodes with a pumped store or a reservoir: 27 of 40, 60 of 76, 94 of 256. Mean node price correlation time at those nodes 15.1, 16.3, 21.0 rounds, at the others 17.2, 20.9, 32.4; without pairs 35.3, 35.9, 45.6 and 31.5, 36.1, 43.3. So the numbers without pairs are the ones to extrapolate, and the numbers with pairs should stay below them.
- **All of this is at one $\beta$ per euro.** Then the ensemble of the larger system is the warmer one relative to its cost: the mean excess cost is about $n/\beta$. At a fixed *relative* distance to the optimum the growth is the same (X25: 34, 33, 46 rounds at 40, 76, 256 nodes, 28.5 at eight times the steps; 30 §30.7).

## 22.13 A floor under the distances
*29 December 2026, 15:01. Proposal 3 of [review 22](reviews/22_less_provable_variants.md), checked and made simpler. Not built; use below.*

**Why.** The weights of the solve are $k\rho_a^2$ with $\rho_a=t_a/u_a$. In $10^8$ limits some distance $u_a$ is always tiny, its weight up to 16 orders above the others, and digits are lost in the factors. Capping weights inside the solver is allowed (it is a preconditioner), but the matrix of the round keeps them.

**The change.** One fixed number $\delta_a>0$ per limit, for instance a thousandth of its distance at a reference centre. It must not move with the state or with the capacities.
- *Step 3:* reflect as before. If the new $t_a>u_a/\delta_a$, this one limit keeps its old $t_a$. (The review wanted the score of the cut-off law. That is not needed.)
- *Pairs and shift:* the wall of limit $a$ stands at $u_a=\delta_at_a$ in place of 0.
- *Step 4 and its test:* unchanged. Limits with $u_a>2\delta_a$ ($k\ge32$) practically never notice anything ($t_a>2$ has probability $e^{-k/2}$).

**Proposition 122.** *Let $G$ be the distribution function of $g$. With these changes every step of Theorem 30 leaves invariant*
$$\pi_\delta(x)\propto e^{-c\cdot x}\prod_ie^{\eta_i|d_i|}\prod_aG\!\big(u_a(x)/\delta_a\big),\qquad t_a\mid x\sim g\ \text{cut off at}\ u_a(x)/\delta_a .$$
*The price formulas of [23](23_prices.md) stay as they are and give the prices of this law. After a round all weights are at most $k/\delta_a^2$.*

*Proof.* The joint law is $\pi(x)\prod_ag(t_a)1[t_a\le u_a(x)/\delta_a]$; integrating $t$ gives $\pi_\delta$. *Given $t$* the density of $x$ is that of $\pi$ on the smaller polytope $u_a\ge\delta_at_a$: steps 1 and 2. *Given $x$* the $t_a$ are independent, each with $g$ on an interval. The reflection $z\to-\alpha z+\sqrt{1-\alpha^2}\xi$ is reversible for the normal law ($\varphi(z)K(z,z')$ has the exponent $-(z^2+z'^2+2\alpha zz')/2(1-\alpha^2)$, symmetric), so refusing every move out of the interval leaves the cut law invariant: step 3. *In the variables $(x,\rho)$* the new factor is $1[\rho_a\le1/\delta_a]$. It contains no $x$, step 4 keeps $\rho$: nothing in its proof changes. The capacities enter through $u_a$ only, and the factor does not contain them either, so the derivative of the joint density by a capacity at fixed $\rho$ is the old one. $\square$

The walls of the kinks keep their free $t$, or get a floor too: then $e^{\eta|d|}$ becomes $1+\mathbb E\,[e^{\eta(|d|-\delta t)}-1]_+$, the same kink moved by about $\delta$.

**How far is this law from the flat one?** $\prod G(u_a/\delta_a)$ is the average of the flat laws whose limits are moved inwards by $\delta_at_a$, $t_a$ independent with mean about 1 and variance $1/k$. Give every constant $\delta_a\mathbb Et$ back, then the mean shift is 0 and what is left is of second order: with $Z$ the integral of the flat law and $\lambda_a=\partial\log Z/\partial a_{a0}$ the price of limit $a$,
$$\log Z_\delta-\log Z\approx\frac1{2k}\sum_a\delta_a^2\Big(\frac{\partial\lambda_a}{\partial a_{a0}}+\lambda_a^2\Big).$$
At the centre distance times price is 1, so $\delta_a\lambda_a\approx\eta$ for $\delta_a=\eta\times$ distance. The part with $\lambda_a^2$ moves the force on a capacity by about $\frac{\eta}{k}\delta_a$ times the curvature in that capacity: in units of the force's own spread $\frac{\eta^2}k\cdot\frac{\text{distance}}{\text{width of the capacity}}$, some $10^{-5}$ at $\eta=10^{-3}$ and a distance of a thousand widths. *[estimate, second order only; not a bound]* The other part is of the same kind. An original limit may then be passed, by less than $\eta$ times its distance.

**Test** (`scripts/check_round_exact.py`, cases 6 to 8: the plane, four limits, one kink, $\delta$ a tenth to a third of the length, $k=20$, $\alpha=0.85$, solver stopped after two steps, 100 000 chains): six moments within 1.2 standard errors of the quadrature of $\pi_\delta$. Without the refusal in step 3 they are off by 7 to 169, against the flat law by 3 to 333. So the test sees what it should.

**Use.** It bounds the weights and cures one thing seen on the full grid: a chain held up for 11 of 24 rounds by one limit of one battery (docs/gpu_sampler.md, H98). It does not promise fewer iterations: there the slow directions are many stores swapping energy, not limits that are too close. *So: keep it ready, build it when lost digits or such a limit stop a run.* With rounds in a tenth of the capacity steps (X58) the time at stake is small.
