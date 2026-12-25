# 31. Crowding: how many limits move together

2026-12-25. Problem A (rounds at $b=0$) from a new side. Occasion: the agreed order of work, proof of mixing first. Checks: `scripts/check_crowding_toys.py` (exact, small), `scripts/check_crowding.jl` (saved runs of the real system). *Proofs not refereed yet.*

## In short
- A round is slow for one reason only: **many limits report the same thing.** Let every limit reveal its room bit by bit. What a function of the state loses on the way is bounded by one number, the largest eigenvalue $\Lambda$ of the correlations *between the limits*. **Theorem 35:** at most $e\,k\Lambda$ rounds, with the flat density. Neither the number of limits nor the network appears, only $\Lambda$. The other way round, a large $\Lambda$ forces many rounds.
- **A single flat limit costs $\pi$, not infinity.** That is why hard walls are no obstacle.
- **Theorem 36:** any number of units of any size and cost under *one balance*: $\Lambda\le34$, for all sizes. The first bound of this kind for one step without conditions on costs (06, Theorem 5 had some).
- **Theorem 37:** the same for lines in a tree, and for *one store with any prices and any number of units per step*, if level limits speak more quietly: by the factor of how many steps a stored MWh stays.
- **On the real system the number tells slow from fast.** It is computed from variances alone and orders the measured relaxation times: 0.7 → 14 to 36 rounds, around 5 → 80 to 140, 25 to 200 → 400 to 1 100. It finds by itself, without names, the one direction for which the sampler has a separate draw (the shift of a reservoir: 230).
- **It found something the capacity scores do not show:** hydrogen levels slow down with finer time steps, at daily steps 120 rounds, at 3 hours 300 to 860. The cure exists, is exact and knows no names: skip implied level limits ([26](26_skipping_walls.md)), 860 → 44 rounds.
- *Open:* meshed grids and several stores together (reduced to a question about responses, §31.3); worst tilts against typical ones; kinks.

## 31.1 Information that arrives gradually
$\pi\propto e^{-V}1_P$, $V$ convex, $P=\{u_a(x)\ge0,\ a=1..m\}$ without lines. Given $x$, let $r_a(s)$, $s\ge0$, be independent Gamma processes: $r_a(s)\sim\mathrm{Gamma}(s,\text{rate }u_a(x))$, jumps of size $z$ at rate $e^{-zu_a}dz/z$. At $s=k$ this is the variable of a round (08 §8.3). The law of $x$ given $r(s)=r$ is
$$\pi_{s,r}\propto\pi\prod_au_a^s\,e^{-r_au_a}.$$
**Crowding operator** of a law, on functions of mean 0:
$$\langle f,Kf\rangle=\sum_a\int_0^\infty\frac{dz}z\,\frac{\mathrm{Cov}(f,e^{-zu_a})^2}{\mathbb E\,e^{-zu_a}}.$$
$K_{s,r}$ for $\pi_{s,r}$, $K_0$ for $\pi$. $c_*$: the best constant in $\mathrm{Var}f\le c_*\,\mathbb E\nabla f^\top G^{-1}\nabla f$, $G=\sum a_aa_a^\top/u_a^2$.

**Theorem 35.** *Let $\|K_{s,r}\|\le\Lambda$ for $s\le1/\Lambda$ and almost all $r$. Then for $k\ge1/\Lambda$*
$$\mathbb E\,\mathrm{Var}(f\,|\,r(k))\ \ge\ \frac{\mathrm{Var}f}{e\,k\Lambda}\quad\text{for all }f,\qquad\text{and}\qquad\|K_0\|\le c_*\le e\Lambda .$$
*So a round relaxes in at most $ek\Lambda$ rounds, and Theorem 16 (2) applies with $c_*\le e\Lambda$.*

*Proof.* (a) $M_s=\mathbb E[f|r(s)]$ is a martingale. A jump $z$ at limit $a$ comes, given the past, at rate $\mathbb E_s[e^{-zu_a}]dz/z$ and changes the mean of $f$ by $\mathrm{Cov}_s(f,e^{-zu_a})/\mathbb E_se^{-zu_a}$; between jumps $M$ has no martingale part. So $\frac d{ds}\mathbb E\,\mathrm{Var}(f|r(s))=-\mathbb E\langle f,K_{s,r}f\rangle$.
(b) *Always $\|K_{s,r}\|\le1/s$.* $K=AA^*$ with $Ah=\sum_a\int\frac{dz}z\,h_a(z)\,\frac{e^{-zu_a}-\mathbb E}{\sqrt{\mathbb E e^{-zu_a}}}$. For $F=Ah$, $\nabla F=\sum_a\frac{\gamma_a}{u_a}a_a$ with $\gamma_a^2\le\int\frac{dz}z\frac{h_a^2e^{-zu_a}}{\mathbb Ee^{-zu_a}}$ (Cauchy and Schwarz, $\int u_a^2ze^{-zu_a}dz=1$). So $\nabla F^\top G^{-1}\nabla F\le\sum\gamma_a^2$, of mean at most $|h|^2$. The potential of $\pi_{s,r}$ has a Hessian $\ge sG$; Brascamp and Lieb: $\mathrm{Var}F\le|h|^2/s$. With $c_*$ in place of $1/s$: $\|K_0\|\le c_*$.
(c) By (a), (b): $\mathbb E\mathrm{Var}(f|r(k))\ge\exp\big(-\int_0^k\min(\Lambda,\frac1s)ds\big)\mathrm{Var}f$, and the integral is $1+\ln k\Lambda$.
(d) Brascamp and Lieb for $\pi_{k,r}$: $\mathbb E\mathrm{Var}(f|r(k))\le\frac1k\mathbb E\nabla f^\top G^{-1}\nabla f$. With (c): $c_*\le e\Lambda$. $\square$

- *Kind of argument:* spectral independence (Anari, Liu, Oveis Gharan 2020) and localisation (Chen, Eldan 2022), from memory, with limits in place of spins and Gamma jumps in place of pinnings. As there, correlations need not be small, only *summable*: $\Lambda$ may be 10 or 100.
- **One flat limit.** Near $u=0$ with density $u^s$, $K$ has the kernel $(u+v)^{-1-s}$, norm $B(\frac{1+s}2,\frac{1+s}2)$: at $s=0$ Hilbert's $\pi$, at $s=1$ it is 1. Computed on a finite grid: 2.8, 1.0.
- **Lower bound, from variances only.** $y_a=u_a/\mathbb Eu_a$, $\lambda$ the largest eigenvalue of $\mathrm{Cov}(y)$: $c_*\ge\lambda/2$, and a round of shape $k$ needs at least $k\lambda/2$ rounds. *Proof:* $F=\sum c_ay_a$, $\mathrm{Var}F=\lambda|c|^2$, $\nabla F^\top G^{-1}\nabla F\le\sum c_a^2y_a^2$, and $\mathbb Ey_a^2\le2$ for a log-concave room; then (d). $\square$ I call $\lambda$ the **crowding number**. For a Gaussian the nonlinear functions add nothing to the correlations of the linear ones; for our laws $\Lambda\approx\lambda$ up to a constant is a conjecture.
- **Tilts that hardly ever occur do no harm.** If $\|K_{s,r(s)}\|\le\Lambda$ for all $s\le1/\Lambda$ except with probability $q$, then for $|f|\le1$: $\mathbb E\mathrm{Var}(f|r(k))\ge\frac1{k\Lambda}\big(\frac1e\mathrm{Var}f-q\big)$. (Stop at the first violation.) Enough for starts that are not too special.

**With a separate exact draw.** Let $\Pi$ be the mean over the draw (for a shift: over all shifts of the level path). If $\|\Pi K_{s,r}\Pi\|\le\frac12\Lambda'$ and $\|K_{s,r}\|\le\frac12B$ for $s\le1/\Lambda'$, then
$$\mathrm{Var}f\le e\,k\Lambda'\;\mathbb E\mathrm{Var}(f|r(k))+(e-1)\frac B{\Lambda'}\;\mathbb E\mathrm{Var}(f|\text{all but the draw}).$$
*Proof.* $K\le2\Pi K\Pi+2(1-\Pi)K(1-\Pi)\le\Lambda'+B(1-\Pi)$, and $\mathbb E\,\mathbb E_s\mathrm{Var}_s(f|\cdot)\le\mathbb E\mathrm{Var}(f|\cdot)$, since more is known. Then as in (c). $\square$ So a crowded direction with a draw of its own costs no rounds as long as $B\le k\Lambda'^2$. What counts is the crowding number of the rooms *averaged over the draw*.

## 31.2 From limits to units
Group the limits by the quantity $x_i$ they bound (output of a unit, flow of a line, level): at most one lower and one upper limit each.

**Lemma.** *For one quantity with a log-concave law, $\|K_i\|\le h=\frac8{\ln^22}=16.7$. If $\mathrm{Var}\sum_i\varphi_i(x_i)\le\Gamma\sum_i\mathrm{Var}\,\varphi_i(x_i)$ for all functions $\varphi_i$, then $\|K\|\le\Gamma h$.*

*Proof.* 21, Lemma 3 is by duality $\mathrm{Var}\varphi\le\frac4{\ln^22}\mathbb E\,\mathrm{dist}^2\varphi'^2$, dist to the nearer end of the support, at most both rooms. As in (b), $\mathrm{dist}^2F'^2\le(|\gamma_1|+|\gamma_2|)^2\le2(\gamma_1^2+\gamma_2^2)$. For all: $Ah=\sum A_ih_i$, $A_ih_i$ a function of $x_i$. $\square$ (Computed norm for one quantity with two limits: 2.8 to 2.9, so $h$ is five times too large.)

## 31.3 Responses
Let $R_{ij}$ be the largest rate at which the law of $x_i$ given $x_j=y$ moves with $y$ (transport distance per MW): **if $j$ is moved by one MW, how many MW does $i$ move?**

**Theorem 36.** *(1) $\Gamma\le1+\rho(R)$, $\rho$ the spectral radius of $R$ without its diagonal. (2) For units with independent log-concave laws under one balance $\sum_ix_i=D$: $\Gamma\le2$. So for one balance with any capacities, linear or convex costs and any number of units $\Lambda\le2h$, $c_*\le91$.*

*Proof.* (1) $(T\varphi)_j=\sum_{i\ne j}\mathbb E[\varphi_i(x_i)|x_j]$ is self-adjoint on $\bigoplus L^2_0(x_i)$, and $\mathrm{Var}\sum\varphi_i=\langle\varphi,(1+T)\varphi\rangle$. For Lipschitz constants $\ell_i$ of the $\varphi_i$, $T\varphi$ has at most $\sum_iR_{ij}\ell_i$. So $T^n\varphi$ grows at most like $\rho(R)^n$ in a weighted maximum of these constants, which bounds the $L^2$ norm ($x$ bounded). Lipschitz functions are dense and $T$ is self-adjoint: $\|T\|\le\rho(R)$. (2) Given $x_j=y$ the others have the sum $D-y$. For log-concave laws each $x_i$ is stochastically increasing in the sum (Efron 1965), so when the sum falls by one MW there is a transport with rates $\tau_i\ge0$, $\sum\tau_i=1$. The step in (1) gives $\sum_i\mathbb E[\tau_i\ell_i]\le\max\ell_i$. The laws $\pi_{s,r}$ are of the same kind (each limit contains one unit), so Theorem 35 applies with every $r$. $\square$

- *Computed* (2 to 20 units, random sizes and costs, exact): largest $\Gamma$ 2.000, 2.000, 2.000, 2.000, 1.875.
- The proof needs no sign or order of the costs and no partner that is always free. It is where the balance enters: *one MW more here is exactly one MW less elsewhere, in total.*

**Theorem 37 (trees).** *Units at the nodes of a tree of lines, a balance per node, all laws of units and lines log-concave. $\ell$: the largest mean number of lines that one MW passes until units take it up, over all $s\le1/\Lambda$, $r$ and starting points. Let the limits of the lines have Gamma variables of shape $\theta k$. Then*
$$\Lambda\le h\,\max\big(3,\ \theta(1+4\ell)\big).$$
*Proof.* Condition on $x_j=y$. At the next node the extra MW is split among units and lines with rates $\tau\ge0$, $\sum\tau=1$ (Efron again: what lies beyond a line enters as a log-concave function of its flow, by Prékopa), and so on outwards. So a unit moves the others by 1 in total and the lines by $\ell$; a line, with two sides, by 2 and $2\ell$. Now $\|K\|\le\|\kappa^{1/2}(1+T)\kappa^{1/2}\|\le\rho(\kappa(1+T))$ with $\kappa=h$ for units, $\theta h$ for lines. Allow the functions of lines a Lipschitz constant $1/\ell$, those of units 1: the row of a unit gives $h(1+1+1)$, that of a line $\theta h(1+2\ell+2\ell)$. (With $\theta$, Theorem 35 reads the same with $\theta_a$ before each limit in $K$ and $G$.) $\square$

**One store is a tree.** Per step a node of the grid, with all units of the step, and a node of the store; between them a line with the store's power as its flow; from store node to store node a line with the level as its flow. $\ell$: the number of steps that a MWh put into the store stays there, in the mean. A MWh passes at most two power lines, which keep full strength. The same count with three classes (units and power 1, levels $1/\ell$) gives rows $5h$, $5h$ and $\theta h(1+6\ell)$: $\ \Lambda\le h\max(5,\theta(1+6\ell))$. So:
- *One store, any number of units per step, any prices, first and last level free or given:* with level limits weakened to $\theta=\frac1{1+6\ell}$ the rounds do not depend on the length of the year, the size of the store or the number of units. $\ell\le T$ always. This extends Theorem 15 (flat price, free ends).
- *With all level limits at full strength* the bound is $h\max(5,1+6\ell)$: rounds in proportion to the time a MWh stays. Exact on small stores ($\|K_0\|$; flat price; $E$ in steps of full power): 2.1, 4.4, 7.4 at $E=2,4,6$ with $\ell=1.7,7,15$, and 1.2 to 1.5 at every $E$ once weakened.
- *Not covered:* the cyclic year (one loop), charging losses (the kink).

**Meshed grids, several stores, Kirchhoff's voltage law:** Theorem 36 (1) holds for every system. What is missing is a bound on $\rho(R)$: if one MW is moved, how many MW move in total, each weighted by how close its limit is? Congested lines and marginal units count, idle ones do not. The proof for trees fails there because responses need not have one sign.

## 31.4 Measured on the real system
Crowding number $\lambda$ of the levels of one store over the year, from saved states of two independent runs; the direction is found on one run and judged on the other. $\tau$: relaxation of exactly this direction, in rounds.

**40 nodes × 365, near-optimal capacities (H60)**

| | $\lambda$ median, largest | after averaging over the shift |
|---|---|---|
| reservoirs (24) | 74, **234** | 1.4, 3.9 |
| hydrogen (40) | 4.1, 8.0 | 4.1, 8.0 |
| pumped storage (25) | 0.7, 1.3 | same |
| batteries (40) | 0.7, 0.9 | same |
| all limits of one step, median over steps, largest | 3.0, 7.8 | |

- **256 nodes** (H60): after the shift 1.4, 6.4 / 3.9, 8.2 / 0.8, 5.4 / 0.7, 0.9; one step 1.9, 3.8 (every 8th step). *No growth with the grid.* Judged values are lower bounds, and noise takes more of them at 256 nodes; the raw values of all limits together (2 800) are noise and say nothing.
- **It orders the relaxation times** (stores of H60 in six groups by $\lambda$): 0.7 → 14 rounds, 0.8 → 15, 0.9 to 2.9 → 49, 3 to 4 → 59, 4 to 8 → 77. Within one kind of store the logarithms of $\lambda$ and $\tau$ correlate at 0.6 to 0.9 (pumped storage, reservoirs) and 0.4 to 0.7 (hydrogen), over all runs looked at; batteries all have the same $\lambda$.
- The reflections ($\alpha=0.85$) are not in the theorem. They can shorten the lower bound by up to $\frac{1+\alpha}{1-\alpha}=12$.

**Finer time steps** (40 nodes, ample capacities, no pairs, hydrogen, medians over 40 stores)

| run | steps, coldness | level limits | $\lambda$ | $\tau$ in rounds |
|---|---|---|---|---|
| H45 | 365, 1 | all | 5.2 | 120 |
| H51 | 2 920, 8 (same per coordinate) | all | 24 | 300 |
| H45 | 2 920, 1 | all | 45 (run too short) | 860 |
| H47 | 2 920, 1 | **implied ones skipped** (26) | 120 | **44** |

And at capacities of H39: daily, without pairs 117, with random pairs in time at most 10 (the spacing of the states); 3 hours with pairs 13.

- *Predictions before the data:* $\lambda$ stays at 5 to 13 from daily to 3-hour steps at the same coldness per coordinate: **wrong** (24, largest 65). I had expected the thermal spread of a level to shrink as fast as the number of steps grows; at a flat price nothing but the store's size bounds it. $\tau$ at least 175 rounds in H45 at 3 hours: right (860). $\lambda$ equal in H45 and H47: not seen, 45 against 120; a run of six relaxation times does not see the whole spread.
- **So "no growth in $T$" (30 §30.4) holds for the capacity scores, not for the levels of hydrogen.** These stores are small here (3 to 40 MW per node), so the scores do not notice. In a system that leans on hydrogen they would.
- *Mistakes on the way, for the record:* I first compared runs of different temperature (H51 is 8 times colder than H48) and of different capacities; both comparisons were discarded.

## 31.5 What follows
1. **A way to find missing moves that knows no unit types** (30 §30.11). Compute $\lambda$ per store, per step, for any group of limits. Where it is far above the rest, the rounds are slow, and its eigenvector says in which direction. Then either draw that direction separately or let those limits speak less. The shift of reservoirs would have been found this way.
2. **At hourly steps skip implied level limits.** The rule of 26 is exact, makes no use of names, and does to the real system what Theorem 37 asks for. It was put aside because it gained only 1.9 on the slowest store and nothing on the capacity scores at 3 hours (30 rounds instead of 26), for 1.3 times the time per round (E65). For the levels of hydrogen it gains 20; those of pumped storage took 67 rounds instead of 44. The random pairs in time do as well but are balanced by gas, a name.
3. **Next in theory:** (i) referee; (ii) responses on a mesh: total travel weighted by closeness, first for lossless networks without voltage law; (iii) typical instead of worst tilts for a store; (iv) the loop of the cyclic year; (v) $\Lambda\le C\lambda$ for log-concave laws.
