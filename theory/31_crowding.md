# 31. Crowding: how many limits move together

2026-12-25. Problem A (rounds at $b=0$) from a new side. Occasion: the agreed order of work, proof of mixing first. Checks: `scripts/check_crowding_toys.py` (exact, small), `scripts/check_crowding.jl` (saved runs of the real system). *Refereed the same day ([reviews/11](reviews/11_crowding.md)): Theorems 35 to 37 are correct with their constants; several conclusions around them were wrong and are corrected here.*

## In short
- A round is slow for one reason only: **many limits report the same thing.** Let every limit reveal its room bit by bit. What a function of the state loses on the way is bounded by one number, the largest eigenvalue $\Lambda$ of the correlations *between the limits*. **Theorem 35:** at most $e\,k\Lambda$ rounds, with the flat density. Neither the number of limits nor the network appears, only $\Lambda$, the worst case over *tilted* laws. The bound can be too large by a factor $T$ (§31.1): a small $\Lambda$ proves speed, a large one proves nothing.
- **What is measured below is another number,** the crowding number $\lambda$, from variances of the actual law. It proves slowness: at least $k\lambda/2$ plain rounds. It does not prove speed.
- **A single flat limit costs $\pi$, not infinity.** That is why hard walls are no obstacle.
- **Theorem 36:** any number of units of any size and cost under *one balance*: $\Lambda\le34$, for all sizes. The first bound of this kind for one step without conditions on costs (06, Theorem 5 had some).
- **Theorem 37:** the same for lines in a tree with limits that speak more quietly, and for *one store with any prices, any size, any length of the year and any number of units per step*, if the level limits get no variable at all: $\Lambda\le67$. This counts rounds with an exact second step.
- **On the real system the number tells slow from fast.** It is computed from variances alone and orders the measured relaxation times: 0.7 → 14 to 36 rounds, around 5 → 80 to 140, 25 to 200 → 400 to 1 100. It finds by itself, without names, the one direction for which the sampler has a separate draw (the shift of a reservoir: 230).
- **It found something the capacity scores do not show:** hydrogen levels slow down with finer time steps, at daily steps 120 rounds, at 3 hours 300 to 860. The cure exists, is exact and knows no names: skip implied level limits ([26](26_skipping_walls.md)), 860 → 44 rounds.
- **Leaving out what practically never happens** (§31.6, refereed): for bounded functions, with idle limits cut, the norm at the actual law is bounded up to logarithms by the crowding number and by *how many limits bind together*, and an idle limit counts by its closeness only. For a full theorem one step is missing, a conjecture: that the norm hardly grows under the tilts that occur. For one store it falls. On the real runs no common binding is seen above the noise (3 at 40 nodes, 6 at 256), except that of reservoirs through their shift (307, 317), which has a draw of its own.
- **On a grid with loops the crowding number can grow like $N$** (§31.7): with the voltage law, equal costs and lines far from their limits; there is a formula. Without the voltage law that of the longest waves stays below 1 up to 576 nodes (measured). On our grids of 40, 256 and 1 730 nodes the formula gives 0.2 to 1.6, no growth.
- **Without tilts and without the conjecture** (§31.8, refereed): with linear costs and the theorem of Kannan, Lovász and Simonovits the law splits in *one* step into Gaussians cut by the limits, at the price of the factor $\lambda\delta^{-2}$; there only the limits near at the same moment matter (room below $\delta$ of its mean), and it suffices that they fall into small, weakly coupled groups (**Theorems 41, 43**). The bound is $k\lambda\ell/(\eta\delta^2)$ up to logarithms; it is small *if* these numbers are, which is shown for no large system. In seven states of a whole year at 40 nodes the groups are the kink of one node (at most 8 limits) and, in two of them, one reservoir that stays near empty for weeks (24, 125).
- **The whole year and grid together are no more crowded than their worst step or store** (§31.9): 4 to 6 at 40 nodes, 4 to 9 at 256, except for seasonal motions (reservoirs 194; the rest at most about 17 at 40 nodes, not settled at 256). Only limits *with a variable* count; with thinned levels the largest reservoir falls from about 235 to 22 (counted, §31.10).
- **Long spells and finer steps** (§31.10): in a group only limits with a variable count (**Lemma 44**), 6 and 8 instead of 24 and 125. If levels get variables at a fixed distance in hours, finer steps add nothing to the bound from the levels.
- **The rule the sampler uses is inside the theorem** (§31.11, refereed twice): a limit counts by how often the rule names it (**Theorems 45, 47**, Lemmas 46, 48). Counted with the implemented rule at 40 nodes, judged on a second run: crowding number of the worst reservoir 234 → 0.9, of the worst hydrogen store 8.0 → 1.2; pumped storage and batteries as before, about 1. Year and grid together: at least about 4 in every band of time scales and 8 at the worst single step, there from the dump limits (judged values are lower bounds; one run alone gives up to 8 and 28). At most 8 limits really named in a group, 7 in the spell with 125.
- **A store's levels never crowd** (§31.16, Theorem 53, Lemma 54, not refereed): with weights that follow the store's own random motion the crowding number of its levels is bounded by a constant, for any prices, size, length of the year, time step and number of units at its node (computed: at most 1.5 in 56 cases, 2.5 in a search for the worst), and with the same weights the far limits count at most logarithms. For one store only the near limits in long spells are left of the conditions of Theorem 47.
- **Tiny rooms cost no digits** (§31.17, Lemma 55): the few limits that act as equations come into a step's matrix as an exact small correction, a sum of positive parts. It cures the solve that broke off in H68 (400 iterations without result → 147) and would replace the dense answers of such steps.
- **One store without groups and rare states** (§31.18, Props. 56, 57, not refereed): followed along the year, the bound for one store is $k$ times one number per scale, whatever the near limits in long spells do. The number can be computed for any price series in seconds; it was at most 9.3 in all cases tried (on a grid of 20 cells per step's power; it grows slowly with the grid), at every size and length, but that it is bounded for *all* prices is not proved. It also gives the first numbers for stores with losses, up to moderate strength.
- **Several stores on a grid** (§31.19, Props. 58, 59, Lemma 60, not refereed): along the year there is an exact balance for any number of stores and any grid, in which nothing multiplies up from step to step. The second half, that the limits are paid out of this balance, holds for the flat law without obtuse angles and fails step by step when the future fixes a level sharply. A conjecture for the whole year at once, with a free metric, was refuted the next day by one store; the form with the covariance of the law is open.
- **The missing half in a better metric** (§31.23, Props. 63, 64, not refereed): in a metric that fades at the walls there are no wall terms, at any angle, and linear costs drop out. The bound becomes a constant of about 8 times a crowding number in the *local* metric, if an inequality in one variable holds. Missing: that inequality for our systems, and the rare states. *Simpler, the same day (Lemma 65, Prop. 66):* no curvature and no crowding number, one computable condition per limit and state, refereed. It gives the sharp 4 for the flat law on intervals, simplices and their products in every dimension, explicit bounds for any polygon tried, but far too large ones where walls are almost parallel. *For a store* (§31.24, Prop. 67): with a limit's own speed as multiplier, almost parallel neighbours drop out; with weights that follow the store's scale everything needed is independent of the store's size at typical states. At rare corners (from full to empty in exactly $k$ steps at full power) it fails; §31.25, Prop. 68 cures them: the multiplier must move a limit's *share* of the balance, not its room. Proved for one such run of any length (flat law, at the corner itself), computed for chains of them. §31.26: with shares taken over all nearly saturated stretches the constant for a *whole* store is at most about 27 at every state found, for stores of 3 to 40 steps, and does not grow; without it is $10^7$. A search, not a proof. §31.27: the gap of the operator behind it follows from the crowding number and the local constants *of all limits*, for any system, given the theorem of Kannan, Lovász and Simonovits (**Prop. 69**; useful where no store is large); for one store at flat prices in an endless year, at least 4 steps of full power in size, it is bounded at every size and length (**Prop. 70**, proved), and with weights at the store's own pace nothing crowds at any state (**Lemma 71**, proved).
- **The condition at states of the real runs** (§31.28, Props. 73, 75, Lemma 74, refereed, [reviews/16](reviews/16_local_constant.md)): at seven states every limit, up to 10 million per state, has a multiplier whose value at $1/\eta=20$ is at most 7.7. *Corrected 2026-12-27: this is not yet the constant of a bound.* The multiplier and its factor were chosen at each state by itself, and the sum over the limits, the explained parts and the passage from one choice to the next are not included. The simple multiplier fails at nearly parallel limits of one node's dump and at prices.
- **One matrix inequality per state** (§31.29, **Prop. 81**, not refereed) replaces all of that: one fixed formula and one factor for all limits, no sets, no crowding factor, and bad limits are set off against good neighbours exactly. *Computed so* ($\alpha=4$, $1/\eta=16$): 200 and 32 at 40 nodes with daily steps, 104 and 42 with 3-hourly ones, 295 and 137 at 256 nodes. So with the simplest formula it grows with the grid at these states, and it is much larger than what a choice at each state gave. At the corners of small systems the inequality holds with fixed formulas: one formula covers a node with up to 5 lossy stores, a store run from full to empty and chains of runs. **It fails at two almost parallel walls that cross** (7, 55, 207 at slopes 0.1, 0.01, 0.001), and neighbouring levels of a large store are such walls. There the inequality itself, tested directly in the plane, shows nothing above 4 to 6.4, or about 4 per limit where several almost coincide (lower bounds). So the formulas fail and probably not the theorem.
- **Two almost parallel walls** (§31.30, **Prop. 82**, proved, not refereed): the averaged inequality holds there with a constant that depends on neither the slope nor the stiffness of the rest (200; computed about 3.5). A near limit counts as two dimensions in this metric, and Hardy's inequality in three dimensions does the rest. **Any number of near limits that are independent** (§31.31, **Prop. 84**, proved, not refereed): the same, with a constant that contains their number and one number for how stiffly they are tied, no slope and no size. **Limits far apart do not add up** (§31.32, **Prop. 85**, proved, not refereed): only limits whose directions move one same limit do. For the near levels of one store, any size and any length of the year, next to changes with room $\delta$: $16+64/\delta$, without weights. **At full power next to the limit** (§31.33, **Prop. 88**, proved, not refereed) the constant is a number plus $\ln E$, any length of the year, unless the run touches the limit again or reaches the other one. **Any system, with costs** (§31.34, **Prop. 89**, proved, not refereed): the same for every limit that can move without touching limits nearer than a multiple of its own room; and limits tied by exactly one relation (**Prop. 90**), such as a store that runs from full to empty in any number of steps. **One direction per limit is enough** (§31.35, **Prop. 91**, proved, refereed, [reviews/17](reviews/17_one_direction.md)): a limit that is not redundant at a corner can be lowered alone, however many ties there are; so every exact corner is settled, and **one store completely** (**Theorem 92**): every limit, every state, any length of the year, $A$ a number, $B\sim\ln E$. **On a grid over a year** (§31.36, **Theorem 93**): links, units, stores that can charge, shedding and dump at every node: constants that contain neither the number of nodes nor of steps, the hours of storage per step only as a logarithm, but are astronomical. *The first version was wrong in one step* (it grew with the hours of storage, [reviews/17](reviews/17_one_direction.md)); its replacement is refereed too ([reviews/18](reviews/18_new_steps.md)). **For this class the crowding number decides about growth** (§31.38, **Theorem 96**, refereed): it bounds the relaxation constant from both sides, up to local constants and a logarithm. **With the voltage law** (§31.37, **Theorem 94**, refereed and repaired) the constants also contain the size of the largest group of nodes joined by lines at their limits: at most 10, 10, 14 nodes at saved states of our grids, but not bounded over all states that are possible. Missing: a way to give rare large groups less weight, reservoirs without pumps, the limits of the capacities themselves, a bound of $\lambda$.
- **What prices can do** (§31.28, Lemmas 76, 79, Props. 77, 78, 80, refereed): a price is at most one over the mean room of its limit, for any system, and a room far beyond its price is exponentially rare. Over all limits, price times mean room adds up to exactly the number of dimensions. Pushes minus prices, relative to the limit's own room, have mean zero over all states, and their mean square is an explicit formula. *Open:* that their sum is rarely large; several neighbours at once.
- **It does not grow with the grid** (§31.39, measured): summed over blocks from one node and one step to the whole grid and year, the crowding stays at 2 to 3.5 without levels and at 3 to 6 with all levels but reservoirs, at 40, 256 and 1 730 nodes; reservoirs about 220 each at every size. By Theorem 96 (§31.38) growth of the rounds would have to show here. A first evaluation showed strong growth; it was an error of the evaluation, found and explained there.
- **Units, shedding and dump cannot crowd** (§31.40, **Theorem 98**, refereed, [reviews/19](reviews/19_reverse_rule.md)): on every network of links and stores, any size, year and costs, two of them never rise together, so their crowding number is at most 2 per limit used, and $\Lambda\le34$ if only their limits get a variable. Fixed capacities, without voltage law and losses. What can grow there is the part of links and stores only.
- **With losses and conversion** (§31.43, Theorem 104, not refereed): units, shedding and dump still cannot crowd where the links form a tree, for example one region with one lossy store. Rings are open; 18 million exact small cases found no violation, and it holds where an extra MW does not drive a circle through both halves of the ring (Props. 108, 109: with an explicit remainder). That a MW travels a simple path fails with losses.
- **Links and stores: crowding is at most the number of limits that a MWh passes on its way** through lines and time, each counted by its closeness (§31.42, Theorems 101 to 103, refereed, [reviews/20](reviews/20_way_length.md)), on every such network. One MW more somewhere moves the flows along simple paths only. Nodes, steps and costs do not enter by themselves. It fits that hydrogen slows down with finer steps and that skipping implied levels helps. With Theorem 96 growth of the rounds becomes the question how far a MWh travels; whether local data bound that is open.
- *Open:* the seasonal part at 256 nodes; how rare states without small groups are; what finer time steps do to the groups; free loops.
- **Solves stopped early** (§31.14, Prop. 50): with fixed coefficients an *absolute* error of one over the logarithm of the rounds costs a factor 2, at any size. The refusals they cause follow a formula, $\mathrm{erfc}(\varepsilon/2\sqrt{1+\alpha})$; per accepted round about one refusal in ten is the cheapest tolerance; with reflections it should be less, since a refusal turns the motion back.
- **Reflections, shifts and all other exact moves** (§31.15, Prop. 51): with one plain round in 50 the bound, 200 times larger, holds for the whole sampler, whatever the other rounds do; in a toy that costs a few per cent. For linear costs only: *kinks of the cost that are not convex (stores with losses, without burning) are open*, since the plain round has them too.
- **Next place for the same rule** (§31.13): the $2^s$ dump limits of a node. Skipping the implied ones lowers the worst single step from 7.9 to 2.6 and the bands from about 4 to below 2 (judged, 40 nodes, weights as really named; with the weights for which far limits are proved harmless the seasonal band stays at 3.3). $M$ and the near branches per node stay small; the groups and $\eta$ were not counted with this rule. In a toy the dump relaxes twice as fast (X35).
- **Refusals do not spoil it** (§31.12, Prop. 49): with $k$, $k_w$ and $z^2$ of the order $\ln m$ the Gaussian step with its test needs at most twice the rounds of an exact draw, up to a small error. Assumed: the estimates have Gaussian tails, fresh variables ($\alpha=0$), exact solves. This is about the order only; as numbers the constants say nothing at $k=32$.

## 31.1 Information that arrives gradually
$\pi\propto e^{-V}1_P$, $V$ convex, $P=\{u_a(x)\ge0,\ a=1..m\}$ without lines. Given $x$, let $r_a(s)$, $s\ge0$, be independent Gamma processes: $r_a(s)\sim\mathrm{Gamma}(s,\text{rate }u_a(x))$, jumps of size $z$ at rate $e^{-zu_a}dz/z$. At $s=k$ this is the variable of a round (08 §8.3). The law of $x$ given $r(s)=r$ is
$$\pi_{s,r}\propto\pi\prod_au_a^s\,e^{-r_au_a}.$$
**Crowding operator** of a law, on functions of mean 0:
$$\langle f,Kf\rangle=\sum_a\int_0^\infty\frac{dz}z\,\frac{\mathrm{Cov}(f,e^{-zu_a})^2}{\mathbb E\,e^{-zu_a}}.$$
$K_{s,r}$ for $\pi_{s,r}$, $K_0$ for $\pi$. $c_*$: the best constant in $\mathrm{Var}f\le c_*\,\mathbb E\nabla f^\top G^{-1}\nabla f$, $G=\sum a_aa_a^\top/u_a^2$.

**Theorem 35.** *Let $\|K_{s,r}\|\le\Lambda$ for $s\le1/\Lambda$ and almost all $r$. Then for $k\ge1/\Lambda$*
$$\mathbb E\,\mathrm{Var}(f\,|\,r(k))\ \ge\ \frac{\mathrm{Var}f}{e\,k\Lambda}\quad\text{for all }f,\qquad\text{and}\qquad\|K_0\|\le c_*\le e\Lambda .$$
*So a round relaxes in at most $ek\Lambda$ rounds, and Theorem 16 (2) applies with $c_*\le e\Lambda$.*

*Proof.* (a) $M_s=\mathbb E[f|r(s)]$ is a martingale, and $\mathbb E\mathrm{Var}(f|r(s))\to\mathrm{Var}f$ as $s\to0$, since $\prod u_a^se^{-r_au_a}\to1$. A jump $z$ at limit $a$ comes, given the past, at rate $\mathbb E_s[e^{-zu_a}]dz/z$ and changes the mean of $f$ by $\mathrm{Cov}_s(f,e^{-zu_a})/\mathbb E_se^{-zu_a}$; between jumps $M$ has no martingale part. So $\frac d{ds}\mathbb E\,\mathrm{Var}(f|r(s))=-\mathbb E\langle f,K_{s,r}f\rangle$.
(b) *Always $\|K_{s,r}\|\le1/s$.* $K=AA^*$ with $Ah=\sum_a\int\frac{dz}z\,h_a(z)\,\frac{e^{-zu_a}-\mathbb E}{\sqrt{\mathbb E e^{-zu_a}}}$. For $F=Ah$, $\nabla F=\sum_a\frac{\gamma_a}{u_a}a_a$ with $\gamma_a^2\le\int\frac{dz}z\frac{h_a^2e^{-zu_a}}{\mathbb Ee^{-zu_a}}$ (Cauchy and Schwarz, $\int u_a^2ze^{-zu_a}dz=1$). So $\nabla F^\top G^{-1}\nabla F\le\sum\gamma_a^2$, of mean at most $|h|^2$. The potential of $\pi_{s,r}$ has a Hessian $\ge sG$; Brascamp and Lieb: $\mathrm{Var}F\le|h|^2/s$. With $c_*$ in place of $1/s$: $\|K_0\|\le c_*$.
(c) By (a), (b): $\mathbb E\mathrm{Var}(f|r(k))\ge\exp\big(-\int_0^k\min(\Lambda,\frac1s)ds\big)\mathrm{Var}f$, and the integral is $1+\ln k\Lambda$.
(d) Brascamp and Lieb for $\pi_{k,r}$: $\mathbb E\mathrm{Var}(f|r(k))\le\frac1k\mathbb E\nabla f^\top G^{-1}\nabla f$. With (c): $c_*\le e\Lambda$. $\square$ *Sharper at no cost:* with a bound $\Lambda(s)$ for each $s$, $\exp\int_0^k\min(\Lambda(s),\frac1s)ds$ in place of $ek\Lambda$.

- *Kind of argument:* spectral independence (Anari, Liu, Oveis Gharan 2020) and localisation (Chen, Eldan 2022), from memory, with limits in place of spins and Gamma jumps in place of pinnings. As there, correlations need not be small, only *summable*: $\Lambda$ may be 10 or 100.
- **One flat limit.** Near $u=0$ with density $u^s$, $K$ has the kernel $(u+v)^{-1-s}$, norm $B(\frac{1+s}2,\frac{1+s}2)$: at $s=0$ Hilbert's $\pi$, at $s=1$ it is 1. Computed on a finite grid: 2.8, 1.0.
- **Lower bound, from variances only.** $y_a=u_a/\mathbb Eu_a$, $\lambda$ the largest eigenvalue of $\mathrm{Cov}(y)$: $c_*\ge\lambda/2$, and a round of shape $k$ needs at least $k\lambda/2$ rounds. *Proof:* $F=\sum c_ay_a$, $\mathrm{Var}F=\lambda|c|^2$, $\nabla F^\top G^{-1}\nabla F\le\sum c_a^2y_a^2$, and $\mathbb Ey_a^2\le2$ for a log-concave room; then (d). $\square$ I call $\lambda$ the **crowding number**. It is a lower bound and a diagnosis, *not* an estimate of $\Lambda$ (I had conjectured $\Lambda\le C\lambda$: false, next item).
- **Two ways in which $\Lambda$ is too pessimistic** (review). *Worst tilts:* one store, flat price, $E=4$, all limits: $\|K_0\|=3.7,4.2,4.4$ at $T=10,20,40$, but an alternating price is an allowed tilt, and there it is $8.7,16.6,32.3$, while $c_*\le16$ for all $T$. *Idle limits:* density $e^{px}$ on $[0,1]$ with $p^2$ copies of the limit $x\ge0$, a nearly full store: $\lambda\approx2$, but $\|K_0\|=298$ at $p=10$ and $c_*\ge4p^2$. Those rounds *are* slow, for functions that live on a set of probability $e^{-p}$.
- **Tilts that hardly ever occur do no harm.** If $\|K_{s,r(s)}\|\le\Lambda$ for all $s\le1/\Lambda$ except with probability $q$, then for $|f|\le1$: $\mathbb E\mathrm{Var}(f|r(k))\ge\frac1{k\Lambda}\big(\frac1e\mathrm{Var}f-q\big)$. (Stop at the first violation.) From a start with density at most $B$ the variance falls to about $eqB^2$, no further: it needs $q\ll B^{-2}$.

**With a separate exact draw.** Let $\Pi$ be the conditional mean under $\pi_{s,r}$ given everything but the draw (for a shift: over all shifts of the level path), $k\ge1/\Lambda'$. If $\|\Pi K_{s,r}\Pi\|\le\frac12\Lambda'$ and $\|K_{s,r}\|\le\frac12B$ for $s\le1/\Lambda'$, then
$$\mathrm{Var}f\le e\,k\Lambda'\;\mathbb E\mathrm{Var}(f|r(k))+(e-1)\frac B{\Lambda'}\;\mathbb E\mathrm{Var}(f|\text{all but the draw}).$$
*Proof.* $K\le2\Pi K\Pi+2(1-\Pi)K(1-\Pi)\le\Lambda'+B(1-\Pi)$, and $\mathbb E\,\mathbb E_s\mathrm{Var}_s(f|\cdot)\le\mathbb E\mathrm{Var}(f|\cdot)$, since more is known. Then as in (c). $\square$ So a crowded direction with a draw of its own costs no rounds as long as $B\le k\Lambda'^2$. *Not yet an explanation for the reservoirs:* some tilts pin the shift (the counterexample of 21 §21.4; norm 4.3, 7.5, 14.1 at $T=12,22,42$), so the hypothesis fails for long stores. With such tilts of probability $q$ the inequality holds for $|f|\le1$ with $eq$ added. The number measured below averages the rooms over the draw *at $\pi$ itself*.

## 31.2 From limits to units
Group the limits by the quantity $x_i$ they bound (output of a unit, flow of a line, level): at most one lower and one upper limit each.

**Lemma.** *For one quantity with a log-concave law, $\|K_i\|\le h=\frac8{\ln^22}=16.7$. If $\mathrm{Var}\sum_i\varphi_i(x_i)\le\Gamma\sum_i\mathrm{Var}\,\varphi_i(x_i)$ for all functions $\varphi_i$, then $\|K\|\le\Gamma h$.*

*Proof.* 21, Lemma 3 is by duality $\mathrm{Var}\varphi\le\frac4{\ln^22}\mathbb E\,\mathrm{dist}^2\varphi'^2$, dist to the nearer end of the support, at most both rooms. As in (b), $\mathrm{dist}^2F'^2\le(|\gamma_1|+|\gamma_2|)^2\le2(\gamma_1^2+\gamma_2^2)$. For all: $Ah=\sum A_ih_i$, $A_ih_i$ a function of $x_i$. $\square$ (Computed norm for one quantity with two limits: 2.8 to 2.9, so $h$ is five times too large.)

## 31.3 Responses
Let $R_{ij}$ be the largest rate at which the law of $x_i$ given $x_j=y$ moves with $y$ (transport distance per MW): **if $j$ is moved by one MW, how many MW does $i$ move?**

**Theorem 36.** *(1) $\Gamma\le1+\rho$ if for some weights $w_i>0$, all $j$ and all $y$: $\sum_{i\ne j}R_{ij}(y)\,w_i\le\rho\,w_j$, $R_{ij}(y)$ the rate at $x_j=y$. (2) For units with independent log-concave laws under one balance $\sum_ix_i=D$: $\Gamma\le2$. So for one balance with any capacities, linear or convex costs and any number of units $\Lambda\le2h$, $c_*\le91$.*

*Proof.* (1) $(T\varphi)_j=\sum_{i\ne j}\mathbb E[\varphi_i(x_i)|x_j]$ is self-adjoint on $\bigoplus L^2_0(x_i)$, and $\mathrm{Var}\sum\varphi_i=\langle\varphi,(1+T)\varphi\rangle$. For Lipschitz constants $\ell_i$ of the $\varphi_i$, $T\varphi$ has at most $\sup_y\sum_iR_{ij}(y)\ell_i$. So $T^n\varphi$ grows at most like $\rho^n$ in $\max_i\ell_i/w_i$, which bounds the $L^2$ norm (finite variances). Lipschitz functions are dense and $T$ is self-adjoint: $\|T\|\le\rho$. (2) Given $x_j=y$ the others have the sum $D-y$. For log-concave laws each $x_i$ is stochastically increasing in the sum (Efron 1965), so when the sum falls by one MW there is a transport with rates $\tau_i\ge0$, $\sum\tau_i=1$. The step in (1) gives $\sum_i\mathbb E[\tau_i\ell_i]\le\max\ell_i$. The laws $\pi_{s,r}$ are of the same kind (each limit contains one unit), so Theorem 35 applies with every $r$. $\square$

- *Computed* (2 to 20 units, random sizes and costs, exact): largest $\Gamma$ 2.000, 2.000, 2.000, 2.000, 1.875.
- The proof needs no sign or order of the costs and no partner that is always free. It is where the balance enters: *one MW more here is exactly one MW less elsewhere, in total.*

**Theorem 37 (trees).** *Units at the nodes of a tree of lines, a balance per node, all laws of units and lines log-concave. $\ell$: the largest mean number of lines that one MW passes until units take it up, over all $s\le1$, $r$ and starting points. (All $r$ means all prices: $\ell$ is the longest way that *some* prices allow, not the usual one.) Let the limits of the lines have Gamma variables of shape $\theta k$. Then*
$$\Lambda\le h\,\max\big(3,\ \theta(1+4\ell)\big).$$
*Proof.* Condition on $x_j=y$. At the next node the extra MW is split among units and lines with rates $\tau\ge0$, $\sum\tau=1$ (Efron again: what lies beyond a line enters as a log-concave function of its flow, by Prékopa), and so on outwards. So a unit moves the others by 1 in total and the lines by $\ell$; a line, with two sides, by 2 and $2\ell$. Now $\|K\|\le\|\kappa^{1/2}(1+T)\kappa^{1/2}\|\le\rho(\kappa(1+T))$ with $\kappa=h$ for units, $\theta h$ for lines. Allow the functions of lines a Lipschitz constant $1/\ell$, those of units 1: the row of a unit gives $h(1+1+1)$, that of a line $\theta h(1+2\ell+2\ell)$. (With $\theta$, Theorem 35 reads the same with $\theta_a$ before each limit in $K$ and $G$.) $\square$

**One store is a tree.** Per step a node of the grid, with all units of the step, and a node of the store; between them a line with the store's power as its flow; from store node to store node a line with the level as its flow. A MWh passes at most two power lines, which keep full strength. **Give the level limits no variable at all** ($\theta=0$). They then drop out of the count, and the rows of units and of power are $h(1+1+2)$:
$$\Lambda\le4h=67\quad\text{for every }T,\ \text{size, price, number of units per step, first and last level free or given.}$$
- This contains the corollary of Theorem 15 (flat price, free ends) without its $\epsilon$; the first level may keep its limits, counted as a unit. ($G$ is then degenerate; (b) works with the pseudo-inverse.) Exact on small stores: $\|K_0\|$ 1.3 to 1.6 at $T=10$ to 40 (review).
- With level limits of strength $\theta$: $\Lambda\le h\max(5,\theta(1+6\ell))$, with $\ell$ up to about $T/2$ for *every* store, because some prices make every MWh stay. My first reading, "rounds in proportion to the time a MWh stays", is **not proved**. With $\ell$ at the actual law the count bounds $\|K_0\|$ only: 2.1, 4.4, 7.4 at $E=2,4,6$ with $\ell=1.7,7,15$.
- **What it costs.** The theorem counts rounds with an *exact* second step. Our Gaussian draw needs $k_a\ge C\log m$ at every limit it is to respect; a limit without variable is a wall it does not see, and it is refused there. That is why *skipping only the implied ones* (26) is the right form: walls that others imply are hardly ever hit.
- *Not covered:* the cyclic year (one loop), charging losses (the kink), ramp limits and reserves (a limit then contains several units).

**Meshed grids, several stores, Kirchhoff's voltage law:** Theorem 36 (1) holds for every system. What is missing is a bound on $\rho$: if one MW is moved, how many MW move in total? The proof for trees fails there because responses need not have one sign. And the plan to count only congested lines and marginal units cannot aim at $\Lambda$ or $c_*$, where idle limits do count (§31.1). It needs a statement for bounded functions with an error term, which cuts off rare states as well as rare tilts.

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
2. **At hourly steps skip implied level limits.** The rule of 26 is exact, makes no use of names, and is the practical form of what Theorem 37 asks for. It was put aside because it gained only 1.9 on the slowest store and nothing on the capacity scores at 3 hours (30 rounds instead of 26), for 1.3 times the time per round (E65). For the levels of hydrogen it gains 20; those of pumped storage took 67 rounds instead of 44. The random pairs in time do as well but are balanced by gas, a name.
3. **Next in theory:** (i) ~~a version of Theorem 35 for bounded functions that ignores rare tilts and rare states~~ done, §31.6 and §31.8; (ii) with it, responses on a mesh, first lossless networks without voltage law (computed in §31.7, no proof); (iii) skipped limits as in 26 inside Theorem 37; (iv) the loop of the cyclic year.

## 31.6 Leaving out what practically never happens
Added 2026-12-25, after the review. Refereed the same day ([reviews/12](reviews/12_crowding_rare.md)): theorems correct, wording corrected here. Aim: a bound that uses the law as it is, not every tilt, and in which idle limits do not count.

**Theorem 38 (soft and hard information).** *Let $\pi$ be log-concave in $n$ dimensions with $m\ge2$ limits, $\bar u_a$ the mean rooms, $\lambda$ the crowding number, $0<\delta<1$. Let $\Gamma_\delta$ be the best constant in $\mathrm{Var}\sum_a\varphi_a(u_a)\le\Gamma_\delta\sum_a\mathrm{Var}\varphi_a(u_a)$ for functions $\varphi_a$ that vanish where $u_a>\delta\bar u_a$. Then, with a universal $C$,*
$$\|K_0\|\ \le\ C\Big(\Gamma_\delta+\frac{\ln(n+1)\,\ln^2m}{\delta^2}\,\lambda+1\Big).$$
*Proof.* $K_0=AA^*$; bound $\mathrm{Var}F$, $F=Ah$, for $|h|=1$. Cut at $Z_a=\frac{2\ln m}{\delta\bar u_a}$.
*Soft part, $z\le Z_a$.* $F_a$ has the derivative $F_a'=-\int_0^{Z_a}h_a\frac{e^{-zu_a}}{\sqrt{\mathbb Ee^{-zu_a}}}dz$, so $F_a'^2\le\frac{Z_a^2}2\int\frac{dz}z\frac{h_a^2e^{-zu_a}}{\mathbb Ee^{-zu_a}}$. Klartag (2023): $\mathrm{Var}F\le C\ln n\;\mathbb E\nabla F^\top\Sigma\nabla F=C\ln n\;\mathbb E\sum_{ab}F_a'F_b'\,\mathrm{Cov}(u_a,u_b)\le C\ln n\,\lambda_{\max}\big[Z_aZ_b\mathrm{Cov}(u_a,u_b)\big]\cdot\frac12$, and the matrix is $\big(\frac{2\ln m}\delta\big)^2$ times that of $\lambda$.
*Hard part, $z>Z_a$, where $u_a>\delta\bar u_a$.* $\mathbb E[e^{-2zu_a};u_a>\delta\bar u_a]\le e^{-z\delta\bar u_a}\mathbb Ee^{-zu_a}$, so its norm is at most $|h_a|/m$ per limit, together $m^{-1/2}$.
*Hard part, where $u_a\le\delta\bar u_a$.* At most $\Gamma_\delta$ times the sum of the single variances. These are at most $C|h_a|^2$: the operator of one limit has norm at most $8.4$ (§31.2), and removing the mean costs $\int_{Z_a}\frac{dz}z\mathbb Ee^{-zu_a}\le C$, since $P(u_a\le t\bar u_a)\le Ct$ for log-concave rooms. $\square$

- **News that helps:** the conjecture of Kannan, Lovász and Simonovits is reported proved since October 2026 (Song and Zhang, [2610.01447](https://arxiv.org/abs/2610.01447); Bizeul, Klartag and Lehec, [2610.05474](https://arxiv.org/abs/2610.05474); Balasubramanian and Kasiviswanathan, [2610.07728](https://arxiv.org/abs/2610.07728), with the constant 25). I read abstracts and introductions, not the proofs. If it stands, $\ln(n+1)$ drops out here, and so does the logarithm in 08, Prop. 6 and 14, Theorem 12.
- **So $\lambda$ bounds one part, and a second number is needed:** $\Gamma_\delta$, *how many limits bind together*. The example of the review ($p^2$ copies of the wall of a nearly full store) has $\lambda\approx2$ and $\Gamma_\delta=p^2$.
- The powers of the logarithm are useless as numbers.

**Theorem 39 (rare events, idle limits).** *Name some limits idle, with cuts $Z_a$. Let $K^{\rm cut}$ be $K$ without the jumps $z>Z_a$ at idle limits, $s_0=1/\Lambda$,*
$$q_1=s_0\sum_{a\ \rm idle}\mathbb E\int_{Z_a}^\infty e^{-zu_a}\frac{dz}z,\qquad q_2=P\big(\|K^{\rm cut}_{s,r(s)}\|>\Lambda\text{ for some }s\le s_0\big).$$
*Then for $k\ge1/\Lambda$ and $f$ with values in an interval of length 1:* $\ \mathbb E\mathrm{Var}(f|r(k))\ge\frac1{k\Lambda}\big(\frac1e\mathrm{Var}f-q_1-q_2\big)$.
*Proof.* A jump changes the mean of $f$ by at most 1, so the idle jumps cost at most $\sum\int\frac{dz}z\mathbb E_se^{-zu_a}$ per unit of $s$. **Its mean over $r(s)$ is the value under $\pi$ itself**, whatever the tilts. Stop at the first violation, as in §31.1. $\square$

- *For idle limits only the soft part is left* in $K^{\rm cut}$ (in $K_0$ they count fully): they enter the bound through $\lambda_{\max}[Z_aZ_b\mathrm{Cov}(u_a,u_b)]$ alone, with $1/Z_a$, the room practically reached (up to a logarithm), in place of $\delta\bar u_a$. The weight of a limit is $(\text{spread}/\text{nearest room})^2$. That is the weighting by closeness that §31.3 needed.

**What is still missing: the norm along the process.** Theorem 38 speaks about $\pi$ and holds for each tilted law with its own $\lambda$ and $\Gamma_\delta$. Needed: that the norm does not grow for the tilts that occur. *Computed* for one store with all level limits (`scripts/check_typical_tilts.py`: state from $\pi$, $r_a\sim\mathrm{Gamma}(s,u_a)$, norm exact; median and largest of 6 to 10 draws):

| case | $s=0$ | 0.05 | 0.1 | 0.2 | worst tilt known |
|---|---|---|---|---|---|
| $T=20$, $E=4$, flat price | 4.2 | 3.6, 3.8 | 3.2, 3.4 | 2.7, 2.8 | 17 |
| $T=40$ | 4.4 | 3.9, 4.0 | 3.4, 3.6 | 2.8, 2.9 | 32 |
| $T=80$ | 4.6 | | 3.4, 3.6 | 2.7, 2.9 | 64 |
| $T=40$, $E=6$ | 7.1 | 5.8, 5.9 | 4.8, 5.0 | | 38 |
| $T=40$, $E=4$, random prices of size 3 | 3.0 | 2.8, 3.1 | 2.5, 2.8 | 2.1, 2.4 | 32 |

**At the tilts that occur the norm falls** in the median of every case, also at three more prices tried by the review; single draws can rise a little (3.0 → 3.1). (6 to 10 draws exclude only probabilities above 20 to 30 %.) So the worst case of Theorem 35 is an artefact of the proof here, and one may expect

> **Conjecture** (no longer needed for bounds up to logarithms, §31.8). For log-concave laws $\|K^{\rm cut}_{s,r(s)}\|\le\mathrm{polylog}(m)\,\|K_0^{\rm cut}\|$ for $s\le1/(\|K_0^{\rm cut}\|\,\mathrm{polylog}(m))$, except with small probability. Then, from starts with density at most $B$, $B^2(q_1+q_2)\ll1$, **the rounds are at most $k\,(\lambda+\Gamma_\delta+1)$ times powers of logarithms, for every network, with both numbers taken from the law itself** ($\lambda$ with $1/Z_a$ for idle limits).

- *Soft limits:* the jumps are many and small, the process is close to a Gaussian observation of the rooms with a constant metric, and for that the statement is known: Klartag and Lehec ([2203.15551](https://arxiv.org/abs/2203.15551), Lemma 5.2, read by the reviewer). Missing: the step from small Gamma jumps to a Gaussian.
- *Hard limits* are new: one jump can change a covariance by a constant factor. The review tried three ways to build a counterexample; each gains only $\ln\frac1p$ or its square at probability $p$.
- *At least one logarithm is necessary:* of $n$ independent two-sided exponential variables one reaches a variance of the order $\ln n$ at $s\approx1/\ln n$.

**In time.** *For a whole grid with an open year, limits and costs separate by step, let $\rho_j$ be the largest correlation, over all moments, between a function of all levels at one moment and one of all levels $j$ steps later. Then $\|K\|\le\big(3+2\sum_{j\ge1}\rho_j\big)\max_t\|K_t\|$, $K_t$ the operator of the limits of step $t$ alone.* (Limits of steps $t$, $t'$ are functions of the variables of these steps, which are independent given the levels between; Schur's test on the matrix of norms.) So a year is at most as crowded as its worst step times the memory of its slowest store. (Closed year: $\rho_j$ between *pairs* of successive levels, $3+2\sum_{2\le j\le T/2}\rho_j$.) The sum is not measured, for reservoirs it is of the order of the season, and Theorem 35 needs it under the tilts too. This replaces the *window* of 24, Theorem 21, by a step, and its condition by a sum.

**Measured: no common binding above the noise, except that of a reservoir through its common shift,** which has a draw of its own (H60, near-optimal capacities; events "room below $\delta\bar u_a$", divided by the root of their probability; largest eigenvalue of their covariances, judged as in §31.4; independent limits give just under 1):

| | $\delta$ | median | largest |
|---|---|---|---|
| one step, 40 nodes | 0.1 | 0.95 | 2.6 |
| one step, 256 nodes | 0.1 | 0.95 | 1.3 |
| one step, 40 nodes | 0.3 | 1.8 | 4.6 |
| | 0.05 | 0.57 | 1.4 |
| | 0.025 | 0.36 | 0.7 |
| | 0.0125 | 0.23 | 0.5 |
| one step, 256 nodes | 0.03 | 0.49 | 0.7 |
| levels of one store over the year, 40 and 256 nodes: batteries, pumped storage, hydrogen | 0.1 | 0.2 to 0.8 | 1.0 |
| reservoirs, 40 and 256 nodes | 0.1 | 6.6, 3.6 | **307, 317** |
| reservoirs, after averaging over the shift | 0.1 | 0.0 | 1.0, 1.9 |

- *Prediction before the data:* median at most 5, largest at most 15 at both sizes: right.
- *Why several $\delta$:* one is not enough. Limits $u_a=x+v_a$, $v_a\sim\mathrm{Exp}(1)$ and a common $x$ with a tiny mean $s$ bind together only below $s$; $\lambda$ and the events at larger $\delta$ see nothing, the norm is as large as one likes (review). *Prediction before the smaller $\delta$:* no rise, median at most 1, largest at most 2.6: right. (Values below 1 mean that events are too rare to show up in both runs.)
- *Limits of the measurement:* 352 states per run show a common direction only if its value is above about 3 (40 nodes) or 6 (256 nodes) per step. Events bound $\Gamma_\delta$ from below only, and per step or store, not for the whole year. And it is a statement about $\pi$, not about tilts.

## 31.7 One step on a grid with loops
Added 2026-12-25, refereed the same day ([reviews/13](reviews/13_near_limits.md)), corrections worked in. Question: how large can $\lambda$ become for one step on a mesh? Suspicion before the runs: where many equally dear units are marginal and no line is congested, power moves between far regions at no cost, and every line on the way reports it. A flat price in space.

**Proposition 40 (lines far from their limits, voltage law).** *Units $p_v$ with independent log-concave laws under one balance, each of variance at most $\sigma^2$ under the balance, flows $f=Hp$ of equal lines with mean zero, limits $|f_e|\le F$ that never bind, $\mu_2$ the smallest nonzero eigenvalue of the grid's Laplacian. Then the lines alone have*
$$\lambda_{\rm lines}\ \le\ \frac{4\sigma^2}{F^2\mu_2},\qquad\text{and for equal units about}\quad\lambda_{\rm lines}\approx\frac{2\sigma^2}{F^2\mu_2}.$$
*In the plane $1/\mu_2$ grows like $N$. So plain rounds with a variable at every line limit need at least $k\lambda/2\approx kN\sigma^2/(10F^2)$ rounds on such a grid.* (For mean flows other than zero put $F-|\bar f_e|$, the smaller room, for $F$. The variance *before* the balance would be wrong: units $\propto e^{-30p}$ on $[0,1]$ have 0.001 before and 0.084 under a balance at half of the capacity. Both corrected after the review.)

*Proof.* The rooms are $F\mp f_e$ with mean $F$. For weights $c$ on the lines the best sum over both limits of a line has the variance $\frac2{F^2}\mathrm{Var}(c^\top Hp)$, $|c|=1$. Theorem 36 (2): $\mathrm{Var}\sum_v(H^\top c)_vp_v\le2\sigma^2|H^\top c|^2$, and $H^\top H=L^+$, so $|H^\top c|^2\le1/\mu_2$, with equality for the longest wave. Given the sum, equal independent units have the covariance $\sigma^2(1-\frac1N11^\top)$ to leading order. The lower bound is that of §31.1. $\square$ *That no line binds is no contradiction:* the spread of a single flow grows only like $\sigma\sqrt{\ln N}$.

**Computed** (`scripts/check_mesh_step.py`: $L\times L$ grids, one unit of 0 to 1 per node, demand half of the capacity, exact draws along lines; $\lambda$ of the longest waves):

| case | $N=16$ | 64 | 256 | 576 | formula |
|---|---|---|---|---|---|
| voltage law, $F=1$, equal costs | 0.30 | 1.1 | **4.5** | | 0.28, 1.1, 4.3 |
| the same, costs spread by 10 temperatures | | 0.54 | 1.8 | | 0.48, 1.8 |
| voltage law, tight lines $F=0.4$ | | 2.9 | 5.0, 5.05 | 6.5 | 6.5, 26, 59 (does not apply) |
| no voltage law (loops free), $F=1$ | 0.24 | 0.58 | 0.89, 0.84 | **0.97** | 0.27, 1.1, 4.2, 9.4 (does not apply) |
| no voltage law, $F=0.4$ | | 0.81 | 0.85 | **0.85** | |

- **So "bounded on every mesh" is false** with the voltage law, and there is a formula for when it fails. Cost differences lower it only through the number of units that are marginal.
- **Tight lines slow the growth.** Fitted after the first runs: $1/\lambda=\mu_2F^2/(2\sigma^2)+\kappa$, the limits acting as a stiffness $\kappa$. *Prediction for $N=576$ from it, before the run:* voltage law 4.8 to 5.7, **missed** (6.5; $\kappa$ falls from 0.19 over 0.16 to 0.14, so an end of the growth is not shown); no voltage law 0.85 to 1.1, right (0.97, 0.85).
- **Without the voltage law the number of the longest waves stays below 1** (all limits together, raw: 1.1 to 2.1, noise included). Free loops let every line wander through its whole range. *Measured, not proved.* The nearest theorems are about random surfaces with a potential of the slope, which are flows with free loops on the dual grid: variances bounded for potentials that are flat on an interval but grow outside it (Dario, [2302.00547](https://arxiv.org/abs/2302.00547), with Efron's theorem as in Theorem 36), and for potentials with curvature almost everywhere (Magazinov, Peled, [2006.05393](https://arxiv.org/abs/2006.05393)). Hard limits are in neither.
- *Binding together* rises with the size in the raw value (2.2 to 3.4 at $N=256$, 3.5 to 5.0 at 576), but so does the noise (2 900 to 4 300 states, up to 3 360 limits). Nothing is concluded from it.

**On our grids it does not happen** (`scripts/check_mesh_real.jl`; the formula with the true lines and limits, *all* gas plants marginal, uniform over their capacity):

| | 40 nodes | 256 | 1 730 |
|---|---|---|---|
| near-optimal capacities | 0.18 | 0.28 | |
| ample capacities | 1.55 | 1.64 | 1.02 |

The lines together have 3 to 26 times the capacity of the gas plants, and a flow spreads over 2 to 11 % of its limit (median). *It is an estimate of the longest waves of gas only;* storage at a flat price moves more power and is not in it. The measured numbers per step in §31.4 (3.0 and 1.9 at 40 and 256 nodes, all limits) do not grow either. *It would matter* for many equal plants behind small lines, or for lines whose capacity is itself chosen small.

**The cure, if needed, is the one for stores and knows no names:** a line limit that the others keep away from needs no variable (26, applied to lines). Without line variables one step has $\Lambda\le2h$ on *every* network whose line limits are implied (Theorem 36), voltage law or not.

**One picture for §31.3 to §31.7.** Replace every limit by a soft one of the same width: a Gaussian law. Then the sum of all limits can never move by more than each alone, $\lambda\le1$, on any network and over any time. A crowding number above 1 comes only from the flat bottom of hard limits: a common motion meets no resistance until some limit is reached. It appears where many limits lie along one cheap motion: a store at a flat price, a region that exchanges power with another at equal cost.

## 31.8 The tilts are not needed: from the whole law to near limits
Added 2026-12-25, after §31.7; refereed the same day ([reviews/13](reviews/13_near_limits.md)): the theorems stand, given the theorem of Kannan, Lovász and Simonovits; one argument of step 2 was missing, several conclusions were too strong; corrected here. Theorem 35 follows the law through all tilts of a process, and §31.6 ends in a conjecture about them. This section reaches the same goal without a process: *one* step from the law to small Gaussian pieces, then a local count. It needs the theorem of Kannan, Lovász and Simonovits for $\pi$ itself, with constant $C_K$ (reported: 25; with the older proof of Klartag $C\ln n$).

$\pi\propto e^{-c\cdot x}1_P$, $P$ without lines, $y_a=u_a/\bar u_a$ the relative rooms, $\bar G=\sum_aa_aa_a^\top/\bar u_a^2$ (constant), $G=\sum_aa_aa_a^\top/u_a^2$, $\lambda$ the crowding number of *all* limits.

**Theorem 41 (localisation in one step).** *Observe all relative rooms with Gaussian noise of precision $\tau$: $z_a=y_a+\xi_a/\sqrt\tau$. Given $z$, $x$ has the law $\pi_z$: **a Gaussian with the constant precision $\tau\bar G$, cut by the limits.** And for all $f$*
$$\mathrm{Var}f\le(1+C_K\tau\lambda)\,\mathbb E\,\mathrm{Var}(f|z),\qquad\text{so}\qquad c_*(\pi)\le(1+C_K\tau\lambda)\,\sup_zc_*(\pi_z).$$
*The factor is of the right size: for the crowded direction $\mathrm{Var}f\ge\tau\lambda\,\mathbb E\mathrm{Var}(f|z)$.*

*Proof.* The exponent of $\pi_z$ is $-c\cdot x-\frac\tau2\sum(y_a-z_a)^2$. The covariance of $y$ has the largest eigenvalue $\lambda$, that is $\mathrm{Cov}(\pi)\le\lambda\bar G^{-1}$, and the theorem says $\mathrm{Var}g\le C_K\mathbb E\nabla g^\top\mathrm{Cov}(\pi)\nabla g\le C_K\lambda\,\mathbb E\nabla g^\top\bar G^{-1}\nabla g$. In the metric $\bar G$ the pair $x\to z\to x$ is the proximal sampler with step $1/\tau$, which contracts by $1/(1+\frac1{C_K\lambda\tau})$ (Chen, Chewi, Salim, Wibisono 2022). *Directly, with 2 in place of 1:* let $g=Pf$, $P$ the map $x\to z\to x$. Its slope comes from the noise only: $\nabla g^\top\bar G^{-1}\nabla g\le\tau\,\mathrm{Var}(\mathbb E[f|z]\,|x)$, with mean at most $\tau\langle f,(P-P^2)f\rangle\le\tau\,\mathbb E\mathrm{Var}(f|z)$; and $\mathrm{Var}f=\mathrm{Var}g+\langle f,(1-P^2)f\rangle\le\mathrm{Var}g+2\mathbb E\mathrm{Var}(f|z)$. Last claim: $f=v\cdot y$, $|v|=1$, has at most the variance $1/\tau$ under $\pi_z$ (Brascamp and Lieb). $\square$

- **From $c_*$ to rounds, for every $k$:** with the Gamma variables the same argument is that of 08 §8.3 and Theorem 16 (2): $\mathrm{Var}f\le(1+kc_*)\,\mathbb E\mathrm{Var}(f|r(k))$.
- *Computed exactly* (`scripts/check_local_walls.py soft`), relaxation of $x\to z\to x$ at $\tau=3,10,30,100$: interval ($\lambda=0.67$) 3.2, 8.8, 25, 82; triangle ($\lambda=0.75$) 3.8, 11, 31, 102. That is 1.2 to 1.4 times $\tau\lambda$, plus one.
- So for observations of *constant* width the crowding number is the answer from above and from below. What is left is what happens close to limits, and that is local.

**Lemma 42 (one wall).** *A Gaussian of width $\sigma$, any centre, cut at $u\ge0$: $\mathrm{Var}\varphi\le C_1\,\mathbb E\,\varphi'^2/(\frac1{\sigma^2}+\frac1{u^2})$ with $C_1=16/\ln^22=33$.* *Proof.* Split $\varphi$ at $u=\sigma$ into a part that varies below and one that varies above. Below: 21, Lemma 3; above: Brascamp and Lieb. $\min(u^2,\sigma^2)\le2/(\frac1{\sigma^2}+\frac1{u^2})$. $\square$ *Computed:* at most 3.2 for all centres from $-100\sigma$ to $10\sigma$.

**Near limits.** Let $N$ be a set of limits, divided into groups $\beta$ whose normals span independent subspaces. Under the Gaussian of precision $\bar G$, let $J$ be the inverse covariance of the coordinates of all groups, and
$$B_{\beta\gamma}=\big\|J_\beta^{-1/2}J_{\beta\gamma}J_\gamma^{-1/2}\big\|\ (\beta\ne\gamma),\qquad\text{for single limits }B_{ab}=\frac{|J_{ab}|}{\sqrt{J_{aa}J_{bb}}}.$$
Call $N$ *weakly coupled* with $(\ell,\eta)$ if groups have at most $\ell$ limits and the largest eigenvalue of $B$ is at most $1-\eta$. $B$ does not depend on $\tau$.

**Theorem 43.** *Costs linear, $0<\delta<1$. For a state $x$ of the whole system let $N_\delta(x)=\{a:u_a<\delta\bar u_a\}$, and let $q$ be the probability that $N_\delta(x)$ is not weakly coupled with $(\ell,\eta)$. Then, with universal constants $C$, for all $f$ with values in an interval of length 1,*
$$\mathrm{Var}f\ \le\ C\Big(1+C_K\lambda\frac{\ln m}{\delta^2}\Big)\Big(\frac{C_\ell}\eta\,\mathbb E\nabla f^\top G^{-1}\nabla f+q+\frac1m\Big),\qquad C_\ell=C\ell\ln m,\ \text{for single limits }C_1.$$
***So the rounds are at most $k\,\lambda\,\ell/\eta$ times $\delta^{-2}$ and logarithms,** down to an error of the order $\lambda\delta^{-2}(q+\frac1m)$ (times the square of the density of the start; $\frac1m$ can be any power $m^{-p}$, with $C=C(p)$), for every network with linear costs. $\lambda$, $\ell$, $\eta$, $q$ are properties of the law itself; no tilted law appears.*

*Linear costs are essential.* $N$ rooms $u_a=x+v_a$, $v_a\sim\mathrm{Exp}(1)$, $x$ common and tiny: with all limits written down the near ones form one huge group and the theorem is silent, rightly (this example defeated §31.6). With $x$ integrated out only $u_a\ge0$ is left, uncoupled, and the statement would be false. So no coordinate may be integrated out, and no smooth convex cost added, before groups are counted.

*Proof.* Theorem 41 with $\tau=C\ln m/\delta^2$; to show: for all $z$ but a set of probability $C(q+\frac1m)$ the bracket holds for $\pi_z$ without $q$.
1. *Which limits are near, seen from $z$.* $N(z)$: those with $\pi_z(u_a<\frac\delta3\bar u_a)\ge m^{-4}$. Under $\pi_z$ each $y_a$ is at least as concentrated as a Gaussian of width $\tau^{-1/2}$. So for $x\sim\pi_z$, except with probability $m^{-3}$, $N(z)\subset N_\delta(x)$, and all limits outside $N(z)$ have $u_a\ge\frac\delta3\bar u_a$. For all $z$ but a set of probability $2q$ at least half of $\pi_z$ consists of weakly coupled states, so one of them, $x'$, has $N(z)\subset N:=N_\delta(x')$. This $N$ is used below. (Its members need not be near, only the others have to be far.)
2. *Only near walls.* Let $\mu$ be the Gaussian cut by the limits in $N$ alone. *It has at most the mass $m^{-2}$ beyond the others:* $h=\min_{a\notin N}y_a$ is concave with slope at most 1 in $\bar G$, so $L(t)=-\ln\mu(h\ge t)$ is convex and increasing (Prékopa), and step 1 says $L(\frac\delta3)-L(0)\le2m^{-3}$. So $L$ has slope at most $6m^{-3}/\delta$ on $(-\infty,0]$. If the mean of $h$ were $-H<0$, then $L(0)\ge\tau H^2/2$ by concentration and $L(0)\le m^{-3}+6m^{-3}(H+\delta)/\delta$, which forces $H\ll\delta$ and $L(0)\le13m^{-3}$ (reviewer's argument). Replace $f$ by $\theta f$, $\theta$ a product of cut-offs in $u_a$, $a\notin N$, between $\frac\delta6\bar u_a$ and $\frac\delta3\bar u_a$: cost at most $C/m$, since a cut-off has a slope of order 1 in the metric $G$. So it suffices to treat $\mu$ and functions that vanish where some $u_a<\frac\delta6\bar u_a$, $a\notin N$.
3. *Groups relax each other.* Let $w=Lx$ be the coordinates of the groups. Under $\mu$ the rest of $x$ is, given $w$, Gaussian and uncut, with covariance $\Sigma_\perp$. $w$ itself has the precision $\tau J$, cut group by group. Given the others, the law of $w_\beta$ is a cut Gaussian whose centre moves with them; two such laws are at most as far apart as their centres (same noise in both reflected diffusions). In the metrics $J_\beta$ the update of one random group contracts squared distances by $1-\frac1{n_g}(1-(1-\eta)^2)$, $n_g$ the number of groups. For reversible updates that is a spectral gap of at least $\frac\eta{2n_g}$: $\mathrm{Var}F(w)\le\frac2\eta\,\mathbb E\sum_\beta\mathrm{Var}_\beta F$.
4. *One group* (simpler and better in §31.10, Lemma 44). $\mathrm{Var}_\beta F\le C_\ell\,\mathbb E_\beta\nabla_\beta F^\top(\tau J_\beta+D_\beta)^{-1}\nabla_\beta F$, $D_\beta=\sum_{a\in\beta}a_aa_a^\top/u_a^2$. One limit: Lemma 42. More: put the group in a box around the mean of its conditional law, of half side $\sqrt{C\ln m}$ in units of $(\tau J_\beta)^{-1/2}$, which costs $m^{-4}$; now a law on a polytope with at most $3\ell$ limits, constant $16\cdot3\ell$ (08 §8.5), and the walls of the box give at least $\tau J_\beta/(C\ln m)$.
5. *Together.* With $V=\Sigma L^\top\tau J$ ($LV=1$): $\mathrm{Var}_\mu f\le\mathbb E\nabla f^\top\big[\Sigma_\perp+\frac{2C_\ell}\eta\sum_\beta V_\beta(\tau J_\beta+D_\beta)^{-1}V_\beta^\top\big]\nabla f$. The inverse of the bracket is, for $v=v_\perp+VLv$, $v_\perp^\top\Sigma^{-1}v_\perp+\frac\eta{2C_\ell}\sum_\beta(L_\beta v)^\top(\tau J_\beta+D_\beta)L_\beta v$. And $v^\top Gv\le\sum_\beta(L_\beta v)^\top D_\beta L_\beta v+\frac{36}{\delta^2}v^\top\bar Gv$, where $\tau v^\top\bar Gv=v_\perp^\top\Sigma^{-1}v_\perp+(Lv)^\top\tau J\,Lv\le v_\perp^\top\Sigma^{-1}v_\perp+2\sum_\beta(L_\beta v)^\top\tau J_\beta L_\beta v$ and $36/\delta^2\le\tau$. So the bracket is at most $\frac{4C_\ell}\eta G^{-1}$. $\square$
*Normals inside a group may be dependent* (repeated or parallel limits): the coordinates are any basis of their span. Only the spans of different groups must be independent.

**What it says.** A round is fast if (i) no cheap common motion reaches many limits ($\lambda$), and (ii) the limits that are near *at the same moment* fall into small groups that hardly feel each other. (ii) is what "binding together" of §31.6 meant, now as a statement about single states. *That the network is sparse does not give (ii)* (my first reading): with the voltage law $J$ couples lines like $1/r^2$, and near lines drawn at random with share 0.1 on plane grids form groups of up to 5, 48, 108 at $N=64,256,576$; at share 0.03 single limits still suffice there. So $\delta$ has to fall like $1/\ln N$ in such a case (review).

**Measured** (`scripts/check_near_limits.jl`; H60, near-optimal capacities, windows of $W$ steps with the levels at both ends fixed; groups formed until the largest eigenvalue of $B$ is at most 0.9; largest group, median and maximum over windows and states):

| | states × windows | $\delta=0.3$ | 0.1 | 0.03 | 0.01 |
|---|---|---|---|---|---|
| share of limits that are near | | 0.09 to 0.12 | 0.03 to 0.04 | 0.01 | 0.003 |
| 40 nodes, $W=1$ | 48 | 6, 9 | 2, 8 | 1, **4** | 1, 4 |
| 40 nodes, $W=4$ | 8 | no | 8, no | 2, **3** | 1, 2 |
| 40 nodes, $W=10$ | 12 | no | 21, no | 2, **4** | 2, 2 |
| 256 nodes, $W=1$ | 12 | 8, 12 | 4, 8 | 2, **4** | 1, 2 |
| 256 nodes, $W=3$ | 4 | no | 4, no | 3, **4** | 1, 2 |

- At $\delta=0.03$ the largest group in these few windows has 4 limits, at both sizes. At 0.3 near limits of several steps hang together over the whole window ("no": no grouping reaches 0.9, or only one with more than 20 limits).
- *No prediction was written before these runs.* A state has 365 steps, so a few windows say nothing about $q$ (review); hence the next table.

**Honest limits.**
- *The constants are absurd* ($25\cdot\lambda\cdot C\ln m/\delta^2$ is about $10^6$ and more at $\delta=0.03$). The theorem is about growth. Real rounds are some 20 to 50. *But $1/\eta$ is no artefact:* $N$ walls with a small common part have $c_*\ge3.2,\ 23,\ 186$ at $\frac1\eta=10^2,10^3,10^4$ (review). One single strong pair costs nothing (two walls, exact: 2.9 to 3.4 for couplings up to 0.9).
- *$\lambda$ is that of all limits of the year together:* measured in §31.9.
- *Reservoirs* have $\lambda=234$ through their shift, which the sampler draws separately. That draw is not in Theorem 43; §31.9 has a way around it.
- **Finer time steps** (review): in a flat valley consecutive levels are near together, for about $(\delta E/P)^2$ steps ($E$ size, $P$ power per step). Then $\ell$ grows, or $\delta$ must fall like $P/E$: with a variable at every level the bound grows like a power when steps are refined, not when the year gets longer. The same phenomenon as in §31.4, with the same cure: fewer levels with a variable (§31.10, X34).
- Limits that get no variable (26), an inexact second step and reflections are not in it either. Charging losses are: the dump makes the set convex, at the price of the parallel limits.
- It stands on the theorem of Kannan, Lovász and Simonovits, whose proofs are two months old; with Klartag's $C\ln n$ in its place nothing changes but a logarithm.

> **The conjecture of §31.6 is no longer needed.** The rounds are at most $k\,\lambda\,\ell\,\delta^{-2}/\eta$ up to logarithms. Whether that stays small as systems grow is a question about these numbers. It is easy for independent units, plausible for one balance, and open for everything larger.

**The whole year at once** (added after the review, *written before the run*). 40 nodes × 365, all steps in one Gaussian, no fixed ends, three states. *Prediction:* largest group at $\delta=0.03$ between 5 and 15 limits in the middle state (60 %), at most 20 in all three (65 %); at $\delta=0.01$ at most 6 (75 %); at least 90 % of the pairs with $B_{ab}>0.3$ are branches of a dump (60 %; the others levels of consecutive steps).

**Outcome** (`check_near_limits.jl … year`, seven states of the two runs of H60; groups joined only where the largest eigenvalue sits, until it is at most 0.9; about 3 400 near limits per state at $\delta=0.03$, 1 100 at 0.01):

| state | $\delta=0.03$: largest groups | what the largest is | $\delta=0.01$: largest |
|---|---|---|---|
| run A, first | **24**, 6, 5 | one reservoir near empty, 24 of the steps 31 to 61 | 4 |
| A, middle | 8, 7, 4 | the dump and its branches at one node and step | 2 |
| A, three quarters | 8, 6, 4 | the same | 4 |
| A, last* | 6, 4, 4 | the same | 4 |
| run B, first | **125**, 8, 7 | the *same* reservoir near empty, 120 of the steps 22 to 144, with its least release | 4 |
| B, middle | 5, 5, 4 | dump, with levels of a battery | 4 |
| B, last | 4, 4, 4 | dump | 4 |

(* grouped by a threshold on $B$, a coarser way.)
- **Two kinds of groups only.** (1) The kink of one node: up to 8 limits that describe *one* convex function. Its size is the number of stores at a node; it grows neither with the grid nor with the year. (2) A reservoir that stays near empty for weeks, in two of seven states. There $\ell$ is the length of that spell. Checked for the four largest groups of each state: every group of dump branches belongs to one node, and no group contains two stores of the same kind. Some join a battery's level to the dump of a step beside it.
- *Predictions:* middle state 5 to 15 right (8); at most 20 in all states **wrong** (24, 125); at most 6 at $\delta=0.01$ right; 90 % of the strong pairs from dumps: right in 5 of 7 states, 73 and 82 % in the two with the reservoirs.
- So for (2) $q$ is not small at $\delta=0.03$ with $\ell\approx10$, and one has to pay $\ell\approx100$ or take $\delta=0.01$. The theorem pays linearly in $\ell$, which is a bound, not a measurement. It is again the reservoir's own slow direction. Whether the rule of 26 would drop most of these limits (they imply each other if the reservoir changes slowly) is not checked. *With thinned levels only 6 and 8 of these limits count, §31.10.*
- *Not covered:* 256 nodes for a whole year (too large here), 3-hour steps, and $q$ below some 10 %.

## 31.9 The crowding number of the whole year and grid
Added 2026-12-25. *Question:* Theorem 43 needs $\lambda$ of all limits together; §31.4 has it per store and per step only. With 440 states per run and 418 000 limits the largest eigenvalue drowns in noise. *Way out:* cosines in time are an orthonormal basis; if the law changes slowly over the year, different time scales hardly mix, and $\lambda$ is about the largest value of one band. Per band (9 frequencies, all limits of a step: about 10 000 directions) it can be found on one run and judged on the other.

*Predictions, before the run:* all limits: 200 to 300, in the slowest band, i.e. the stores do not add up (70 %). Without the levels of reservoirs at most 15 (65 %). Without any levels at most 8 (60 %). 256 nodes within 1.5 times of 40 nodes (65 %).

**Measured** (`scripts/check_crowding_bands.jl`; H60, two runs per size). First by single bands of 9 frequencies: all limits, slowest band **194** (reservoirs), every other band 2 to 4; but with 10 000 directions and few independent samples these are lower bounds only. Then *pooled*: within a band the covariance between the limits of a step is taken as equal for all frequencies (exact for a law that does not change over the year, else a mean over the year). That leaves 1 146 or 5 728 directions. "Judged" is a lower bound for the number, "one run" contains its noise and is too large:

| limits | nodes | seasonal (0 to 2 half waves a year) | 3 to 8 | 9 to 26 | 27 to 78 | 81 to 357 |
|---|---|---|---|---|---|---|
| all, judged (one run) | 40 | 70 (88) | 3.3 (9.8) | 3.7 (5.5) | 4.2 (5.5) | 3.9 (5.2) |
| | 256 | 58 (127) | 3.4 (35) | 2.3 (8.9) | 3.4 (7.0) | 3.6 (6.7) |
| without the levels of reservoirs | 40 | 5.0 (17) | 3.3 (9.8) | 3.7 (5.5) | 4.2 (5.5) | 3.9 (5.2) |
| | 256 | 3.8 (63) | 3.4 (35) | 2.3 (8.9) | 3.5 (7.0) | 3.6 (6.7) |
| without any levels | 40 | 3.6 (7.5) | 4.1 (6.6) | 3.9 (5.3) | 4.2 (5.5) | 4.0 (5.2) |
| | 256 | 2.3 (15) | 2.4 (11) | 3.7 (7.2) | 3.6 (6.7) | 3.7 (6.6) |

(In the pooled form the 194 of the reservoirs are spread over the three frequencies of the first band.)
- **The year and the grid together are no more crowded than their worst step or store.** From 9 half waves a year on the number lies between 4 and 6 at 40 nodes and between 4 and 9 at 256: no growth seen. It comes from the branches of the dumps.
- *Seasonal:* without reservoirs at least 8 (one hydrogen store, §31.4) and at most about 17 at 40 nodes. At 256 nodes between 8 and 63: not settled, because hydrogen levels change slowly and a run holds only some 10 to 20 independent samples of them.
- *Predictions:* reservoirs do not add up, right (194; I had said 200 to 300). Without them at most 15: right as far as resolved. Without any levels at most 8: right. 256 nodes within 1.5 times of 40: right where it is resolved.
- *Weak point:* a crowding that is confined to a few weeks is averaged down. §31.4 has the single steps (largest 7.8 and 3.8).

**Limits without a variable** (not refereed). *Theorems 41 and 43 hold for any fixed set "on" of limits that get a variable, with $\bar G$, $G$ and $\lambda$ formed from these limits alone, as long as $\bar G_{\rm on}$ is regular; all limits still cut.* "Near" means for a limit without a variable: room below $\delta\bar u_a\max(1,\sqrt{P_a})$, $P_a=a_a^\top\bar G_{\rm on}^{-1}a_a/\bar u_a^2$.
*Proof.* Theorem 41 observes only rooms of "on"; given them the law is a Gaussian of precision $\tau\bar G_{\rm on}$ cut by all limits, and $\mathrm{Cov}(\pi)\le\lambda_{\rm on}\bar G_{\rm on}^{-1}$. In Theorem 43 rooms without a variable fluctuate by $\sqrt{P_a/\tau}\,\bar u_a$ in $\pi_z$, hence the new meaning of near. Step 4 gives the walls of a group with *all* its limits, which only helps: $(\tau J_\beta+D_\beta)^{-1}\le(\tau J_\beta+D_\beta^{\rm on})^{-1}$. Step 5 needs only limits of "on". $\square$
- **So the reservoirs need no theorem of their own.** Give variables to one level in thirty: I estimated that their part of $\lambda$ falls from 194 to about $194/30\approx6$ (their levels move together). *Counted in §31.10, with a rule that knows no names: 22 to 23,* for reservoirs that keep every 7th level. Dividing by the spacing is right; the rule only thins them less than by thirty. The same for hydrogen at finer time steps: $\lambda$ counts the limits with a variable, not the steps. One level per store must keep its variable, otherwise $\bar G_{\rm on}$ does not hold the shift.
- *Price:* the second step must respect the walls without a variable. An exact step does; our Gaussian step is refused there. Rule 26 takes the variable only from limits that others imply, which is the practical form; it chooses them anew in each round, and that is *not* covered by a fixed set (*covered in §31.11*).
- What is *not* cured: spells of an empty reservoir still form one group (§31.8), now with $\ell$ limits of which few have a variable. *Settled in §31.10:* only those with a variable count.

**State of the bound** $k\,\lambda\,\ell/(\eta\,\delta^2)$ for the system at 40 nodes, near-optimal capacities, daily steps: with thinned levels $\lambda$ about 23 for a reservoir and at most 17 for the rest, so at most about 40 if both met in one direction (not measured together); $\eta\ge0.1$ at $\delta=0.03$, and $\ell\le8$ limits with a variable in a group, spells of an empty reservoir included (§31.10, two states). From 40 to 256 nodes no factor is seen to grow where it can be resolved. *Not known:* $q$ below 10 %, the seasonal part at 256 nodes, finer steps.

## 31.10 Long spells: only limits with a variable count
Added 2026-12-25. *Question:* a reservoir near empty for weeks makes one group of up to 125 limits (§31.8), and finer time steps make such groups longer. Is the factor $\ell$ real?

*Predictions, before the counts below* (levels thinned without names: a store keeps the variable of every $s$-th level, $s$ a quarter of its size in steps of full power, at least 1; the two states with long spells, $\delta=0.03$): at most 10 limits with a variable in any group (75 %); crowding number of the thinned levels of any reservoir at most 15 (70 %).

*(Lemma 46 in §31.11 replaces this lemma: better constant, and valid for rules.)*

**Lemma 44 (one group).** *A Gaussian of precision $H$, cut to any convex set, among whose walls are limits on $\ell\ge1$ quantities that have a variable, $D=\sum_{\rm with\ variable}a_aa_a^\top/u_a^2$. Then*
$$\mathrm{Var}F\ \le\ e\,h\,\ell\;\mathbb E\nabla F^\top(H+D)^{-1}\nabla F,\qquad h=\frac8{\ln^22}=16.7,$$
*and with constant 1 if no limit has a variable. The walls without a variable, and their number, do not appear.*

*Proof.* Without variables: Brascamp and Lieb, valid on every convex set. With variables: let those of the $\ell$ quantities arrive gradually, as in §31.1, starting from this law. All laws on the way are again log-concave, so by the Lemma of §31.2 each quantity contributes at most $h$ to the norm, and $\mathrm{Var}\sum_{i\le\ell}F_i\le\ell\sum\mathrm{Var}F_i$: the norm is at most $\ell h$ for *every* tilt. So at $s=\frac1{\ell h}\le1$: $\mathrm{Var}F\le e\,\mathbb E\mathrm{Var}(F|r(s))$. Given $r(s)$ the exponent has at least the curvature $H+sD\ge s(H+D)$; Brascamp and Lieb again. $\square$

- **It replaces step 4 of Theorem 43:** $C_\ell=46\,\ell$ instead of $C\ell\ln m$, no box and no error term, and $\ell$ is now *the number of limits with a variable in a group*. With §31.9: rounds at most $k\,\lambda_{\rm on}\,\ell_{\rm on}/(\eta\,\delta^2)$ up to logarithms, both numbers counting only limits with a variable.
- *Computed exactly* (`check_local_walls.py two_off`): two walls, the second without a variable: 2.9 to 3.2 for couplings from $-0.9$ to $0.9$ and three centres.
- **Counted on the two states with long spells** (`check_near_limits.jl … thin`; whole year, 40 nodes, $\delta=0.03$):

| state | near limits | largest group, all limits | largest group, *with a variable* |
|---|---|---|---|
| run A, first | 3 442 | 24 | **6** |
| run B, first | 3 530 | 125 | **8** |

  The rooms of levels without a variable fluctuate at most $\sqrt{3.9}$ times as much as assumed for the others; near is widened by that factor. $\eta\ge0.1$ in both. What is left are the kinks of single nodes.
- *Crowding of the thinned levels, largest store:* reservoirs 239 → **22**, 234 → **23**; hydrogen 16 and 18, pumped storage 9, batteries 5, unchanged since they keep (nearly) all levels at daily steps. (One run each, noise included, so a little too large.)
- *Predictions:* at most 10 with a variable, right (6, 8). Reservoirs at most 15, **wrong** (22, 23): I had counted on one level in thirty for all, but the rule keeps every 7th level of nine reservoirs. Store by store the number falls by the spacing: 157 at spacing 7 → 22.4, 112 at 23 → 4.7, 239 at 101 → 2.0 (run A; the same in run B). So a wider spacing for these nine would bring them to about 5 as well, at the price of larger fluctuations in between (now at most a factor 3.9 in the variance). A spacing learned from the measured $\lambda$ of each store would need no names either; not tried.

**Do finer time steps hurt?** *Not the bound, if the levels with a variable keep a fixed distance in hours* and the second step is exact. Then the levels add to $\lambda$ and to $\ell$ by their number per year, not per step; and the rooms in between fluctuate less, not more ($P_a\sim$ (gap in hours) $\times$ (step) $\times$ (power/size)$^2$). With a variable at *every* level both grow, as measured for hydrogen (§31.4) and as the reviewer computed for spells. Not shown: how the other near limits (units, lines, powers) group when steps are refined, since a slow plant or line stays near for more steps. No states with fine steps and near-optimal capacities exist yet; X34 will bring them.

**What it says for the sampler.** The number of variables on levels should follow the hours, not the steps. A Gaussian second step is refused at walls without a variable, so in practice only levels that others imply can go: the rule of 26, X34. In theory the variables may also be thinned by a fixed pattern; then the second step has to respect the walls in another way.

## 31.11 A rule that chooses anew in every round
Added 2026-12-25. *Question:* §31.9 and §31.10 need a *fixed* set of limits with a variable. The sampler uses the rule of [26](26_skipping_walls.md): in every round it names limits one after another, depending on the variables drawn so far, and leaves out those already implied. Which limits "count" then?

*Predictions, before the counts* (rule as implemented, $z=5$, $k_w=50$, $k=32$; saved states of H60, 40 nodes, daily steps; $p_a(x)$ the probability that limit $a$ is named in state $x$, $\bar p_a$ its mean over the run): (1) crowding number of a store's levels with weights $\bar p_a$: reservoirs at most 10 (70 %), hydrogen at most 10 (60 %). (2) In the two states with long spells: at most 30 expected variables among the near limits of the empty reservoir (60 %; 24 and 125 limits). (3) Reservoirs outside such spells: at most 6 variables a year on their levels (65 %).

*Predictions, before the second count* (what the theorem below needs besides): (4) far limits, $M$ defined in Theorem 47, for every store and ten states: at most 1.5 at $\delta=0.03$ (75 %). (5) Uninterrupted runs of near levels of one store (gaps of at most 2 steps): at most 8 expected variables on any (75 %).

*Prediction, before the third count* (whole year and grid as in §31.9, level limits weighted with the weight of Lemma 48, $\min(1,\text{full power per step}/\text{mean room})$, all else 1): seasonal band at most 6 judged at 40 nodes (65 %) and at 256 (60 %), the other bands as before.

*Predictions, before the counts after the review* (one set of weights for everything: $\bar p$ = mean of the rule, taken from the other run; realised numbers instead of expected ones): (6) crowding number of the worst single store, direction from one run and value from the other: at most 4 (65 %); year and grid at most 4.5 in every band, led by the dump branches (75 %). (7) $M$ for the set really named, rooms above $\delta_a$: at most 2 in 99 % of the draws (70 %), at most 4 in all (60 %). (8) Groups with these weights in the two states with long spells: at most 10 limits really named in any group (70 %), with $\eta\ge0.1$.

**Theorem 45 (a limit counts by how often it is named).** *Let a rule name limits one after another, each at most once, reading only the variables drawn so far, $V$ the set it named, $p_a(x)=P(a\in V|x)$ and*
$$G_p(x)=\sum_ap_a(x)\,\frac{a_aa_a^\top}{u_a^2}.$$
*(inverse on its range, $+\infty$ outside). If $\mathrm{Var}f\le c_p\,\mathbb E\nabla f^\top G_p^{-1}\nabla f$ for all $f$, then $\mathrm{Var}f\le(1+Jc_p)\,\mathbb E\mathrm{Var}(f|V,\rho_V)$: a round with exact second step relaxes in at most $1+Jc_p$ rounds.* ($J\approx k$, Theorem 16; the largest one if limits have different $k$.)

*Proof.* The probability of $(V,\rho_V)$ given $x$ is $\prod_{a\in V}u_ag(\rho_au_a)$ where the rule allows it. Its score is $\sum_{a\in V}\frac{a_a}{u_a}S_a$, $S_a=1+t_ag'(t_a)/g(t_a)$, and each $S_a$ has mean 0 and variance $J$ given all that came before. So $e_a=1_{a\in V}S_a/\sqrt{Jp_a}$ are orthonormal given $x$. For $h(x)=\mathbb E[\varphi(V,\rho_V)|x]$: $\nabla h=\sum\sqrt{Jp_a}\,\gamma_a\frac{a_a}{u_a}$ with $\sum\gamma_a^2\le\mathrm{Var}(\varphi|x)$, so $\nabla h^\top G_p^{-1}\nabla h\le J\,\mathrm{Var}(\varphi|x)$. The rest as in Theorem 16 (2). $\square$

- Since $G_p\le G$, $c_p\le c_*$: the statement of Prop. 22 (2), now with a number.
- *Computed exactly* (`scripts/check_adaptive_rule.py`: an interval, a cost, two or three limits, rules that skip what is implied, $k=8$ and 30, twelve cases): rounds are 0.5 to 0.6 times the bound at $k=8$ and 0.8 to 0.9 times at $k=30$. (A first run with evenly spaced cells violated the bound; at the wall its cells differed by a factor of three. With cells fine at the walls three resolutions agree.)

**Lemma 46 (a Hardy inequality without dimension).** *$\mu$ log-concave on a convex set with limits $a$, its exponent of curvature at least $H\ge0$. Let $N_x(v)=\max\big(|v|_H,\ \max_a\frac{|a_a\cdot v|}{u_a(x)}\big)$ and $N_x^*$ the dual norm. Then*
$$\mathrm{Var}F\le C_0\,\mathbb E\,N_x^*(\nabla F)^2,\quad C_0=\tfrac4{\ln^22}=8.33;\qquad\text{so}\quad\mathrm{Var}F\le C_0\,\mathbb E\,(1+\ell(x))\,\nabla F^\top\Big(H+\sum_aw_a(x)\frac{a_aa_a^\top}{u_a^2}\Big)^{-1}\nabla F$$
*for any weights $w_a(x)\ge0$ with sum $\ell(x)$. Limits without weight, and their number, do not appear.*

*Proof.* If the first claim fails for some $F$ of mean 0, the localisation lemma (Lovász and Simonovits 1993; Kannan, Lovász and Simonovits 1995) gives a segment with direction $v$, $|v|=1$, and on it a log-concave density $\psi$ of curvature at least $|v|_H^2$ with $\int F\psi=0$ for which it fails too (applied to $F^2-C_0N^{*2}-\epsilon$ with a small $\epsilon>0$, $F$ smooth and bounded). There let $w(t)$ be the smaller of $|v|_H^{-1}$ and the distance to the nearer end of the segment. With $Q$ the distribution function, $\min(Q,1-Q)\le w\psi/\ln2$: for the distance this is Lemma 3 of 21; and on the side where $\psi$ falls the rest is at most $\psi\int_0^\infty e^{-|v|_H^2s^2/2}ds=1.26\,\psi/|v|_H$. Hardy: $\mathrm{Var}F\le\frac4{\ln^22}\int w^2(\nabla F\cdot v)^2\psi$. Both parts of $w$ are at most $1/N_x(v)$, since the segment lies inside the set, and $|\nabla F\cdot v|\le N_x(v)N_x^*(\nabla F)$: contradiction. Second claim: $v^\top(H+\sum w_a\frac{a_aa_a^\top}{u_a^2})v\le(1+\ell)N_x(v)^2$. $\square$

- *Known:* without $H$ this is the inequality in the Hilbert metric behind the $16m$ of 08 §8.5 (Lovász 1999; Lovász and Vempala 2007; Gu et al. 2026). New here, as far as I know: the curvature, and weights that depend on the state.
- **For every system with convex costs, at once:** $c_p\le8.33\,\max_x\mathbb E[|V|\,|x]$. *What counts is the number of variables a round draws, not the number of limits.* Still useless as a number for a whole year.
- **It replaces Lemma 44** (constant $8.33(1+\ell)$ instead of $46\,\ell$, shorter, and for rules).

**Theorem 47 (Theorem 43 for a rule).** *Costs linear. Fixed reference weights $\bar p_a\in[0,1]$; $\bar G=\sum\bar p_a\frac{a_aa_a^\top}{\bar u_a^2}$ regular; $\lambda$ the largest eigenvalue of $\mathrm{Cov}(\sqrt{\bar p_a}\,y_a)$; $P_a\ge a_a^\top\bar G^{-1}a_a/\bar u_a^2$; near: $u_a<\delta_a\bar u_a$, $\delta_a=\delta\max(1,\sqrt{P_a})$; $\tau=C\ln m/\delta^2$. Draw $z$ as in Theorem 41 (precision $\tau\bar p_a$ on $y_a$) and two independent states $x,x'$ from $\pi_z$; that is, two typical states whose rooms differ by a share $\delta_a/\sqrt{\ln m}$ of their mean. Run the rule at $x$: it names $V$. Let $q$ be the probability that one of these fails:*
1. *(near limits) $N=N_\delta(x')$ falls into groups, weakly coupled with $\eta$, and $V$ contains at most $\ell$ limits of each group;*
2. *(far limits) $\displaystyle\sum_{a\in V\setminus N}\frac{a_aa_a^\top}{u_a(x')^2}\le\frac M{\delta^2}\,\bar G$.*

*Then for $f$ with values in an interval of length 1*
$$\mathrm{Var}f\le C\,(1+C_K\tau\lambda)\Big(1+J\,\frac{(1+\ell)(1+M/\ln m)}\eta\Big)\Big(\mathbb E\mathrm{Var}(f|V,\rho_V)+q+m^{-p}\Big):$$
***rounds at most $k\,\lambda\,\ell\,(\ln m+M)/(\eta\,\delta^2)$.** Both conditions speak of the limits really named in a typical state; a run can test them* (with $x'=x$, as the scripts do; the pair differs from that only at limits close to the threshold $\delta_a$).

*Proof.* Theorem 41: given $z$ a Gaussian of precision $\tau\bar G$, cut by all limits; $\mathrm{Cov}(\pi)\le\lambda\bar G^{-1}$. Fix $z$. For all $z$ but a set of probability $Cq$ there is an $x'$ for which the rule, run at $x\sim\pi_z$, breaks 1 or 2 with at most $C$ times its probability $q_z$ given $z$ (of mean $q$), with $N(z)\subset N$, and with all rooms within $\frac{\delta_a}{24}\bar u_a$ of their means under $\pi_z$ (Markov; the last holds except with probability $m^{-p}$; step 1 of Theorem 43).
*The stopped rule.* Let it stop just *before* it would name an $(\ell+1)$-th limit of a group, or one with which 2 fails. This depends on $z$ and on what is named, not on $x$, so within $\pi_z$ it is a rule. It agrees with the full rule except on an event that it sees, of probability $Cq_z$: $D:=\mathbb E\mathrm{Var}(f|V,\rho_V)\ge D_{\rm stopped}-Cq$ on average over $z$ (knowing $z$ as well only lowers $D$). Write $V'$, $p'$ for it.
*Claim:* in $\pi_z$, $\mathrm{Var}h\le c\,\mathbb E\nabla h^\top(G_{p'}+\tau\bar G)^{-1}\nabla h+e$ for bounded $h$, $c=C(1+\ell)(1+\frac M{\ln m})/\eta$, $e=m^{-p}$. With Theorem 45 and $\mathrm{Var}h\ge(\mathrm{Var}f-D)^2/\mathrm{Var}f$ for $h(x)=\mathbb E[\mathbb E(f|V',\rho)|x]$ this gives $\mathrm{Var}f\le(2+cJ)D+e$, and the theorem.
*Cut-offs:* $\theta(x)$ falls from 1 to 0 as some $|y_a(x)-y_a(x')|$, $a\notin N$, goes from $\frac{\delta_a}{12}$ to $\frac{\delta_a}6$. Its slope in the metric $\tau\bar G$ is at most 1, and $\theta=1$ except with probability $m^{-p}$, since rooms have the width $\sqrt{P_a/\tau}$ in $\pi_z$ and those of $x'$ are close to their means. So one may drop the walls outside $N$ (step 2 of Theorem 43), and all far rooms are within a factor 1.2 of those at $x'$. By 2, $\sum_{a\notin N}p'_a(x)\frac{a_aa_a^\top}{u_a(x)^2}\le\frac{1.5M}{\delta^2}\bar G$ where $\theta>0$.
*Groups* relax each other as in step 3. *One group:* let $F(w)=\mathbb E[h|w]$. The first claim of Lemma 46 with $H=\tau J_\beta$ has no weights in it: $\mathrm{Var}_\beta F\le C_0\mathbb E_\beta N^*_w(\nabla_\beta F)^2$. Jensen brings $\nabla h$ in place of $\nabla F$; *then*, at each $x$, $N^*_w(\xi)^2\le(1+\ell)\,\xi^\top(\tau J_\beta+D'_\beta(x))^{-1}\xi$, since $\sum_{a\in\beta}p'_a(x)\le\ell$. *Together* as in step 5: $v^\top(G_{p'}+\tau\bar G)v\le\sum_\beta(L_\beta v)^\top D'_\beta L_\beta v+(\frac{1.5M}{\delta^2}+\tau)v^\top\bar Gv$. $\square$

- A fixed set is the case $V$ constant, $M=1$. (This also closes a gap in §31.9: the cut-offs at limits without a variable have no small slope in $G_{\rm on}$, but they have in $G_{\rm on}+\tau\bar G$.)
- *My first version* asked for 2 for every state with rooms above $\frac{\delta_a}6$. That is true with $M\approx53/\delta$ only (review: sharp), which makes the bound $\delta^{-3}$.

**Lemma 48 (levels under the rule of 26).** *Rooms of levels in units of the largest possible change per step (inflow and spill included); a variable on every limit of power; $k_w>z^2$; estimates cut to the possible range, as in `thin.jl`, and their bias corrected; weights $\bar p=\min(1,1/\bar u)$ for level limits; $P_a$ from the store alone. Then the level limits satisfy condition 2 with $M\le C\ln m/\delta$ except with probability $m^{-p}$, for every path of the level, any length of the year and any size.*

*Proof.* One wall. Sort the levels by room into scales $U_j$, $u\in[a_j,(1+r)a_j)$, $a_j=(1+r)^j$, and the year into windows of $n_j=\lceil c\,a_j\rceil$ steps, $r$, $c$ small. *In a window the rule names at most $C\ln m$ limits of $U_j$, except with probability $m^{-p}$:* if a named limit's own variable gives $u_s$ up to a factor $1\pm r$, and the estimated changes in the window are right up to $ra_j$, then it implies all others of $U_j$ in the window, because $z^2\big(\frac{(1+r)^4}{k_w}+\frac Ck\frac{n_j}{a_j^2}\big)<(1-4r)^2$. The first fails with a probability $q_0<1$, independently at each named limit: a geometric number. The second fails with probability $Ce^{-ca_j}$ (Hoeffding), which is below $m^{-p}$ for $a_j\ge C\ln m$; below that $n_j\le C\ln m$ anyway. (That all windows share the same estimated changes does no harm.) Now, with $\max_wv^2\le\frac2{n_j}\sum_wv^2+2n_j\sum_w(\Delta v)^2$, the second term absent for $n_j=1$,
$$\sum_{t\in V\cap U_j}\frac{v_t^2}{u_t^2}\le\frac{C\ln m}{a_j^2}\sum_w\Big[\frac1{n_j}\sum_{s\in w}v_s^2+n_j\sum_{s\in w}(v_{s+1}-v_s)^2\Big].$$
All levels in such a window have rooms of the order $a_j$, so each counts in $O(1)$ scales. The second part is at most $C\ln m\sum(v_{s+1}-v_s)^2$, which the limits of power give in $\bar G$. The first is at most $C\ln m\sum v_s^2/(u_s^2\max(1,u_s))$, and with $u_s\ge\frac\delta2\bar u_s$ at most $\frac{C\ln m}{\delta^3}\sum\bar p_sv_s^2/\bar u_s^2$. *A year shorter than the window:* then all rooms at this scale are of one size, and $O(\ln m)$ limits are named; each costs $\frac{v_a^2}{u_a^2}\le\frac{P_a\bar u_a^2}{\delta_a^2\bar u_a^2}v^\top\bar G_iv\le\frac1{\delta^2}v^\top\bar G_iv$, $\bar G_i$ the part of store $i$. $\square$

- Here $P_a>1$ is needed, not only harmless as I had written. Losses, and windows around the closed year, change constants only.
- *No names:* a store is a quantity whose changes per step are bounded by other limits. If a change has no upper limit (spill without limit), the lemma says nothing.
- In numbers the lemma is far too careful: it lets the level move at full power all the time.

**Measured with one set of weights** (after the review; `scripts/check_rule_theorem.jl`, `check_crowding_bands.jl … pbar=`, `check_near_limits.jl … rule=`; the rule as implemented, H60, 40 nodes, daily steps, $\delta=0.03$). $\bar p$: the mean share of draws in which the rule names a level limit, *taken from the other run* where $M$ and the groups are judged; "judged": direction from one run, value from the other, a lower bound; "one run": with noise, too large.

| kind | variables per store and year (of 730), median, most | crowding number, worst store, all levels: judged (§31.4), one run | the same with $\bar p$: judged, one run | $M$ of the levels really named: 99 %, largest |
|---|---|---|---|---|
| reservoirs | 4, 86 | 234, 235 to 268 | **0.9**, 0.9 | 1.00, 1.39 |
| hydrogen | 78, 120 | 8.0, 16 to 18 | **1.2**, 2.0 | 0.90, 0.95 |
| pumped storage | 522, 562 | 1.3, 9 | 1.3, 7.1 | 0.99, 1.00 |
| batteries | 526, 555 | 0.9, 5 | 0.8, 5.3 | 0.99, 1.00 |

| year and grid, judged (one run) | seasonal | 3 to 8 half waves | 9 to 26 | 27 to 78 | 81 to 357 | worst single step |
|---|---|---|---|---|---|---|
| 40 nodes, all limits a variable, §31.9, §31.4 | 70 (88) | 3.3 (9.8) | 3.7 (5.5) | 4.2 (5.5) | 3.9 (5.2) | 7.8 |
| 40 nodes, rule, $\bar p$ | **3.3** (8.0) | 4.0 (6.7) | 3.9 (5.3) | 4.2 (5.5) | 4.0 (5.2) | 7.9 (28) |
| 40 nodes, weights of Lemma 48 | 3.0 (12) | 3.4 (7.9) | 3.8 (5.4) | 4.2 (5.5) | 3.9 (5.2) | 7.9 (28) |
| 256 nodes, weights of Lemma 48 | 2.4 (45) | 2.2 (24) | 3.1 (8.0) | 3.4 (7.0) | 3.6 (6.7) | not counted |

| groups of near limits, state | near limits | largest groups | limits *really named* in these, most of 25 draws |
|---|---|---|---|
| run A, first | 3 473 | 24, 6, 5 | 1, 6, 5 |
| run B, first | 3 577 | **125**, 8, 7 | **7**, 8, 7 |
| run A, middle | 3 468 | 8, 7, 4 | 8, 7, 4 |
| run B, last | 3 391 | 4, 4, 4 | 4, 4, 4 |

- **All three numbers of the theorem are small:** $\lambda$ about 4 in the bands and 8 at the worst step, $\ell\le8$, $M$ about 1 per store, with $\eta\ge0.1$. What leads in $\lambda$ is the kink of one node (dump branches). In $\ell$ it is a tie, 8 for a kink and 7 for the spell.
- *The rule matters for two kinds of store,* reservoirs and hydrogen. Pumped storage and batteries keep most of their variables and were not crowded before either. Their one-run values are mostly noise, but nothing here excludes a 4.
- *How exact "the same weights" is:* $M$ and the groups use $\bar p$ of the other run, $\lambda$ the mean of both runs. The two differ by at most a factor 2 in the bad direction, so the statement holds up to 2.
- *Upper end:* the seasonal value is pooled over three frequencies; a single one can have up to three times as much, 10 judged or 24 in one run. For reservoirs one by one that is excluded, for all stores together it is not. At 256 nodes the slow bands are not resolved.
- *$M$ for all limits together:* limits that always have a variable add at most 1. With the levels and the branches of §31.13 that makes about 6 in the worst draw seen at 40 nodes, beside $\ln m=13$.
- *How much was looked at:* $M$ of the levels twelve states; groups four states, 25 draws each.
- *With the weights of Lemma 48* (proved, not only measured; unit: the largest possible change per step, inflow included): one store alone at most 9.6 for reservoirs (median 2.6) and 10.8 for hydrogen (8.4), one run of 100 states. An earlier version of the scripts left the inflow out of the unit; the bands hardly changed.
- *Predictions:* (1) right; (2) right; (3) reservoirs at most 6 variables a year: **wrong** as said for all, median 4 but 34 to 37 at the 90 % quantile (small reservoirs); (4), (5) right; crowding with the weights of Lemma 48 right; (6), (7), (8) right.
- *Corrected after the review:* I had written "2 to 4 at every time scale", then "between 4 and 8". The first numbers used one set of weights for $M$ and another for $\lambda$, the second range had a wrong lower end (a step is part of the whole, so $\lambda$ is at least about 8). "Judged" is a lower bound throughout.

**What this gives.** *The rule the sampler really uses is inside the theorem, for an exact second step.* A level gets a variable where it is close to a limit and hardly ever elsewhere; that does better than a fixed thinning (§31.10: 22 for the worst reservoir).

**Finer time steps.** *For every store the levels' part of $\lambda$ is at most $\sum_a\bar p_a\mathrm{Var}(y_a)\le T/\bar u$ per wall: how many times a year the store could be emptied. This does not depend on the step.* With $M$ from Lemma 48 the levels therefore add nothing under refinement beyond a logarithm.

**Limits of this section.** Refereed ([reviews/14](reviews/14_rule.md)); a second pass found the repaired theorem and lemma correct. The error $q$ is multiplied by the whole bound: with all constants 1 it would have to be below $10^{-9}$, while the counts say something about $q$ down to some per cent only. So for the real system the theorem names the right quantities; as a number it proves nothing. An exact second step is assumed (§31.12 for the rest). Groups of units and lines at finer steps are not counted.

## 31.12 The Gaussian second step and its refusals
Added 2026-12-25. *Question:* everything above assumes an exact draw of the state given the variables. The sampler draws from a Gaussian and tests; a limit without a variable is a wall the Gaussian does not see. 26 §26.7: "how often a round is refused has no bound". What has to be small is not the mean rate of refusals but the share of rounds in which $Z(\rho)$, the probability to be accepted given the variables, is small: there the chain is stuck for that round.

*Prediction, before the check* (one store, flat price, $E=20$, $T=128$, $k=30$, $k_w=50$; share of rounds with $Z<\frac12$): below 0.3 % at $z=5$ (75 %), below 1 % at $z=4$ (65 %), more than 5 % at $z=2$ (65 %).

**Proposition 49 (Gaussian step and test instead of an exact draw).** *Let $G_\rho$ be the Gaussian given the variables, $w\le1$ the weight of the test, $Z(\rho)=G_\rho(w)$.*
1. *For $\alpha=0$ and all $f$: $\ \langle f,(1-P)f\rangle\ge\mathbb E\big[Z(\rho)\,\mathrm{Var}(f|V,\rho_V)\big]$, $P$ the round with the test. So for $f$ with values in an interval of length 1 it is at least $\frac12\big(\mathbb E\mathrm{Var}(f|V,\rho_V)-\mathbb P(Z<\frac12)\big)$: every bound of this note holds for the real round with twice the rounds and the error $\mathbb P(Z<\frac12)$ (which, like $q$ in Theorem 47, is multiplied by the whole bound). $P$ is a positive operator, so this does bound the rounds.*
2. *Let the rule leave a limit $a$ without a variable only if its estimate from the variables is $\hat u_a>z\sigma_a$, $4\sigma_a^2\ge\mathrm{Var}_{G_\rho}(u_a)$. Let $\epsilon(\rho)$ be the probability, under the* exact *law of $x$ given the variables, that $u_a<2\sigma_a$ for some limit without a variable or $|\rho_au_a-1|>\frac18$ for some limit with one. Let $\min(k,k_w)\ge\ln2m$. Then $1-Z(\rho)\le C\epsilon\sqrt{\ln\frac1\epsilon}+m\,e^{-7\min(k,k_w)/4}$. With estimates whose errors have Gaussian tails, $\mathbb E\epsilon\le Cm^2e^{-c\min(k,k_w,z^2)}$: so $k$, $k_w$ and $z^2$ of the order $\ln m$ suffice, for every network and any length of the year.*

*Proof.* (1) Given $\rho$ the step proposes $y\sim G_\rho$ and accepts with $\min(1,w(y)/w(x))\ge w(y)$. The exact law is $\pi_\rho=G_\rho w/Z$. So the rate from $x$ to $y$ is at least $G_\rho(y)w(y)=Z\pi_\rho(y)$. *Positive:* off the diagonal the rate is $G_\rho(y)\min(1,\frac{w(y)}{w(x)})$, and $\min(w(x),w(y))=\int_0^1 1[s<w(x)]\,1[s<w(y)]\,ds$ is a positive kernel; what stays put only adds to it. $\square$
(2) Let $w=w_V1_A$, $A$ the limits without a variable, $\nu\propto G_\rho w_V$: log-concave with at least the curvature $M$ of $G_\rho$, since $\ln(1-e^{-s})$ is concave. $\pi_\rho=\nu(\cdot|A)$. *Limits without a variable:* $h=\min_{a\notin V}u_a/2\sigma_a$ is concave with slope at most 1 in the metric $M$. So $L(t)=-\ln\nu(h\ge t)$ is convex and increasing (Prékopa), and $L(1)-L(0)\le2\epsilon$ says that its slope is at most $2\epsilon$ on $(-\infty,0]$. If the mean of $h$ under $\nu$ is $-H<0$, then $L(0)\ge\frac{H^2}2$ and $L(-H-s)\le2e^{-s^2/2}$ (concentration), so $L(0)\le2e^{-s^2/2}+2\epsilon(H+s)$; with $s^2=2\ln\frac1\epsilon$ this gives $H\to0$ and $L(0)\le C\epsilon\sqrt{\ln\frac1\epsilon}$. (For a mean above 0 the same with $H=0$.) So $\nu(A)\ge1-C\epsilon\sqrt{\ln\frac1\epsilon}$. *Limits with one:* so $\nu$ and $\pi_\rho$ differ by as little, and $\nu(|\rho_au_a-1|>\frac18\text{ for some }a\in V)\le C\epsilon\sqrt{\ln\frac1\epsilon}$. That is the situation of the proof of Theorem 16 (3), with $V$ for all limits: it gives $G_\rho(w_V)\ge1-C\epsilon\sqrt{\ln\frac1\epsilon}-m\,e^{-7\min(k,k_w)/4}$, where $\min(k,k_w)\ge\ln2m$ keeps $w_V\ge\frac12$ on the larger set it uses. And $Z=G_\rho(w_V)\nu(A)$. $\square$

- *In words:* the Gaussian could only run into a wall it does not see if the true law often came close to it. But the rule has left out only walls that are $z$ standard deviations away, and the true law comes close to those with probability $e^{-cz^2}$. A convex set that is hardly noticed from inside cuts off hardly anything outside. (The same argument as in step 2 of Theorem 43.)
- **This answers 26 §26.7 in the order only.** The probability of $|t-1|>\frac18$ is about $e^{-k/128}$, so as a number (2) would ask for $k$ above 2 000; in use are 32 and 50.
- *Which starts:* with $\mathbb E[Z\,\mathrm{Var}]$ part (1) compares the two rounds directly and needs no warm start. The form with $\mathbb P(Z<\frac12)$ has an additive error, so from there to a given start one needs a density of bounded size, as in Theorem 43.
- *Two repairs after the review:* the term with $m$ and the condition on $k$ were missing; and the code sets $\sigma_a$ by the distance to the wall, which can be smaller than the Gaussian's own spread when both $t$ of a step are small, hence the factor 4 (the proof runs with $2\sigma_a$ and $\frac z2$).
- *The assumption on the estimates:* the change per step $\hat d-d=\big(\rho_+(t_+-1)-\rho_-(t_--1)\big)/(\rho_+^2+\rho_-^2)$ is at most $\sqrt{v}$ times $\sqrt k\,|(t_+-1,t_--1)|$; Gaussian tails, but with a bias of the order $\sqrt{v/k}$ that adds up over a chain of steps. Without the correction by the table of 26 §26.2 the statement holds only for chains of up to about $z^2k$ steps. That the corrected sums have Gaussian tails is assumed, not proved.
- **Computed** (`scripts/check_walls.py 20 128 30 50 z 0.9 1600 skip 0 12 shift refuse`, 864 rounds each, 300 draws per round):

| $z$ | walls with a variable | mean of $1-Z$ | least $Z$ | share $Z<\frac12$ | half years, $\tau$ |
|---|---|---|---|---|---|
| 2 | 0.7 % | 0.004 | 0.86 | 0 | 6 |
| 3 | 0.9 % | below 0.001 | 0.94 | 0 | 7 |
| 4 | 1.3 % | below 0.001 | 0.83 | 0 | 9 |
| 5 | 2.0 % | below 0.001 | 0.997 | 0 | 13 |
| all walls | 100 % | below 0.001 | 0.99 | 0 | 142 |

  *Predictions:* not contradicted at $z=5$ (0 of 864 means below 0.35 %, predicted 0.3 %), right at $z=4$, **wrong** at $z=2$ (more than 5 % expected, none seen). A smaller $z$ also mixes faster, since fewer walls get a variable. For one store $z=3$ would do; but the refusals of all stores add up, and at $10^4$ stores and 80 times the steps the $z=5$ to 6 in use is right.

**On the real runs** (six finished runs, 40 and 256 nodes, 15 000 rounds; rows found by the implementing session, `barrier/scripts/refusals.jl`, docs/barrier_test.md "Refused rounds in a row"; analysed with `scripts/check_refusal_rows.jl`). Refused: 0.085 on average, as chosen by the formula for $k$. The toy has one store and hardly any refusals, so it says nothing about this.

| | refused |
|---|---|
| right after a refusal | 0.115 ± 0.008 |
| two rounds after one, if the round between was accepted | 0.087 ± 0.008 |
| three rounds after one, the same | 0.077 ± 0.008 |
| after a row of 1, 2, 3 | 105 of 1 133, 26 of 105, 5 of 26 |
| after a row of 4 or more | 10 of 15 (longest row 10) |

- *One accepted round ends the memory.* What is seen are **single pairs of state and variables from which most draws are refused**, roughly one in a thousand of those visited (this rests on the five rows of four or more). Rounds in rows of five or more: 0 to 0.4 % of a run. As a loss of speed that is nothing.
- *What it does not show.* (a) That there is no region where the sampler sticks: none was visited in 15 000 rounds; one that is rarely entered would not show. (b) Whether the state or the variables carry a row: with $\alpha=0.85$ the variables are not new, they are reflected (correlation $-0.85$ with the last round, $+0.72$ with the one before).
- *Against Prop. 49:* it asks how often given *variables* are bad, $Z(\rho)<\frac12$; that needs two draws with the same variables and is not measured. The mean rate alone gives little. The test refuses less than $1-Z$ (at $Z=\frac12$ it refuses 0.43 if the limits act independently), so 0.085 means $\mathbb P(Z<\frac12)\le0.20$ for independent limits and nothing in general. That is too much for the bound (an error of 0.20 against $\mathbb E\mathrm{Var}(f|\rho)$ of the order $\frac1{\text{rounds}}$). So on the real system part (1) holds in the form $\mathbb E[Z\,\mathrm{Var}(f|\rho)]$, and the loss is about the factor 0.9 for a function that does not single out the bad variables; for *every* function $k$ would have to be larger, by about $2\ln$ of the factor wanted.
- At 1 730 nodes (738 rounds, still running): 0.099 refused, 0.192 ± 0.035 after a refusal, longest row 8. Higher than at the smaller sizes by two standard errors; to be looked at when the run is complete.

**At 3-hour steps the margin $z=5$ is too small** (H68, start A, 40 nodes × 2 920 steps, 2 500 rounds per arm; added 2026-12-25). Refused: 0.108 without skipping, 0.213 with it. Two causes:

| | without | with `thin=5 kw=50` |
|---|---|---|
| rounds that end without a usable solve (counted in the log) | 43 | 158, about half of them in rounds 500 to 630 |
| solve finished, but 1 to 5 limits missed by the draw | 0.062 | 0.134 |

- *The first cause is numerical,* not a matter of this section: in the bad stretch many solves break off after 1 to 5 iterations, and 26 refusals in a row belong to it. The cause is open. It is *not* what commit 79cf01d repaired (that concerns blocks of 48 stores or more, here they have at most 16). In the record 51 solves end after 1 to 5 iterations, because the preconditioned residual came out not positive or a step not finite, and 96 at the limit of 400. One of the second kind was later reproduced and explained: tiny rooms of dump limits cost the preconditioner its digits (§31.17); those that end after a few iterations are still open. The snapshots do not reproduce it: single precision and the pull back inside remove the very small rooms (implementing session, 2026-12-25; `barrier/scripts/thin_check.jl` now saves the exact state before every broken solve).
- *The second is what Prop. 49 is about.* Counted on saved states (`scripts/check_unseen_walls.jl`: the rule as implemented, then the true room of every limit left out against the estimate $\hat u$ and the spread $\sigma$ of the limit that implied it):

| | $z$, $k_w$ | limits left out | limits left out with room below $\sigma$, per state | rounds with a missed limit, drawn from each store's own Gaussian | level limits with a variable: batteries, hydrogen |
|---|---|---|---|---|---|
| daily | 5, 50 | 58 000 | 0.1 to 0.25 | 0 of 1 600 | 0.72, 0.10 |
| 3 hours | 5, 50 | 618 000 | 3.4 | **0.077** | 0.344, 0.0107 |
| 3 hours | 5.5, 60 | 611 000 | 0.4 | 0.003 | 0.362, 0.0118 |
| 3 hours | 6, 72 | 604 000 | 0 | 0 of 352 | 0.380, 0.0128 |

- **The count explains the excess:** 0.077 against $0.134-0.062=0.072$ in the run. Nearly all of it are batteries (0.071), the rest pumped storage; hydrogen adds nothing. Single states carry it (0.6 to 0.9 of the draws in two of 44), which fits the short rows with one or two missed limits.
- *The estimates are right* (scores with mean $-0.2$ to 0 and spread 1.0). But the Gaussian of the step is in places wider than $\sigma$, as the review had said: with normal tails at $\sigma$ the count would be 0.003.
- **So $z$ has to grow with the number of limits,** as the proposition says: $z^2$ by $2\ln$ of the factor. From 5.5 at 3 hours and 40 nodes that is about 6 at hourly steps with 256 nodes and 6.5 for the full grid, with $k_w=2z^2$. The price is small: a tenth more variables. *Tried on the merged code* (300 rounds each, implementing session): missed 0.143 with 5/50 and 0.060 with 6/72, refused in all 0.180 and 0.097, same iterations; all four predictions of X34's addition hold. *But skipping with 5/50 made the capacity scores 1.5 times slower and missed the rule of X34 (H68), so it is not taken; 6/72 has to show its scores first* (NEXT_EXPERIMENTS X34).
- *Predictions (made before the counts, in the course of the work):* 0.05 to 0.2 limits per state within one $\sigma$ at 3 hours **wrong** (3.4); below 0.02 at daily steps **wrong** (0.1 to 0.25); batteries or pumped storage at 3 hours right; missed in 0.04 to 0.15 of the rounds at $z=5$ right, below 0.005 at $z=6$ right.

**Still not in the proposition:** the reflection ($\alpha>0$: it changes the round to a non-reversible one; it helps in every test); see §31.15. *Inexact solves:* §31.14.

## 31.13 What is crowded now: the limits of one kink
Added 2026-12-25. With the levels out of the way the largest crowding number (judged about 4 in every band, 7.9 at the worst single step) belongs to the limits `dump_branch`: a node with $s$ stores that lose energy has $2^s$ of them, all of the form dump $+$ something from the stores' changes. If the dump is large they all say the same. The rule of 26 does not care what a limit is: *name the branches of a node and step in random order, leave out those that the ones named and the stores' power limits imply.* Exact by Prop. 22.

*Predictions, before the count* (H60 states, $z=5$, branches with $k_w=50$ like the levels): at most 2 of the up to 8 branches named on average (70 %); year and grid together, all bands judged: at most 2.5 at 40 nodes (65 %) and at 256 (60 %).

*Prediction, before the toy* (one node and step: renewable output free of cost, gas at a cost, three stores with losses, so 8 branches; the sampler's round with $\alpha=0.85$, $k=32$, all branches against the rule): relaxation of the dump faster by a factor of at least 1.5 (65 %), gas within 20 % (60 %), acceptance unchanged.

**Counted** (`check_crowding_bands.jl … weights=2 steps=1`: branches weighted by the share of draws in which the rule names them, taken from one run; levels weighted as said; judged, in brackets one run alone):

| nodes, weights of the levels | branches named (of 4 to 8) | seasonal | 3 to 8 half waves | 9 to 26 | 27 to 78 | 81 to 357 | worst single step, median |
|---|---|---|---|---|---|---|---|
| 40, $\bar p$ | 3.1 | 1.4 (3.9) | 1.7 (3.2) | 1.8 (2.4) | 1.9 (2.5) | 1.8 (2.4) | **2.6** (11), 1.5 |
| 40, Lemma 48 | 3.1 | 3.3 (10) | 1.9 (5.8) | 1.6 (2.5) | 1.9 (2.5) | 1.8 (2.4) | **2.3** (11), 1.4 |
| 256, Lemma 48 | 2.4 | 2.4 (40) | 2.0 (22) | 1.0 (5.5) | 1.1 (3.7) | 1.2 (3.3) | not counted |
| *before:* 40, $\bar p$, every branch a variable | all | 3.3 (8.0) | 4.0 (6.7) | 3.9 (5.3) | 4.2 (5.5) | 3.9 (5.2) | 7.9 (28), 3.1 |

| the other two numbers, branches, per node and step ($\delta=0.03$; weights from run A, 24 states of run B) | median | 99 % | 99.9 % | largest |
|---|---|---|---|---|
| $M$ of the branches really named, 40 nodes | 0.003 | 0.61 | 1.1 | 3.9 |
| the same, 256 nodes | 0.003 | 0.60 | 1.1 | 5.0 |
| near branches really named, 40 nodes | | 2 | 3 | 8 |
| the same, 256 nodes | | 2 | 2 | 8 |

**The toy** (`scripts/check_kink_rule.py`, one node and step, 400 chains started from exact draws, 3 500 rounds, $\alpha=0.85$; $\tau$ in rounds, all branches → rule):

| renewable output up to | branches named of 8 | dump | renewable | gas | store |
|---|---|---|---|---|---|
| 1.6 (short) | 1.8 | 64 → 34 | 16 → 14 | 12 → 10 | 17 → 14 |
| 3 | 1.3 | 77 → 38 | 48 → 27 | 8.5 → 8.0 | 14 → 12 |
| 8 (plenty) | 1.1 | 108 → 47 | 105 → 46 | 7.0 → 6.9 | 10 → 10 |
| 3, with $z=3$ | 1.1 | 72 → 33 | 47 → 23 | 8.6 → 7.7 | 14 → 11 |
| 1.6, with $z=2$ | 1.1 | 63 → 25 | 17 → 12 | 12 → 10 | 17 → 13 |

- **The dump relaxes twice as fast, nothing gets slower, no extra solve.** What is thrown away gains as much only with plenty of renewable output (1.8 and 2.3 times; 1.1 in the short case). Accepted 1.000 throughout. Exact: 20 means of dump and gas agree with independent draws within 2.2 standard errors. With $\alpha=0$ the same (313 → 134 rounds, 420 → 155).
- *Predictions:* at most 2 branches named **wrong** (3.1, 2.4); crowding at most 2.5 in every band: right at 256 nodes (2.4), at 40 right with $\bar p$ (1.9), **wrong** with the weights of Lemma 48 (seasonal 3.3; an earlier count with the wrong unit gave 1.6); dump at least 1.5 times faster right (1.9 to 2.5); gas within 20 % right.
- *A first version of the toy was wrong* (it named nearly all branches: the spread of $1/t$ was taken with its far tail, which `thin.jl` cuts at $t=0.15$).
- **What this does to the theorem's numbers** (40 nodes): $\lambda$ falls from about 8 to about 2.6 at the worst step, and to below 2 in all bands. $M$ stays harmless beside $\ln m=13$. $\ell$ does *not* fall in the worst case: a node whose 8 branches are all near and all really named occurs (99.9 % of nodes and steps have at most 3, but a year at 40 nodes has 14 600 of them, so some 15 exceed that in every state). What is left are $\ell$, $\eta$ and $\delta$, the limits near at the same moment.
- *With what care:* judged values are lower bounds; one run alone gives 11 at the worst step, and at 256 nodes the slow bands are not resolved (22 and 40). With the weights of Lemma 48 the hydrogen levels lead the seasonal band again (3.3); with the shares really named they do not (1.4).
- *Whether the real scores gain* depends on how much they share with the dump: here gas hardly does. The place to look are the scores of wind and solar. Test: X35 in [NEXT_EXPERIMENTS](NEXT_EXPERIMENTS.md).

*Predictions, before the counts asked for by the review* (single steps, and the conditions of Theorem 47 with the branch rule; weights from one run, judged on the other): crowding number of the worst single step at 40 nodes, judged: still 6 to 9 with the levels thinned only (75 %), at most 4 with the branch rule as well (60 %). $M$ of the branches really named at a node and step: at most 1.5 in 99 % (60 %). Near branches really named at a node and step: at most 5 of 8 in 99 % (65 %). *Outcome:* 7.9; 2.3 to 2.6; 0.61; 2: all right.

## 31.14 Inexact solves
Added 2026-12-25. *Question:* the solve in each round is stopped early. The law stays exact (Prop. 19 of 22), but given the noise the step is then a fixed map, and §31.12 compares draws. What does the error do to the number of rounds?

*Prediction, before the check* (derived below for a solver that is a fixed polynomial; $\varepsilon^2$ the mean square of the error of the solve in the energy norm, absolute, not relative): the factor by which inexact solves lower the acceptance is $\mathrm{erfc}\big(\frac{\varepsilon}{2\sqrt{1+\alpha}}\big)$ and nothing else, whatever the matrix and its size: within 0.02 for a fixed polynomial (80 %) and within 0.05 for conjugate gradients (65 %), $n=100$ to 3 000, $\alpha=0$ and 0.85.

**Proposition 50.** *Let the solver, given the variables, be a fixed affine map: $f(v)=f^*(v)+e(v)$, $f^*$ the exact solution, and $\varepsilon^2=\mathbb E|e|_M^2$ for $x\sim G_\rho$, $\varepsilon\le c$.*
1. *(rate, $\alpha=0$) For $f$ with values in an interval of length 1, $P$ the round with test and residual: $\ \langle f,(1-P)f\rangle\ge\frac12\,\mathbb E\big[Z\,\mathrm{Var}(f|V,\rho_V)\big]-C\,\mathbb E\min\big(1,\tfrac1Ze^{-c/\varepsilon}\big)$. So an* absolute *error of about $1/\ln(\text{rounds})$ costs a factor 2, whatever $n$.*
2. *(acceptance) Without limits the test accepts with probability $\mathrm{erfc}\big(\frac\varepsilon{2\sqrt{1+\alpha}}\big)$, up to terms that vanish if no single direction carries the error.*

*Proof.* Measure in $|\cdot|_M$ from the mean of $G_\rho$: old state $\xi$, noise $g$, independent standard Gaussians. At $\alpha=0$ the exact new state is $g$, and $v$ enters as $\xi+g$. So with the error the pair is $(\xi,\ g+E(\xi+g)+e_0)$, a Gaussian vector, the image of $(\xi,g)$ under $1+B$ with $\|B\|_{HS}^2+|e_0|^2\le\varepsilon^2$. The logarithm of its density $j$ against $G_\rho\otimes G_\rho$ is a quadratic form of mean $O(\varepsilon^2)$ (the traces cancel) and Hilbert–Schmidt norm $O(\varepsilon)$, so $|\ln j|\le\ln2$ except with probability $2e^{-c/\varepsilon}$ (Hanson and Wright). Since $1+E$ is invertible, $v$ is a function of $x+y$, the same for $(x,y)$ and $(y,x)$; so the test of Prop. 19 is the Metropolis test for $j$: from $x$ to $y$ at the rate $G_\rho(y)\min\big(j(x,y),j(y,x)\frac{w(y)}{w(x)}\big)\ge\frac12G_\rho(y)w(y)$ outside that set. As in Prop. 49 (1); in terms of $\pi_\rho\otimes\pi_\rho$ the set has at most $Z^{-2}$ times its probability. (2) With $r=(1+\frac1\kappa)Me$ the logarithm of the ratio is $\frac1{1+\alpha}(\xi-\eta)\cdot\tilde e$, $\tilde e$ the error in these units; at leading order $\xi-\eta$ is independent of $v$ and has the variance $2(1+\alpha)$ per direction. So its variance is $\sigma^2=\frac{2\varepsilon^2}{1+\alpha}$. It is Gaussian (many directions) with mean $-\frac{\sigma^2}2$ (the test is exact), and $\mathbb E\min(1,e^L)=2\Phi(-\frac\sigma2)$. $\square$

- **Computed** (`scripts/check_inexact.py`: chains of 100, 600, 3 000 unknowns, condition 290 to 760, errors from 0.02 to 2.5): fixed polynomial within 0.009 of the formula, at $n=3\,000$ within 0.028 (500 chains, error of the mean 0.016); conjugate gradients within 0.040. *Predictions:* right.
- *As a bound on rounds:* with an inexact solve the round need not be a positive operator, so part (1) alone bounds only one end of the spectrum. Prop. 51 with $p=1$ closes this.
- *Conjugate gradients are not covered by part (1):* their coefficients depend on the right-hand side. In numbers they behave like a fixed polynomial and need about half the steps of Chebyshev's. For a proof one would freeze the coefficients.
- **How accurate should a solve be?** For small errors the refusals from the solve are $R\approx0.56\,\varepsilon/\sqrt{1+\alpha}$. If each iteration lowers $\varepsilon$ by the factor $e^{-\theta}$, iterations per *accepted* round $\frac m{1-R}$ are fewest at $R=\frac1{1+\theta m}$: *one over the number of e-foldings.* With some 10 of them about one round in ten may be refused because of the solve; a sharper tolerance costs more than it gains. *Without reflections:* at $\alpha=0.85$ a refusal also turns the motion back, and 22 §22.3 asks for all refusals together to stay well below $1-\alpha=0.15$; so rather less. The refusals of the real runs (0.06 to 0.10, all causes) are in this range.
- 22 §22.9 says "an absolute error of about 1 is enough". With the formula that is an acceptance of 0.60 at $\alpha=0.85$; 0.95 needs $\varepsilon=0.12$.

**State of the proof for the real round** (linear costs). Covered, each up to constants, logarithms and small additive errors: hard limits and the flat density (Theorem 41, 47), the rule (45 to 48), the Gaussian step with its test (49), early stopping with fixed coefficients (50). Not covered by these: the reflection $\alpha=0.85$, the separate shift of each store, pairs in time, coefficients of conjugate gradients. §31.15 covers those at once, if one round in some 50 is a plain one. **Not covered at all: kinks.** In the form without burning (H60) the law has the factor $e^{a|d|}$, $a>0$, for the losses of a store (22 §22.8). It is not log-concave, and the plain round has it too. So the statements hold for the form with burning.

## 31.15 Reflections
Added 2026-12-25. The sampler works with $\alpha=0.85$: the noise of a round is $-\alpha$ times the old one plus something new, which saves a factor of several in every test, but the round is then not reversible and no bound above applies.

*The state of the chain* is $(x,z)$, $z$ the normal scores of *all* limits, named or not, with the law $\pi\otimes N(0,1)^m$: independent of each other. The reflection acts on $z$ alone; the rule reads a variable only after naming its limit; the step keeps $\rho$ of the named limits and $z$ of the others; after an accepted step the scores of the named ones are computed anew. So the set $V$ may change in every round, and every round of the code at a fixed $\alpha$ keeps this law (review 14, third pass).

**Proposition 51.** *With probability $p$ let a round be a plain one: all variables drawn anew, $\alpha=0$. If the plain round has the property $\mathbb E\mathrm{Var}(f|V,\rho_V)\ge\gamma\,\mathrm{Var}f$ and is accepted with $Z\ge Z_0$, then the whole chain on $(x,z)$ contracts the standard deviation of every function by at least $1-\frac p2\gamma Z_0$ per round, whatever the rounds in between do, as long as they leave the law invariant.*

*Proof.* A step that leaves the law invariant never increases a standard deviation. For the plain round write $\rho$ for all that the step keeps (the set $V$, its $\rho_V$, the scores of the others). Let $f(x,\rho)$ have mean 0, $a=\mathbb E[f|\rho]$, $b=K_\rho(f-a)$, $K_\rho$ the step given $\rho$; $\|b\|\le(1-Z_0)\|f-a\|$ since $K_\rho\ge Z\pi_\rho$. For any $h(x)$ with $\|h\|=1$: $\langle h,a+b\rangle\le\|\mathbb E[h|\rho]\|\|a\|+\|h-\mathbb E[h|\rho]\|\|b\|$, where the two norms of $h$ have squares $1-s^2$ and $s^2\ge\gamma$. So the round maps $f$ to at most $\sqrt{1-s^2+s^2(1-Z_0)^2}\,\|f\|\le\sqrt{1-\gamma Z_0}\,\|f\|$. $\square$

So the bound for the sampler *with* reflections is $\frac2p$ times that for plain rounds. It says that reflections do no harm; not that they help.

**With small errors.** Theorem 47 does not give the property in this strict form, only for bounded functions and with an error; and Prop. 49 gives $Z\ge\frac12$ only up to rare variables. That is enough. *Let $\mathbb E\mathrm{Var}(g|V,\rho_V)\ge\gamma\mathrm{Var}g-e$ for all $g(x)$ with values in an interval of length 1, and $\mathbb P(Z<Z_0)\le p_b$. Then for every such $f(x,\rho)$ the standard deviation of $P^nf$ falls by the factor $1-\frac p4\gamma Z_0$ per round until the variance is below*
$$\frac8\gamma\Big(e+p_b\big(\tfrac14+\tfrac1{2Z_0}\big)\Big).$$

*Proof.* Let $P_0$ be the plain round, $g=P_0f$, $\|g\|^2=\mathbb E\,\mathbb E[g|\rho]\,a+\mathbb E\,\mathrm{Cov}_\rho(g,b)$. Where $Z<Z_0$ the covariance is at most $\frac14$; elsewhere as above. With $v$ the part of $\mathbb E\mathrm{Var}(g|\rho)$ where $Z\ge Z_0$: $\|g\|^2-\frac{p_b}4\le\sqrt{\|g\|^2-Z_0v}\,\|f\|$ and $v\ge\gamma\|g\|^2-e-\frac{p_b}4$. Squared, divided by $\|g\|^2$ and with $\|g\|\le\|f\|$: $\|g\|^2\le\big(1-\gamma Z_0+\frac{1}{\|g\|^2}(Z_0e+\frac{Z_0p_b}4+\frac{p_b}2)\big)\|f\|^2$. So either $\|g\|^2\le F$, a quarter of the bound above, or $\|g\|^2\le(1-\frac{\gamma Z_0}2)\|f\|^2$. As long as $\|f\|^2\ge4F$ both give $\|g\|\le(1-\frac{\gamma Z_0}4)\|f\|$. A Markov step keeps the interval, so this can be repeated. $\square$

- With Theorem 47: $\gamma=1/R$, $R$ its number of rounds, floor $8R\,\big(q+m^{-p}+\frac54\mathbb P(Z<\frac12)\big)$. As said there, the errors are multiplied by the whole bound.
- *The rare pairs in Prop. 50:* there $K_\rho\ge\frac Z2\pi_\rho$ holds outside a symmetric set $S$ of pairs, $s=\pi_\rho\otimes\pi_\rho(S)$. Then $|\mathrm{Cov}_\rho(g,K_\rho f)|\le(1-\frac Z4)\,\mathrm{sd}_\rho(g)\,\mathrm{sd}_\rho(f)+5s$, so the statement holds with $\frac{Z_0}4$ for $Z_0$ and an error linear in $s$. (Let $M=\frac Z2\pi_\rho$ off $S$. $\langle\tilde g,M\tilde f\rangle$ is at most $\frac Z2s$, since without $S$ it would vanish; $K_\rho-M\ge0$ has row sums at most $1-\frac Z4$ except on a set of probability $2s$. My first argument, filling up on the diagonal, was wrong; review.)
- *Checked exactly* on small random chains (`scripts/check_plain_rounds.py cases=2000`, 2 000 each, 3 to 8 states, random non-reversible steps in between): the strict form reaches at most 0.72 of the true contraction; with one rare bad value of the variables no round is slower than the second form allows.

*Prediction, before the toy* (what the plain rounds cost; the node of §31.13 with the rule, $\alpha=0.85$): with one plain round in 50 the relaxation of the dump gets slower by at most 15 % (70 %), with one in 10 by 20 to 80 % (65 %).

**Computed** (`scripts/check_kink_rule.py plain=…`, 3 500 rounds, 400 chains; $\tau$ in rounds):

| share of plain rounds | 0 | 1 in 50 | 1 in 20 | 1 in 10 | 3 in 10 |
|---|---|---|---|---|---|
| dump | 40 | 39 | 41 | 43 | 54 |
| renewable | 28 | 28 | 29 | 31 | 42 |
| gas | 7.9 | 8.5 | 9.2 | 11 | 17 |

- *Predictions:* 1 in 50 costs at most 15 % right (gas 8 %, dump nothing); 1 in 10 costs the dump 20 to 80 % **wrong** (6 %; gas 34 %).
- **One plain round in 50 brings the reflections, the shifts of the stores, pairs and solves by conjugate gradients under the theorem for a few per cent:** the proposition does not ask what the other 49 do, as long as each is exact. Only the plain round has to meet the conditions of §§31.11 to 31.14 (fresh variables, the rule, a solve with fixed coefficients or a sharp one, linear costs). Kinks without burning stay open, see §31.14.
- *Price in the bound:* a factor $\frac4p=200$. The proved rate is that of one plain round in 50; that the 49 others do most of the work is measured, not proved.
- *For the implementation:* only worth it if the guarantee is wanted. It makes nothing faster. **A trap:** `take!` (`barrier/src/cg.jl`) computes the scores anew only if `alpha > 0`. Setting `alpha = 0` for single rounds would leave scores that depend on the state, and the next reflected round would use them. In a toy of the review (one limit, exact mean 1) that gives a mean of 1.005 with one plain round in ten and 1.032 with every second one. The scores must be computed anew after *every* accepted round. Runs at a fixed $\alpha$ are right.

## 31.16 The clock of a store
Added 2026-12-25. *Question:* Lemma 48 weights a level by $1/\bar u$ (room in units of the largest change per step). The levels' part of $\lambda$ is then bounded only by how often a year the store could be emptied, hundreds of times for a battery. But the rule of 26 names a level again only when the estimated changes since the last named one have spread by about the room. Their spread per step is not the full power but $s$, $\frac1{s^2}=\frac1{\bar e_+^2}+\frac1{\bar e_-^2}$ with the mean rooms $\bar e_\pm$ of the two limits of the change: small if the store runs at full power or is idle. So the natural weight is
$$\bar p_t=\min\Big(1,\ \frac{s_t^2}{\bar u_t^2}\Big),$$
the share of its *own diffusion time* $\bar u^2$ that the level uses up in step $t$. Is $\lambda$ of one store bounded with these weights, for all sizes, lengths of the year and prices? (Yes, see below; the final form of the weights is by cells, because of short valleys.)

*Prediction, before the computation* (one store, power 1, level in $[0,E]$, free ends, cost $\sum c_td_t$, exact by recursion along the year; $E$ from 1 to 100, $T$ up to 3 200; prices flat, white noise, waves, random walks, each at strengths 0.3 to 10, and a search for the worst): with the new weights $\lambda\le3$ in every case tried (60 %); with $1/\bar u$ above 10 for flat prices at $E=100$ (70 %); with all weights 1 above 1 000 there (70 %).

**Lemma 52 (one step).** *Let $(x,x')$ have a density proportional to $\alpha(x)\,\beta(x')\,e^{-cd}$ on $-P_-\le d=x'-x\le P_+$, $\alpha,\beta$ log-concave, units with $P_-+P_+=2$. Let $s$ be the smaller of the mean rooms $\mathbb E(P_+-d)$, $\mathbb E(P_-+d)$, and $\sigma$ the standard deviation of $x$ or of $x'$, whichever is smaller. Then the maximal correlation $\varrho$ of $x$ and $x'$ (over all pairs of functions) satisfies*
$$\varrho^2\ \le\ 1-c_0\min\Big(1,\frac{s^2}{\sigma^2}\Big),\qquad c_0>0\text{ a number.}$$

*Proof.* By symmetry $\sigma=\mathrm{sd}(x')$. Let $\gamma=\alpha e^{cx}$, $A(y)=\int_{y-P_+}^{y+P_-}\gamma$, $b=\beta e^{-cy}$; $x'$ has the density $\mu=bA$, all three log-concave (Prékopa), and given $x'=y$ the law of $x$ is $\gamma$ cut to a window of length 2. $\bar e_+(y)=\mathbb E[P_+-d\,|\,x'=y]$ is the mean height of $x$ above the lower end of the window, $\bar e_-(y)$ the mean distance to the upper end, $F$ the distribution function of $\mu$, $w=\min(F,1-F)/\mu$.

*(a) For every $y$: $\min(\bar e_+(y),\bar e_-(y))\ge\frac1{14}\min(s,w(y))$.* As the window moves up, the height falls stochastically and $x$ rises ($\gamma$ log-concave), so $\bar e_+$ is nonincreasing with slope at least $-1$. Let $x_0$ be the largest point with $(\ln\mu)'\ge\frac2s$ to its left. There $(x_0-x')_+$ is at most exponential with rate $\frac2s$, so $s\le\mathbb E\bar e_+(x')\le\bar e_+(x_0)+\mathbb E(x_0-x')_+\le\bar e_+(x_0)+\frac s2$: $\bar e_+\ge\frac s2$ at $x_0$ and to its left. A log-concave density on $[0,\infty)$ with the value $F_0$ at 0 has a mean of at most $1/F_0$ (it crosses $F_0e^{-F_0t}$ once, from above). So $-(\ln A)'(x_0)\le1/\bar e_+(x_0)\le\frac2s$, and $(\ln b)'\le\frac4s$ to the right of $x_0$. Now let $y>x_0$ and $\varepsilon=\bar e_+(y)\le\frac s{14}$. A log-concave height of mean $\varepsilon$ exceeds $t$ with probability at most $e^{1-t/\varepsilon}$. So $A(y+4\varepsilon)\le\frac1{10}A(y)$, and since $\ln A$ is concave, $A(y+t)\le A(y)e^{-0.57t/\varepsilon}$ for $t\ge4\varepsilon$; before that $A$ grows by at most 1 %. $b$ grows by at most $e^{4t/s}\le e^{0.29t/\varepsilon}$. Integrated: $1-F(y)\le9\varepsilon\mu(y)$, so $w(y)\le9\,\bar e_+(y)$. The same from the other side for $\bar e_-$.

*(b)* In the coordinate $\varphi=\int dy/w$ from the median $x'$ has *exactly* the density $\frac12e^{-|\varphi|}$. $w$ is 2-Lipschitz (log-concavity of $F$ and $1-F$) and at most $4\sigma$. A log-concave room of mean $e$ is below $\delta$ with probability at most $\frac\delta{e-\delta}$. So the laws of $x$ given $y$ and given $y'$ differ by at most $\frac18$ in total variation if $|y-y'|\le\frac19\min_{\pm}\bar e_\pm$ at both. By (a) that holds if $|\varphi-\varphi'|\le c\,\theta$, $\theta=\min(1,\frac s\sigma)$, because $\min(s,w)\ge\frac14\theta w$.

*(c)* The chain $x'\to x\to x''$ is reversible with law $\mu$ and gap $1-\varrho^2$. The two-sided exponential law has Cheeger constant 1, and from points at a distance of at most $c\,\theta$ the next steps overlap by $\frac78$. So its conductance is at least $c\,\theta$ (Lovász and Simonovits) and its gap at least $c_0\theta^2$. $\square$

**Weights by cells.** *Clock* of the store: $\Theta_t=\sum_{i<t}s_i^2$, $s_i$ the smaller mean room of the change in step $i$ (several units at the node, each with a linear cost: the sum of their squares). A level limit with mean room $\bar u_t\in[2^j,2^{j+1})$ belongs to the cell $(j,\lfloor\Theta_t/4^j\rfloor)$: same scale, and the same stretch of the clock, as long as the room squared. Its weight is $\bar p_t=1/N_t$, $N_t$ the number of limits (of this wall) in its cell. *Every cell has the total weight 1, however many steps it has.* (Where the room changes slowly this is the weight $s_t^2/\bar u_t^2$ above. A bottom that a store passes every day at full power gets a weight too.)

**Theorem 53 (the levels of one store do not crowd).** *One store with linear costs: any prices, size, power, number of steps and number of units at its node; start and end free or fixed. With the weights by cells the crowding number of all its level limits is at most a number $C$.*

*Proof.* The levels are a Markov chain in time; a step with several units is a chain of steps of Lemma 52. $\sigma_t$: standard deviation of $x_t$. Four facts:
1. $|\mathrm{Corr}(x_t,x_r)|\le e^{-R}$, $R=\frac{c_0}2\sum_i\min(1,s_i^2/\min(\sigma_{i-1},\sigma_i)^2)$ over the steps between (Lemma 52; maximal correlations of a Markov chain multiply).
2. $|\mathrm{Cov}(x_t,x_r)|\le\min(\sigma_t^2,\sigma_r^2)$: $\mathbb E[x_r|x_t]$ has slopes in $[0,1]$, and the other way round.
3. $\sigma_{i+1}^2\le\sigma_i^2+s_i^2$, in both directions of time: by 2, and since a log-concave room has a standard deviation of at most its mean, the change has at most $s_i$.
4. $\sigma_t\le\bar u_t$, for the same reason.

*A cell that is passed costs a factor.* Let $t$ have scale $j$, and let the clock run on by at least $4^j$ until $r$. Up to that point $\sigma_i^2\le4^{j+1}+4^j$ by 3 and 4, so the sum in 1 is at least $\frac15$: $R\ge\frac{c_0}{10}$.
*One wall, Schur's test with the weights $\sqrt{\bar p}$:* $\lambda\le\max_t\sum_r\bar p_r|\mathrm{Cov}(y_t,y_r)|$. For $r$ of scale $j$ the covariance is, by 1, 2 and 4, at most $\min(K_j,e^{-R})$, $K_j=\min\big(\frac{2^{j+1}}{\sigma_t},\frac{\sigma_t}{2^j}\big)$. Of the cells of scale $j$ after $t$ the $n$-th has $R\ge\frac{c_0}{10}\lfloor\frac{n-1}2\rfloor$. So scale $j$ gives at most $CK_j(1+\ln\frac1{K_j})$, and the sum over $j$ is a number, since $K_j$ falls geometrically on both sides of $\sigma_t$. Two walls: twice that. $\square$

- **In words:** a level that has moved, by its own random changes, as far as its room is wide has forgotten where it was. Changes that are forced (full power, or no profit) do not move the clock, and then the rule needs no new variable either.
- *What it replaces:* "the levels' part of $\lambda$ is at most $T/\bar u$" of §31.11. The new bound contains neither the length of the year nor the time step nor the size. A constant factor in the weights costs at most the same factor in $\lambda$.
- *With the limits of power,* which always have a variable: Theorem 37 bounds their crowding number by a number ($\lambda\le2c_*$, §31.1), and together it is at most twice the sum.

**Lemma 54 (far limits, with the same weights).** *Rule of 26 with $k,k_w,z^2$ of the order $\ln m$, assumptions as in Lemma 48, rooms between $m^{-C}$ and $m^C$ in units of the power. With the weights by cells the level limits satisfy condition 2 of Theorem 47 with $M\le C\,(\ln m)^4/\delta^2$ except with probability $m^{-p}$, for every path.*

*Proof.* As for Lemma 48, with the clock instead of the time. All rooms of a state are at most $C\ln m$ times their means. Take levels whose true room is about $a$ and whose clocks differ by at most $a^2/L$, $L=C\ln^2m$: the spread of the estimated changes between them is at most $\big(\frac Ck\ln^2m\sum s_i^2\big)^{1/2}$, small against $a$. So a named one whose own variable is right up to a small factor implies all the others, *also on other days and if the level was far away in between*, and at most $C\ln m$ are named. A cell $Q$ of scale $j$ has at most $1+4^jL/a^2$ such stretches, and far means $a\ge\delta2^j$. So its named far limits contribute at most $\frac{CL\ln m}{\delta^4}\,4^{-j}\max_Qv^2$, summed over $a$. And $\max_Qv^2\le2\sum_{t\in Q}\frac{v_t^2}{N_t}+2\cdot4^j\sum_{i\in Q}\frac{(\Delta v_i)^2}{s_i^2}$, since the clock runs by at most $4^j$ in $Q$. Both parts are in $\bar G$; each step lies in at most one cell per scale, and there are at most $C\ln m$ scales. $\square$

**So for one store two of the three numbers of Theorem 47 are bounded for good:** $\lambda\le C$ and $M\le C\,\mathrm{polylog}(m)/\delta^2$, with the same weights. The third (open here; §31.18 does without it): $\ell$, the number of *near* limits really named in a group. A large store that stays near empty for a long time may collect many (counted: 7 in the longest spell, §31.11). There the small scales relax fast by themselves, and the theorem does not use that.

**Computed, one step** (`scripts/check_clock_step.py`: random log-concave $\alpha,\beta$ and prices and a search, 8 000 to 18 000 cases per seed, five seeds): smallest $(1-\varrho^2)/\min(1,s^2/\sigma^2)$ is **0.12**, the same at every size from 3 to 20; claim (a) holds with 0.47 in place of $\frac1{14}$.

**Computed, whole stores** (`scripts/check_clock.jl`, power 1, crowding number of all level limits, exact):

| prices, strength | $E$ | $T$ | cells | $s^2/\bar u^2$ | $1/\bar u$ | all weights 1 |
|---|---|---|---|---|---|---|
| flat | 30 | 3 200 | 0.8 | 0.21 | 6.4 | 97 |
| flat | 100 | 3 200 | 0.4 | 0.13 | 13 | 660 |
| random walk, 3 | 30 | 3 200 | 1.2 | 1.2 | 4.1 | 51 |
| random walk, 3 | 100 | 3 200 | 1.2 | 1.1 | 3.5 | 46 |
| full cycle every day, 10 | 10 | 3 200 | 1.0 | | | |
| waves, blocks, noise, random walks, one year's cycle, 0.3 to 10 (40 cases) | 3, 10 | 400 | at most 1.5 | at most 1.1 | at most 2.8 | at most 13 |
| the worst found by search | 1, 3, 10 | 60 to 200 | **2.5**, 2.0, 1.7 | 2.5, 2.0, 1.9 | | |

*Predictions:* at most 3 with $s^2/\bar u^2$: right. With cells at most 3 in the cases of the table and 5 in the search (made before that run): right. Above 10 with $1/\bar u$ at $E=100$: right (13). Above 1 000 with all weights 1: **wrong** (660; the year is shorter than the $E^2$ steps such a store needs to forget).

**Limits.** One store at given prices; in the whole system the prices respond, and stores influence each other (measured in §31.11: with the weights of the real rule the worst single store has 1.2 to 1.3). A closed year is covered for a given start level only. Kinks without burning are not covered. Not refereed.

## 31.17 Tiny rooms cost no digits if they come in as a correction
Added 2026-12-25. *Question of the implementing session:* one solve of H68 broke off and could be repeated from its exact state (40 nodes, 3 hours). Five steps have limits `dump_branch` with rooms of $10^{-5}$ to $10^{-4}$ MW and lose their digits. Is that the cause, and would the skipping of X35 cure it?

**Cause, tested on the kept state** (only the variables of single groups of limits changed, everything else the same):

| changed | iterations | log of the residual's factor |
|---|---|---|
| nothing | 400, broke off | $-20.6$ |
| `dump`, `dump_branch` at least 0.01 MW, only in the five steps | 136 | 0.02 |
| the same, everywhere but in the five steps | 400, broke off | $-20.6$ |
| all other limits at least 0.01 MW | 151 | $-0.03$ |
| rule of X35, two seeds | 400 broke off; 335 finished | $-75$; 0.01 |

The guess was right for the digits. For the break-off, tiny rooms elsewhere have a share too: without them the same five steps still lose their digits, and the solve just gets through. **X35 is no cure:** of the 84 branch limits with a room below 0.01 MW the rule leaves out none, and it cannot: hardly anything implies a limit with almost no room.

**Why digits are lost.** A limit with several coordinates and a tiny room is a row $b_a$ of weight $W_a=k\rho_a^2$ far above all others. In the first of its coordinates that is harmless. In the others the pivot is $W_ab^2$ minus nearly the same, and what remains is round-off. The tiny room itself is well determined: the limit simply acts as an equation. Limits with one coordinate only (3 444 units of unserved load below 0.01 MW) cost nothing.

**Lemma 55.** *Step with matrix $H=B'WB$, levels $G=B'Wg$, $E=g'Wg$; wanted are $H^{-1}$ and $F=E-G'H^{-1}G$. Cap the weights of a few limits, $W=W^c+D$ with $D>0$ on the rows $b$ (levels $g_b$) of these limits, and let $H_c,G_c,F_c$ belong to $W^c$, $H_c$ positive definite. With $V'=bH_c^{-1/2}$, $N=V'V$, $J=g_b-bH_c^{-1}G_c$:*
$$F=F_c+J'(D^{-1}+N)^{-1}J,\qquad -H^{-1}Gc=y_c-H_c^{-1}b'(D^{-1}+N)^{-1}Jc,\quad y_c=-H_c^{-1}G_cc,\qquad H^{-1}=H_c^{-1}-H_c^{-1}b'(D^{-1}+N)^{-1}bH_c^{-1}.$$

*Proof.* $c'Fc=\min_y\sum_aW_a(g_ac+B_ay)^2$. The part with $W^c$ is $c'F_cc+(y-y_c)'H_c(y-y_c)$. With $y=y_c+\delta$ the capped rows add $(Jc+b\delta)'D(Jc+b\delta)$, since $g_bc+by_c=Jc$. The minimum over $\delta$ is at $\delta=-H_c^{-1}b'(D^{-1}+N)^{-1}Jc$ with the value $c'J'(D^{-1}+N)^{-1}Jc$. The last formula is Woodbury's. $\square$

- **Nothing large is subtracted.** $F$ is a sum of two positive parts. The tiny room enters only as $D^{-1}$, a small number beside $N$: the result converges as the room goes to 0, and the digits do not depend on how tiny it is. This is exact for *any* choice of capped limits; the choice only decides about digits, and that shows in the pivots.
- **Choice without names or units:** in a step whose smallest pivot is below $10^{-9}$ of its diagonal, lower a common ceiling for the weights of limits with several coordinates by factors of 10 until it is above. (A ceiling from each coordinate's own box limits, with a proved bound for the pivots, was tried first and does not apply: some coordinates, flows of lines, have no limit of their own.)

**Computed** (`scripts/check_tiny_rooms.jl`, the kept state, plain double precision against 256 bits; relative error of $F$ in its own norm, 8 worst of 2 920 steps):

| smallest pivot aimed at | limits capped per step that needs it (47 of 2 920) | largest error of $F$ |
|---|---|---|
| no correction | | 180 |
| $10^{-9}$ | 1.2, at most 4 | $6\cdot10^{-3}$ |
| $10^{-7}$ | 3.1, at most 13 | $5\cdot10^{-5}$ |
| $10^{-5}$ | 57, at most 210 | $4\cdot10^{-8}$ |

With the capped weights a million times larger the errors are the same. *In the broken round itself,* with the correction added for the whole year instead of per step: rooms below 0.01 MW in the five steps (6 limits) **147 iterations, finished, 0.007**; in all steps (92 limits) 140; no step needs dense answers any more. With 0.1 MW in the five steps it broke off again, so cap as few as the pivots ask for.

- *What did not work* (my first idea): cap the weights in the preconditioner only and let the conjugate gradients find the few large eigenvalues. In exact arithmetic that costs one iteration per capped limit; in double precision every such variant broke off, the worse the lower the ceiling.
- **Cost.** Per capped limit one solve with the factor of the step and one vector over its coordinates and stores, in place of dense answers (coordinates times stores: 163 MB per step at 1 730 nodes). By proportion that is about 0.1 MB per limit, and no second factor in twice the digits.
- *Limits.* One state of one run. The form per step has been checked on the matrices, not inside the sampler. The preconditioner may be anything that depends on the variables only (Prop. 19), so the law is not touched. Solves that end after 1 to 5 iterations were not explained when this was written.
- **Measured inside the sampler, 2026-12-25** (1 730 nodes, 300 rounds solved both ways from the same states; NEXT_EXPERIMENTS X36): solves not finished 46 → 3, seconds per accepted round 0.57 times. All 40 solves that ended after at most 4 iterations finish with the correction in 20 to 30, so there the lost digits of the step's matrix were the cause (for the stretch of H68 in §31.12 not checked). One solve that ends after 5 iterations and two at 400 break off either way: another cause, open.

## 31.18 One store without groups, far limits and rare states
Added 2026-12-25. *Question:* for one store Theorem 47 still needs $\ell$, the near limits named in a long spell, and an error $q$ for rare states. Can one do without splitting the law into Gaussians at all? Yes: follow the information *along the year*. That uses that a store's levels are a Markov chain.

**Setting.** Levels $x_0,\dots,x_T\in[0,E]$, changes $d_t=x_t-x_{t-1}\in[-P_t^-,P_t^+]$, linear costs, any prices; several units at the node are several steps in a row, with walls only at the last. $e_t(x)$ the smaller room of $d_t$, $u_t(x)$ the room of a level. A rule names level limits with probabilities $p_a(x)$ and always both limits of every change. Theorem 45 asks for the best $c_p$ in $\mathrm{Var}\,h\le c_p\,\mathbb E\nabla h^\top G_p^{-1}\nabla h$,
$$v^\top G_pv=\sum_t(v_t-v_{t-1})^2\Big(\frac1{e_{t+}^2}+\frac1{e_{t-}^2}\Big)+\sum_ap_a\frac{v_a^2}{u_a^2}.$$
A round with exact second step then relaxes in at most $1+Jc_p$ rounds, $J\approx k$.

**Proposition 56 (recursion along the year).** *Let $f_t(\cdot|x_{t-1})$ be the law of $x_t$ given the level before, $F$ its distribution function, $w=\min(F,1-F)/f$, and $\tau_t(x_{t-1},x_t)\in[0,1]$ the rate at which $x_t$ moves with $x_{t-1}$ at a fixed quantile. Let $G$ be a form as above with weights that depend on the present step only. Suppose for a number $C$ the recursion $W_T=0$,*
$$W_{t-1}(x)=\mathbb E\Big[e^{(2)}(1-\tau)^2+Q\tau^2+\frac{(Q\tau-e^{(2)}(1-\tau))^2}{C/w^2+e^{(2)}+Q}\,\Big|\,x_{t-1}=x\Big],\quad Q=W_t(x_t)+\frac{p_t}{u_t^2},\quad e^{(2)}=\frac1{e_{t+}^2}+\frac1{e_{t-}^2},$$
*stays finite, and that at every step, for every $x_{t-1}$ and $y$, with $n$ the median, $\min(F,1-F)(y)\,\big|\int_n^y(e^{(2)}+Q)/f\,\big|\le\frac C2$. (The same for the first level, with $\mathbb E$ and $e^{(2)}$ left out.) Then for every $\psi$ of mean 0 there is a field $v$, the same for all $G$, with $\mathbb E\,v\cdot\nabla h=\mathbb E\,\psi h$ for all $h$ and*
$$\mathbb E\,v^\top Gv\le8C\,\mathbb E\psi^2;\qquad\text{so}\quad\mathrm{Var}h\le8C\,\mathbb E\nabla h^\top G^{-1}\nabla h .$$

*Proof.* Write $\psi=\sum_t\psi_t$, $\psi_t=\mathbb E[\psi|x_{\le t}]-\mathbb E[\psi|x_{<t}]$. Let $z_t(x_{\le t})$ solve $f_tz_t=-\int^{x_t}\psi_tf_t$; it vanishes at both ends since $\psi_t$ has mean 0. For any $h$, $\mathbb E\,\psi_th=\mathbb E\,\psi_t\,\mathbb E[h|x_{\le t}]=\mathbb E\,z_t\,\partial_{x_t}\mathbb E[h|x_{\le t}]$. Draw the later levels from the earlier ones by quantiles with fresh uniform numbers: $\partial_{x_t}\mathbb E[h|x_{\le t}]=\mathbb E\big[\sum_{r\ge t}\tau_{t+1}\cdots\tau_r\,\partial_rh\,\big|\,x_{\le t}\big]$. So $v_r=\tau_rv_{r-1}+z_r$ is the field. ($\tau\in[0,1]$: with $a(y)$ the log-concave factor of $f$, $\tau=[(1-F)a(l)l'+Fa(r)r']/a(y)$, $l,r$ the ends of the window, $l',r'\in\{0,1\}$; and $a$ as a function of $F$ is concave.) *One step:* let $\frac1\omega=\frac1{w^2}+\frac2C(e^{(2)}+Q)$. Then $\min(F,1-F)\int\frac1{\omega f}\le1+1$, so $\mathrm{Var}\varphi\le8\,\mathbb E\,\omega\varphi'^2$ (Muckenhoupt), and by duality $\mathbb E\,z_t^2/\omega_t\le8\,\mathbb E\psi_t^2$. *Backwards:* given $v_{t-1}=v$, the largest value of $e^{(2)}(\tau v+z-v)^2+Q(\tau v+z)^2-Cz^2/\omega$ over $z$ is $v^2$ times the bracket, because $C/\omega=C/w^2+2(e^{(2)}+Q)$. Hence $\mathbb E\,v^\top Gv\le C\sum\mathbb E\,z_t^2/\omega_t\le8C\,\mathbb E\psi^2$. Last claim: $\mathrm{Var}h=\mathbb E\,\psi h$ with $\psi=h-\mathbb Eh$, then Cauchy and Schwarz. $\square$

- **The field does not depend on $G$.** Bounds for several $G$ may be added. That makes scales harmless: they cost their number, not their product.
- *No groups, no $\delta$, no split into Gaussians, no rare states, no weights fixed beforehand.*

**One variable per cell.** For a wall and a scale $a$ let the *cells* be the stretches of length $a^2$ of the state's own clock $\sum e_i(x)^2$; $G_a$: the power limits, and one term $v_r^2/a^2$ per cell that contains a level with room in $[a,2a)$. For the recursion a flag does this: it comes up with the chance $\min(1,e_t^2/a^2)$ per step; the next level with room in $[a,2a)$ counts and takes it down ($W$ then has two values per level). Let $C_a$ be the constant of Prop. 56 for $G_a$, and $C_0$ that for a variable on *every* level with a room below a quarter of the power.

**Proposition 57 (one store under the rule of 26).** *Linear costs, power 1. In every state, wall, scale $a=\frac14,\frac12,\dots,\frac E2$ and cell let the rule name at most $L$ limits on average. Then $c_p\le C\,\big(C_0+L\sum_{a,\,\rm walls}C_a\big)$, $C$ a number; the sum has about $2\log_2(4E)$ terms. The rule of 26 has $L\le C$ if $k_w\ge Cz^2$, $k\ge Cz^2$, $k\ge C\ln m$.*

*Proof.* In a stretch $I$ of the clock $|v_t-v_r|\le(\sum_Ie_i^2)^{1/2}(\sum_I(v_i-v_{i-1})^2/e_i^2)^{1/2}$: within two neighbouring cells all $v_t^2$ agree up to a factor 2 and $Ca^2$ times their part of the power limits. With probability at least $1-\frac1e$ the flag comes up in the cell before; then a level counts in that cell or, at the latest, at the first one at this scale in the present cell. So the terms of all named limits at scale $a$ are at most $CL$ times the mean of $G_a$ over the flags. Sum over scales and walls (first remark); rooms below $\frac14$ are in $C_0$, however often they are named. *Rule:* let $r$, $t$ lie in the same piece of clock length $ca^2$, both with rooms in $[a,2a)$. If the estimates of the changes and $r$'s own variable are right up to $\frac a8$, the named $r$ implies $t$, since $z^2(\frac4{k_w}+\frac{Cc}k)$ is small. The own variable is right with probability at least $\frac12$, independently: a geometric number. The changes are wrong with probability $m^{-p}$. $\square$

- **So for one store $\lambda$, $\ell$, $M$, $\eta$, $\delta$ and $q$ are gone.** Left is one number per scale, $C_a$, which for a given store takes seconds to compute: linear in $T$. In that sense it is a certificate for any price series.

**Computed** (`scripts/check_store_martingale.py`; power 1; 20 cells per unit; $C$ of Prop. 56, times 8 for $c_p$):

| weight of a level limit | $E$, $T$ | prices | $C$ |
|---|---|---|---|
| none | 3 to 30, to 400 | flat | 4.9 |
| $\min(1,e^2/u^2)$ | 3 to 30, to 400 | flat, noise, waves, season, blocks, random walk, strength 1 and 5 | **6.6 to 6.7** |
| the same | 30 and 100, 2 000 and 1 000 | noise, walk, season | 6.6 to 6.7 |
| the same, prices from a search for the worst | 1 and 3, 12 | | at most 8.2 |
| 10 times as often | 10, 30 | flat, noise | 9 to 12 |
| always | 3, 10, 30 | flat | 6.6, 24, **146** |
| **one per cell**, each scale from $\frac18$ to $\frac E2$ | 3 to 30, 200 to 800 | nine | 4.9 to **8.7** |
| every room below $\frac14$ | 3 and 10, 200 and 800 | eight | 6.4 to **9.3** |

- *Finer grids* (40, 80, 160, 320 cells per unit, strength 5): 8.7, 10.8, 12.9, 15.3 in the worst case, a fixed amount per doubling (small rooms: 9.3, 12.1, 15.3 at 20, 40, 80). The logarithm comes from corners: a level exactly one full step above empty, where the limit of the power and the limit of the level meet. Flat prices do not show it.
- *Second route* (`scripts/check_store_exact.py`): the true $c_p$ of stores with two levels, 18 cases, is 1.5 to 3.1; $8C$ is 51 to 65. The inequality holds and is some 20 times too large.
- **What is not proved:** $C_0,C_a\le C\ln m$ for *every* price series. Computed are nine kinds of prices at up to eight sizes, and a search on short years. What a proof can use: $S_t=-(\ln b_t)''$, $b_t$ the weight of the future, satisfies $S_{t-1}=\mathbb E[\tau_tS_t]$ exactly, the condition at one step holds with $W=S$ and the constant 2, and $\mathbb E[e^{(2)}(1-\tau)^2]\le C\,\mathbb E[S(1-\tau)]$ by Hardy. The corners are what is missing.

**Losses without burning** (`scripts/check_store_kink.py`). The factor $e^{a|d|}$ is not log-concave, and all earlier theorems stop there. Prop. 56 does not need log-concavity beyond $\tau\in[0,1]$, and the recursion works with any $\tau$:

| $a$ times half the range of the change | 0 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| $C$, flat; noise; random walk | 6.6 | 6.7; 8.7; 7.8 | 8.5; 13; 15 | 30; 53; 71 | none found |

It does not grow with $T$ from 100 to 400 (43 against 39, 71 against 61 at $a=2$). On the real system (40 nodes) that strength is, median and largest: hydrogen 0.38 and 0.54, batteries 0.10 and 0.16 at daily steps, 0.35 and 3.8 at 3 hours, pumped storage 1.8 and **13.7**. *So hydrogen and most batteries are in the range where this gives a number, the strongest pumped stores are not.* There charging and releasing at full power are two lumps, a barrier of the density itself (22 §22.8). The extra walls the round draws for the kink are not counted here.

*Predictions, before the runs* (numbers for the weight $\min(1,e^2/u^2)$ unless said): pointwise condition instead of the integral: $C\le20$ **wrong**, it grows like the number of cells, which led to the integral. Integral form: at most doubling from 10 to 80 cells, right; independent of $T$ and $E$, right; at most 20 at 320 cells, right; at most 12 in the search, right; always naming grows at least 3 times, right; true $c_p$ at least 3 times smaller, right; naming $L$ times as often costs at most $\sqrt L$, right; one per cell at most 15, right; small rooms at most 12 at 20 to 40 cells, just missed (12.1); kinks up to 2 at most 20, **wrong** (71).

**Limits.** One store at given prices, an exact second step, an open year (closed year: given the start level). Stores that act on each other through the grid are not covered; the same argument works along the year for the vector of all levels, with matrices in place of $\tau$ and one step of the whole grid in place of the one-dimensional inequality (§31.19: half of that works). Not refereed.

## 31.19 Several stores on a grid: nothing compounds, but one half is missing
Added 2026-12-25. *Question:* does the recursion of §31.18 carry over to all stores and the grid, with matrices in place of $\tau$? The fear was a factor per step that multiplies up over the year. *Answer:* there is an exact balance without any such factor. The inequality that would turn it into a bound on the rounds holds for the flat law in special shapes and **fails step by step in general**.

**Setting.** $x_t\in\mathbb R^S$ the levels of all stores. The variables of step $t$, $\xi_t=(d_t,y_t)$, are the changes of all stores and the dispatch of the whole grid, in a polytope that does not depend on the level; $x_t=x_{t-1}+d_t$; linear costs. $b_t(x)$ is the weight of the future (with the box of $x_t$), log-concave, $S_t=-\nabla^2\ln b_t\ge0$ (at hard walls a measure: the limit of smooth penalties). $P_t$ any constant metric on $\xi_t$.

**Proposition 58 (balance along the year).** *For $\psi$ of mean 0 let $\psi_t=\mathbb E[\psi|\xi_{\le t}]-\mathbb E[\psi|\xi_{<t}]$. Given the past and $w=v_{t-1}$, let $u$ solve on the polytope of step $t$, without flux through its walls,*
$$-L_tu=\chi:=w\cdot\nabla\ln b_t(x_{t-1}+d)-\text{mean}+\psi_t,\qquad q_t=P_t\nabla u,\quad v_t=v_{t-1}+(q_t)_d ,$$
*$L_t$ the generator of the law of $\xi_t$ in the metric $P_t$. Then $\mathbb E\,\psi h=\mathbb E\sum_t\big(v_t\cdot\partial_{x_t}h+(q_t)_y\cdot\partial_{y_t}h\big)$ for all $h$, and*
$$\mathbb E\big[S_t(v_t,v_t)+|\nabla q_t|^2\,\big|\,\text{past}\big]=S_{t-1}(v_{t-1},v_{t-1})+\mathbb E[\psi_t^2|\text{past}],\qquad\text{so}\quad\sum_t\mathbb E|\nabla q_t|^2\le\mathbb E\,\psi^2,\quad\mathbb E\,S_t(v_t,v_t)\le\mathbb E\,\psi^2 .$$

*Proof.* *Field:* for $H=\mathbb E[h|\xi_{\le t}]$, differentiating $\mathbb E[H|x_{t-1}]$ at fixed $\xi$ gives $w\cdot\nabla\mathbb E[H]=\mathbb E[w\cdot\nabla H+H(\chi-\psi_t)]$, and $\mathbb E\,\chi H=\mathbb E\,q_t\cdot\nabla_\xi H$; go backwards. *Balance:* the walls are flat and the cost is linear, so Bochner's formula gives $\mathbb E\chi^2=\mathbb E|\nabla q|^2+\mathbb E S_t(q,q)$ ($q$ short for $q_d$ in $S_t$). Next $\mathbb E S_t(w,q)=-\mathbb E\,q\cdot\nabla(\chi-\psi_t)=-\mathbb E\chi^2+\mathbb E\chi\psi_t$. With $\chi_0=\chi-\psi_t$: $\mathbb E S_t(w+q,w+q)=\mathbb ES_t(w,w)-\mathbb E|\nabla q|^2-\mathbb E\chi_0^2+\mathbb E\psi_t^2$. And $S_{t-1}(w,w)=-\partial_w^2\ln b_{t-1}=\mathbb ES_t(w,w)-\mathbb E\chi_0^2$. $\square$

- **Any number of stores, any grid, any prices, any length: the curvature of the future passes with the factor 1.** So the fear of §31.18 is settled.
- What a bound on the rounds still needs: that the limits' form is paid by this budget, $\mathbb E\sum_t\big(|q_t|^2_{A_t}+|v_t|^2_{B_t}\big)\le K\,\mathbb E\sum_t|\nabla q_t|^2$, with $A_t$ the limits of a step and $B_t$ those of the levels that get a variable. Then $c_p\le K$. For the levels a further idea, not worked out: a store that comes within one step of a wall in its own clock $Ca^2$ with a chance $\rho$ pays for its limits at scale $a$ out of $A_t$.

**Proposition 59 (flat law, no obtuse angles).** *Uniform law on a polytope with walls $n_a$, a constant metric $P$ with $n_a^\top Pn_b\le0$ for every two walls. Then*
$$\mathrm{Var}h\le4\,\Theta_P\,\mathbb E\nabla h^\top G^{-1}\nabla h,\qquad\Theta_P=\lambda_{\max}\Big[\frac{(n_a^\top Pn_b)^2}{(n_a^\top Pn_a)(n_b^\top Pn_b)}\Big]_{ab}.$$

*Proof.* Take $P=1$, $|n_a|=1$. Let $-\Delta u=h-\mathbb Eh$ without flux, $H=\nabla^2u$, $g_a=n_a\cdot\nabla u$, which vanishes at wall $a$. $\mathbb E\mathrm{tr}H^2=\mathrm{Var}h$. Since $\partial_{n_a}(1/u_a)=1/u_a^2$, integrating by parts $\mathbb Eg_a^2/u_a^2=-2\mathbb Eg_a\partial_{n_a}g_a/u_a+\sum_{b\ne a}(n_a\cdot n_b)\oint_bg_a^2/u_a$, and the walls contribute nothing positive. So $\mathbb Eg_a^2/u_a^2\le4\,\mathbb E(n_a^\top Hn_a)^2$. The matrices $n_an_a^\top$ have the products $(n_a\cdot n_b)^2$, so $\sum_a(n_a^\top Hn_a)^2\le\Theta\,\mathrm{tr}H^2$. Finally $\mathrm{Var}h=\mathbb E\nabla u\cdot\nabla h$, Cauchy and Schwarz. $\square$

- *Short and nearly sharp* ($c_p\ge4$ for every polytope), but the class is small: such polytopes are products of simplices. Our walls do meet at obtuse angles, for instance "full power" and "store full". $\Theta$ is not the $\Lambda$ of §31.1: it is pure geometry, one matrix, no tilts.

**Lemma 60 (linear costs add no crowding).** *$e^{-c\cdot x}$ on $\{u_a\ge0\}$ is the limit $N\to\infty$ of the $x$-part of the uniform law on $\{u_a(x)\ge0,\ y\in\mathbb R^N_{\ge0},\ \sum y_i\le N-c\cdot x\}$. With the metric $P\oplus1$ the $\Theta$ of the larger polytope tends to $\Theta_P$, and its $c_p$ bounds that of the law with costs.* *Proof.* The $y$-volume is proportional to $(1-c\cdot x/N)^N$. The new long wall has with wall $a$ a squared correlation $\le\frac{c^\top Pc}{c^\top Pc+N}$, with each $y_i\ge0$ at most $\frac1N$: its block has the eigenvalue $1+N^{-1/2}$. The Schur complement of $y$ in the larger form is at least $G$. $\square$ *So a theorem for all flat polytopes would cover all linear costs; costs are nothing but walls at angles just above a right one.*

**Computed** (`scripts/check_step_identity.py`, two stores in one step, seconds). $K$: the best constant over all fields tangential at the walls, which bounds $c_p$ from above; both grow slowly with the mesh, since a wall alone gives 4 in the limit. So the values below 4 are unfinished, comparisons are at equal mesh (for 12 sides $K$ has not yet passed $c_p$, as it must in the limit).

| | $c_p$ | $K$ | $4\Theta$ |
|---|---|---|---|
| square; triangle | 2.7; 2.0 | 2.8; 2.6 | 8; 6 |
| cut square; hexagon; 12 sides; a corner of 178° | 2.8; 2.8; 4.4; 3.9 | 3.0; 3.1; 4.1; 4.1 | 10.5; 12; 24; 12 |
| cut square with costs of 5 and 20 | 2.5 to 2.8 | 2.4 to 2.9 | 10.5 |
| strips 8 to 32 long, bent | 2.9 to 3.1 | 3.0 to 3.3 | 11 to 12 |
| cut square, future a Gaussian of width 3; 1; 0.3; 0.2; 0.15 | 2.8; 2.5; 1.6; 1.2; 0.9 | 3.0; 3.3; **9.7; 85; 3 750** | |

- *The balance:* two stores in one step, four polygons, 0.05 to 0.2 % on the finest mesh; one store with level walls, year of 4 and 8 steps, flat and random prices: $1\cdot10^{-3}$ to $6\cdot10^{-3}$ at 40 cells, about halved with the mesh.
- **Where the route breaks:** if the future fixes the level sharply, the field need not vanish where the law sits, $\nabla q$ is tiny and the limits still cost. Then $K$ is not bounded, although $c_p$ is small. For one store the recursion of §31.18 copes by also keeping $e^{(2)}(1-\tau)^2$ in $W$; $W=K\,S$ alone is not enough.
- For the flat law, with and without costs, $K\le4\Theta$ in every case here, obtuse angles or not. *In two dimensions only: in many dimensions it is false, see the correction below.*

*(2026-12-26: §31.23 removes the wall terms by another metric.)* **Two ways on.** (i) *Whole year at once:* one polytope, no future weights. *Conjecture as first written:* $K\le C\,\Theta_P$ for every polytope and every $P$. **False** (correction below). *What is left of it:* $c_p\le C\,\Theta_{\rm Cov}$, perhaps with logarithms, $P$ being the covariance of the law itself. Missing in either form: the wall terms with $n_a\cdot n_b>0$. (ii) *Step by step:* $W_t=K S_t+R_t$ with a remainder that takes the resets. (i) comes first. *What the conjecture would give for one store over the year* ($P$ from a random walk held in the store, $T=200$ and 1 000; with weights $p_a$ on the levels $\Theta$ is that of the matrix times $\sqrt{p_ap_b}$):

| $E$ | every level gets a variable | weight $\min(1,4/E^2)$, about one per cell |
|---|---|---|
| 3 | 7.3 | 3.5 |
| 10 | 89 to 98 | 3.6 to 3.9 |
| 30 | 306 to 720, still growing with $T$ | 2.0 to 3.2 |

So $\Theta$ with this metric sees both the crowding of the levels and its cure, and the length of the year drops out with the cure.

**Correction, 2026-12-26: the metric is not free.** (`scripts/check_free_metric.py`, 3 s.) Take one store, flat prices, a variable on *every* level, and $P=1$: the walls of the changes and of the levels are then nearly orthogonal in the sense of $\Theta$, $4\Theta\approx18$ for every size. But the slow motion of the level is slow. Lower bound of the true $c_p$ from $h=\sum_tw_tx_t$, $w$ half waves, exact draws of the law:

| $E$, $T$ | variable on | $c_p$ at least | $4\Theta$ at $P=1$ | $4\Theta$ at the covariance |
|---|---|---|---|---|
| 3, 200 | every level | 3.9 | 18 | 24 |
| 10, 400 | every level | **20.8** | **18** | 186 |
| 20, 800 | every level | **66.6** | **18** | 699 |
| 3; 10; 20 | every 2nd; 25th; 100th | 1.9; 1.2; 1.3 | 16; 15; 15 | 16; 12; 13 |

The angles that Prop. 59 forbids do the harm: at $P=1$ "full power at $t$" and "full at $t$" have the correlation 0.71. In two dimensions this cannot be seen, and I drew the conjecture from two dimensions. At the covariance of the law the number moves with the constant, about ten times above it, and it falls with the thinning. That is evidence from one family of examples, no more. *It is also close to an older question:* the crowding number $\lambda$ of §31.1 is a lower bound made of the same correlations, so the new form asks whether a number of this kind bounds from above as well. For the *worst tilts* that was false (§31.1); for the law itself it is open.

*Predictions, before the runs:* the balance, right (three times); no obtuse angle, below $4\Theta$, right; obtuse angles below $4\Theta$ (55 %), right; angles of 170 and 178°, right; costs make $K$ three times larger, **wrong** (it falls); bent strips let $K$ grow, **wrong** on these meshes; $K$ at most doubled by future weights, **wrong**, which showed the break; narrower futures more than double it each time, right; $\Theta$ of a store like $E^2$ without thinning, right, and at most 5 with it, right. *Two faults of the test, not of the theory:* the first $K$ (13 for every shape) came from elements whose gradient does not vanish at the wall; the first check of one store (20 to 50 % off) had dropped the point masses of $S$ where a window begins to be cut.

**Limits.** An open year, exact second step, linear costs without the kinks of losses. Prop. 59 does not apply to our system. Bochner's formula on convex sets without flux is standard; regularity at corners is used, not proved here. Not refereed.

## 31.20 When a room is too tiny: a threshold that knows the weight
Added 2026-12-26. Scripts: `check_bad_round.jl` (what goes wrong), `check_weight_threshold.jl` (the cure). An estimate and tests on kept rounds, no theorem.

**The fault.** Some rounds could not be solved with any version of the solver: it stops at 400 iterations, or after a few with a residual that is not positive, or, worse, it *finishes* and the accept test then finds a log factor of $-10^2$ to $-10^3$ and refuses. The law is safe, the round is lost, and such rounds come in stretches, because a refused draw leaves the chain where it was. Looked at closely (1 730 nodes, daily, round 79 of X38's test):
- Not round-off in the solution: with twice the digits the residual is the same, and the running residual drifts by an energy of $10^{-7}$. *My guess in X36 (too few digits) is wrong for this round.* It is right in substance for another stretch, 31.21.
- What is left sits in the levels of the reservoirs around *one* step, in the direction in which all dispatch of a node cluster moves together. From iteration 5 on the log factor stays at −1 963, while the solver's own measure falls to $10^{-4}$.
- That step has a dump limit with weight $10^{13}$. Its lowest pivot is $2.6\cdot10^{-9}$ of the diagonal, just above the threshold $10^{-9}$ of 31.17, so the correction of Lemma 55 is not used there.

**Why a small pivot does harm long before it is lost.** Let $d$ be the diagonal, $p$ the pivot, $\varepsilon=1.1\cdot10^{-16}$. The pivot carries a relative error of $\varepsilon d/p$, and so does the step's answer to a level that moves by one unit and with it the limit by $g$. The answer should keep the limit; it misses by about $g\,\varepsilon d/p$, which costs, with the weight $\approx d$, the energy
$$\delta\approx g^2\varepsilon^2\,\frac{d^3}{p^2}.$$
The solver compares that with the energy a level has by itself, $\Lambda_s$ (its own two limits), which for large reservoirs is as low as $10^{-6}$. Where $\delta\gg\Lambda_s$, every step along this reservoir looks stiff in the product with the true matrix and soft in the preconditioner: tiny steps, no progress, and a measure that says "done". So the threshold has to grow with the weight:
$$\frac pd\ \ge\ \max\Big(10^{-9},\ g\,\varepsilon\sqrt{d/\tau}\Big),\qquad \tau=\tfrac1{100}\min_s\overline{\Lambda_s}\ \text{(mean over the year)},\quad g=\max|\text{change of a limit per unit of level}|.$$
Below it, weights of limits with several coordinates are capped as in 31.17 and brought back exactly, so the energies stay right. No unit types; reads $\rho$ and fixed data only, so the law stays.

*Added 2026-12-29:* with skipped level limits (`thin`) this $\tau$ is next to nothing and caps far too much. The energy of the stores' own power limits is the better yardstick (33 §33.17, Lemma 121).

**Six kept rounds** (1 730 nodes, daily; the same state, variables and noise both ways):

| round | $10^{-9}$: iterations, log factor | by weight: iterations, log factor |
|---|---|---|
| X38, 79 | 18, −1 993 | 26, −0.02 |
| X36, 7 | 164, −2.3 | 28, −0.003 |
| X36, 8 | breaks off after 6, −2 748 | 27, −0.003 |
| X36, 38 | breaks off at 400, −1.2 | 26, 0.002 |
| X36, 30 and 33 of the first look (other noise than then) | 29, 0.002; 26, 0.005 | 25, 0.002; 25, 0.012 |

Steps with capped limits 202 to 223 of 365 before, 287 to 307 after; time of the set-up the same (3.2 and 3.3 s), because fewer steps are factored again and again. A tenth of the threshold solves all six as well. A fixed $10^{-7}$ solves round 79 but caps nearly every step.

**What to count.** Not unfinished solves but rounds with $|\log\text{factor}|>1$. Finished solves can be as wrong as unfinished ones. *Consequence for earlier numbers:* laws and correlation times stand (the test is exact); refusal rates and iterations of X36, X38, H61, H70 and H71 contain such stretches. *Growth:* the number of heavy limits per round grows with steps times nodes, so without the cure such rounds would become common on the full grid at hourly steps.

*Predictions, before the runs:* the residual real, right; the harm in one step, half right (in the levels at its border); a room below $10^{-7}$ there, wrong ($1.4\cdot10^{-6}$); more solving does not help, right; own energies off by a factor of 10, wrong (1.6); all six solved by weight, right.

**How deep may a cap go?** (Added the same day, after the measuring session found in a small test that lower caps cost digits in the correction: an energy of $8\cdot10^{16}$ wrong by 2 %.) The question is whether such an error is even in all directions; two stores with different errors would make a cheap swap between them look dear. Check with exact fractions (`check_correction_digits.py`): two capped limits with the same dispatch coordinates (two branches of a dump), three stores, own energies from $10^{-5}$ to $0.1$. Values of the computed energies against the exact ones, all directions:

| weight over cap | $10^8$ | $10^{10}$ | $10^{12}$ | $10^{14}$ | $10^{16}$ |
|---|---|---|---|---|---|
| smallest, largest | 1.000, 1.000 | 1.000, 1.000 | 0.9998, 1.008 | 0.991, 1.003 | 0.04, 1.03 |

So below $10^{14}$ nothing is distorted, cheap swaps included. Beyond it the floor under the second pivot (`small_factor!`) makes *one* direction per such pair too soft. The threshold does not come near: it stops capping once $p/d\ge g\varepsilon\sqrt{d/\tau}$, that is at $d\approx(p\sqrt\tau/g\varepsilon)^{2/3}$, some $10^9$ for $p=100$, $\tau=10^{-8}$; the heaviest limit seen had about $10^{17}$, a ratio of $10^8$.

## 31.21 When the solver drifts from its own answer
Added 2026-12-26. Fault and cure found by the implementing session; checked here with `check_drift.py`. An estimate and a small model, no theorem.

**The fault.** H71 (40 nodes, hourly) lost most rounds from 186 to 225. The solver says "done", the accept test finds a log factor of $-10$ to $-10^3$. The threshold of 31.20 does not help there: of 8 kept rounds 4 solved with the fixed one, 3 by weight. *I had expected at least 6: wrong.*

**The cause.** The iterations carry the limits' values $U=Af+2a_0$ along by adding small changes; the accept test makes them from $f$. The two part by round-off, about $10^{-10}$ MW where flows of $3\cdot10^5$ MW meet. A room of $1.6\cdot10^{-8}$ MW notices that: one limit, weight $3\cdot10^{17}$.

**The bound.** With $g_a$ the root of the weight and $\Delta U$ the difference of the two, the solver has solved for a right side that is off by $cA'g^2\Delta U$. The error it leaves in $f$ is, in the norm of the round's matrix $M\succeq A'g^2A$,
$$\|\Delta f\|_M^2\ \le\ D=\sum_a g_a^2\,\Delta U_a^2,$$
because $\|M^{-1}A'g\,(g\Delta U)\|_M\le\|g\Delta U\|$ (a projection). The walls enter the sum in the same way. $D$ costs one product. In the small model it equals the true error to two digits.

**The cure.** At the stop make $U$ from $f$; if $D$ is above the tolerance, begin again from $f$. $f$ stays a function of $(\rho,q,s)$, so the law stays. Small model, one heavy limit, $k=38$, tol 0.03:

| room, MW | $|\log\text{factor}|$ without: median, 90 % | with | iterations |
|---|---|---|---|
| $10^{-6}$ | 0.003, 0.008 | the same | 41, 41 |
| $10^{-8}$ | 0.13, 1.3 | 0.04, 0.15 | 85, 92 |
| $10^{-9}$ | 3.8, 67 | 0.5, 3 | 142, 160 |

On four kept rounds (their test): 0.14, 0.75, 5.9, 59 become 0.03, 0.02, 0.07, 0.10, for 4 to 16 more iterations. A tolerance ten times tighter than theirs only costs iterations in the model (104 against 92). *I had thought theirs too generous: wrong.*

**What stays.** $f$ itself is stored to about $6\cdot10^{-11}$ MW at $3\cdot10^5$ MW, so $D$ cannot fall below about $k\,(3\varepsilon|x|/\text{room})^2$: rooms below some $2\cdot10^{-9}$ MW stay hard. The smallest room of a round shrinks like one over the number of limits, so these rounds become more frequent on larger grids and finer steps. The cure would be more digits for the few coordinates at such a limit. Not needed now; counted in X41.

**Telling the faults apart.** At the stop, with everything made from $f$: $D$ large means drift; $D$ small and the solver's own measure large means a wrong preconditioner (31.20); 400 iterations with neither means directions the preconditioner does not hold.

## 31.22 A stiff step hides what a constant level costs: carry the row sums
Added 2026-12-26. Scripts: `check_row_sums.jl` (whole rounds), `check_row_sums.py` (small model). Prop. 62 not refereed.

**The fault.** 1 730 nodes, daily, rounds 113 to 149 of X40's first run: solves end unfinished at 400 iterations or need 440 to 480, some "finish" with a log factor of $-10^3$. No threshold, no coarse vectors and no dense answers change that. The spectrum of such a round has nothing large (3.6) but some 40 values below 0.05, down to $10^{-6}$. Each belongs to *one* reservoir whose level stays constant over many days. Such a direction costs only the store's own two level limits, $\Lambda\approx10^{-6}$, and the preconditioner takes it for up to a million times stiffer.

**The cause.** The levels of a group form a ring over the year with the energy
$$\sum_t|l_t-l_{t+1}|^2_{F_t}+|l_t|^2_{\Lambda_t}.$$
The usual elimination writes $F_t+F_{t-1}+\Lambda_t$ on the diagonal and subtracts from it. In round 113 one step (357) has a direction with $F=5\cdot10^{13}$. Of a sum of $10^{13}$ and $10^{-6}$ with 16 digits nothing of the second is left. *Check:* given exactly the force of a constant level of 1, the factor should answer 1; for the softest stores it answers 0.0008, 0.01, 0.006, 0.009. Scaling the diagonal does not help. One stiff direction that many stores share is enough to spoil all of them; that is why the large group (256 stores) suffers and the 40-node grid does not.

**Prop. 62 (row sums).** Write the ring by its couplings $K_t$ (at the start $F_t$) and its block row sums $g_t$ (at the start $\Lambda_t$); the diagonal is then $g_t+K_t+K_{t-1}'$. Eliminate step $p$ between $l$ and $r$:
$$H=g_p+K_p+K_l',\quad g_l\mathrel{+}=K_lH^{-1}g_p,\quad g_r\mathrel{+}=K_p'H^{-1}g_p,\quad K_l\leftarrow K_lH^{-1}K_p,$$
until one step is left, whose matrix is its $g$. (a) This is the usual elimination, exactly. (b) Column $i$ of every $g$ is a linear function of store $i$'s own energies $\Lambda_\cdot(i)$ alone. (c) Nothing is subtracted; $H$ is made anew and never updated.

*Proof.* The Schur complement is $S'_{kk}=S_{kk}-S_{kp}H^{-1}S_{pk}$. Its row sum is $\big(S_{kk}+\sum_{j\ne k,p}S_{kj}\big)-S_{kp}H^{-1}\sum_{j\neq p}S_{pj}$. The row sum of $p$ is $g_p$, so $\sum_{j\ne p}S_{pj}=g_p-H$, and the row sum of $k$ was $g_k$, so the bracket is $g_k-S_{kp}$. Together $g_k-S_{kp}H^{-1}g_p$, with $S_{lp}=-K_l$ and $S_{rp}=-K_p'$: the two updates. The coupling $S'_{lr}=-K_lH^{-1}K_p$ in the same way. A ring of one step has no neighbour, so its matrix is its row sum. (b) The updates multiply $g_p$ from the left only, and at the start $g_t e_i=\Lambda_t(i)e_i$. (c) By inspection. $\square$

*What it means for round-off.* By (b) the relative error of a store's column is of the size $\varepsilon$ times the error growth of the solves with $H$, whatever the other stores' energies and whatever $F$. For one store per step this is the elimination of Grassmann, Taksar and Heyman for Markov chains, which is known to be accurate entry by entry. For blocks I have no such theorem: a dense stiff direction still costs digits *inside* $H$ (small model: 0.008 at a stiffness of $10^{14}$ over 1, against 1.5 the usual way).

*Cost.* One more triangular solve per block and two products with $g_p$ in place of the two updates of the diagonal: about 12 % more operations. Same pattern as cyclic reduction, so as good or bad for a GPU.

**Whole rounds** (1 730 nodes, daily, same state, variables and noise; threshold by weight unless said):

| round | as built: iterations, log factor | row sums |
|---|---|---|
| 113, 16 zones | 441 (400 are allowed) | **23** |
| 113, no zones | 579, 0.04 | **41**, −0.002 |
| 114, no zones | 594, 0.03 | **42**, 0.01 |
| 116, no zones | 615, 0.002 | **38**, −0.004 |
| 129, fixed threshold | 142, −1 038 | **50** (no zones), 0.02 |

*Only the three groups of 256 stores* with row sums, all others as built, 16 zones: 113, 116, 129 in 23, 22, 25 iterations, log factors −0.005, 0.003, 0.002. So the small groups can stay as they are here. (129 needs the threshold by weight; with the fixed one it stays at 142 and −1 038 unless all groups have row sums.) On 8 threads such a solve takes 5 s; round 113 as built took 69 s.

*Ordinary rounds* (three, from the end of H70) do not change: 28, 29, 28 iterations both ways with zones, 46, 49, 47 without. So the growth of iterations with the grid measured so far is not this fault, only the stretches are.

**What it does not cure.**
- *Round 79 of X38 with the fixed threshold:* breaks off with row sums too; with the threshold by weight 26 iterations either way. 31.20 stays. *I had hoped that one cure would do for both: wrong.*
- *Finer steps at 40 nodes:* 3 h, 166 and 166 iterations. The swaps between groups (18 §18.8) are real and need the pairs of X38. *I had expected part of it to be round-off: wrong.*
- *H71's hourly stretch:* two kept rounds, 68 and 69 iterations, still refused (−22, −4). That is drift, 31.21.

**In running chains (X42, 2026-12-26): holds.** From inside the stretch 32 of 100 rounds lost without, none with; seconds per accepted round 16.4 and 3.35. Ordinary rounds the same (0.993 times).

**The coarse chain has the same fault** (script `check_coarse_sums.jl`). At hourly steps one round of X41 (45) was lost whatever the groups did; 60 coarse vectors, one per group and zone. Its energy is $\sum|Z_tc_t-Z_{t+1}c_{t+1}|^2_{F_t}+|Z_tc_t|^2_{\Lambda_t}$ with weights $Z_t$ that change from step to step. Prop. 62 holds for any couplings and row sums (its proof uses nothing else):
$$K_t=Z_t'F_tZ_{t+1},\qquad g_t=Z_t'\Lambda_tZ_t+Z_t'F_t(Z_t-Z_{t+1})+Z_t'F_{t-1}(Z_t-Z_{t-1}).$$
But $g_t$ is small beside a stiff $F_t$ only if $Z_t=Z_{t+1}$ there. So: *equal weights at both ends of a stiff step*, the smallest of the solver's weights over a run of such steps, each label scaled to 1 again. Stiff: some label $j$ with $1.1\cdot10^{-16}\,(Z'F_tZ)_{jj}>0.01$ times the yearly mean of its own energy $(Z'\Lambda Z)_{jj}$, at either end. Repeat until no new step turns stiff (two passes). In these rounds 10 or 11 of 8 760 steps are stiff.

| hourly, 40 nodes; groups as built | coarse chain as built | row sums, equal weights at stiff steps | row sums, constant weights |
|---|---|---|---|
| round 45 | 400, unfinished, −4 730 | **60**, 0.003 | 102, −0.03 |
| round 1 | 65 | 64 | 106 |
| round 17 | 107 | 107 | 165 |

Weights that never change need no such rule, but cost half as many iterations again. *The groups with fewer than 48 stores need no row sums here:* round 45 is solved with them as built. (With row sums in all groups and plain zones it needs 260, because plain zones do not hold the swaps.) *A fault of my test on the way:* a matrix shared between threads made the version with equal weights look broken; the table is from after the repair.

**Open.** (1) Whether the coarse chain needs this at 1 730 nodes: X43 found no harm there and no lost round either way; hourly at 40 nodes it ends the last ones (3 of 100, then 0). (2) The free capacities use such chains too (`capacity.jl`): not looked at. (3) How often stiff steps come on larger grids: the largest $F$ of a round grows like the inverse square of its smallest room, so like the square of the number of limits (an estimate). Without the cure the stretches would become the rule.

**Three faults, three cures.**

| at the stop, made from $f$ | fault | cure |
|---|---|---|
| $D$ large | the running product has drifted | go on from $f$ (31.21, X41) |
| $D$ small, own measure large | a step's answer has lost digits | threshold by weight (31.20, X40) |
| many iterations or unfinished | a chain of levels, of a group or the coarse one, has lost the own energies | row sums (31.22, X42, X43) |

## 31.23 A metric that fades at the walls: the wall terms are gone
Added 2026-12-26. *Refereed the same day ([reviews/15](reviews/15_fading_metric.md)): the mathematics of Lemma 65 and Prop. 66 stands, several summary sentences were too strong and are corrected below.* *Question:* §31.19 lacks one half, the terms of walls that meet at obtuse angles. (**Read Lemma 65 and Prop. 66 below first;** Props. 63 and 64 were the way there.) *Answer:* they come from the *constant* metric. In a metric that vanishes in the direction of each wall there are none, at any angle, and linear costs drop out as well. What remains is one inequality in one variable, plus a crowding number in the *local* metric. Its worst case over all states is not bounded here.

**Setting.** Law $\mu\propto e^{-c\cdot x}$ on a polytope with rooms $u_a=b_a-n_a\cdot x$, $G=\sum n_an_a^\top/u_a^2$ over the limits with a variable (the law may have more limits). $\varphi$ strictly convex inside, $\tau=(\nabla^2\varphi)^{-1}$ with $\tau n_a=0$ on wall $a$; $Lu=e^{c\cdot x}\,\mathrm{div}(e^{-c\cdot x}\tau\nabla u)$, $q=\tau\nabla u$.

**Proposition 63 (criterion).** *For every $u$ smooth up to the walls*
$$\mathbb E(Lu)^2=\mathbb E\big[|\mathrm{Hess}\,u|^2+R(q,q)\big],\qquad R_{ij}=-\tfrac14\varphi_{iab}\varphi_j{}^{ab}+\tfrac12\varphi_{ijab}\tau^{ab}-\tfrac12\varphi_{ijk}\tau^{kl}\big(\varphi_{lab}\tau^{ab}+c_l\big).$$
*If $\mathbb E\,q^\top Gq\le K\,\mathbb E(Lu)^2$ for these $u$, then $c_p\le K$. It suffices that $G\le K\,R$ at every point.*

*Proof.* Bochner's formula for the metric $\nabla^2\varphi$; every flux through a wall contains $\tau n_a=0$. The formula for $R$: Kolesnikov 2012, Cor. 4.2, with the law's image under $\nabla\varphi$; derived again here and checked against third and fourth derivatives. With $-Lu=h-\mathbb Eh$: $\mathrm{Var}\,h=\mathbb E\,q\cdot\nabla h$, Cauchy and Schwarz. $\square$

*A metric to write down:* $\varphi=\sum w_au_a\ln u_a$, so $\nabla^2\varphi=\sum w_an_an_a^\top/u_a$, the matrix of a round with $1/u$ in place of $1/u^2$, equally sparse. For one interval, cubes and simplices with $w=1$ (computed up to dimension 20) the largest $G/R$ is **4**, which is the sharp constant. Prop. 59 gives 8 and 6 for the square and the triangle.

**Proposition 64 (the metric that suits the law).** *Let $\psi$ be convex on $\mathbb R^n$ with $\nabla\psi$ carrying $e^{-\psi}$ to $\mu$ (barycentre at 0; Klartag's moment map), and $\tau(x)=\nabla^2\psi$ at $\nabla\psi=x$. Then*
$$R=\tfrac12\tau^{-1}+\tfrac14Q,\qquad Q(q,q)=\big\|\tau^{-1/2}(\partial_q\tau)\tau^{-1/2}\big\|^2,\qquad\mathbb E\,\tau=\mathrm{Cov},$$
*for every linear cost. With $\tau_{aa}=n_a^\top\tau n_a$ and $C(x)$ the matrix of the correlations of the walls in $\tau(x)$,*
$$\sum_a(\partial_q\ln\tau_{aa})^2\le\lambda_{\max}(C\circ C)\,Q(q,q).$$
*If in addition (H) holds with a constant $C_H$ along the lines below, then* $\;c_p\le C_H\,\sup_x\lambda_{\max}\big(C(x)\big).$

*Proof.* The equation of $\psi$ is $\ln\det\nabla^2\psi=-\psi+c\cdot\nabla\psi+$ const. Put into $R$, all terms with $c$ and with $\nabla\psi$ cancel. $\mathbb E\tau=\mathrm{Cov}$: integrate $\nabla\psi\otimes\nabla\psi\,e^{-\psi}$ by parts. With unit vectors $\tilde n_a=\tau^{1/2}n_a/\sqrt{\tau_{aa}}$ and $S=\tau^{-1/2}(\partial_q\tau)\tau^{-1/2}$: $\partial_q\ln\tau_{aa}=\tilde n_a^\top S\tilde n_a$, and the matrices $\tilde n_a\tilde n_a^\top$ have the products $C_{ab}^2$. *Last part:* in $y$ with $x=\nabla\psi(y)$ one has $q=\nabla_yu$. On a line in direction $n_a$ let $f=n_a\cdot q$, $z=u_a$, $r=-\partial_q\ln\tau_{aa}$. Then $\mathrm{Hess}\,u(\tilde n_a,\tilde n_a)=-f_z+\tfrac12r$, and $(-f_z+\frac12r)^2+\frac14r^2\ge\frac12f_z^2$ for every $r$. The inequality needed is
$$\textbf{(H)}\qquad\int\frac{f^2}{z^2}\,m\,dz\le C_H\int\Big[\tfrac12f_z^2+\tfrac{f^2}{2\tau_{aa}}\Big]m\,dz,\qquad m=\frac{e^{-\psi}}{\tau_{aa}} .$$
Sum over $a$: the squares of $\mathrm{Hess}\,u$ and $S$ cost $\lambda_{\max}(C\circ C)$, the last term $\lambda_{\max}(C)$, and $\lambda_{\max}(C\circ C)\le\lambda_{\max}(C)$ (Schur). $\square$

- **It is the old number again, in the right metric.** §31.19 had $\Theta_P$, the same matrix with one constant $P$, and the open conjecture put $P=\mathrm{Cov}$. Here the metric is local, and its mean *is* the covariance. That fits with $P=1$ having failed.
- **(H) is no universal inequality.** Computed: flat 7.2 (8 in the limit), costs of 6 to 36 over the length, near and far wall, 6.9 to 7.2. *Critical:* a density that grows like $z$, as for a wall that barely cuts off an edge: 7.2, 7.6, 10, 15 for a cut $d$ of $10^{-1}$ to $10^{-4}$, and about $2(\ln(1/d)/\pi)^2$ for smaller ones. For arbitrary $m$ it is false (a law that keeps a distance from the wall). *Whether it holds along the lines of our systems has to be shown.*

**The same without any curvature, and an explicit bound** (added the same day; simpler than Props. 63 and 64 and to be read first). $\varphi=\sum_bw_bu_b\ln u_b$ over *all* limits, $M=\nabla^2\varphi$, $\tau=M^{-1}$, $q=\tau\nabla u$, $p_a=n_a\cdot q/u_a$. At each point let
$$s_a=\frac{\tau_{aa}}{u_a},\qquad\ell_a=Lu_a=n_a^\top\tau\Big(\sum_bw_b\frac{\tau_{bb}}{u_b^2}\,n_b+c\Big)$$
be the squared speed and the drift of a room under the diffusion of $L$.

**Lemma 65.** *(a) For every field $q$ tangential at the walls and every linear cost: $\mathbb E(\mathrm{div}_\mu q)^2=\mathbb E\,\mathrm{tr}(\nabla q)^2$. (b) For $q=\tau\nabla u$ this is $\mathbb E(Lu)^2=\mathbb E\|H\|^2$ with a symmetric $H$, and $h_a=n_a^\top\nabla q\,\tau n_a/u_a$ satisfies $\sum_aw_a^2h_a^2\le\|H\|^2$, at every state, for any number of limits. (c) For all functions $g_a$ that are $C^1$ up to the walls, $\partial_a$ the derivative along $\tau n_a$:*
$$\mathbb E\,p_a^2\big[(\ell_a-2s_a)g_a-\partial_ag_a\big]=2\,\mathbb E\,g_a\,p_ah_a .$$

*Proof.* (a) Integrate by parts twice. The flux is $q\cdot\nabla(n_a\cdot q)$ on wall $a$, zero because $n_a\cdot q=0$ along a flat wall. (b) With $y=\nabla\varphi(x)$, $\nabla q=DM$, $D$ the second derivatives of $u$ in $y$; $H=M^{1/2}DM^{1/2}$. With $v_a=\sqrt{w_a/u_a}\,\tau^{1/2}n_a$: $w_ah_a=v_a^\top Hv_a$, $\sum v_av_a^\top=1$, $|v_a|\le1$, so $\sum(v_a^\top Hv_a)^2\le\sum|Hv_a|^2=\|H\|^2$. (c) $\mathbb E\,\partial_aF=\mathbb E\,\ell_aF$ for $F=g_ap_a^2$, no flux since $\tau n_a$ is tangential at every wall; $\partial_au_a=-\tau_{aa}$. $\square$

**Proposition 66 (explicit bound).** *On a simple polytope let $w_a(2s_a-\ell_a)\ge\delta-Cw_au_a$ at every point for the limits with a variable. Let $\lambda_1$ be the gap of $L$. Then*
$$c_p\le\Big(\frac{1+\sqrt{1+\delta C/\lambda_1}}{\delta}\Big)^2 .$$
*Proof.* (c) with $g_a=-w_a$, summed: $\delta P^2\le2P\|H\|+C\,\mathbb E\sum w_au_ap_a^2$, $P^2=\mathbb E\sum p_a^2$. The last sum is at most $\Gamma(u)$, whose mean is at most $\mathbb E(Lu)^2/\lambda_1$. *The $u$ needed exists:* near a face put $u_i=|z_i|^2$ with $z_i$ in the plane. Then $L$ is elliptic with smooth coefficients and the walls have codimension 2, so the solution of finite energy is smooth. $\square$ *On a simple polytope $s_a=\ell_a=1/w_a$ on wall $a$, so $\delta<1$ always works with some finite $C$; at corners where more walls meet it can fail for every $\delta$.*

- **Flat law on intervals, simplices of any dimension and all their products: $c_p\le4$, by hand.** (With costs not: $2s-\ell$ gets the term $\mp c\tau$.) Interval of length $E$, rooms $u,u'$: $s=u'/E$, $\ell=(u'-u)/E$, so $2s-\ell=1$. Simplex $\sum u=S$ in dimension $d$: $s=1-u/S$, $\ell=1-(d+1)u/S$, so $2s-\ell\ge1$. Hence $\delta=1$, $C=0$. The value 4 cannot be improved, and it replaces the 4 to 8 of Prop. 59.
- **No crowding number appears.** (b) holds with the constant 1 for any number of limits at any state, also at the rare ones. What can go wrong is one number per limit and state, $2s_a-\ell_a$, and the gap $\lambda_1$.
- *Explicit bounds* (gap from finite elements): cut square 9.1, hexagon 8.1, twelve sides 66, corner of 170° 89, of 178° 1 544. *Finite, but useless at almost parallel walls,* where the truth is 4 or little more.
- *Why there:* near wall $b$, at a distance $d\gg u_b$ from the almost parallel wall $a$, $2s_a-\ell_a\approx2u_b/u_a-1<0$. Multipliers along the neighbour, $\partial_b$ in place of $\partial_a$, gain a factor 2 only (tried: 849 for 178°). *Reason:* the field along the wall does not change with the depth, so it has to be split off first. Not done.
- *One store, 40 typical states:* the changes have $2s-\ell$ near 1 at small rooms and only rarely below 0; the levels are often negative at rooms of about one step (5 % below $-0.1$ to $-1.3$ at weights 0.3 to 1). So Prop. 66 as it stands gives nothing useful for the store; §31.24 improves it.

**Computed** (`scripts/check_curvature.py`, seven parts, each under a minute; exploratory, no predictions written before).

*In the plane, average over the law, $w=1$.* The point-by-point criterion fails where two walls are almost parallel. The average does not:

| | $c_p$ | $K$ averaged | $G/R$, worst point | constant metric (31.19) |
|---|---|---|---|---|
| square; triangle | 2.2; 2.0 | 2.6; 2.5 | 4.0; 4.0 | $4\Theta=8$; 6 |
| cut square; hexagon | 2.4; 2.8 | 2.9; 3.2 | 14.6; 6.6 | 10.5; 12 |
| 12 sides | 4.5 | 4.8 | none | 24 |
| a corner of 178°; 170° | 3.4; 3.0 | 4.0; 3.4 | none; not computed | 12; – |

(Values grow slowly with the mesh, as in 31.19. *Every true $c_p$ here is at least 4, so entries below 4 have not converged* and their ratio, at most 1.24 at equal mesh, is a hint only. The one entry that says something is twelve sides, 4.5 and 4.8.)

*One store, flat law, exact draws.* Crowding number $\lambda_{\max}(C\circ C)$ in the local metric of $\varphi$ with weight 0.3 on the levels, not in that of $\psi$, which is not known; then the averaged ratio over 81 to 309 trial functions, chosen on one half of the draws and tested on the other. The latter is a lower bound of $K$.

| store / largest change | variable on every level: number; ratio | one per $E^2/4$ steps: number; ratio |
|---|---|---|
| 1.5 | 4.9; 3.4 | the same |
| 3 | 6.1; 3.6 | 3.7; 3.0 |
| 6 | 8.5; 6.0 | 2.7; 2.6 |
| 10 | 10.9; 7.6 | **2.5; 1.9** |
| 20 (480 steps) | 15.1; – | **2.4; –** |

The crowding number grows where the rounds grow and stays bounded with the cure (medians of a few states; Prop. 64 needs the largest value, and of $\lambda_{\max}(C)$, which is about 20 for the store of 10 with every level). *The ratios are lower bounds of a number that is at least 4: those below 4 say nothing.* In 31.19 the constant metric $P=1$ gave 18 for every size and was wrong.

**What this gives and what not.**
1. *Gone:* the terms of obtuse angles, the factor per step of the year, with Lemma 65 the curvature and the count of limits. Linear costs are gone from Prop. 64; in Prop. 66 they enter through $\ell_a$. Several stores and a grid have not been looked at. *Strong costs with a limit on either side* make $C$ grow like cost times length with these weights; other weights for the far limit should cure it (not done).
2. *Missing (i):* (H) along the lines of the moment map, or directly the averaged inequality for $\varphi$, where everything is explicit.
3. *Missing (ii):* the supremum over $x$. At rare states (all changes pinned for a long time) the levels of a whole year can move as one, and $\lambda_{\max}(C(x))$ grows with $T$. The average should not see them. *A handle:* with $\varphi$ every set of limits whose leverage $\sigma_a=w_a\tau_{aa}/u_a$ is at least $s$ has $\lambda_{\max}\le1/s$, at every state and in every dimension, because $\sum_a\sigma_a\tilde n_a\tilde n_a^\top=1$. So crowding sits only in limits of small leverage; and a limit far away in its own clock ($u_a^2\ge\tau_{aa}$) is paid point by point, since there $f^2/u_a^2\le f^2/\tau_{aa}$ (the sum over such limits costs their crowding again).
4. *Missing (iii):* smoothness of $u$ up to the walls. For $\varphi$ on polytopes with simple corners $L$ is of the type treated by Epstein and Mazzeo (diffusions of Wright and Fisher on manifolds with corners); for $\psi$ an approximation as in Klartag's proof. Not carried out.
5. Kinks of losses, refusals and inexact solves are outside, as before.

*Next:* better multipliers in Lemma 65 (c), first for one almost parallel pair of walls, then for one store: this replaces (i) and (ii) by a condition per limit. Also the gap $\lambda_1$ of $L$, which for a store is that of its slow levels unless the weights of the levels follow its size. Then $2s_a-\ell_a$ on states of the real runs, to see which limits are the difficult ones. That needs one factorisation per state, with the solver's own matrix and $1/u$ in place of $1/u^2$.

## 31.24 A limit's own speed as multiplier: one store
Added 2026-12-26, after the review. *Question:* can Prop. 66 be repaired where walls are almost parallel, and for a store? *Answer:* at typical states yes, with numbers that do not depend on the size of the store; at some rare corners not yet.

**Setting.** As in Lemma 65, but with $\varphi=\sum_b\theta_b(u_b)$ and any $\theta_b''>0$ with $u\,\theta_b''\to w_b$ at the wall. $\zeta_b=-u_b\theta_b'''/\theta_b''$ (1 for $w\,u\ln u$), $\sigma_b=\theta_b''\tau_{bb}$ the leverage, $C_{ab}$ the correlation of two walls in $\tau$, $\hat h_a=\tilde n_a^\top H\tilde n_a$ with unit vectors.

**Proposition 67.** *(a) For every limit $a$ and every linear cost*
$$\mathbb E\,p_a^2\,(1-X_a)=-2\,\mathbb E\,p_a\hat h_a,\qquad X_a=\sum_{b\ne a}\zeta_b\,\sigma_b\,(1-C_{ab}^2)\,\frac{\tau_{ab}\,u_a}{\tau_{aa}\,u_b}+\frac{u_a\,n_a^\top\tau c}{\tau_{aa}} .$$
*(b) For any field $V_a=\tau\nu_a$, $\nu_a$ a combination of normals with $C^1$ coefficients, let*
$$c_a=-\mathrm{div}_\mu V_a-\frac{2\,n_a\cdot V_a}{u_a}-\eta\,\frac{\tau_{aa}}{u_a^2}\,\nu_a^\top\tau\nu_a .$$
*If $(1-c_a)\,\tau_{aa}/u_a^2\le C$ at every state for the limits with a variable, then $c_p\le\Theta\,\big(\tfrac1\eta+\tfrac C{\lambda_1}\big)$, $\Theta=\sup_x\lambda_{\max}(C_{ab})$ over these limits.*

*Proof.* (b) $\mathbb E\,\mathrm{div}_\mu(V p_a^2)=0$ gives $\mathbb Ep_a^2[-\mathrm{div}_\mu V-2n_a\cdot V/u_a]=2\,\mathbb E\,p_a\,n_a^\top D\nu_a/u_a$, $D$ as in Lemma 65. The right side is at most $\eta\,p_a^2\frac{\tau_{aa}}{u_a^2}\nu_a^\top\tau\nu_a+\frac1\eta(\tilde n_a^\top H\tilde\nu_a)^2$, and $\sum_a(\tilde n_a^\top H\tilde\nu_a)^2\le\sum_a|H\tilde n_a|^2\le\Theta\|H\|^2$. The remainder: $p_a^2\tau_{aa}^{-1}u_a^2=(n_a\cdot q)^2/\tau_{aa}$, summed at most $\Theta\,\Gamma(u)$. (a) is $\nu_a=-n_au_a/\tau_{aa}$: $-\mathrm{div}_\mu V-2n_a\cdot V/u_a=2-\ell_a/s_a+\partial_a(u_a/\tau_{aa})$, with $\ell_a=\sum\zeta_b\sigma_b\tau_{ab}/u_b+n_a^\top\tau c$ and $\partial_a\tau_{aa}=-\sum\zeta_b\theta_b''\tau_{ab}^3/u_b$; the terms $b=a$ cancel. $\square$ Both identities checked by quadrature on two polygons, with a cost, unequal weights and falling $\theta''$ (`scripts/check_own_speed.py identity`).

*Added after the review (2026-12-27).* (a): $V_a$ is not tangential at a wall opposite to $a$, and $\nu_a$ is not $C^1$ up to the walls; the flux vanishes all the same, since $\tau n_a/\tau_{aa}$ solves a weighted least squares problem and is bounded for all weights, and $p_a=0$ at such a wall. (b) assumes further: $\lambda_1>0$; that the regular $u$ exist (known for simple polytopes, Prop. 66; the corner of §31.25 is not simple); and, in place of $C^1$, that $\tau\nu_a$ is bounded and $p_a^2V_a\cdot n_b\to0$ at every wall.

- **Parallel neighbours drop out:** $1-C_{ab}^2=0$. A copy of a wall, or the level of the next step far from both limits, does no harm.
- **Weights that follow the store.** With $w/u$ throughout, a level in the middle of a large store hardly moves under $L$. A level at distance $u$ from a limit moves freely over $u$ in $u^2$ steps, so $\theta''=1/(u(1+u^3))$, in units of the largest change: $1/u$ within one step of the limit, $u^{-4}$ beyond.

**Computed at typical states** (exact draws, flat law; own speed alone, $\delta=0.3$, that is $(X_a-0.7)\tau_{aa}/u_a^2\le C$; crowding of all limits of the changes and one level per $E^2/4$ steps; the rate is an upper bound of $\lambda_1$ from waves of the level):

| store $E$, steps | $C$ of the levels | crowding $\Theta$ | slowest wave of $L$ | the same with $w/u$ throughout |
|---|---|---|---|---|
| 3, 24 | 0.9 | 4.9 | 0.63 | 0.25 |
| 6, 40 | 1.0 | 3.8 | 0.55 | 0.06 |
| 10, 100 | 1.3 | 3.9 | 0.63 | 0.016 |
| 20, 400 | 1.1 | 3.9 | **0.53** | **0.002** |

Nothing grows with the store or the year. *If* these values held at every state, and the slowest wave were the gap, (a) would give $c_p\le\Theta(1+\sqrt{1+\delta C/\lambda_1})^2/\delta^2$, 210 to 260 at the four sizes: surely far too large, but without $E$ and $T$.

**At the worst states not.** (Hill climbing, 40 s each, `worst`.) *Own speed alone:* no bound, at states that run up and down at full power and touch the limit every second step; there $X_a$ reaches 1.4. Many limits shrink together at such a corner, so a pull of the whole cluster to its corner helps: $\nu_a=-\alpha n_au_a/\tau_{aa}+\beta\sum_b\omega_bn_b$, $\omega_b=1/(1+(u_b/\kappa u_a)^2)$, a gain of about $\beta(n-2)$ for a cluster of dimension $n$. With $\alpha=4$, $\beta=0.4$, $\kappa=3$, $\eta=0.02$:

| store $E$ | 2.5 | 5.3 | 8.3 | 10.4 | 3, 4, 6, 8, 10 |
|---|---|---|---|---|---|
| largest $(1-c_a)\tau_{aa}/u_a^2$ found | 16 | 70 | 107 | 115 | no bound ($2\cdot10^6$ to $10^7$, at the levels) |

- *Whole numbers of steps:* the corner "from full to empty in exactly $k$ steps at full power". There the two level limits and the $k$ limits of the changes meet, $k+2$ walls in $k+1$ dimensions. (The reviewer's corner "from the start to full in exactly $k$ steps" is a limit that the changes imply; it gets no variable and is left out here.)
- *Else* finite, but the value grows with $E$. A search finds only lower values than the true maximum.
- *My guess, an entropy with a negative term for the common sum, was not needed:* §31.25 cures this corner with the metric as it is.

**What is missing for one store:** (i) this corner (done at the corner itself, §31.25); (ii) a lower bound of $\lambda_1$, here only an upper one; (iii) $\Theta$ at the worst state; (iv) prices, with limits on both sides. *Then* several stores and the grid. Not refereed.

## 31.25 The corner from full to empty: move the share, not the room
Added 2026-12-26. *Question:* the corner where §31.24 fails. *Answer:* cured with a closed formula, for any number of steps; computed also for chains of such corners.

**The corner.** $k$ steps at full power from full to empty: rooms $a_1,\dots,a_k$ of the changes, $u_{\rm f}$, $u_{\rm e}$ of the levels, and one balance $u_{\rm f}+u_{\rm e}=\sum_ia_i=r$. It is a cone over (interval) × (simplex). In general: $J$ groups of rooms $a^{(j)}_i\ge0$, $i\le k_j$, $k_j\ge2$, each group with the same sum $r$; weights $w_j$ in $\varphi=\sum_jw_j\sum_ia_i^{(j)}\ln a_i^{(j)}$; $\kappa=\sum_jw_j$; dimension $n=1+\sum_j(k_j-1)$.

**Proposition 68.** *Let $a$ be a room of group $j$ and $\alpha=a/r$ its share. The condition of Prop. 66 is*
$$w_j(2s_a-\ell_a)=1+(k_j-2)\,\alpha-\frac{w_j(n-2)}{\kappa}\,\alpha .$$
*With the multiplier $V_a=w_j\,r\,\tau\nabla(a/r)$ instead of $w_j\tau\nabla a$ it is $1+(k_j-2)\alpha\ge1$, and the price $\frac{\tau_{aa}}{a^2}|V_a|^2=(1-\alpha)(1-\alpha+\frac{w_j}\kappa\alpha)\le1$. Both hold for all $k_j$ and all weights. So the condition of Prop. 67 (b) holds at this corner with $C=0$, $\alpha=2$, $\eta=\frac14$. (Flat law, the exact cone; $c_p$ itself is a number of the whole law, not of a corner.)*

*Proof.* In the coordinates $r$ and shares the metric is $\varphi''=\kappa\frac{dr^2}r+r\sum_jw_j\sum_i\frac{(d\alpha_i^{(j)})^2}{\alpha_i^{(j)}}$ and the volume $r^{n-1}dr$ times the flat one. So $Lr=n/\kappa$, $\Gamma(r)=\Gamma(a,r)/\alpha=r/\kappa$, $r L\alpha=(1-k_j\alpha)/w_j$, $r\,\Gamma(\alpha)=\alpha(1-\alpha)/w_j$. Hence $s_a=\frac\alpha\kappa+\frac{1-\alpha}{w_j}$, $\ell_a=La=\frac{n\alpha}\kappa+\frac{1-k_j\alpha}{w_j}$, the first formula. The change of the multiplier, $-\frac ar\tau\nabla r$, adds $\frac ar(Lr-\frac{\Gamma(r)}r)-\frac{\Gamma(a,r)}r=\frac{(n-2)\alpha}\kappa$, the second. The price is $\frac{s_a}{a}r^2\Gamma(\alpha)\,w_j^2$. $\square$ Checked by numerical derivatives (`scripts/check_corner_chains.py single`), $k=3$ to 10, three choices of weights: $10^{-9}$.

- *Why it failed before:* the levels have $k_j=2$, so without the share the condition is $1-\frac{k-1}2\alpha$ at equal weights: 0 for 3 steps, $-3.5$ for 10, without bound in $k$. The room of the level shrinks mostly because the whole corner shrinks, and that motion must be taken out.
- *Three cures that do not work:* small weights for the levels (right for this corner, wrong where a store touches the same limit again and again); pulling the cluster to its corner (costs as much at a single wall as it gains); a fixed mixture of balances as $r$ (large balances drown the small one that matters).

**Chains of touches.** Between two touches of a limit at full power there is a balance for every stretch: level + rooms on one side = level + rooms on the other. A level belongs to stretches on its left and on its right, a change to all stretches that contain it. Take
$$V_a=\tau\nabla u_a-\theta\,u_a\sum_{\text{sides}}\tau\nabla\ln\rho,\qquad\rho=\Big(\sum_rr^{-p}\Big)^{-1/p},$$
the sum over the balances $r$ with $a$ (levels: one $\rho$ per side; changes: one). $\theta=5$, $p=4$, all weights 1. All terms from the curvature of $\rho$ are included (checked against the numerical divergence, `derivative`). The smallest value over all states of a corner, by a minimiser with starts at many scales, also with nearly equal levels:

| corner | without balances: levels, changes | with: levels, changes | price | $1/\eta$ |
|---|---|---|---|---|
| one run, 10 / 40 steps | −3.5, 1.0 / −18.5, 1.0 | 1.00, 1.00 | 4 | 4.5 |
| full, empty, full, …, runs of 3 / 10 / 40 | −0.4, 0.6 / −5.0, 0.7 / −25, 0.7 | 1.00, 1.00 | 9 | 4.7 |
| touching every second step, 4 / 8 / 16 / 32 times | 0.2, −0.2 / 0.0, −0.3 / −0.2, −0.5 / 0.0, −0.1 | 1.00, 1.00 | 9 | 8.3 |
| touches 2, 6, 12, 2, 4 steps apart | 0.1, −0.2 | 1.00, 1.00 | 9 | 6.4 |
| touches, a run of 10 / 40 / 80, touches | −3.9, −2.9 / −18.8, −12.9 / −39, −26 | 1.00, 1.00 | 9 | 7.6 |
| four more mixed corners | −18.8, −9.3 | 1.00, 1.00 | 9 | 8.2 |

- **The condition is 1.00 at every corner tried, the value of a single wall, whatever the length of the runs and of the chain.** So the local constant $\Theta/\eta$ is at most $8.3\,\Theta$. *This is a search, not a proof*, and thin for the largest corners (rounds of the minimiser: one for 32 touches, 13 for cycles of 40, 29 for the run of 80; several hundred for the small ones). That the value is exactly 1 suggests that a proof exists.
- *Simpler and better (added the same day):* $\theta=3$, $p=1$, so $1/\rho=\sum1/r$. The condition stays 1.00 on every corner repeated (runs up to 160 steps), the price falls to 2.8 and $1/\eta$ to 4.5, near the 4 of a single wall.
- $\theta=1$ is not enough where a run meets touches ($-2.8$ for 40 steps): there the share is not the whole effect. $\theta=3$ was at least 0.5, $\theta=5$ gives 1. Favouring long stretches by $r/\text{length}^{q}$ makes it worse (0.84 for $q=\frac14$, 32 touches).
- *A store that fills in one step:* its power limits follow from the level limits and get no variable; it is a box, $c_p\le4$.
- **Crowding at these corners:** at most 2 for the changes alone, at any length. With a variable at every level it is the number of touches plus one: levels that lie at a limit together move together. So the levels must be thinned to one per cell (§31.23), and even then a store that lies at its limit for many cells stays crowded.

**What this changes for one store.** For the changes alone the corners are no longer an obstacle: local constant at most about 17, independent of size and length (computed). *Still missing:* (i) a proof of the condition for chains; (ii) the same multiplier between the corners (§31.26); (iii) the lower bound of the gap $\lambda_1$; (iv) crowding of the levels while a store lies at its limit for long; (v) prices. Then several stores and the grid. Not refereed.

## 31.26 One whole store: the constant does not grow with its size
Added 2026-12-26. *Question:* do the shares also work between the corners, with a constant $C$ of Prop. 67 that is independent of the store's size $E$? *Answer:* yes at every state found. Computed, not proved.

**Setting.** One store, flat law, free start level, weights $1/u$ for the changes and $1/(u(1+u^3))$ for the levels. Rooms $a_i=1-x_i$, $b_i=1+x_i$, $f_t=E-l_t$, $e_t=l_t$. $C$ is the largest value of $(1-\alpha c_a+\eta\alpha^2\,\text{price}_a)\,\tau_{aa}/u_a^2$ with $\alpha=3$, $1/\eta=5.5$.

**The multiplier.** For two times $s<t$ and a limit at each, the stretch between them is *nearly saturated* if $\sigma=u_s+u_t+\frac12\sum_{s<i\le t}a_ib_i$ is small ($\frac12ab$ is the smaller of the two rooms when one is small, and smooth). Only such stretches count, through a smooth cut $h(\sigma/R)=(1-\sigma^2/R^2)^3_+$.
- *Opposite limits:* $r=f_s+e_t+\sum_ia_i(b_i/2)^2+\sigma/\lceil E\rceil$ for the levels and the steps upwards, $\sum_ib_i(a_i/2)^2+\sigma/\lceil E\rceil$ for the steps downwards (from empty to full mirrored), $R=\max(3,E/4)$. *The same limit:* $r=\sigma/2$, $R=2$.
- $S_a=2+\sum_rh/r$ over the stretches with $a$ (levels: to the right and to the left separately), and
$$V_a=g_a\,\tau\nabla u_a+3\,\omega_a\,\tau\nabla\ln S_a,\qquad g=u\theta''(u)\ \text{(1 near a limit, }u^{-3}\text{ far away)},$$
$\omega_a=u_a$ for levels, $a_i(b_i/2)^2$ or $b_i(a_i/2)^2$ for changes. All derivatives are included and agree with the numerical divergence to $10^{-9}$ (`scripts/check_store_shares.py derivative`). Nothing in it refers to the kind of store; $E$ is measured in steps of full power.

**The largest $C$ near the bad corners, at every scale** (`family`; levels / changes; runs, cycles, runs between touches, runs after touches; the worst of the four):

| $E$ | 3 | 5.3 | 10 | 19.95 | 20 | 40 |
|---|---|---|---|---|---|---|
| without shares | $3\cdot10^6$ / $6\cdot10^5$ | $2\cdot10^5$ / $9\cdot10^4$ | $10^7$ / $4\cdot10^6$ | 1600 / $7\cdot10^4$ | $10^7$ / $6\cdot10^6$ | $2\cdot10^7$ / $9\cdot10^6$ |
| **with shares** | **16 / 9** | **14 / 7** | **14 / 6** | **14 / 6** | **13 / 5** | **9 / 7** |

**Free search in all steps** (`free`, up to 77 000 states a run, from corners and from random walks): levels at most 21, 21, 18, 19 and changes at most 26, 21, 17, 10 for $E=3$, 5.3, 10, 20 (years of 18 to 52 steps); for years of 71 and 96 steps 16 and 9 (fewer states).

- **So $C\lesssim27$, with no growth in the size of the store or the length of the year.** If this holds at all states, Prop. 67 gives $c_p\le\Theta\,(5.5+27/\lambda_1)$ for one store.
- *What each part is for* (each was needed): only saturated stretches, else unrelated limits that are small at the same time cost up to 2.5 (at $p=4$) and $C$ is unbounded at harmless corners; $\sigma/\lceil E\rceil$ and the own sums on each side for sizes just off a whole number (with $\sigma$ alone 229 at $E=19.95$); the factor $g$, else levels far from their limit cost 136 at $E=40$; $R$ growing with $E$, else 36 at $E=40$; the square in $a(b/2)^2$, since with the fourth power the step before a run costs about $0.17\,E$.
- *Limits of this evidence:* a search finds lower bounds of the largest value. $E=40$ and the long years were searched thinly. One store, no prices, no losses, no standing loss.

**What is missing for one store now:** (i) a proof of this $C$; (ii) a lower bound of the gap $\lambda_1$ of $L$: a Poincaré inequality for a store's walk with speeds that fade at the limits (§31.27: done); (iii) $\Theta$ while a store lies at its limit for long: the levels move together (§31.25; §31.27: done); (iv) prices. Not refereed.

## 31.27 The gap of $L$, and crowding at rare states
Added 2026-12-26. *Question:* two of the four missing pieces of §31.26: a lower bound of the gap $\lambda_1$, and $\Theta$ while a store lies at its limit for long. *Answer:* (i) For *any* system the gap is no separate question: it follows from the crowding number and the local constants of *all* limits in $M$ (Prop. 69; it uses the theorem of Kannan, Lovász and Simonovits). Prop. 67 gives these constants only for limits with a variable, so with thinned levels the two do not combine as they stand. That is useful for limits whose room is usually of one size, not for the levels of large stores. (ii) For one store at flat prices it is bounded for all sizes and lengths, proved for an endless year and $E\ge4$ (Prop. 70, Lemma 72). (iii) With weights for the levels that follow the store's own pace nothing crowds at any state (Lemma 71, proved), and the local constant does not suffer (computed). Not refereed.

**Any system.** $\mu\propto e^{-c\cdot x}$ on a polytope, $M=\sum_b\theta_b''(u_b)n_bn_b^\top$ over all limits, $-Lu=h-\mathbb Eh$, $q=M^{-1}\nabla u$, $p_a=n_a\cdot q/u_a$, $\Gamma(u)=q^\top Mq$. Weights $\pi_a(x)\in[0,1]$, $G_\pi=\sum\pi_an_an_a^\top/u_a^2$, $X=\mathbb E(Lu)^2$. Let a constant matrix $\bar H\ge\sum_bh_bn_bn_b^\top$ be given with $\mathrm{Cov}(\mu)\le\Lambda\bar H^{-1}$ and $(u_b\theta_b'')^2\le\kappa\,h_b\,\pi_b$ at every state. $C_K$: the constant of Kannan, Lovász and Simonovits (§31.8).

**Proposition 69 (the gap costs nothing extra).** *If $\mathbb E\sum_a\pi_ap_a^2\le A\,X+B\,\mathbb E\Gamma(u)$ for all these $u$, both sides finite (this is what Prop. 67 gives, $A=\Theta/\eta$, $B=\Theta C$), then with $S=C_K\kappa\Lambda$*
$$\frac1{\lambda_1}\le S\,B+\sqrt{S\,A},\qquad\mathrm{Var}h\le\big(\sqrt A+B\sqrt S\big)^2\;\mathbb E\,\nabla h^\top G_\pi^{-1}\nabla h .$$
*With $\theta_b''=1/(\bar u_bu_b)$, $h_b=1/\bar u_b^2$, $\pi=1$: $\kappa=1$ and $\Lambda=\lambda$, the crowding number of §31.1.*

*Proof.* $\nabla u=Mq=\sum_bc_b\sqrt{h_b}\,n_b$ with $c_b=\theta_b''(n_b\cdot q)/\sqrt{h_b}$. The matrix with the rows $\sqrt{h_b}n_b$ has norm at most 1 with respect to $\bar H$, so $\nabla u^\top\bar H^{-1}\nabla u\le\sum c_b^2=\sum(u_b\theta_b'')^2p_b^2/h_b\le\kappa\sum\pi_bp_b^2$. Hence $\mathrm{Var}u\le C_K\mathbb E\nabla u^\top\mathrm{Cov}\,\nabla u\le S(AX+B\,\mathbb E\Gamma)$, and $\mathbb E\Gamma=-\mathbb E\,uLu\le(\mathrm{Var}u)^{1/2}X^{1/2}$. For $y=\mathbb E\Gamma/X$: $y^2\le S(A+By)$, so $y\le SB+\sqrt{SA}$; the first claim is the largest $y$. $\mathrm{Var}h=X=\mathbb E\,q\cdot\nabla h$, so $\mathrm{Var}h\le(A+By)\,\mathbb E\nabla h^\top G_\pi^{-1}\nabla h$, and $A+SB^2+B\sqrt{SA}\le(\sqrt A+B\sqrt S)^2$. $\square$

- **What is left for a system without large stores:** the crowding number $\lambda$, a number of the law (measured, §31.9: about 4 to 9), and the local constants $\Theta$, $C$, which are pure algebra at single states: no probabilities, no groups, no $\delta$, no error $q$ as in Theorem 47. Whether $C$ is bounded there is not known.
- *Why not for stores:* a level is usually $E/2$ away from its limits, so $h\approx(2/E)^4$; once near a limit it has $u\theta''\approx1$, and $\kappa$ is of the order $E^4$. The constant metric does not know that a store near its limit moves in short steps. The proof works with any inequality $\mathrm{Var}g\le K_0\mathbb E\nabla g^\top N(x)^{-1}\nabla g$ in place of the constant one, so what is missing for several stores is one whose $N$ knows the levels.
- *Checked* on six polygons, with and without costs (`scripts/check_gap.py system`; polynomials of degree 7): the step with the norm holds and is nearly sharp (0.90 to 1.00 of its bound); the resulting bound of the gap is 0.32 to 0.67 where the gap is 0.76 to 1.00.

**One store.** Flat law, an *endless* year: the first and the last level carry the weight $h$, the positive solution of $\int_{[e-1,e+1]\cap[0,E]}h=\kappa_0h(e)$; so the path is a piece of an endless one. $M$ as in §31.24. $a$, $U=1-a$, $\ell=-(\ln h)''$, $\sigma=\frac12\mathbb E[aU\ell|e]+q_{\rm wall}q_{\rm power}1\{\text{wall end}\}$ as in [21](21_one_store.md) §21.2, $\rho=\min(e,E-e)$.

**Proposition 70.** *Let $E\ge4$. Then $\mathrm{Var}f\le K\,\mathbb E\nabla f^\top M^{-1}\nabla f$ for all functions of the path, with a constant $K$ that depends neither on $E$ nor on $T$. So $\lambda_1\ge1/K$.*

*Proof.* It rests on (S) $\sigma(e)\ge c_1\min(1,\rho^{-4})$ on $[0,E]$, Lemma 72 below. The field $V$ of 21 (2), $V_{s+1}=a_sV_s+\psi_{s+1}$, $\Delta_s=\psi_{s+1}-U_sV_s$. To show: $\mathbb E\,V^\top MV\le K\,\mathrm{Var}f$. *Levels with $\rho\ge1$:* $\theta''\le\rho^{-4}\le\sigma/c_1$, and $\sum\mathbb E\sigma_sV_s^2\le2\mathrm{Var}f$ (21, Lemma 2; the last level from $V_T^2\le2V_{T-1}^2+2\psi_T^2$). *Changes:* $\frac1a+\frac1b\le\frac2{u_s}$, $u_s\le1$ the smaller room. $\mathbb E\psi_{s+1}^2/u_s\le C_0\mathbb E\varphi_{s+1}^2$ (Lemma 3). With two power ends $\mathbb E[U^2/u_s|e]\le\mathbb E[U^2/u_s^2|e]\le128C_0\sigma$. With a wall end, say $e<1$: $U\le1$, $U$ vanishes linearly at the power end, densities are bounded (Lemma 4), and at the wall $1+d=1-e+y$: $\mathbb E[U^2/u_s|e]\le C(1+\ln\frac1{1-e})$. *Levels with $e_t<1$:* let $z$ be the lower end of the window of $e_{t-1}=e$. $\psi_t^2\le C(y-z)\,\mathbb E[\varphi_t^2|\text{past}]$ by Cauchy and Schwarz, so $\mathbb E[\psi_t^2/e_t|\text{past}]\le C\,\mathbb E[\varphi_t^2|\text{past}]$. If $e<1$, $a\le Cy$ and $\mathbb E[a^2/e_t]\le C$; if $1\le e<2$, $\mathbb E[a^2/e_t]\le C(1+\ln\frac1{e-1})$. *So all that is left* is $\sum\mathbb E\,V_s^2(1+L(e_s))1\{e_s<2\}$, $L(e)=\ln\frac1{|e-1|}$, and the same at the upper wall. Without $L$: $\sigma\ge c_1/16$ there. With $L$: given the past, $e_s$ has a bounded density and $\psi_s^2\le C\,\mathbb E[\varphi_s^2|\text{past}]$, so $\mathbb E[V_s^2L|\text{past}]\le C\big(V_{s-1}^21\{e_{s-1}<3\}+\mathbb E[\varphi_s^2|\text{past}]\big)$, and again $\sigma\ge c_1/81$. First level: $\psi_0^2\le Q_0\mathbb E\varphi_0^2/q_0^2$ and $\min(Q_0,1-Q_0)/q_0\le C\rho$, so both sums are at most $C\,\mathbb E\varphi_0^2\int\rho\,(\theta''+L1\{\rho<2\})d\rho$. $\square$

**Lemma 72.** *(S) holds with one $c_1>0$ for all $E\ge4$.*

*Proof.* *1. Only the slope of $\ln h$ matters.* For $\rho<1$ the wall term is at least a constant (Lemma 4). For $1\le\rho$ there are two power ends, $a\ge\frac1{64}$, and $\mathbb E[U\ell|e]=\mathrm{Var}(\lambda(e_{s+1})|e)$, $\lambda=(\ln h)'$, since $\lambda(e)=\mathbb E[\lambda(e_{s+1})|e]$ there and $(Uq)'=(\lambda-\lambda(e))q$. $\lambda$ falls, and the quarters of the window beyond $e\pm\frac12$ have probability at least $\frac1{32}$ each. So $\sigma\ge c\,D^2$, $D=\lambda(e-\frac12)-\lambda(e+\frac12)$, and $D\ge2D_2$, $D_2=2\ln h(e)-\ln h(e-\frac12)-\ln h(e+\frac12)$. To show: $D_2\ge c/\rho^2$ for $1\le e\le\frac E2$.
*2. A cosine solves the equation away from the walls.* $g(e)=\cos\mu(e-\frac E2)$ with $2\sin\mu/\mu=\kappa_0$ satisfies $\int_{e-1}^{e+1}g=\kappa_0g(e)$ everywhere. *$\frac\pi{E+1}\le\mu\le\frac\pi E$:* the same cosine with $\mu'=\frac\pi{E+1}$ is positive on $[0,E]$ and has its zero at $-\frac12$, so its integral over $[e-1,0]$ is $\ge0$ for every $e\in[0,1]$; cut to $[0,E]$ it therefore satisfies "$\le$", and pairing with $h$ gives $\kappa_0\le\kappa(\mu')$. With $\mu'=\frac\pi E$ all signs turn. So $g(e)=\sin\mu(e+\delta)$, $0\le\delta\le\frac12$, and $-(\ln g)''=\mu^2/\sin^2\mu(e+\delta)\ge(e+\frac12)^{-2}$.
*3. $h/g$ settles exponentially.* $R=h/g$ is at $\rho>1$ the mean of its values at the next step under the kernel $g(y)/\kappa_0g(e)$, and symmetric. Whoever starts at $\rho\ge k+1$, $k\ge2$, enters the strip $k\le\rho<k+1$ first ($R$ is folded at the middle), and from any point of it the next step has a density of at least a constant on that same strip. So the oscillation of $R$ on $\{\rho\ge k+1\}$ is at most $1-c$ times that on $\{\rho\ge k-1\}$; on $\{\rho\ge1\}$ it is at most $C$ times $R$ (Lemma 4). Hence $h=R_\infty g\,(1+\varepsilon)$, $|\varepsilon|\le C\vartheta^{\rho}$, $\vartheta<1$, and because $h'(e)=\frac{h(e+1)-h(e-1)}{\kappa_0}$, and the same for $g$, also $(\ln\frac hg)''=O(\vartheta^\rho)$. For $\rho\ge\rho_0$ then $\ell\ge\frac12(e+\frac12)^{-2}$, with $\rho_0$ independent of $E$.
*4. Near the walls,* $1\le e\le\rho_0$, $4\le E\le\infty$. $D_2$ is continuous in $(e,E)$; for $E\to\infty$ the $h$, equal to 1 at $e=1$, converge to a positive log-concave solution on the half-line with $\kappa_0=2$ (Lemma 4 and bounded slopes; the limits of subsequences suffice). $D_2$ is never 0: otherwise $\ell=0$ on an interval of length 1, by $\ell(e)=\mathbb E[a\ell|e]$ and $a>0$ also one step around it, and so on down to $e<1$, where the wall term is positive. A positive continuous function on a compact set has a positive minimum. $\square$

- **The weight $u^{-4}$ of §31.24 was a guess from scaling; here the proof produces it.** $\ell\approx\rho^{-2}$ is the curvature of the future, $U\approx\rho^{-2}$ its effect on one step, and $\sigma$ is their product.
- **The constant in (S), computed** (`check_gap.py sigma`; the lemma gives none, because of its step 4): smallest $\sigma/\min(1,\rho^{-4})$: 0.044 at $E=4$, 0.028 at 10, 0.0252 at 40, 0.0250 at 80 and 160, always at $\rho=1$; $\ell\rho^2\ge0.39$ everywhere. $h/g$ varies by 0.8 % beyond one step from the wall and by 0.03 % beyond two.
- **$K$ itself** by the recursion of 21 §21.3 with $M$ in place of $G$, for *all* functions of the path (`size`, `store`):

| flat prices, endless year, $E$ | 3 | 5 | 10 | 20 | 40 | 80 | 120 |
|---|---|---|---|---|---|---|---|
| $K$ | 2.5 | 3.4 | 4.9 to 5.3 | 6.9 | 8.2 | 9.1 | 9.7 |

  It rises slowly to **12**: far from both limits the recursion becomes $\beta^2-K\beta+3K=0$ for its value $\beta/\rho^2$ (steps of variance $\frac13$; in general $K\ge4/\text{variance}$), solvable from $K=12$ on. (By expansion, not proved. Like Hardy's constant it is only approached.)
- **With prices the weights must follow the store's own pace.** Prices that make the store cycle at full power leave each change a small typical size $r$, and the level moves on its own only slowly. With $r=1$ throughout $K$ grows with the year; with $\theta''=1/(u(1+(u/r)^3))$, $r^2$ three times the mean variance of a change given the level before (a fixed number per time, from the prices), it does not:

| prices (strength), $E$ | $T=60$ | 240 | 720 |
|---|---|---|---|
| day cycle 5, 4: $r=1$ / own | 8.0 / 1.7 | 11 / 2.2 | 12 / 2.3 |
| day cycle 10, 4 | 11 / 0.8 | 22 / 1.2 | 28 / 1.4 |
| day cycle 5, 10 | | 24 / 3.9 | 38 / 5.7 |
| random 10; one free step 10; blocks 5; $E=4$, own | | 1.8; 1.3; 1.8 | |

**No crowding at any state.** In the metric $M$ one store is a chain of resistors: links $r_i=a_ib_i/2$, leaks $g_t=\theta''(e_t)+\theta''(f_t)$. $e_t'$: the smaller room of the change *into* level $t$ (1 for the first).

**Lemma 71.** *$E\ge2$, $M$ as in §31.24, any path, any length. Give the smaller room of every change the weight 1 and every level limit with $u_t<1$ the weight $\pi_t=\min(1,e_t'^2/u_t^2)$. Then $\lambda_{\max}(\sum_a\pi_a\tilde n_a\tilde n_a^\top)\le32$. All other limits, with the same $\pi_t$, are paid by $\Gamma$: $\pi_ap_a^2\le2\theta_a''(n_a\cdot q)^2$.*

*Proof.* Let $Q=v^\top Mv$, $x_i=v_i-v_{i-1}$. *Changes, at most 13:* let $L_i$, $R_i$ be the conductances from the two ends of link $i$ to the ground on either side. The variance of $x_i$ is a resistance, $\frac1{\tau_i}=\frac1{r_i}+(\frac1{L_i}+\frac1{R_i})^{-1}$. If $\frac1{L_i}+\frac1{R_i}\ge\frac{r_i}4$, $x_i^2/\tau_i\le5x_i^2/r_i$. Otherwise (*loose* links) $x_i^2/\tau_i\le\frac{x_i^2}{r_i}+L_iv_{i-1}^2+R_iv_i^2$. $L_iv_{i-1}^2$ is the least energy on the left given $v_{i-1}$; take the actual values back to the previous loose link $j$ and 0 beyond: it is at most the energy of that stretch plus $\frac{v_j^2}{r_j}\le\frac{2x_j^2}{r_j}+\frac12L_jv_{j-1}^2$, since $\frac1{r_j}<\frac{L_j}4$. The stretches are disjoint, so $\sum L_iv_{i-1}^2\le4Q$, the same on the right: $5+8$. *Levels, at most 19:* going one link to the right the potential falls by at least the factor $1+r_tg_t\ge1+y_t$, $y_t=e_t'/4u_t$, so $C_{st}^2=\frac{\tau_{st}}{\tau_{ss}}\frac{\tau_{st}}{\tau_{tt}}\le\prod_{s<i\le t}(1+y_i)^{-1}$ (product over near levels), and $\pi_t=\min(1,16y_t^2)$. The products telescope: $\sum_{t>s}\pi_tC_{st}\le\frac1{\sqrt{5/4}-1}=8.5$, $\sum_{s<t}\pi_sC_{st}\le\frac1{1-\sqrt{4/5}}=9.5$. Schur's test with the weights $\sqrt{\pi_t}$: $1+2\sqrt{8.5\cdot9.5}$. $\square$

- *Largest found* (`crowding`, hill climbing over all states, years of 20 and 40 steps, $E=4$ and 10): **9.6**; changes alone 2.0, levels alone 8.8. With $\min(1,1/u^2)$ instead of the store's own pace: 21 at 20 steps, 35 at 40, growing with the year. *(A first search showed 14 for the changes, against the lemma: round-off at rooms of $10^{-11}$; with 80 digits 1.0. The script now adds and multiplies positive numbers only.)*
- *The same with the leverage as weight,* $\pi_t=\theta''\tau_{tt}$: 1 for the levels, by $\sum_a\sigma_a\tilde n_a\tilde n_a^\top=1$, in every system.
- This is the weight already used in §31.18 for the recursion, and what the rule of 26 does: it names a level when the changes since the last named one are not small against its room.

**The local constant with these weights.** With a weight in the identity of Prop. 67, $\mathbb E\,\mathrm{div}_\mu(\pi_aV_ap_a^2)=0$, $c_a$ becomes $c_a-V_a\cdot\nabla\ln\pi_a$, the condition $(1-c_a)\min\big(\frac{\tau_{aa}}{u_a^2},\frac{\pi_a}{u_a^2\theta_a''}\big)\le C$ suffices, and $A=\Theta/\eta$, $B=C(\Theta+1)+2$. Computed with the shares of §31.26 (`check_store_shares.py … w=own|lev`, derivatives checked to $3\cdot10^{-9}$; $\pi=r^2/(r^2+u^2)$, $r=ab/2$, which is below the weight of the lemma, and the leverage): near the corners at most **18** for the levels ($E=3$ to 40), in the free search at most **24** ($E=3$ to 20, 14 runs of 40 s). Without weights it was 16 and 21. The changes have no weight; for them §31.26 stands (26).

**Where one store at flat prices now stands:**

| piece | state |
|---|---|
| gap $\lambda_1$ | **proved** bounded for all $E\ge4$, $T$; computed $K\le10$ up to $E=120$, limit 12 |
| crowding at every state | **proved**, 32 (found: 9.6) |
| local constant $C$ with shares | at most 27 in every search; **not proved**; found for a free start level, not for the endless year of Prop. 70 |
| so $c_p$ | bounded without $E$ and $T$ *if* that last inequality holds **and** both are brought to the same law at the ends of the year (free start level there, endless year here; the two differ by a factor of the order $E$ there, so this is a real gap); as a number useless (thousands) |

- *Honest comparison:* for one store the recursion of §31.18 gives a better number directly, 53, for each price series. The way over $L$ is worth its trouble only for what carries over to many stores: conditions at single states instead of a recursion in the levels of all stores.
- *Next:* the reference inequality for several stores. In Prop. 58 the step's loss of curvature plays the part of $\sigma$; what is needed is that the future's curvature is at least $c/\rho^2$ for each store, also when the grid couples them. And $C$ at states of the real runs, one factorisation per state.

## 31.28 The local constant at states of the real system
Added 2026-12-26. *Question:* Prop. 69 leaves one unknown for the whole system: the local constants $C$ and $\Theta$ of Prop. 67, which are algebra at single states. How large are they at states of the real runs, and which limits make them large?

**What is computed.** H60, 40 nodes, 365 daily steps, near-optimal capacities, states from both runs. $\theta_a''=1/(\bar u_au_a)$, $\bar u_a$ the mean room over the run (as in Prop. 69); for a limit on a single quantity that couples steps $\theta''=1/(r_au_a(1+(u_a/r_a)^3))$, $r_a^2$ three times the variance of its change per step (§31.27; no names). For *every* limit and state the simplest multiplier, $V_a=g_a\tau\nabla u_a$, $g_a$ = 1 near the limit: $C_a=(1-3c_a+\frac{9}{5.5}\,\text{price}_a)\,\tau_{aa}/u_a^2$. It needs one factorisation, the diagonal of the inverse and one solve. For the worst limits also the own speed of Prop. 67 (a). $\Theta$ with weight 1 for every limit.

*Predictions, before the first run:* (1) fewer than 1 % of the limits have $C_a>30$, in every state (65 %). (2) The largest $C_a$ over all states lies between $10^2$ and $10^5$: the simple multiplier is not enough here either (65 %). (3) Of the 100 worst limits of a state more than half are nearly parallel to a nearer one, branches of a dump or levels of neighbouring steps (60 %). (4) The own speed lowers the largest value at least tenfold (55 %). (5) $\Theta$ between 10 and 60, led by dump branches (55 %).

*First run (two states of run A), with weight 1 for every limit as announced.* Largest $C_a$ 433 and 493; share above 30: 0.5 and 0.7 %; the 100 worst are all levels of reservoirs, 99 of them parallel to a nearer one; with the own speed none is above 0; $\Theta=726$. By the letter (1) to (4) are right and (5) is wrong. *But it is not what I meant to measure:* these reservoirs are at 0.8 to 0.9 of their usual room, nowhere near a limit. They stand out because I gave far levels the weight 1, against §31.27, where Lemma 71 asks for weights.

*Second definition, fixed before its first run.* A limit on a quantity that couples steps gets the weight $\pi_a=1/(1+(u_a/r_a)^2)$, all others 1; as in §31.27, $c_a$ gets $-V_a\cdot\nabla\ln\pi_a$ and $C_a$ the factor $\min\big(\frac{\tau_{aa}}{u_a^2},\frac{\pi_a}{u_a^2\theta_a''}\big)$; $\Theta$ with the weights. *Predictions:* (6) largest $C_a$ over all states between 30 and 1 000 (60 %); (7) share above 30 below 0.01 % in every state (60 %); (8) more than half of the 50 worst are limits of a node's dump (60 %); (9) the own speed brings the largest below 30 (50 %); (10) $\Theta$ between 5 and 30, led by the dump (60 %).

*Result of the second definition* (states 0 and ½ of run A, 0 and 1 of run B):

| | A, 0 | A, ½ | B, 0 | B, 1 |
|---|---|---|---|---|
| largest $C_a$ | 173 | 132 | 304 | 265 |
| share above 3 / above 30 | 0.14 % / 0.004 % | 0.12 % / 0.002 % | 0.13 % / 0.002 % | 0.13 % / 0.002 % |
| of the 50 worst, limits of a dump | 50 | 50 | 49 | 49 |
| largest with the own speed / the better of the two | 233 / 76 | 504 / 68 | 615 / 221 | 387 / 40 |
| $\Theta$ (led by) | 81 (lines) | 86 (lines) | 74 (lines) | 96 (lines) |

(6), (7), (8) right; (9) wrong; (10) wrong in both parts.

**What the worst ones are.** Always the same picture: two limits of *one* dump, almost parallel, the farther one in trouble and only the nearer one pushing it. (A node with $m$ stores has $2^m$ limits for its dump, one for each choice of charging or releasing.) If two limits with the rooms $a>b$ move together and nothing else is near, then
$$c_a=\frac{b^2+2ab-a^2}{(a+b)^2},\qquad\frac{\tau_{aa}}{a^2}=\frac{\bar u\,b}{a(a+b)},$$
negative from $a>2.4\,b$ on, with a factor that is not bounded. At the first, third and worst limit: $-0.27$, 0.15, 0.23 by the formula, $-0.22$, 0.18, 0.26 computed. The own speed cures it only if the two are *really* parallel; at correlations of 0.2 to 0.7 it drives the nearer room by many times its size.

**The cure: the nearest limit first.** The farther limit needs no variable of its own for the part of its motion that the nearer one explains. Let $N$ be a set of limits without $a$; $\tau^N$ the inverse of $M$ on motions that leave all rooms in $N$ unchanged, $\sigma_c^N$, $C_{ac}^N$ with $\tau^N$; $\gamma^{(c)}_b$ the coefficients of the regression of $n_c$ on $N$ in $\tau$; $p_c^{\rm e}=\sum_{b\in N}\gamma_b^{(c)}\frac{u_b}{u_c}p_b$ the explained part, $p_a^{\rm v}=p_a-p_a^{\rm e}$ the own part, $\hat h^{\rm v}=n_{\rm v}^\top Hn_{\rm v}/|n_{\rm v}|^2_\tau$, $n_{\rm v}=n_a-\sum\gamma_b^{(a)}n_b$ ($H$ as in Lemma 65).

**Proposition 73.** *For every limit $a$, every fixed set $N$ and every linear cost*
$$\mathbb E\,(p_a^{\rm v})^2(1-X_a^N)=-2\,\mathbb E\,p_a^{\rm v}\Big(\hat h^{\rm v}+\sum_{c\notin N}\zeta_c\,\sigma_c^N\,(C_{ac}^N)^2\,p_c^{\rm e}\Big),\qquad X_a^N=\sum_{c\ne a,\,c\notin N}\zeta_c\sigma_c^N\big(1-(C_{ac}^N)^2\big)\frac{\tau^N_{ac}u_a}{\tau^N_{aa}u_c}+\frac{u_a\,n_a^\top\tau^Nc}{\tau^N_{aa}} .$$

($n_a\notin\mathrm{span}(N)$; the sum over $c\notin N$ contains $c=a$; $c$ in $n_a^\top\tau^Nc$ is the cost. More exactly $\hat h^{\rm v}=n_{\rm v}^\top Dn_{\rm v}/|n_{\rm v}|_\tau^2$ with $D=\tau^{1/2}H\tau^{1/2}$.)

*Proof.* $V=u_a\tau^Nn_a/\tau^N_{aa}$ changes $u_a$ at the rate $-u_a$ and no room in $N$. $\mathbb E\,\mathrm{div}_\mu\big(V(p^{\rm v}_a)^2\big)=0$, $p^{\rm v}_a=n_{\rm v}\cdot q/u_a$. The divergence is that of Prop. 67 (a) with $\tau^N$, since the space of motions that keep $N$ is fixed: $\mathrm{div}_\mu V+2=1-X_a^N$. In $V(p_a^{\rm v})$ the coefficients move as well: $V(\gamma_b^{(a)})=-\sum_c\zeta_c\theta_c''\frac{u_a(\tau^N_{ac})^2}{u_c\,\tau^N_{aa}}\gamma_b^{(c)}$, which is the second term. At a wall $c$ where $V$ is not tangential, $n_{\rm v}\cdot q=\tau^N_{aa}\,(\text{bounded})\to0$. $\square$ Checked by quadrature, all pairs $(a,N=\{b\})$ on two polygons, with a cost and unequal falling weights (`check_own_speed.py nearest`): equal to $6\cdot10^{-5}$; without the second term off by up to 0.8.

**Lemma 74 (two near limits, their difference held by the rest).** *Rooms $a\ge b$, $R=a/b$, $M=\frac{n_an_a^\top}{\bar u\,a}+\frac{n_bn_b^\top}{\bar u\,b}+K(n_a-n_b)(n_a-n_b)^\top$ with any constant $K\ge0$, $k=K\bar u\,b$. Then for all $R\ge1$, $k\ge0$:*
*(i) the nearer limit is harmless: $c_b=1-\frac{k(1+2k)}{(1+k(R+1))^2}\ge\frac12$, its value $1-3c_b+\frac9{5.5}\sigma_b^2\le-0.09$, and with the own speed $X_b=\frac k{(1+kR)^2}\le\frac14$;*
*(ii) the farther one with the own speed has $X_a=\frac{kR}{(1+k)^2}$, up to $\frac R4$ at $k=1$: no bound;*
*(iii) with the nearer one first it is harmless: $X_a^{\{b\}}=0$, the explained share is at most $\frac1R\le1$, and the coupling through $a$ itself is $\frac k{(1+kR)^2}\le\frac14$.*

*Proof.* Units $\bar u=b=1$; $D=1+k(R+1)$, $\tau_{bb}=\frac{1+kR}D$, $\tau_{aa}=\frac{(1+k)R}D$, $\tau_{ab}=\frac{kR}D$. $c_b=2\tau_{bb}-\tau_{bb}^2-\frac{\tau_{aa}\tau_{ab}}{R^2}$ gives the first formula; $D\ge1+2k$ gives $c_b\ge1-\frac k{1+2k}$. With $x=\frac kD\le\frac k{1+2k}$: $\sigma_b=1-x$, $1-c_b\le x$, and $-2+3x+\frac9{5.5}(1-x)^2$ is convex, $-0.36$ at $x=0$ and $-0.09$ at $x=\frac12$. $\sigma_a(1-C_{ab}^2)=\frac1{1+kR}$ and $\sigma_b(1-C_{ab}^2)=\frac1{1+k}$ give $X_b$ and $X_a$. In (iii) the only other limit is in $N$, and $K$ is constant, so no term is left; the share is $\frac{\tau_{ab}}{\tau_{bb}}\frac ba=\frac k{1+kR}\le\frac1R$. $\square$ (200 000 random $k$, $R$ against the general formulas: $4\cdot10^{-11}$.)

- *Why it should help:* what is in $N$ is not pushed. In the pair above $X^N=0$. The explained part is then a sum of the $p_b$ of nearer limits with weights of total size at most $\sum_b|\gamma_b|u_b/u_a$. *Corrected: a bound on this sum alone does not make it free.* Many limits can lean on the same neighbour; needed is a bound for the matrix of all shares, and the crowding of the split vectors instead of that of the limits (review 16, B1). Prop. 81 contains both.
- *Which limits are "near" needs no names and no units:* $b$ goes into $N(a)$ if the motion $V$ would change $u_b$ by more than half of $u_b$; repeat until no such $b$ is left.
- *Open:* $N(a)$ changes from state to state, so the final multiplier needs smooth transitions; near a transition the rooms are of similar size.

**And the crowding of the lines:** 80 lines far from their limits move together, each a little. Such a limit needs no multiplier: $p_a^2=\varphi_ap_a^2+(1-\varphi_a)p_a^2$, $\varphi_a=1/(1+(u_a/r_a)^2)$, the second part paid by $\Gamma$. So two numbers in place of $\Theta$: $\Theta_{\rm near}=\lambda_{\max}(\sum\varphi_a\tilde n_a\tilde n_a^\top)$, $\Theta_{\rm far}=\lambda_{\max}$ of $\sum(1-\varphi_a)n_an_a^\top/u_a^2$ against $M$ (for the limits that couple steps as before, weight $\pi_a=\varphi_a$ and no second part). $r_a^2$ for these limits: $\tau_{aa}$ of the metric at the mean rooms.

*Predictions, before the run* (eight states, four of them new; the 50 limits with the largest $C_a$ in each): (11) the value of the own part, $(1-3(1-X_a^N)+\frac9{5.5})\,\tau^N_{aa}/u_a^2$, is below 10 for all of them (70 %); (12) $\sum_b|\gamma_b|u_b/u_a\le1$ for all of them (75 %); (13) $N(a)$ never has more than 3 limits (65 %); (14) $\Theta_{\rm near}$ between 2 and 10 and $\Theta_{\rm far}$ between 1 and 20 in every state (55 %).

*First result* (states A 0 and B 1): (11) and (14) right, own part at most 2.8 and 8.9, $\Theta_{\rm near}=7.7$, $\Theta_{\rm far}=1.8$ instead of 81 and 96. **(12) and (13) wrong:** the rule for $N(a)$ runs away. Once the nearer branch is in $N$, the levels of the battery come in, then more, up to 60 limits, until nothing of the limit's own is left; explained share up to 45, coupling up to 2 400. *A sparing rule, found on the states A 0, A ½, B 1:* only the limit pushed most goes into $N$, and none any more once the own part is at most 10. There: own part at most 13.3, explained share at most 0.58, coupling ($\sum_c\zeta_c\sigma_c^N(C^N_{ac})^2\sum_b|\gamma_b^{(c)}|u_b/u_c$) at most 0.14, never more than one limit in $N$.

*Prediction for four states not used so far* (A ¼, A ¾, B ¼, B ¾), this rule: (15) for the 50 worst of each: own part below 20, explained share at most 1, coupling at most 0.5, at most 2 limits in $N$ (75 %).

*Result:* (15) right in all four: own part at most 8.2, 9.1, 9.5, 18.1; explained share at most 0.65; coupling at most 0.10; never more than one limit in $N$; $\Theta_{\rm near}$ 7.6 to 7.9, $\Theta_{\rm far}$ 1.6 to 2.1.

*Does it grow with the system? Prediction, before the run:* one state (½) from each of the runs A and B at 256 nodes, daily, and at 40 nodes, 3-hourly. (16) In all four: share of $C_a>30$ below 0.01 %; for the 50 worst own part below 30 and explained share at most 1; $\Theta_{\rm near}<12$, $\Theta_{\rm far}<5$ (60 %).

*The first attempt at the larger systems broke off in all four.* My first explanation: the shift of a reservoir far from its limits costs $10^{-18}$ of its other motions in $M$, below the precision of a double (true, but not the main cause, see below). $M$ is ours to choose, so the levels now have $\theta''=\frac1{r\,u(1+(u/r)^3)}+\frac{10^{-10}}{r^2}$, with $\zeta$ to match. At 40 nodes no number changes (states A 0, B ¾; $\Theta$ by power iteration, good to about 5 %).

*Second attempt: again no factorisation in three of four, so the floor was not the (whole) cause.* The saved states are in single precision. The level of a large reservoir is then good to 0.06 MWh at 256 nodes and 0.24 at 3-hourly steps, and so is every change; 10 to 25 rooms per state come out *negative* (counted). At 40 nodes, daily, it is none or one of 418 290, and at most 6 rooms are smaller than their rounding error, so the eight states above stand. For the larger systems the last state of each run is used instead, which was kept in double precision, with the 300 worst limits instead of 50; the same for both runs at 40 nodes as a check. The predictions of (16) are applied to these.

*Result* (last states, 300 worst limits each; "better" = the smaller of the simple multiplier and the own part):

| | 40 nodes, daily, A / B | 256 nodes, daily, A / B | 40 nodes, 3-hourly, A / B |
|---|---|---|---|
| limits | 418 290 | 2 090 720 | 3 346 320 |
| largest $C_a$; share above 30 | 185, 262; 0.004, 0.002 % | 256, 220; 0.005, 0.005 % | 104, 59; below 0.001 % |
| crowding, weight 1 | 70, 96 | 355, 349 | 81, 78 |
| $\Theta_{\rm near}$; $\Theta_{\rm far}$ | 7.9, 7.8; 1.8, 1.8 | 7.9, 7.8; 2.3, 2.4 | 7.9, 7.8; 2.0, 2.2 |
| own part, largest: 50 worst / all 300 | 26 / 26 and 15 | 8.6, 9.7 / 20, 51 | – / 77, 93 |
| better, largest of 300 | 26, 15 | 19, 24 | at most 47, 49 |
| explained share, largest | 1.2, 0.6 | 0.7, 0.7 | 2.9, 3.2 |

(16) right at 256 nodes, in all parts. **At 3-hourly steps wrong for the own part;** the share and the two $\Theta$ are right. *With the grid nothing grows*, although weight 1 gave a crowding that follows the number of lines. *With the time step a second kind of limit appears:* close to its limit (leverage 0.6 to 0.8), no single neighbour changed by more than half, so the rule left $N$ empty, but the many small pushes add up to $X=1.4$. The fault is in the rule (stop at one half; $\alpha=3$ for every limit), not in Prop. 73.

**One node by itself** (`scripts/check_kink.py`). All $2^m$ limits of a dump with $m$ lossy stores, any rooms, any constant stiffness on each store. With the factor $\alpha$ left free a multiplier is as good as its *strength*, gain over the root of its price: $c_a/\sigma_a$ for the simple one, $1-X_a^N$ for nearest first; needed is $2\sqrt\eta$ (0.85 at $1/\eta=5.5$, 0.58 at 12, 0.45 at 20). The weakest found in a search of 18 s each, explained share at most 1.5:

| stores | simple alone | nearest first | the better of the two |
|---|---|---|---|
| 1 | no bound | 0.93 | 1.00 |
| 2 | no bound | 0.35 | 0.73 |
| 3 | no bound | 0.34 | 0.58 |

*So a kink seems harmless at every state, not only at the ones the runs visit,* with $1/\eta$ about 12 (a search: the true values may be lower). For one store it is Lemma 74.

*Third rule, fixed now:* for each limit the stronger of the simple multiplier and nearest first with 0 to 6 limits in $N$ (always the one changed most), explained share at most 1; value $\max\big(0,1-\frac{\text{strength}^2}{4\eta}\big)$ times the factor. *Seen so far with it:* only A, 40 nodes, daily: weakest 0.55, value at $1/\eta=12$: 0.5. *Prediction* for the last states of the four larger runs and of a run not looked at before, H71 A (40 nodes, **hourly**), 100 to 300 worst limits each: (17) weakest strength at least 0.4 and value at $1/\eta=12$ below 30 in all five (70 %).

*Result of (17):*

| last state of | worst limits | weakest strength | below 0.58 | $C$ at $1/\eta$ = 5.5 / 8 / 12 / 20 | explained, coupling at most |
|---|---|---|---|---|---|
| A, 40 nodes, daily | 50 | 0.55 | 1 | 16 / 9 / 0.5 / 0 | 0.62, 0.13 |
| A, 256 nodes, daily | 300 | 0.30 | 4 | 27 / 18 / 8 / 6 | 0.71, 0.20 |
| B, 256 nodes, daily | 300 | 0.01 | 8 | 14 / 13 / 10 / 7 | 0.97, 0.61 |
| B, 40 nodes, 3-hourly | 100 | 0.11 | 8 | 35 / 29 / 20 / 12 | 0.96, 0.63 |
| A, 40 nodes, 3-hourly | 100 | −0.45 | 10 | 20 / 17 / 14 / 14 | 0.96, 0.74 |
| A, 40 nodes, hourly | 100 | −0.07 | 8 | 26 / 25 / 23 / 20 | 0.83, 0.80 |

**(17) is wrong in its first half** (five strengths below 0.4, two negative) and right in the second ($C$ below 30 at $1/\eta=12$ in all five, the hourly run included). The limits without a good multiplier are those whose factor $\tau_{aa}/u_a^2$ is moderate (7 to 14), so they cost little. *What weakens them* (split of $X$ for the eight worst at 3-hourly steps in each run): the kink itself hardly any more, but (a) **prices**: the cost part of $X$ is 0.2 to 0.6 in most, 1.2 and 1.7 in the two worst of run A; (b) **many small pushes**: up to 370 limits, mostly levels of batteries, each changed by 1 to 5 %, together up to 1.5. Both are absent in the toy of one node.

*(The script first squared negative strengths, which counts them as good. Run A had one at hourly steps, factor 7, which does not set the largest value, and some at 3-hourly steps; that row is corrected from the printed factors, 11.6 → 14.0 and 8.4 → 14.0 in the last two columns.)*

**Prices: hold a neighbour without splitting it off.** Write $c=\sum_b\lambda_b\nabla u_b$ with prices $\lambda_b$. If $V$ shrinks $u_b$ at the relative rate $\rho_b$, the cost part of $X_a$ is $-\sum_b\lambda_bu_b\,\rho_b$. A limit whose room *shrinks along* helps; one whose room *grows* ($\rho_b<0$) and that is already far beyond what its price allows, $\lambda_bu_b\gg1$, hurts. In the two worst cases this is a battery level with $\rho=-0.3$ to $-0.4$. It is 20 to 30 times farther away than $a$, so it must not go into $N$ of Prop. 73: the explained share would be large.

**Proposition 75.** *Let $N_1\subset N$ be fixed sets without $a$. Prop. 73 holds with $V=u_a\tau^Nn_a/\tau^N_{aa}$ (all of $N$ held) and the variable split along $N_1$ only: gain $1-X_a^N$, price $\tau^{N_1}_{aa}/\tau^N_{aa}$, explained part and share from $N_1$, coupling $\sum_c\zeta_c\theta_c''\,\tau^N_{ac}\tau^{N_1}_{ac}/\tau^N_{aa}\;p_c^{\rm e}$, factor $\tau_{aa}^{N_1}/u_a^2$. For $N_1=\emptyset$ nothing is split off and there is no coupling; the price is $1/(1-C^2)$, $C$ the multiple correlation of $a$ with $N$.*

*__Corrected once more, 2026-12-27:__ the condition below makes the inequality true, but not useful: at a wall with a negative coefficient the price $\tau^{N_1}_{aa}/\tau^N_{aa}$ grows like $1/u_c$ while the gain stays bounded (square with $x+y\le1.5$, $a$: $x\ge0$, the slanted wall held: price 99 at $u_a=10^{-2}$, $u_c=10^{-4}$). So for $N_1\ne N$ no such wall may exist with either sign, or $V$ has to be cut off there.*

*__Corrected the same day__ (the first version had no condition and was wrong): for $N_1\ne N$ this needs that no limit $c\notin N$ has $n_a\in\mathrm{span}(N,n_c)$ with a positive coefficient on $n_c$. At such a wall $V$ does not vanish, and the left side gets the term $F=\int_{u_c=0}\mu\,(p_a^{\rm v})^2\,V(u_c)\,dS/|n_c|$, $V(u_c)=-u_a\tau^N_{ac}/\tau^N_{aa}$. With a negative coefficient $V$ points inwards, $F\ge0$, and the identity becomes the inequality that is needed; with a positive one it points outwards and the step fails. For $N_1=N$ (Prop. 73) the own part vanishes there and nothing is needed.*

*Proof.* The divergence does not see the split, so the gain is that of Prop. 73. $n_{\rm v}^\top DV/u_a$ has the norms $|n_{\rm v}|_\tau=(\tau^{N_1}_{aa})^{1/2}$ and $|V|_M/u_a=(\tau^N_{aa})^{-1/2}$. $V(\gamma^{(a)})$ as there, with $n_c^\top\tau n_{\rm v}=\tau^{N_1}_{ac}$ for one of the two factors. For $N_1=\emptyset$ it is Prop. 67 (b). Walls: $V(u_c)=-u_a\tau^N_{ac}/\tau^N_{aa}\to0$ at $u_c=0$ unless $\tau^N_{aa}\to0$ there, that is unless $n_a\in\mathrm{span}(N,n_c)$. $\square$ Checked by quadrature on a tetrahedron, all 60 cases (`check_own_speed.py held`): with two limits held the identity without $F$ is off by up to 9.8, with $F$ by 0.036, falling with the resolution as in the cases without $F$; $F\ge0$ in all of them; on a simplex it cannot be otherwise. The reviewer tested both signs, on a pyramid and a prism: with $F$ the identity holds up to the quadrature.

*Rule:* as before (add the limit changed most), and for every $N$ three versions: nothing split off, the members nearer than $a$, or all of $N$ (Prop. 73; this third one was added after the check at 40 nodes and daily steps, where all rules give the same numbers, and before any of the five runs, so that the new rule contains the old one). *Prediction, before any run of it* (last states of A and B at 3-hourly steps and at 256 nodes, and the hourly state): (18) weakest strength at least 0.5 at 3-hourly steps, and $C\le10$ at $1/\eta=12$ in all five (60 %).

**Lemma 76 (what a price can do).** *Law $\propto e^{-c\cdot x}$ on a polytope $\{u_b\ge0\}$, every facet listed once, $\lambda_b$ the density of the room $u_b$ at $0$. Then $c=\sum_b\lambda_b\nabla u_b$ exactly, $\sum_b\lambda_b\bar u_b=n$, the dimension, and $\lambda_bu_b$ is stochastically at most a standard exponential variable: $P(\lambda_bu_b>t)\le e^{-t}$ for every limit. In particular $\lambda_b\le1/\bar u_b$.*

*Proof.* Divergence theorem for $e^{-c\cdot x}$: $cZ=\sum_b\frac{n_b}{|n_b|}\int_{u_b=0}e^{-c\cdot x}dS$, and the surface integral over $|n_b|Z$ is the density of $u_b$ at $0$. Marginals of a log-concave law are log-concave, so the hazard rate of $u_b$ does not decrease; it starts at $\lambda_b$. Hence $P(u_b>s)\le e^{-\lambda_bs}$. $\square$ (`scripts/check_prices.py`: identity to 4e-13, bound attained, 300 polygons.)

($\sum\lambda_b\bar u_b=n$: the divergence theorem for $x\,e^{-c\cdot x}$; added after the review.)

So the prices are not a new unknown: each is at most one over the mean room, and a room far beyond its price is exponentially rare. All $m$ of them are at most $\log(m/\delta)$ except with probability $\delta$.

**Proposition 77 (prices and small pushes hurt only limits with a small factor).** *Let $f_a=\tau_{aa}/u_a^2$, $\rho_b=\frac{u_a\tau_{ab}}{\tau_{aa}u_b}$ the relative rate at which $V_a$ shrinks $u_b$, so that $X_a=\sum_{b\ne a}\zeta_b\sigma_b(1-C_{ab}^2)\rho_b-\sum_b\lambda_bu_b\rho_b$. For any set $B$ of limits:*
*(a) if $\theta_b''\ge\kappa\lambda_b/u_b$ on $B$, then $\big|\sum_B\lambda_bu_b\rho_b\big|\le\big(\sum_B\lambda_bu_b/\kappa f_a\big)^{1/2}$; for $\theta_b''=1/(\bar u_bu_b)$ this holds with $\kappa=1$;*
*(b) without a condition, $\big|\sum_B\lambda_bu_b\rho_b\big|\le f_a^{-1/2}\,|\sum_B\lambda_bn_b|_\tau$;*
*(c) $\big|\sum_B\zeta_b\sigma_b(1-C_{ab}^2)\rho_b\big|\le\big(\sum_B\zeta_b^2\sigma_bf_b/f_a\big)^{1/2}$.*
*The same with $\tau^N$ in place of $\tau$.*

*Proof.* $\sum_b\theta_b''u_b^2\rho_b^2=|V_a|_M^2=u_a^2/\tau_{aa}=1/f_a$. (a), (c): Cauchy–Schwarz with the weights $\theta_b''u_b^2$; $\sigma_b=\theta_b''\tau_{bb}$, so $\sigma_b^2/(\theta_b''u_b^2)=\sigma_bf_b$; and Lemma 76 for $\kappa=1$. (b): $\sum_B\lambda_bu_b\rho_b=\frac{u_a}{\tau_{aa}}\,n_a^\top\tau\sum_B\lambda_bn_b$. $\square$

*Meaning.* A price part of at least $\varepsilon$ forces $f_a\le\sum_B\lambda_bu_b/\kappa\varepsilon^2$, and $C_a$ is at most a small multiple of $f_a$. If a *bounded number* of limits carries the price part, $C$ is raised to a few times $\lambda_bu_b$ at most, the logarithm of the number of limits. *Corrected 2026-12-27: not in general.* The sum over $B$ has the mean $n$ over all limits, and many small prices can add up: for $u_a=U-\sum_{i\le m}x_i$ with $m$ units of price 1 the price part is 1 for every $m$, while $f_a$ grows like $\sqrt m$ (4.2, 9.1, 19, 39 for $m=25$ to $1\,600$). There the pushes cancel it (−0.96 to −0.999). So the two must not be bounded one by one; that is what Prop. 78 is about. *Not covered:* levels far from their limits, where $\theta_b''\approx r_b^2/u_b^4$ and (a) fails; there only (b). *Open:* that $|\sum_B\lambda_bn_b|_\tau$ stays bounded for the levels of a store.

*Measured by one number per state:* $Q=\max_a\hat f_a\,(\text{price part of }X_a)_+^2$ over **all** limits, $\hat f_a=\min\big(f_a,\frac{\pi_a}{u_a^2\theta_a''}\big)$ the factor in $C_a$; the price can then spoil a limit only if $\hat f_a\le Q/\varepsilon^2$. *Known before:* the two worst limits of run A at 3-hourly steps have price parts 1.2 and 1.7 with factors of about 10, so there $Q\ge15$. *Prediction, before the computation:* (19) $Q\le60$ at all last states, and less than twice as large at 256 as at 40 nodes at daily steps (65 %).

*Result of (19), A and B at 40 nodes and daily steps:* $Q=160$ and $175$, **wrong**. The number was badly chosen: it sits at levels of large reservoirs far from their limits, whose factor $\hat f_a$ is below 0.001. Such a limit needs no multiplier ($C_a\le\hat f_a$ with none), whatever its price part. What matters is the price part where the factor is large: at most 0.31 (A) and 0.16 (B) where $\hat f_a>20$, at most 0.09 and 0.07 where $\hat f_a>50$. *New number, fixed after seeing this:* $Q_5$, the same maximum over the limits with $\hat f_a>5$. *Prediction for the five larger states, not computed yet:* (20) $Q_5\le60$ in all, and at 256 nodes less than twice that at 40 nodes (daily) (65 %).

*Result of (18)* (superseded by the table of (25) below, where the hourly state is; the sets used here were not checked for the condition at the walls). In brackets the values without holding:

| last state of | worst limits | weakest strength | below 0.58 | $C$ at $1/\eta$ = 5.5 / 8 / 12 / 20 |
|---|---|---|---|---|
| A, 256 nodes, daily | 300 | 0.30 (0.30) | 4 (4) | 27 / 18 / 8.3 / 6.3 (the same) |
| B, 256 nodes, daily | 300 | 0.01 (0.01) | 7 (8) | 14 / 13 / 10.2 / 7.4 (the same) |
| A, 40 nodes, 3-hourly | 100 | 0.20 (−0.45) | 5 (10) | 18 / 13 / 7.0 / 6.4 (20 / 17 / 14 / 14) |
| B, 40 nodes, 3-hourly | 100 | 0.35 (0.11) | 4 (8) | 17 / 9 / 7.7 / 4.9 (35 / 29 / 20 / 12) |

**(18) is wrong in both halves:** strengths 0.20 and 0.35 at 3-hourly steps (at least 0.5 was predicted), and $C=10.2$ at 256 nodes, B (at most 10). Holding does help where prices were the trouble: at 3-hourly steps $C$ at $1/\eta=12$ falls to less than half. At daily steps and 256 nodes it changes nothing.

*Result of (20) so far:* $Q_5=3.8$ and $2.0$ at 40 nodes, $51$ and $34$ at 256 nodes (all daily). At most 60 is right so far; **"less than twice as large at 256 nodes" is wrong.** There are seven times as many limits, and $Q_5$ is a maximum. The price part is at most 0.13 wherever the factor is above 50, in all four.

**Proposition 78 (pushes minus prices is centred).** *Flat law with cost $c=\sum\lambda_bn_b$ on $\{u\ge0\}$, $M=\sum_b\theta_b''(u_b)n_bn_b^\top$ with $\theta_b''\to\infty$ at the wall, $\zeta_b=-u_b\theta_b'''/\theta_b''$, $r_b=\tau_{ab}/(\tau_{aa}u_b)$, so $\rho_b=u_ar_b$. For every limit $a$*
$$E\Big[\sum_{b\ne a}\big(\zeta_b\sigma_b(1-C_{ab}^2)-\lambda_bu_b\big)\,r_b\Big]=0 ,$$
*the sum over limits $b$ that are not parallel to $a$ (an opposite limit of the same quantity, $n_b=-\kappa n_a$, has no push and keeps its price: it adds $\kappa\lambda_bu_a$ to $X_a$; added the same day).*
*Up to its own price, which only helps, and that of an opposite limit, $X_a/u_a$ has mean zero over all states, whatever the number of terms. Call the sum $S$ ($n_b=\nabla u_b$ here). Without an opposite limit, and where it is finite,*
$$E\,S^2=E\,\mathrm{tr}(D\xi)^2-\lambda_a\,E[S\,|\,u_a=0]$$
*(the wall term was missing in the first version; it is not small: 1.51 = 3.27 − 1.76 at one limit of a tetrahedron). So $\lambda_aE[S|u_a=0]\le E\,\mathrm{tr}(D\xi)^2$: also given that $a$ is at its limit, the harmful sign is bounded on average. The trace is* $E\sum_{b,b'}\zeta_b\zeta_{b'}r_br_{b'}\theta_b''\theta_{b'}''(\tau^a_{bb'})^2$, *at most* $\bar\zeta\,E\sum_b\zeta_b\sigma_b(1-C_{ab}^2)r_b^2$ *with $\bar\zeta=\max\zeta_b$: a sum of squares, not the square of a sum (this holds for the trace, not for the wall term).*

*Proof.* $\xi=\tau n_a/\tau_{aa}$. $D\xi\,v=-\sum_b\theta_b'''(n_b\cdot v)w_b$ with $n_{b'}\cdot w_b=\frac{\tau_{ab}}{\tau_{aa}}\tau^a_{bb'}$, so $\operatorname{div}\xi=\sum_b\zeta_b\theta_b''\tau^a_{bb}r_b$, and $\theta_b''\tau^a_{bb}=\sigma_b(1-C_{ab}^2)$. At a wall $b\ne a$ not parallel to $a$ the flux $\xi\cdot n_b=\tau_{ab}/\tau_{aa}$ vanishes, at an opposite one it is $-\kappa$ and cancels that limit's price; at wall $a$ it is 1, which gives $E[\operatorname{div}\xi-c\cdot\xi]=-\lambda_a$: the first claim. Second: integrate $E(\operatorname{div}_\mu\xi)^2$ by parts twice; at walls $b\ne a$ there is no flux, at wall $a$, where $\xi\cdot n_a=1$, it is $-\lambda_aE[\operatorname{div}_\mu\xi|u_a=0]$, and $\operatorname{div}_\mu\xi=S-\lambda_a$. Third: the trace is the double sum, and since $\sum_{b'}\theta_{b'}''(\tau^a_{bb'})^2=\tau^a_{bb}$ its matrix has row sums at most $\bar\zeta\zeta_b\theta_b''\tau^a_{bb}$. $\square$ (`scripts/check_score.py`, 141 limits: mean zero to 1e-4 and falling with the resolution; trace formula to round-off on a law on which it is finite; trace at most its bound.)

*When it is infinite:* near a corner of two other limits $r_b$ grows like one over the distance, and the square diverges like a logarithm. These are limits nearer than $a$: the same ones that nearest first takes out.

**Lemma 79 (who can trouble whom).** *With $f_b=\tau_{bb}/u_b^2$: $\rho_b=C_{ab}\sqrt{f_b/f_a}$, and the explained share of $a$ if $b$ alone is split off is $|C_{ab}|\sqrt{f_a/f_b}$. Hence $\sum_b\sigma_b\rho_b^2\le\max_bf_b/f_a$.*

*Proof.* Insert $\tau_{ab}=C_{ab}\sqrt{\tau_{aa}\tau_{bb}}$. Last: $\sigma_b\rho_b^2=(\theta_b''u_b^2\rho_b^2)f_b$ and $\sum\theta_b''u_b^2\rho_b^2=1/f_a$. $\square$

*What the two say together.* Let $z_a=X_a/S_a$ with $S_a^2=\sum_b\zeta_b^2\sigma_b(1-C_{ab}^2)\rho_b^2$: a variable over its natural size ($X_a/u_a$ is centred, not $z_a$). If $|z_a|\le L$, limit $a$ can be bad ($X_a\ge\varepsilon$) only if some limit outside $N$ has $f_b\ge(\varepsilon/L\bar\zeta)^2f_a$, so only limits with a comparable or larger factor matter. One with $f_b\ge C_{ab}^2f_a$ can be split off at an explained share of at most 1; the others can only be held. **So the right order is by the factor $f$, not by the room,** and the expected loss is a power of $L$, with $L$ logarithmic in the number of limits, if $z_a$ has exponential tails. *Open:* those tails; and several limits in $N$ at once. At 40 nodes (A, daily) the four weakest limits have $z=0.9$, $1.8$, $1.1$, $0.3$. *Prediction for the 15 weakest limits at each of the four larger states, not looked at yet:* (21) all $|z_a|\le5$, median below 2 (75 %).

*Result of (20), 3-hourly steps:* $Q_5=63$ (A) and $29$ (B), hourly 18 (A); so **(20) is wrong in its first half too**, narrowly. Where the factor is above 50 the price part is at most 0.30.

*Result of (21):*

| 15 weakest limits at | median of $\lvert z_a\rvert$ | largest | above 5 |
|---|---|---|---|
| A, 256 nodes, daily | 0.5 | 1.9 | 0 |
| B, 256 nodes, daily | 0.7 | 2.0 | 0 |
| A, 40 nodes, 3-hourly | 1.1 | 9.8 | 2 |
| B, 40 nodes, 3-hourly | 2.0 | 9.6 | 2 |

**(21) is wrong:** at daily steps the sum behaves like a centred variable of its natural size, at 3-hourly steps 4 of 30 are above 5. Those have a small $S_a$ (0.03 to 0.07) and hundreds of pushes below 0.005 that all point the same way, 0.2 to 0.4 together. Such a state is allowed: Prop. 78 is a mean over all states, and it holds neither at a given state nor given that $a$ is near its limit, where the wall term enters. The sums themselves stay moderate.

*What weakens the rest:* a price part of 0.3 to 1.0 with battery levels 10 to 100 times farther than $a$ (256 nodes, all of the first seven but one), and a *much* nearer branch of the same dump (0.1 to 0.3 times the room of $a$, rate 5 to 8) that the greedy rule did not use well.

*Fourth rule, fixed now:* the condition only needs *some* good $N$ to exist. For every limit with strength below 0.9: all sets of at most 4 out of the up to 7 limits the greedy rule meets, all of $N$ held, any part of it split off, explained share at most 1; for $C$ the smallest value over all these multipliers, "none" ($C_a\le\hat f_a$) included. *Seen so far:* only A, 40 nodes, daily, 20 worst: weakest 0.60 instead of 0.59. *Prediction for the four larger states:* (22) weakest strength at least 0.5 and $C\le5$ at $1/\eta=12$ in all four (55 %).

*Result of (22):*

| last state of | worst limits | weakest strength: greedy → best set | below 0.58 | $C$ at $1/\eta=12$: greedy → best set | $C$ at 5.5 / 8 / 20 |
|---|---|---|---|---|---|
| A, 256 nodes, daily | 300 | 0.30 → 0.63 | 4 → 0 | 8.3 → **0.0** | 4.8 / 2.2 / 0 |
| B, 256 nodes, daily | 300 | 0.01 → 0.53 | 7 → 1 | 10.2 → **1.2** | 4.3 / 3.0 / 0 |
| A, 40 nodes, 3-hourly | 100 | 0.20 → 0.47 | 5 → 1 | 7.0 → **2.4** | 4.2 / 3.2 / 0 |
| B, 40 nodes, 3-hourly | 100 | 0.35 → 0.59 | 4 → 0 | 7.7 → **0.0** | 14.2 / 5.6 / 0 |

**(22) is wrong by its first half** (0.47 at one state, at least 0.5 was predicted) **and right in the second** ($C\le5$ at all four). At $1/\eta=20$ nothing is left at any of them. *So the bad cases above came from the greedy choice of $N$, not from the states:* for each of the listed limits there is a set of at most 4 neighbours that, held fixed, leaves a good multiplier. Typical are 1 to 4 limits: other branches of the same dump, and with prices one or two levels of batteries. *Gap:* the list was ordered at $1/\eta=5.5$; a limit outside it could be worse at 12.

**Proposition 80 (one neighbour).** *Let only one other limit $b$ matter for $a$, and let no third limit break the condition of Prop. 75 for $N=\{b\}$; $C=C_{ab}$, $R=\sqrt{f_b/f_a}$. The best of the three multipliers (nothing held; $b$ held; $b$ held and split off, explained share at most 1) has strength 1 if $|C|\le R$; at least $1-\zeta_b/4$ if $C>R$; and if $C<-R$ at least $\max\big(\sqrt{1-C^2},\,1-\lambda_bu_b|C|R\big)$.*

*Proof.* By Lemma 79 the explained share is $|C|/R$: if it is at most 1, splitting off gives gain 1 at price 1. Else $X_a=\big(\zeta_b\sigma_b(1-C^2)-\lambda_bu_b\big)CR$ with nothing held. For $C>R>0$: $X_a\le\zeta_b(1-C^2)C^2\le\zeta_b/4$. For $C<-R$: $X_a\le\lambda_bu_b|C|R$; holding $b$ costs $1/(1-C^2)$. $\square$

*Added after the review:* for $C>R$ one may also hold $b$, so the strength is at least $\max\big(\sqrt{1-C^2},1-\zeta_b(1-C^2)C^2\big)$, with the least values 0.75, 0.56, 0.47, 0.42 for $\zeta_b=1,2,3,4$; without this the bound is empty for a level far from its limits, where $\zeta_b\to4$.

*So with one neighbour the only case without a bound is a price on a limit $b$ that is farther (in the sense of $f$) and moves the opposite way,* with $|C|$ near 1 and $\lambda_bu_b\ge1$: then $f_a\le\lambda_bu_b/\kappa(\lambda_bu_b|C|R)^2$ by Prop. 77 (a), and by Lemma 76 that is rare. *Open:* the same for several neighbours, where the explained shares add up; the search above says that at most four are needed.

*Prediction* (the list ordered by the value at $1/\eta=12$, 400 to 1 200 limits, everything outside bounded by the simple multiplier or none; the six states and the hourly one): (23) the largest value over **all** limits is at most 5 at every state (70 %).

*Result of (23) before the correction of Prop. 75, over **all** limits:* 2.3 and 3.0 (40 nodes, daily, A and B), 4.9 and 4.2 (256 nodes, daily), 4.3 and 2.6 (40 nodes, 3-hourly); outside the lists at most 3.3. At most 5 at all six. **But the search did not check the new condition** (no wall that $V$ runs into from inside), so some of the sets it used may not be allowed. The hourly run was stopped for the same reason. The rows of (18) and (22) have the same fault where limits were held and not split off (4 to 22 limits per state).

*In the search the condition is exact algebra:* for $N_1\ne N$ no limit $c\notin N$ with $\tau^N_{ac}>0$ and $(C^N_{ac})^2=1$ (to $10^{-7}$), true copies of $a$ excepted. *Prediction for the same seven states with it:* (24) the largest value over all limits is at most 6 at $1/\eta=12$ at every state (70 %).

*Result of (24), with the condition at the walls,* largest value over **all** limits at $1/\eta=12$: 2.3 and 3.0 (40 nodes, daily, A and B), 8.5 and 5.9 (256 nodes, daily), 4.4 and **19.6** (40 nodes, 3-hourly). **(24) is wrong:** at two of six states it is above 6. So part of the gain above rested on sets that Prop. 75 does not allow.

**A second fault, found in the same output:** the coupling in Prop. 73 and 75 has to be at most about 1, like the explained share. In the short lists it was (at most 0.8), so I had not asked for it. In the long lists it reaches 510 in a few of the sets chosen. From here on both are at most 1.

**Fixed sets or not.** The condition at the walls is one for sets $N$ that are the same at every state. But the sets in all these tables are chosen state by state, and a problem wall $c$ matters only where $u_c$ is comparable with $u_a$. Cut $V$ off by $\chi(\ln(u_c/u_a))$, rising from 0 at $u_c=u_a$ to 1 at $u_c=Ku_a$. Along $V$ that ratio grows at the rate $1-\rho_c\ge0$ as long as $\rho_c\le1$, so for $V$ the cut-off only helps; the multiplier that takes over near the wall loses at most $1/\ln K$ of its gain. *This is an argument, not a proof:* the chosen sets must also stay good over the range of the cut-off, and the split parts of two multipliers differ. *As a principle it is false* (review 16): on the line with weight $e^{-|s|}$ one of the two fields $\pm\partial_s$ has gain 1 and price 1 at every point, and still $\int p^2\le C\int p'^2$ fails for $p=1$. Good values at every state, each with its own field, prove nothing by themselves; the change from one field to the next has to be counted (§31.29 (c)). *Counted from now on, both:* fixed sets (no such wall at all), and sets that may change with the state (no such wall nearer than $20\,u_a$, loss at most $\frac13$).

*Prediction* (same seven states, coupling and explained share at most 1): (25) at $1/\eta=12$ over all limits at most 6 at every state with changing sets, and at most 25 with fixed ones (60 %).

***How to read this table (corrected 2026-12-27).*** *"Fixed sets" means only that the set passes the condition for fixed sets; it was still chosen at that one state, and so was the factor $\alpha$, in both columns. So both columns say that a good multiplier exists at each of these states, not that one multiplier is good at all of them.*

**Result of (25), both conditions checked, largest value over all limits.** These numbers replace those of (18), (22), (23) and (24):

| last state of | limits | value above 10 at $1/\eta=12$ with the simple multiplier or none | $C$ at $1/\eta=12$: fixed sets / sets that may change | $C$ at $1/\eta=20$: greedy → fixed sets / sets that may change |
|---|---|---|---|---|
| A, 40 nodes, daily | 0.42 million | 39 | 2.5 / 2.5 | 3.6 → **2.3** / 2.3 |
| B, 40 nodes, daily | 0.42 million | 21 | 3.0 / 3.0 | 4.6 → **3.0** / 3.0 |
| A, 256 nodes, daily | 2.1 million | 259 | 8.5 / 8.2 | 6.3 → **6.2** / 6.2 |
| B, 256 nodes, daily | 2.1 million | 231 | 5.9 / 5.5 | 8.0 → **5.5** / 5.5 |
| A, 40 nodes, 3-hourly | 3.3 million | 44 | 4.4 / 4.3 | 14.0 → **4.1** / 4.1 |
| B, 40 nodes, 3-hourly | 3.3 million | 32 | 19.6 / 4.6 | 12.3 → **3.2** / 3.2 |
| A, 40 nodes, hourly | 10.0 million | 62 | 9.0 / 3.9 | 20.4 → **7.7** / 3.9 |

**(25): wrong for changing sets** (8.2 at one state, at most 6 was predicted), right for fixed ones (at most 25, all seven).

*What can be said.* (i) At $1/\eta=20$ every limit of all seven states has *a* multiplier, chosen there, with a value of at most 7.7 (6.2 without the sign condition far away). It is a bound of nothing yet: see the note above the table, and §31.29 for a number that is. (ii) *Growth is not excluded, in either direction:* 5.5 and 6.2 at 256 nodes against 2.3 and 3.0 at 40; and for run A at 40 nodes 2.3, 4.1, 7.7 with daily, 3-hourly and hourly steps and fixed sets (2.3, 4.1, 3.9 with changing ones). The number of limits that are bad for the simple multiplier grows like the number of nodes (6 to 11 times as many for 6.4 times the nodes) and little with finer steps (39, 44, 62). So their share stays the same per node and year, and a maximum over more of them is larger. A slow growth of the maximum, like a logarithm, fits; a handful of states cannot show it. (iii) The worst that is left are limits of moderate room (0.03 to 0.3 of the mean) with a factor of 3 to 15 and hardly any multiplier: branches of a dump, and levels of batteries. There $C_a\le\hat f_a$ is used as it stands.

## 31.29 One matrix inequality per state
Added 2026-12-27, after a second review ([reviews/16](reviews/16_local_constant.md)). *Question:* the review found that the table of (25) is not the constant of anything proved: the factor $\alpha$ and the sets $N$ were chosen state by state, and nothing says how the own parts of many limits add up. Can one do without all of that?

**Setting** as in Prop. 69: $\mu\propto e^{-c\cdot x}$, $M=\sum\theta_b''n_bn_b^\top$ over all limits, $\tau=M^{-1}$, $q=\tau\nabla u$, $\nabla q=DM$, $H=M^{1/2}DM^{1/2}$, so $\mathbb E(Lu)^2=\mathbb E\|H\|^2$ (Lemma 65).

**Proposition 81 (one inequality per state).** *Let $V_k$, $w_k$ be finitely many smooth fields with $(w_k\cdot q)^2\,V_k\cdot n_b\to0$ at every wall $b$. At each state let, for $y\in\mathbb R^n$,*
$$\mathcal A(y)=-\sum_k\Big[(\mathrm{div}_\mu V_k)(w_k\cdot y)^2+2\,(w_k\cdot y)\,(\partial_{V_k}w_k)\cdot y\Big],\qquad\mathcal P(y)=\Big\|\sum_k(w_k\cdot y)\,\mathrm{sym}\big(M^{1/2}V_k\otimes\tau^{1/2}w_k\big)\Big\|_F^2 .$$
*If with constants $\eta>0$, $B\ge0$ at every state and for all $y$*
$$\sum_a\pi_a\frac{(n_a\cdot y)^2}{u_a^2}\;\le\;\mathcal A(y)-\eta\,\mathcal P(y)+B\,y^\top My ,\tag{M}$$
*then $\mathbb E\sum_a\pi_ap_a^2\le\frac1\eta\,\mathbb E(Lu)^2+B\,\mathbb E\,\Gamma(u)$: the hypothesis of Prop. 69 with $A=1/\eta$ and this $B$, without a factor $\Theta$.*

*Proof.* $0=\mathbb E\sum_k\mathrm{div}_\mu\big(V_k(w_k\cdot q)^2\big)$ and $\partial_{V}(w\cdot q)=(\partial_Vw)\cdot q+w^\top DMV$. So $\mathbb E\mathcal A(q)=2\,\mathbb E\langle H,S(q)\rangle$, $S(q)$ the matrix inside the norm, and $2\langle H,S\rangle\le\frac1\eta\|H\|^2+\eta\|S\|^2$. Insert $y=q$ in (M). $\square$ (Quadrature on a triangle with a cost, unequal weights and the multiplier (c) below: both sides 3.0990, the difference $10^{-3}$, $2.5\cdot10^{-4}$, $6\cdot10^{-5}$ at doubled resolution; `scripts/check_master.py identity`.)

*What it does to the open points of review 16.* The sum over the limits, the explained parts, the coupling and the crowding of split parts are all inside one matrix, whose largest eigenvalue against $M$ is $B$. Nothing is estimated one limit at a time. All limits of $M$ take part, as Prop. 69 needs.

**(a) The plain multiplier has no crowding factor.** $w_a=n_a/u_a$, $V_a=\alpha\,\pi_a g_a\tau n_a$ (§31.28), $s_a\le\sigma_a$ the root of its price. *Then (M) holds with*
$$B=\lambda_{\max}\Big(\sum_az_a\frac{n_an_a^\top}{u_a^2},\,M\Big),\qquad z_a=\pi_a\big(1-\alpha c_a+\eta\,\alpha^2\pi_as_a\big).$$
*Proof.* $\mathcal P=\alpha^2\sum_{ab}(\pi_as_ap_a)(\pi_bs_bp_b)\,C_{ab}^2$. The matrix $\sqrt{\sigma_a}\,C_{ab}^2\sqrt{\sigma_b}$ has the positive eigenvector $\sqrt{\sigma_a}$ with eigenvalue 1, because $\sum_b\sigma_bC_{ab}^2=1$; so its norm is 1 (Perron), and with $s\le\sigma$ also that of $\sqrt{s_a}C_{ab}^2\sqrt{s_b}$. Hence $\mathcal P\le\alpha^2\sum\pi_a^2s_ap_a^2$. $\square$ *Where the crowding went:* among $m$ equal limits each has $c_a=\frac1m$, so $\alpha\ge m$ and $1/\eta\ge4m$ are needed. It sits in the choice of $\alpha$ and $\eta$, and only the crowding of near limits counts.

**(b) Bad limits are set off against good neighbours.** A farther limit almost parallel to a nearer one has $c_a<0$; but then $(n_a\cdot y)^2/u_a^2$ is small against that of the nearer limit, whose $z$ is negative. This is what "nearest first" did by hand.

**(c) Changing from one multiplier to another.** For smooth weights $\chi_j\ge0$, $\sum_j\chi_j=1$, and families $T_j=(V^j_k,w^j_k)_k$ take all $(\chi_jV^j_k,w^j_k)$ together. *Then*
$$\mathcal A=\sum_j\chi_j\mathcal A_j-\sum_{j,k}V^j_k(\chi_j)\,(w^j_k\cdot y)^2,\qquad\mathcal P\le\sum_j\chi_j\mathcal P_j ,$$
*the second because $S=\sum\chi_jS_j$ and the square is convex.* So the only cost is the first derivative of the weights, computable at every state, also where the split parts differ. This is the exact form of the cut-off argument of §31.28. In the counterexample there it is this term that does not vanish. *Also:* for given $\eta$ the best $B$ is the value of a convex problem in $(V\otimes w\otimes w)$, since $\mathcal A$ is linear and $\mathcal P$ quadratic in it.

**Fixed formulas at the corners of small systems.** "Largest" is the largest eigenvalue of (left side $-\,\mathcal A+\eta\mathcal P$) against the left side itself, over all rooms and stiffnesses found by a search of 15 to 100 s; at most 0 means that (M) holds there with $B=0$, at every depth of the corner. A stiffness $K$ stands for other near limits and pays $K^2$. $\alpha=8$, $1/\eta=100$, all weights 1, no cost:

| corner | plain | $V_a=\alpha u_a\xi_a$, $\xi_a\propto(M+u_aG)^{-1}n_a$, $w_a=M z_a/u_a$ | share of the balance (Prop. 68) |
|---|---|---|---|
| two near limits and a stiffness | **−0.40** | **−0.82** | |
| one node, 2 / 3 / 4 lossy stores | 0.07 / 0.5 / 1.4 | **−0.63 / −0.27** / 0.65 | |
| a store from full to empty in 6 / 20 / 40 steps | 3.3 / 31 / 71 | 0.8 / 9.2 / – | **−6.36 / −6.36 / −6.36** |

- *The second formula* is the smooth form of nearest first: $G=\sum_{b\ne a}n_bn_b^\top/u_b^2$ is the matrix of the usual barrier, and $u_aG$ makes a limit the stiffer the nearer it is compared with $a$; $z_a=(M+u_aG)^{-1}n_a$, $\xi_a=z_a/n_a\cdot z_a$. No sets, no choice. The strength matters: with 0.6 of $u_aG$ three stores still pass (−0.24), with 0.3 only two (−0.23; three 0.05), with three times as much not even two (0.27); a square instead of the first power, or holding only limits nearer than $a$, is worse. With four stores it needs smaller $\eta$ (0.23 at $\alpha=16$, $1/\eta=333$) and still fails.
- *The third* gives $1-\alpha+\eta\alpha^2$, exactly the value of one wall by itself, for any number of steps found. On a run the level's own motion drags the whole corner with it, which costs in proportion to its dimension; the share does not.
- *Tried for both at once, without success:* hold in addition the sum of the pushes itself, $h_a\cdot\xi$ with $h_a=\sum_{b\ne a}\sigma_bn_b/u_b$, by a term $K_2u_ah_ah_a^\top$ in the matrix, with and without letting it into $w_a$. Runs of 10 and 20 steps go down from 4.7 and 9.2 to 2.5 and 3.8 at best, and a kink with two stores becomes unbounded: next to a nearer, almost parallel limit the sum cannot be held while $a$ moves. (Derivatives checked against differences to 8 digits.)
- *For unlimited angles and weights no formula tried is good* (up to 1 400 for 4 to 9 limits in 2 to 4 dimensions). Part of this is not real: rooms measured in their means satisfy $u_b=1+n_b\cdot(x-\bar x)$, and the search did not impose it. *(Later the same day: with that imposed the formulas still fail, see (e). So it was not the reason.)*
- *All of these are searches:* the largest value found is a lower bound of the largest value.

*Prediction, before the computation* (the plain multiplier for every limit, one $\alpha$ and one $\eta$ for all limits and states, $B$ of Prop. 81 at the seven states of (25)): (26) at $\alpha=8$, $1/\eta=32$: $B\le30$ at all seven (60 %). (27) At daily steps $B$ at 256 nodes is less than twice that at 40 nodes, for A and for B (55 %).

*Result* (last states; one bisection per entry: is $BM-Z$ positive definite; `check_local_constant.jl … master=1`; upper ends of the last interval, 1 to 2 % wide):

| $\alpha$, $1/\eta$ | 4, 8 | 4, 16 | 4, 32 | 8, 16 | **8, 32** | 8, 64 | largest single term (8, 32) |
|---|---|---|---|---|---|---|---|
| A, 40 nodes, daily | 213 | 200 | 195 | 362 | **339** | 325 | 393 |
| B, 40 nodes, daily | 66 | 32 | 29 | 56 | **45** | 40 | 79 |
| A, 256 nodes, daily | 343 | 295 | 270 | 535 | **435** | 386 | 450 |
| B, 256 nodes, daily | 159 | 137 | 134 | 245 | **235** | 230 | 414 |
| A, 40 nodes, 3-hourly | 114 | 104 | 100 | 215 | **197** | 187 | 260 |
| B, 40 nodes, 3-hourly | 54 | 42 | 40 | 75 | **66** | 61 | 112 |
| A, 40 nodes, hourly | 88 | 63 | 50 | 112 | not computed | not computed | – |

*The hourly run reached its time limit before the last columns* (five hours; not repeated; at 4, 16 the largest single term is 106).

**(26) is wrong at the six states where it was computed** (at most 30 was predicted); at the hourly state the value at 8, 32 is missing, but it is 50 already at 4, 32, and at all other states 8, 32 gave more than that. **(27) is wrong:** 1.3 times as large at 256 nodes for A, but 5.2 times for B. So with the plain multiplier the constant grows with the grid at these states; with finer steps there is no clear trend (A lower: 200, 104, 63 at 4, 16 with daily, 3-hourly, hourly steps; B higher).

*What decides it.* Setting off helps (B, 40 nodes daily: largest single term 195, $B=32$ at 4, 16), but in the end one limit remains: at daily steps a dump limit at 0.002 of its mean room with $c_a=-0.15$ to $-0.64$, with battery levels of its node at 0.2 to 0.8 of theirs; at A, 3-hourly, a level of pumped storage and a dump limit at 0.1. Its own nearest neighbour does not pay for it, since the two do not move together. *These numbers can go into Prop. 69 as they are, one formula and one $\alpha$ for all limits; what is missing is their largest value over all states.* They are much larger than the 2 to 8 that a choice at each state gave: the formula matters.

*Round-off.* The first runs at 3-hourly steps gave values that did not fall with $1/\eta$, which is impossible: the entries of the nearest limits hid the stiffness of large reservoirs. The helpful terms are now capped at $10^4\theta_a''$ and at $10^8$ over the square of the own scale, and the floor of the levels is $10^{-8}$. A cap can only raise $B$. At 3-hourly steps a cap of $10^6$ gives the same within 3 %.

**(d) One formula for kinks, runs and chains** (added 2026-12-27, not refereed; `scripts/check_formula.py`). The second formula of the table above is good at kinks, the third on runs. Both at once: hold in addition the *size* of the near corner. With rooms and rows in units of the mean rooms, $\chi_b=1/(1+(u_b/3u_a)^2)$, $p=\sum_b\chi_bn_b$, $r=\sum_b\chi_bu_b$, $m=\sum_b\chi_b$ (all sums with $a$ itself):
$$z_a=\Big(M+u_aG+0.3\,\frac{m}{r}\,pp^\top\Big)^{-1}n_a,\qquad V_a=\alpha u_a\frac{z_a}{n_a\cdot z_a},\qquad w_a=\frac1{u_a}M(M+u_aG)^{-1}n_a .$$
Derivatives by complex steps, so a formula is tested by writing down $V$ and $w$ only. $\alpha=16$, $1/\eta=333$, largest eigenvalue against the left side as before, searches of 80 s; at most 0 passes with $B=0$ at every depth:

| corner | largest value found |
|---|---|
| two near limits and a stiffness; one node with 2 / 3 / 4 / 5 lossy stores | −0.84; −0.79 / −0.74 / −0.70 / −0.65 |
| a store from full to empty in 6 / 10 / 20 / 40 / 60 steps | −5.8 / −4.3 / −1.8 / −3.9 / −13.6 (40 and 60: 4 and 2 starts only) |
| a store that goes empty, full, empty, …: 2 steps × 3 and × 6 runs, 3 × 4, 6 × 3 | −3.7, −3.2, −3.6, −0.6 |
| network rows (a coordinate or a difference of two), any rooms: 5 in 2, 8 in 3, 7 in 4 dimensions | −2.0, −0.6, −0.8 |
| the same, 10 in 5 and 12 in 7 dimensions; rows of −1, 0, 1 | **0.15, 0.57**; **4.2, 5.5** |

- The factor $m$ matters. With $K_2/r$ and no $m$ there is no good constant: 10 is right for runs and fails at a corner cut off by a third limit (7), 1 is right there and fails on runs of 10 steps (3.1).
- If a stiffness pays for itself once and not squared (a limit at its mean room and not a near one), kinks with 2 to 4 stores still pass (−0.66, −0.34, −0.07) and the pair needs $B$ of about 1.
- *Chosen by hand on these cases*, so the table is no test of the formula on new ones. (e) is one, and there it fails.

**(e) The inequality itself seems much better than the formulas.** (`scripts/check_polygon.py`; exploratory, no predictions written before.) Is it the formula or the hypothesis of Prop. 69 that fails? In the plane the hypothesis can be tested directly: flat law, *true* mean rooms, $\mathbb E\sum p_a^2\le A\,\mathbb E(Lu)^2+B\,\mathbb E\,\Gamma(u)$ over polynomials and logarithms of rooms with their products. **That gives lower bounds of the constants**, since a function outside this set can only do worse; on a square the truth is 4, found 3.45. More functions (degree 8 or 9, five logarithms per wall) changed the values by at most 4 %, and the finite elements of §31.23 gave the same 4.8 for twelve sides.

| polygon | inequality: $A$ at $B=0$ | formula of (d), worst state |
|---|---|---|
| square | 3.5 | −14 |
| square, corner cut at 0.3 / 0.01 | 3.5 / 3.6 | −7.3 / −5.0 |
| twelve sides | 4.8 | −4.0 |
| square and a wall that crosses $y=0$ at a slope of 0.1 / 0.01 / 0.001 | 4.0 / 4.9 / 5.7 | **7 / 55 / 207** |
| square and 1 / 2 / 4 / 8 walls almost on $y=0$ | 6.6 / 9.8 / 16.2 / 28.8 | |

- *Eight searches for the worst polygon* (a box and 1 to 5 more walls of any direction and offset, 90 s each) found at most **6.4**, always with walls that almost coincide.
- With $k$ walls that almost coincide it is 3.2 to 3.5 times $k$ and the gap $2/(k+1)$. **Conjecture:** *in the plane, with the flat law, $A=4k$ is enough with $B=0$, $k$ the number of limits that almost coincide.* What "almost coincide" means for twelve sides or at a slope of 0.01 would have to be said by a formula such as the crowding number of §31.23.
- *So at two almost parallel walls that cross, it is the formula that fails and, as far as these functions show, not the inequality.* It decides by the metric whether $a$ moves along the nearer wall or takes it along, and between the two the change is as fast as the ratio of the two rooms. A hold by rooms alone, without $M$, is worse (about 4 000 and more, also at kinks).
- *With rooms that belong to one mean state* in 2 to 4 dimensions the formula reaches 66 to 79 with network rows, 101 to 145 with efficiencies, 290 to 370 with any rows. (A large value has to show in three systems of coordinates; before that check round-off gave up to $10^{15}$.)
- **For stores this is the normal case.** The levels of two neighbouring steps, measured in their mean room of $E$ steps, are walls with a slope of $1/E$. Formula of (d), $B=5$ allowed, 5 levels in a row: −2.2 with weights at the pace of one step ($E=1$), 15 at $E=10$, 108 at $E=100$. That fits with §31.27: the weights of levels have to follow the store's own pace. With 13 and 31 levels in a row, each with full weight, it fails at $E=1$ too (22, 48); thinned weights were not tried here.

**What follows.** (i) Prop. 69 needs the inequality on average, not (M) at every state. In the plane nothing bad was found for the average in any case tried, and the formulas do fail. So the way through a hand-made formula per state is probably the wrong one for a proof. I stop looking for further formulas. (ii) What to prove instead: the inequality for two almost parallel walls that cross, with a constant that does not depend on the slope; then the conjecture above. *(The first: Prop. 82, §31.30, the same day.)* Prop. 66 fails at the same place ("the field along the wall does not change with the depth, so it has to be split off first"). (iii) The same direct test for one store with a few steps and own weights gives lower bounds only, as in §31.23, but shows whether something new appears in more dimensions. (iv) The table of $B$ at the states of the real runs stays what it is: valid numbers for the plain multiplier, far above what the inequality itself seems to need.

## 31.30 Two almost parallel walls: the slope does not enter
Added 2026-12-27, not refereed. *Question:* §31.29 (e) (ii), the place where Prop. 66 and every formula fail: two walls that cross at a small slope, for example the levels of a large store at two neighbouring steps ($x$ the change between them, slope one over the size of the store). *Answer:* the averaged inequality holds there with a constant that depends neither on the slope nor on the stiffness of the rest, and the proof is short. It uses two Hardy inequalities, on lines and in three dimensions, and no multiplier formula.

**Setting.** Walls $u_a=y$ and $u_b=y+\varepsilon x$, any $\varepsilon>0$, on $P=\{u_a,u_b\ge0\}\subset\mathbb R^2$ with the flat law, and
$$M=k\,dx^2+\frac{du_a^2}{u_a}+\frac{du_b^2}{u_b},$$
$k$ the stiffness that far limits give to $x$. $\tau=M^{-1}$, $q=\tau\nabla u$, $\nabla q=DM$, $H=M^{1/2}DM^{1/2}$, $p_a=n_a\cdot q/u_a$ as before; $u$ smooth up to the walls and zero far out.

**Proposition 82.** *For all $\varepsilon,k>0$:* $\;\int_P(p_a^2+p_b^2)\le200\int_P\|H\|^2.$

*Proof.* In units of $x$ with $k=1$ ($\varepsilon/\sqrt k$ is the new $\varepsilon$). For constant vectors $\nu$, $\xi$: $\partial_\xi(\nu\cdot q)=(\tau^{1/2}\nu)^\top H\,(M^{1/2}\xi)$, so
$$|\partial_\xi(\nu\cdot q)|^2\le\nu^\top\tau\nu\;\xi^\top M\xi\;\|H\|^2,\qquad|d(\nu\cdot q)|_\tau^2\le\nu^\top\tau\nu\,\|H\|^2 .\tag{1}$$
The map $x\to-x$, $y\to y+\varepsilon x$ exchanges the walls and keeps $M$, so take the half $x>0$, where $a$ is nearer: $y\le u_b$.

*(i) The nearer wall.* On a line $x=$ const the function $q_y$ vanishes at $y=0$; Hardy: $\int q_y^2/y^2\,dy\le4\int(\partial_yq_y)^2dy$. By (1) the price is $\tau_{yy}M_{yy}=1/(1-\rho^2)$ with $\rho^2=\frac{T}{1+T}\frac y{u_b+y}\le\frac12$, $T=\varepsilon^2/u_b$. So $\int_{x>0}p_a^2\le8\int_{x>0}\|H\|^2$.

*(ii) The farther wall near the crossing, $u_b\le\varepsilon^2$.* On a line $y=$ const the function $n_b\cdot q$ vanishes where it meets wall $b$ and $u_b$ grows from 0. Hardy on $0\le u_b\le\varepsilon^2$ needs no condition at the far end. The price is $\tau_{bb}M_{xx}/\varepsilon^2\le u_b\,(1/\varepsilon^2+1/u_b)=1+u_b/\varepsilon^2\le2$. So $\int_{u_b\le\varepsilon^2}p_b^2\le8\int\|H\|^2$ (both signs of $x$).

*(iii) The farther wall outside, $u_b\ge\varepsilon^2$.* There $p_b=\frac y{u_b}p_a+\frac{\varepsilon q_x}{u_b}$, so $p_b^2\le2p_a^2+2\varepsilon^2q_x^2/u_b^2$. With $y=\varrho^2/4$, $\varrho$ the radius of a plane, $dx\,dy$ is $dx\,\frac{\varrho\,d\varrho}2$ and $g_x^2+y\,g_y^2=g_x^2+g_\varrho^2$: **the wall $y=0$ is the axis of a space of three dimensions.** Hardy's inequality there, on the half space without any condition at $x=0$ (reflect), is
$$\int_{x>0}\frac{g^2}{x^2+4y}\le4\int_{x>0}\big(g_x^2+y\,g_y^2\big).\tag{2}$$
Take $g=q_x$. From $M\le(1+2T)dx^2+3\,dy^2/y$ and $\tau_{xx}=\big(1+\frac{\varepsilon^2}{u_b+y}\big)^{-1}\le(1+T/2)^{-1}$: $\tau\ge\frac14\tau_{xx}\,\mathrm{diag}(1,y)$, so by (1) $g_x^2+y\,g_y^2\le4\|H\|^2$, at every point of $x>0$. And $u_b\ge\varepsilon^2$ gives $x^2\le u_b^2/\varepsilon^2$, $4y\le4u_b\le4u_b^2/\varepsilon^2$, so $\varepsilon^2/u_b^2\le5/(x^2+4y)$. Together $\int p_b^2\le(2\cdot8+2\cdot5\cdot16)\int_{x>0}\|H\|^2=176\int_{x>0}\|H\|^2$.

*Sum:* $8+176$ on each half and $8$ for each wall near the crossing: 200. $\square$

*Checked* (`scripts/check_two_walls.py`): the four pointwise facts at 200 000 random states ($\rho^2\le\frac12$ and $\tau_{bb}\le u_b$ are sharp); the integral estimates over 20 to 44 trial functions at slopes 1 to 0.001: at most 3.0 of 8 in (i), 1.8 of 8 in (ii), 2.0 of 16 in (2) with $\|H\|^2$, and 2.6 to 3.5 in total against the proved 200. So 200 is far from sharp; near 4 is likely.

- **Why the formulas failed.** For the farther wall $b$ the right motion is the dilation $x\partial_x+2y\partial_y$ about the crossing: $b$ approaches, and the nearer room $a$ shrinks *in proportion*, twice as fast. The formulas either held $a$ or moved it by the same amount as $b$, which is many times its room.
- **The reason in one sentence.** A limit with the term $u\ln u$ in the metric counts as two dimensions, so a crossing of a wall with one free direction is a point in three dimensions, and a point in three dimensions needs no boundary condition for Hardy's inequality. In two it would be false by a logarithm.
- **With linear costs** the line estimates (i), (ii) stay as they are if the cost pushes towards the wall (the weight falls away from it), and hold up to a distance of half the length of the cost with 16 for 4 if it pulls away. (iii) with costs is not done.
- **Levels $j$ steps apart** are the same problem with the sum of $j$ changes for $x$ and $k/j$ for $k$. *As long as the levels between them are far,* the constant is the same for every $j$. Then the sum over all levels of a spell grows with their number unless their weights are thinned, which is the known crowding of levels (§31.27).

**What is missing.** (a) *(Done for independent limits the same day: Prop. 84, §31.31.)* Three and more near walls, also in more dimensions: (i) and (ii) are one statement for any polytope (*if the price is at most $C$ on the whole segment from the wall to the point, that part costs $4C$*), (iii) needs the dilation about a common face of several walls. (b) How the constants add up over many limits: here two were summed, in general a crowding number has to come in. (c) Far limits not as a constant $k$ but as they are; at rooms near their means the term $B\,\Gamma$ should pay for the difference. *Next:* (a) for a store near empty with three levels, then for one node with a dump and a battery, the pair that decides $B$ at the real states.

## 31.31 Any number of near limits that are independent of each other
Added 2026-12-27, not refereed. *Question:* §31.30 (a): three and more near walls. *Answer:* the proof of Prop. 82 carries over with hardly a change, to any number of near limits in any dimension, if they are linearly independent and the rest of the metric is constant. The constant contains their number, and one number $R$ about how stiffly each is tied to the others; no slope, no size, no angle.

**Setting.** $u_1,\dots,u_n$ linearly independent functions on $\mathbb R^N$, $P=\{u_1,\dots,u_n\ge0\}$, flat law, $M=K+\sum_cdu_c^2/u_c$ with a constant form $K\ge0$ (the far limits). Coordinates: the $u_c$ and $N-n$ more. $e_b$: the vector that raises $u_b$ by 1 and nothing else, $e=\sum_ce_c$ the common shift. $K_{bb}=K(e_b,e_b)$, and $\sigma_{ab}^{-2}$ the least $K(v,v)$ among all $v$ that change $u_b-u_a$ by 1.
$$R=\max_{a\ne b}K_{bb}\,\sigma_{ab}^2\ge1\ \text{(or 0)},\qquad\kappa=K(e,e).$$
*For levels of a store $j$ steps apart,* $K=k\sum(\text{change})^2$: $R=2j$ and $\kappa=0$.

**Proposition 84.** *(a) If $\kappa=0$:* $\int_P\sum_bp_b^2\le\big[12n+(n-1)(8n+80+40(n+1)R)\big]\int_P\|H\|^2.$ *(b) In general, with a constant $C(n,R)$ that depends on nothing else,* $\int_P\sum_bp_b^2\le C(n,R)\int_P\big(\|H\|^2+\kappa\,\Gamma(u)\big).$

*Proof of (a).* As in §31.30, $|\partial_\xi(\nu\cdot q)|^2\le\nu^\top\tau\nu\;M(\xi,\xi)\|H\|^2$. Let $P_a$ be the part where $u_a$ is the smallest room, $y=u_a$ there, $S_c=u_c-y\ge0$.

*Nearest wall.* Along $e$ from wall $a$ all $S_c$ stay, so the line stays in $P_a$. $M(e,e)=\sum1/u_c\le n/y$ and $\tau_{aa}\le y$: the price is at most $n$, so $\int_{P_a}p_a^2\le4n\int_{P_a}\|H\|^2$.

*Wall $b$ at $u_b\le1/K_{bb}$.* Along $e_b$ from wall $b$, all other rooms fixed. Price $\tau_{bb}(K_{bb}+1/u_b)\le1+K_{bb}u_b\le2$: at most $8\int\|H\|^2$.

*Wall $b$ at $u_b\ge1/K_{bb}$, on $P_a$.* $p_b=\frac y{u_b}p_a+\frac g{u_b}$ with $g=(du_b-du_a)\cdot q$. Fix everything but $s=S_b$ and $y$; both run over $(0,\infty)$. $T=\nu^\top\tau\nu$ for $\nu=du_b-du_a$ satisfies $T\le\sigma_{ab}^2$ (from $M\ge K$) and $T\le u_a+u_b\le2u_b$ (from the walls). $\partial_s$ is $e_b$ and $\partial_y$ is $e$, so
$$g_s^2\le T\big(K_{bb}+\tfrac1{u_b}\big)\|H\|^2\le(R+2)\|H\|^2,\qquad K_{bb}\,y\,g_y^2\le K_{bb}\,T\,n\,\|H\|^2\le nR\,\|H\|^2 .$$
Hardy's inequality in three dimensions, (2) of §31.30 with $K_{bb}y$ in place of $y$ in the gradient: $\int\frac{g^2}{s^2+4y/K_{bb}}\le4\int(g_s^2+K_{bb}y\,g_y^2)$. And $s^2+4y/K_{bb}\le5u_b^2$ here. So $\int_{P_a}p_b^2\le(8n+40((n+1)R+2))\int_{P_a}\|H\|^2$. Sum over $a$ and $b$.

*(b)* $M\ge du_b^2/u_b$ gives $p_b^2\le\Gamma/u_b$, at every state. So limits with $u_b\ge1/\kappa$ are paid by $\kappa\Gamma$. For the others all rooms that matter are below $2/\kappa$, where $M(e,e)\le(n+2)/y$; cut $g$ off by a function of $\kappa u_b$ between 1 and 2. That adds $\kappa^2g^2\le8\kappa\Gamma$ (since $g^2\le2(u_a+u_b)\Gamma$) and $K_{bb}\,y\,\kappa^2g^2\le2R\,\kappa\,\Gamma$ (since $g^2\le\sigma_{ab}^2\Gamma$). $\square$

*Checked* (`scripts/check_many_walls.py`, 12 s): the pointwise facts at 100 000 random $K$ and rooms for 2 to 8 walls and up to 2 more coordinates; three levels of a store near empty, 40 trial functions: **2.6** against the proved 884 (nearest wall 2.0 of 12). The constant is crude, mostly from the third step.

- **What it covers.** Any near limits that are independent, of any kind: levels of a store, a level and a change, a dump limit and a battery at a node, limits of different nodes. The rest of the system enters through $R$ and $\kappa$ only, and rows are measured in their mean rooms, so units do not matter.
- **What it means for the slope:** a large store does not make the inequality worse. What the slope did to Prop. 66 and to the formulas was an artefact of these methods.
- **What it does not cover.** (i) *Dependent near limits:* the up to $2^s$ dump limits of one node, or a run from full to empty in which all changes are at their limit (more near limits than dimensions). For runs there is Prop. 68, for kinks the search of §31.29 (d), both of the pointwise kind. (ii) *(Done the same day for clusters of near limits, Prop. 85, §31.32.)* *The number of near limits:* $n$ and $R$ enter as factors, and over a year $n$ is large. Limits far from each other in space and time should not see each other; to show that, the lines of one limit have to leave the others alone ($e_b$ does, the common shift $e$ does not) and the sum over $b$ has to be taken like a crowding number. (iii) *The far limits* are a constant $K$; in truth they change with the state, slowly where their rooms are near the mean. (iv) *Costs:* the lines allow a cost that pushes towards the wall; the third step with a cost is open.
- *Next:* (ii), since it decides whether the constant of the whole system stays bounded: §31.32.


## 31.32 Limits far apart do not add up
Added 2026-12-27, not refereed. *Question:* §31.31 (ii): in Prop. 84 the number of near limits enters as a factor, and over a year and a grid it is large. *Answer:* only limits whose lines move one same limit add up, so what counts is a local number, not the size of the system. It holds for lines with any metric of our form (a), and for clusters of near limits (b). *Not* covered: a near change next to a near level, that is, a store running at full power near its limit.

**Setting.** Flat law on a polytope, $M=\sum_c\theta_c''(u_c)\,n_cn_c^\top$, $q=\tau\nabla u$, $H$ as in §31.30. For constant vectors, (1) of §31.30 in full: $\partial_\xi(\nu\cdot q)=(\tau^{1/2}\nu)^\top H\,(M^{1/2}\xi)$.

**Proposition 85.** *(a) Lines.* Let $\mathcal B$ be a set of limits, for each $b\in\mathcal B$ a constant vector $e_b$ with $n_b\cdot e_b=1$ and a set $S_b$ of states from which, going along $-e_b$, wall $b$ is the first wall hit. $S_b'$: all points on these ways. ($n_b\cdot q$ vanishes at wall $b$, since $(n_b\cdot q)^2\le\tau_{bb}\Gamma$ and $\theta_b''\to\infty$ there.) With the price $r_b=\tau_{bb}\,M(e_b,e_b)$ and weights $\pi_b\ge0$
$$\int\sum_{b\in\mathcal B}\pi_b\,1_{S_b}\,p_b^2\ \le\ 4\,\max_b\Big(\sup_{S_b}\pi_b\ \sup_{S_b'}r_b\Big)\;\Lambda\int\|H\|^2,\qquad\Lambda=\sup_x\lambda_{\max}\Big(\frac{M(e_b,e_c)}{\sqrt{M(e_b,e_b)M(e_c,e_c)}}\Big)_{b,c:\,x\in S_b',S_c'} .$$
*If $\pi_b$ does not grow along $e_b$, $\sup_{S_b'}\pi_br_b$ may stand in the bracket. And $\Lambda\le m$, the largest number of directions $e_b$ that move one same limit.*

*(b) Clusters.* Let the near limits be linearly independent, sorted into clusters $A$ of at most $n$, $M=K+\sum_cdu_c^2/u_c$ over all near limits, $K\ge\sum_AK_A$ with forms $K_A\ge0$, and $e_b$ any constant vectors that raise $u_b$ by 1 and move no other near limit. $R=\max_{a\ne b\in A}K(e_b,e_b)\,\sigma_{ab}^2$ with $\sigma_{ab}$ taken in $K_A$; $e_A=\sum_{b\in A}e_b$, $\kappa=\max_AK(e_A,e_A)$. Then
$$\int\sum_bp_b^2\ \le\ C(n,R)\int\big(\Lambda\,\|H\|^2+\kappa\,\Gamma(u)\big),$$
*$\Lambda$ the largest eigenvalue of $M$ on the span of all $e_b$ against its part inside the clusters, at most the number of clusters whose vectors move one same limit. The number of clusters does not enter.*

*Proof of (a).* On a line along $e_b$ from wall $b$, $s=u_b$ is the length and $g=n_b\cdot q$ vanishes at $s=0$. Hardy on the initial interval that belongs to $S_b'$, which needs nothing at its far end: $\int\pi_b1_{S_b}g^2/s^2\le4\sup_{S_b}\pi_b\int_{S_b'}g_s^2$. With $\pi_b$ not growing, $\sqrt{\pi_b(s)}\,|g(s)|/s\le\frac1s\int_0^s\sqrt{\pi_b}\,|g_s|$, and the weight goes under the integral. With unit vectors $\hat\nu_b=\tau^{1/2}n_b/\sqrt{\tau_{bb}}$ and $\hat\xi_b=M^{1/2}e_b/\sqrt{M(e_b,e_b)}$
$$g_s^2=r_b\,(\hat\nu_b^\top H\hat\xi_b)^2=r_b\,\langle H,\hat\nu_b\hat\xi_b^\top\rangle^2 .$$
At one state the sum of the squares over $b$ is at most $\|H\|^2$ times the largest eigenvalue of the Gram matrix $(\hat\nu_b\cdot\hat\nu_c)(\hat\xi_b\cdot\hat\xi_c)$, an entrywise product of two correlation matrices, so at most $\lambda_{\max}$ of either one (Schur). The second is $\Lambda$. $\Lambda\le m$: for $\xi=\sum_b\alpha_be_b$ with $M(e_b,e_b)=1$, $M(\xi,\xi)=\sum_c\theta_c''(\sum_b\alpha_b\,n_c\cdot e_b)^2\le\sum_c\theta_c''\,m\sum_b\alpha_b^2(n_c\cdot e_b)^2=m\sum\alpha_b^2$. $\square$

*Proof of (b).* All estimates for $\|H\|^2$ in the proof of Prop. 84 differentiate $\nu\cdot q$, $\nu$ among the $du_b$ of a cluster, along $\xi$ among its $e_b$. So $\|H\|^2$ may be replaced there by $\|HQ_A\|^2$, $Q_A$ the projection onto $M^{1/2}\mathrm{span}(e_b)_{b\in A}$, and $\sum_A\|HQ_A\|^2\le\lambda_{\max}(\sum_AQ_A)\|H\|^2=\Lambda\|H\|^2$. The lines of a cluster move no near limit of another one, so the regions "$a$ is the nearest in $A$" are swept as before; $T\le\sigma_{ab}^2$ holds since $M\ge K_A$. The terms with $\Gamma$ add up because $\Gamma=M(q,q)\ge\sum_AK_A(q,q)+\sum_bu_bp_b^2$: limits with $u_b\ge1/\kappa$ cost $\sum p_b^2\le\kappa\Gamma$; the cut-off costs $\kappa^2g^2\le4\kappa(u_ap_a^2+u_bp_b^2)$ and $K(e_b,e_b)\,y\,\kappa^2g^2\le2R\kappa\,K_A(q,q)$, both summable over pairs and clusters with a factor $n$. $\square$

**One store of any size, any length of the year.** Weights of §31.24 ($\theta''=1/(u(1+u^3))$ for levels, unit: the largest change per step), $E>2$. $S_b$: level limit $b$ has $u_b\le1$ and both adjacent changes have rooms of at least $u_b+\delta$. Move the one level alone. Then $\Lambda\le2$ (a change sees two levels), $\tau_{bb}\le2u_b$, $M(e_b,e_b)\le\theta_b''+\frac12+\frac4\delta$, so $r_b\le2+8/\delta$ and
$$\int\sum_b1_{S_b}\,p_b^2\ \le\ \Big(16+\frac{64}\delta\Big)\int\|H\|^2 .$$
*No weight, no size, no slope, no number of steps.* Far levels ($u_b\ge1$) are paid by $\Gamma$ with the weights of Lemma 71. What is left are near levels with an adjacent change that is itself near its limit, and the changes.

*Checked* (`scripts/check_many_walls.py`, 17 s): 300 random systems with clusters of 1 to 3: the parts add up to at most 0.81 of $\Lambda\|H\|^2$, $\Lambda/m\le1.000$ (attained). Chains of 10, 100, 1 000 levels near empty: $\Lambda$ = 1.27, 1.46, 1.52. One store, 16 800 near levels in 4 000 random paths: $\Lambda\le1.74$ of 2, price at most 0.09 of $2+8/\delta$, so that bound is generous. These are checks of the pointwise facts; the integral inequality itself was not computed for long chains.

- **On a grid** the lines of a level or a unit move limits of the same node at the same or the next step only, if the direction is balanced at the node, so $m$ is the number of units and stores at a node and not the grid. If the balance has to be closed through lines, the directions reach further and $m$ has to be counted. The $2^s$ dump limits count as limits that are moved, which does no harm; as limits to be paid for they are dependent and not covered.
- **Difference to the crowding number.** $\Lambda$ here compares *directions one is free to choose*, while the $\Theta$ of Prop. 67 compares the limits themselves in $\tau$. For levels of a large store the latter is large without weights, the former at most 2. Where a good direction exists, crowding costs nothing.
- **What is not covered.** (i) *A near change next to a near level:* the store runs at full power towards or away from its limit. Lowering the one level hits the change first. A vector that keeps the near changes moves the whole run, its length is then a factor in $M(e_b,e_b)$ or in $m$, and which changes are near depends on the state, while $e_b$ has to be constant on a line. Tried without success: thresholds, a partition of unity over the sets of near changes, vectors that fade along the run. (ii) *Dependent near limits* (dump limits). (iii) *Costs:* (a) allows a cost that pushes towards the wall; the third step of (b) with a cost is open. (iv) In (b) the far limits are constant; in (a) not.
- *Next:* (i). *(Done the same day for runs that lead away from the limit, with a field in place of lines: Prop. 88, §31.33.)*

## 31.33 A store at full power next to its limit
Added 2026-12-27, not refereed. *Question:* §31.32 (i): a near level whose neighbouring change is itself near its limit. Lowering the level alone hits the change; moving the whole run with it works, but where the run ends depends on the state, and lines cannot follow that. *Answer:* a field instead of lines. The level goes down, the run goes with it, and at every change a share of the shift is absorbed that depends on the room there like a power. The price is a logarithm of the store's size, nothing else.

**Setting.** One store, flat law, $E\ge4$, metric and weights of §31.24, unit: the largest change per step. $b$: a lower level limit (upper ones by reflection), $y=x_b$ its room. $r_i$: the smaller room of a change. $k=2E+1$, $\gamma=\ln k$, $K=4e\ln k$. Going away from $b$ to either side,
$$p_i=\min\Big(1,\Big(\frac{r_i}{Ky}\Big)^{\gamma}\Big),\qquad\sigma_j=\prod_{i\text{ between }b\text{ and }j}(1-p_i),\quad\sigma_b=1,\qquad V=-y\sum_j\sigma_j\,\partial_{x_j}.$$
A level or change is *passed* if $\sigma>0$ behind it: all changes on the way have rooms below $Ky$. $S_b'$: the states with $y\le y_0=\frac1{2K}$ at which every passed change leads away from $b$ and every passed level is at least $\frac14$ from the other limit. The year is longer than $4E+4$ steps.

**Proposition 88.** *With the weights $\pi_b=\min(1,e_b'^2/y^2)$ of Lemma 71 for levels with $y<1$*
$$\int\sum_b\pi_b\,1_{S_b'}\,p_b^2\ \le\ 1024\int\|H\|^2,\qquad\sum_{b:\,y\ge y_0}\pi_bp_b^2\ \le\ 4K\,\Gamma(u)\ \text{ at every state, }K=4e\ln(2E+1).$$
*So for all near levels but those with another touch or the other end of the store in the same run at full power, $A$ is a constant and $B$ grows like $\ln E$; the length of the year does not enter.*

*Proof.* Passed changes have $r<Ky\le\frac12$, so they move at least $\frac12$ per step, all away from $b$: $x_j\ge y+\frac12|j-b|$, and at most $2E$ are passed on a side.

*(1) Divergence.* In the coordinates $y$ and the changes (volume preserving) $V$ moves $y$ by $-y$ and change $i$ by $\pm yp_i\sigma_{i-1}$, where $\sigma_{i-1}$ depends on $y$ and nearer changes only. So $\mathrm{div}V=-1+\sum_i\pm\sigma_{i-1}\frac{\gamma}{K}\rho_i^{\gamma-1}$ over $\rho_i=\frac{r_i}{Ky}<1$, and $\rho^{\gamma-1}=p^{1-1/\gamma}$. Hölder with $\sum_i\sigma_{i-1}p_i\le1$: on each side at most $\frac\gamma K\big(\sum\sigma_{i-1}\big)^{1/\gamma}\le\frac{\gamma k^{1/\gamma}}K=\frac{e\ln k}{K}=\frac14$. So $|\mathrm{div}V+1|\le\frac12$.

*(2) $V$ does not leave $S_b'$.* $y$ falls. $\rho_i$ grows: $r_i$ falls at most at the rate $yp_i\sigma_{i-1}$, that is relatively by $p_i/(K\rho_i)\le1/K$, and $y$ falls at the rate 1. So $p_i$ grows and every $\sigma_j$ falls, and nothing new is passed. $x_j-y$ changes at the rate $y(1-\sigma_j)\ge0$, the distance to the other limit grows. $V$ is tangential at all walls ($p_i=0$ at $r_i=0$). And $\pi_b$ grows, since $e_b'$ falls relatively by at most $1/K$.

*(3) Integration by parts* of $wV$, $w=\pi_bp_b^2=\pi_bg^2/y^2$, $g=n_b\cdot q$, over $S_b'$: the flux through its boundary is directed inwards or zero, so $\int_{S_b'}\mathrm{div}(wV)\le0$. As $V\cdot\nabla y^{-2}=2y^{-2}$: $\int w\,(2+\mathrm{div}V)\le-2\int\pi_b\frac{g\,\partial_Vg}{y^2}$, so $\int_{S_b'}\pi_bp_b^2\le16\int_{S_b'}\pi_b\big(\frac{\partial_Vg}y\big)^2$.

*(4) Price.* $\partial_Vg/y=-(\tau^{1/2}n_b)^\top H(M^{1/2}\sigma)$, $\sigma$ the vector of the $\sigma_j$. $\tau_{bb}\le y(1+y^3)$, and $M(\sigma,\sigma)$ is $\theta_b''$ (with the far limit), plus the passed levels, at most $2\cdot(2.6+5.4)$ since $\theta''$ is summable along a run at full power, plus the changes: $\frac1a+\frac1{b}\le\frac2r$ and $\sum\frac2{r_i}p_i^2\sigma_{i-1}^2\le\frac2{Ky}\sum\frac{p_i}{\rho_i}p_i\sigma_{i-1}\le\frac2{Ky}$ per side. With $K\ge23$: $\tau_{bb}M(\sigma,\sigma)\le2$. A change that absorbs with $r_i\ge Ky$ has $p_i=1$ and the same bound.

*(5) Sum.* $\big((\tau^{1/2}n_b)^\top H(M^{1/2}\sigma)\big)^2\le2\,|H\hat\nu_b|^2$, $\hat\nu_b=\tau^{1/2}n_b/\sqrt{\tau_{bb}}$, and $\sum_b\pi_b|H\hat\nu_b|^2\le32\|H\|^2$ by Lemma 71. Together $16\cdot2\cdot32=1024$. *Second claim:* $p_b^2=\theta_b''(n_b\cdot q)^2\,\frac{1+y^3}y$, for $y_0\le y\le1$ at most $4K$ times its part of $\Gamma$; beyond by Lemma 71. $\square$

*Checked* (`scripts/check_full_power.py`, 4 seeds side by side, 5 s): 5 800 states with $E$ from 4 to 60 and up to 110 passed levels, among them runs built to make the divergence large: formula against difference quotients $5\cdot10^{-4}$; $|\mathrm{div}V+1|\le0.27$ of $0.5$; price at most $1.07$ of 2; none of the monotonicities of (2) violated. The integral inequality itself was not computed.

- **Why a power.** The share taken at a change must not jump: with a threshold, one state is passed by as many lines as there are changes near the threshold. A power with a high exponent changes by a bounded *factor* when the room does, and leaves tiny rooms alone. The best exponent is the logarithm of the number of changes. No fixed vector and no partition does this, which is why the attempts in §31.32 failed.
- **It replaces the store statement of §31.32:** no $\delta$ any more. A free change next to a near level is the case where nothing is passed.
- **What is left for one store at flat prices:** (a) runs with several touches (up and down at full power, back at the limit), and the levels in them that are not the lowest; (b) runs from one end of the store to the other at full power; (c) the changes themselves. In (a), (b) the limits are dependent. For (b) and chains of it the shares of Props. 67, 68 work at every state searched. The natural next step is the same absorbing field there: all touches of a run shrink in proportion instead of by the same amount.
- **Costs.** With the law $e^{-c\cdot x}$, $\mathrm{div}V$ gains $y\sum_j\sigma_jc_j$. That helps if the costs push the levels of the run towards $b$; if they pull away, (3) holds with a worse constant as long as $y\sum\sigma_j|c_j|\le\frac14$. Larger $y$ is paid by $\Gamma$ with $B$ of the order of that pull.
- **On a grid** the change of a store near its limit is one limit among those of its node, and the shift at the end of the run has to be taken up by units or lines there. As long as one unit of the node has room, nothing changes; otherwise the same absorbing rule has to run over space as well.

## 31.34 Any system: free limits are settled, so is one tie
Added 2026-12-27, not refereed. *Question:* runs with several touches. *Answer, more general than asked:* the field of §31.33 is a special case of one that works for every polytope, with costs. It settles all limits that can be moved without touching limits that are nearer than some multiple of their own room (*free* limits). What is left are limits *tied* by others of comparable or smaller room; with exactly one tie the shares of Prop. 68 settle them too.

**Setting.** Law $e^{-c\cdot x}$ on a polytope, $M=\sum_b\theta_b''n_bn_b^\top$ with $\theta_b''\le1/u_b$. For a limit $a$ a fixed space $L_a$ of directions (for example those of its node and a stretch of time) that moves at most $N$ other limits. $m_0\le4N$, $K=4\sqrt{m_0N}$. At a state with $u=u_a$
$$w_b=\max\Big(1,\Big(\frac{Ku}{u_b}\Big)^2\Big),\qquad m_a(x)=\min\Big\{\sum_{b\ne a}w_b(n_b\cdot v)^2:\ v\in L_a,\ n_a\cdot v=1\Big\},\quad v_a\text{ the minimiser}.$$
$a$ is *free* at $x$ if $m_a(x)\le m_0$. $c_0$: the largest $-c\cdot v$ over $v\in L_a$ with $n_a\cdot v=1$, $\sum_{b\ne a}(n_b\cdot v)^2\le m_0$. $u_0=\min(\frac1K,\frac1{4c_0})$, and $\theta_a''\ge1/(2u_a)$ for $u_a\le u_0$.

**Proposition 89.** *With $\Theta=\sup_x\lambda_{\max}\big(\sum\hat\nu_a\hat\nu_a^\top\big)$ over the limits that are summed, $\hat\nu_a=\tau^{1/2}n_a/\sqrt{\tau_{aa}}$,*
$$\mathbb E\sum_a1\{a\text{ free},\,u_a\le u_0\}\,p_a^2\le128\,\Theta\;\mathbb E\|H\|^2,\qquad\sum_{a:\,u_a\ge u_0}u_a\theta_a''\,p_a^2\le\frac1{u_0}\Gamma(u).$$
*The number of limits in the system, their angles and the stiffness of far limits do not enter. (Without costs 32 for 128.)*

*Proof.* $V=-u\,v_a$, $t_b=n_b\cdot v_a$. *(1) Speeds.* From $w_bt_b^2\le m_a$: for $u_b<Ku$, $u|t_b|/u_b\le\sqrt{m_a}/K$, and the same for $u_b\ge Ku$, where $|t_b|\le\sqrt{m_a}$. So while $u$ falls at the relative rate 1, every other room changes at a relative rate of at most $\sqrt{m_0}/K<1$. Hence every $Ku/u_b$ falls along $V$, every $w_b$ falls or stays, and so does $m_a$: a free limit stays free. $V$ is tangential at all walls. *(2) Divergence.* $\partial v_a/\partial w_b=-t_b\,T^\circ n_b$ with $T^\circ$ the inverse of the form on $\{v\in L_a:n_a\cdot v=0\}$, and $\partial v_a/\partial u$ is orthogonal to $n_a$. So
$$\mathrm{div}V=-1-2\sum_{u_b<Ku}\frac{u\,t_b}{u_b}\,\ell_b,\qquad\ell_b=w_bn_b^\top T^\circ n_b\in[0,1],$$
and $\frac u{u_b}=\frac{\sqrt{w_b}}K$ gives $|\mathrm{div}V+1|\le\frac2K\sum\sqrt{w_b}|t_b|\le\frac2K\sqrt{Nm_0}=\frac12$. The cost adds $u\,c\cdot v_a\ge-\frac14$. *(3)* As in §31.33 (3), over the region "free and $u_a\le u_0$", which $V$ does not leave: $\mathbb E\,p_a^2\,(2-\frac32-\frac14)\le-2\,\mathbb E\,p_a\,\partial_Vg/u$, so $\mathbb Ep_a^2\le64\,\mathbb E(\partial_Vg/u)^2$. *(4) Price.* In $\tau_{aa}M(v_a,v_a)$, with $\tau_{aa}\le1/\theta_a''\le2u$, the term of $a$ gives at most 1, the others $2u\sum_b\frac{t_b^2}{u_b}\le2u\,\frac{m_0}{Ku}=\frac{2m_0}K\le1$, since $\frac{t_b^2}{u_b}\le\frac{w_bt_b^2}{Ku}$ in both cases. So the price is at most 2, and the sum over $a$ gives $\Theta$. $\square$

**What tied means.** By duality $a$ is *not* free exactly if on $L_a$
$$n_a=\sum_{b\ne a}c_b\,n_b\quad\text{with}\quad\sum_bc_b^2\min\Big(1,\frac{u_b^2}{K^2u_a^2}\Big)<\frac1{m_0}:$$
its room is, up to little, a combination of rooms that are smaller or at most $K$ times larger. If they are all much smaller, $u_ap_a=\sum c_bu_bp_b$ bounds $p_a$ by a small multiple of theirs. *So what is left are ties between comparable rooms.*

**One tie.** Let the near limits be $u_1,\dots,u_n$ with exactly one linear relation, $\sum_{b\in+}u_b=\sum_{b\in-}u_b$, at least two on one side, $M=K+\sum du_b^2/u_b$, $K$ constant, flat law. For $a,b$ on one side $e_{ab}$ is a constant vector that lowers $u_a$ and raises $u_b$ by 1 and moves no other near limit; $\kappa=\max K(e_{ab},e_{ab})$.

**Proposition 90.** $\displaystyle\int\sum_bp_b^2\le16\,\Theta\int\|H\|^2+2\kappa\int\Gamma(u)$, *with $\Theta\le n$ as above for these limits.*

*Proof.* $a$ on a side with sum $r$ and at least two members, $\alpha=u_a/r$, $V=\alpha\sum_{b\ne a}u_be_{ab}$: $u_a$ falls at the rate $1-\alpha$, the others of its side rise at the rate $\alpha$, all else stays. $V$ is tangential everywhere, keeps $r$, and $\mathrm{div}V=k\alpha-1$ for $k$ members. So $2(1-\alpha)+\mathrm{div}V=1+(k-2)\alpha\ge1$, and as before $\int_{u_a\le1/\kappa}p_a^2\le4\int(\partial_Vg/u_a)^2$. Price: $\tau_{aa}\le u_a$, near limits $(1-\alpha)^2+\alpha^2\frac{r-u_a}{u_a}=1-\alpha$, the rest at most $u_a\kappa\le1$; at most 2. If a side has one member, $u_a=\sum_-u_b$, so $p_a$ is a mean of the $p_b$ of the other side with weights $u_b/u_a$, and $p_a^2\le\sum_-p_b^2$. Limits with $u_a\ge1/\kappa$: $\sum p_a^2\le\kappa\Gamma$. $\square$

- **This is the store that runs from full to empty** in any number of steps (rooms of the changes = room at the top + room at the bottom), and the one that leaves its limit and comes back to it once. There $\Theta\le15$ (changes at most 13 by Lemma 71, two levels), so 240 for the exact corner, without $E$. The multiplier found for it in §31.25 by calculation comes out as the plain statement *a room falls, its companions rise in proportion*.
- **Why proportion works:** raising rooms spreads the states out, and that has the good sign.
- *Checked* (`scripts/check_free_limits.py`, 7 seeds, 3 s side by side): 8 700 free states in four kinds of systems (rows with few signs, Gaussian rows, stores, trees with node balances; up to 8 dimensions): formula of the divergence against difference quotients $10^{-4}$, $|\mathrm{div}V+1|\le0.16$ of $\frac12$, speeds up to the bound, $m_a$ never rises, price at most 1.11 of 2. One tie, 6 000 states: identity $10^{-6}$, price at most 1.78 of 2. The integral inequalities themselves were not computed.

**What is left of the inequality now.** (a) *Several ties at once between comparable rooms:* three and more touches in one run at full power; the $2^s$ dump limits of a node. (b) *Ties at different scales:* Prop. 90 has constant far limits; it has to be joined with the moving weights of Prop. 89. (c) $\Theta$, the crowding of the limits in $\tau$: known for one store (Lemma 71), for a grid only measured in another metric. (d) $N$ and $m_0$ on a grid: whether a limit at a node is free depends on a unit or line with room nearby, so $N$ is a number of the neighbourhood as long as such a unit exists. *Next:* (a). For two ties the field has to raise rooms that belong to both; for a node's kink and for zigzags there are the shares with several balances of §31.25, which worked in every search. *(Done the same day, more simply: §31.35. (a) falls away, (c) is replaced by a count.)*

## 31.35 One direction per limit: every corner, and one store completely
Added 2026-12-27, refereed the same day ([reviews/17](reviews/17_one_direction.md)): Prop. 91 and Theorem 92 stand with their constants; wording corrected here. *Question:* §31.34 (a), several ties at once between comparable rooms. *Answer:* the ties were never the difficulty. A limit that is not redundant at a corner can be lowered *alone*, all other limits of the corner standing still or gaining room, however many ties there are. One fixed direction with the right speed then gives the inequality. It settles every exact corner of every bounded polytope, the $2^s$ dump limits of a node included, and with the moving ends of §31.33 it settles one store completely: every limit, any number of touches, any length of the year, $A$ a number and, for bounded prices, $B$ of the order $\ln E$.

**The speed.** Setting of §31.34, $\theta_b''\le1/u_b$, and $\theta_a''\ge1/(2u_a)$ for $u_a\le u_0$. As in §31.34 $n_b=+\nabla u_b$ (not the sign of §31.23). Fix a limit $a$ and a direction $e$ with $n_a\cdot e=-1$: $u_a$ falls; $t_b=n_b\cdot e$. For a set $R$ of limits with $t_b>0$ (*raised*) let
$$\frac1f=\frac1{u_a}+\sum_{b\in R}\frac{t_b^2}{u_b},\qquad V=f\,e,\qquad y_a=\frac f{u_a},\quad y_b=\frac{t_b^2f}{u_b},\quad y_a+\sum_Ry_b=1.$$

**Proposition 91 (one direction).** *(a) The gain $-\frac{2\,V\cdot\nabla u_a}{u_a}+\mathrm{div}V$ is $2y_a-y_a^2+\sum_R\frac{y_b^2}{t_b}\ \ge\ \delta=\min\big(1,1/\sum_Rt_b\big)$ at every state. With one raised limit of the same slope it is exactly 1. (b) The price $\tau_{aa}M(V,V)/u_a^2$ is at most $2+2u_a\sum_{b\notin R\cup\{a\}}t_b^2/u_b$. (c) Let $e_k$ be several such directions and $\omega_k\ge0$ with $\sum\omega_k=1$ where $u_a\le u_0$, $\omega_k=0$ where a room lowered by $e_k$, other than $u_a$, is zero, and $\sum_k|e_k\cdot\nabla\omega_k|\le\ell$. For $V=\sum\omega_kf_ke_k$ the gain is at least $\delta-\ell u_a-u_aC_0$, $C_0=\max(c\cdot e_k)_+$, and if $u_0\le\delta/(4\max(\ell,C_0))$*
$$\mathbb E\,1\{u_a\le u_0\}\,p_a^2\le\frac{16}{\delta^2}\,\mathbb E\,|Hz_a|^2,\qquad z_a=\frac{\sqrt{\tau_{aa}}}{u_a}M^{1/2}V .$$
*(d) $\sum_a|Hz_a|^2\le P\Lambda\,\|H\|^2$, $P$ the largest price, $\Lambda$ the largest number of limits $a$ whose field moves one same limit.*

*Proof.* (a) $e\cdot\nabla\frac1f=\frac1{u_a^2}-\sum\frac{t_b^3}{u_b^2}$, so $\mathrm{div}V=-f^2e\cdot\nabla\frac1f=-y_a^2+\sum y_b^2/t_b$. By Cauchy and Schwarz $\sum y_b^2/t_b\ge(1-y_a)^2/\sum t_b$, and $2y-y^2+(1-y)^2/N$ lies between $1/N$ (at $y=0$) and 1. One raised limit, $t=1$: $2y-y^2+(1-y)^2=1$. (b) $\tau_{aa}\le2u_a$ and $f^2(\frac1{u_a}+\sum_Rt_b^2/u_b)=f\le u_a$. (c) $\mathrm{div}\,\omega f e=\omega\,\mathrm{div}fe+fe\cdot\nabla\omega$, $f\le u_a$; then integration by parts as in §31.33 (3): $V$ lowers $u_a$, so it does not leave $\{u_a\le u_0\}$; at the other walls it is tangential ($f_k\le u_b/t_b^2$ for raised limits, $f_k\le u_a$, $\omega_k=0$ at lowered ones) or points inwards (a room that rises and is not in $R$), and then the flux has the helpful sign. (d) $M(V_a,\xi)^2\le M(V_a,V_a)\sum_{b\text{ moved by }V_a}\theta_b''(n_b\cdot\xi)^2$; sum over $a$. $\square$

- *Where the gain comes from:* if $a$ is the nearest, from its own fall ($y_a$ near 1); if a raised limit is nearer, from that one's rise, which spreads the states. There $V$ is slow and $a$ hardly moves, and it does not have to.
- No crowding number $\Theta$ any more: (d) counts who moves whom. Touches of one run have nearly the same $\hat\nu$, so $\Theta$ grows with their number; their fields are different.

**Corollary (every corner; every bounded polytope).** *Let limits meet in a point or a face, no two of them proportional (of copies keep one: each is redundant because of the other), $a$ among them and not redundant there. Then there is an $e$ with $n_a\cdot e=-1$ and $n_b\cdot e\ge0$ for all other limits of the corner.* This is Farkas' lemma: otherwise $n_a=\sum c_bn_b$ with $c_b\ge0$, and $a$ would be redundant. *If it is redundant, $u_a=\sum c_bu_b$ and $p_a=\sum\frac{c_bu_b}{u_a}p_b$ is a mean of the others, so $p_a^2\le\sum\frac{c_bu_b}{u_a}p_b^2$.* A bounded polytope is covered by finitely many corners, so the averaged inequality holds for **every bounded** polytope with finite $A$, $B$. (Two nearly parallel walls: finite, but $u_0$ here contains the slope; Prop. 82 is better there.) *Finite is not the question for us; how $\delta$, $\Lambda$, $u_0$ depend on the size is.*

**Theorem 92 (one store).** *Levels $0<x_t<E$, changes $|x_t-x_{t-1}|<1$, $t=1..T$, $E\ge2$; law $e^{-c\cdot x}$; $\gamma=1+\log_4(2E+1)$. $C_0$: the largest cost of shifting a block of consecutive levels by 1 (at prices $\pi_t$ on the changes: their largest difference, with price 0 outside the year, since a block that reaches the first or last level costs one price and not a difference). $u_0=\min\big(\frac1{320\gamma},\frac1{16C_0}\big)$. Then, for every $T$,*
$$\mathbb E\sum_{a:\,u_a\le u_0}p_a^2\ \le\ A\;\mathbb E\|H\|^2,\qquad\sum_{a:\,u_a>u_0}u_a^2\theta_a''\,p_a^2\le\Gamma(u),$$
*over all limits of all levels and changes, $A$ a number (the proof gives 10 800; the checked quantities suggest about 25). No condition on the state: any number of touches, runs from end to end, everything at its limit at once.*

*Proof.* Directions are shifts of blocks of levels. *(1) A lower limit,* $u=x_i$. Lower a block $[i-l',i+l]$. At its right end the change $i+l\to i+l+1$ rises; $r_l$ is its room upwards, $\varphi(r)=\min(1,(2r)^\gamma)$, and the end is chosen with the weight $p_l=\varphi(r_l)\prod_{j<l}(1-\varphi(r_j))$. A change is passed only if it rises by more than $\frac12$, so $x_{i+k}\ge\frac k2$ in the block, and at most $n=2E+1$ ends have $p_l>0$; $\sum p_l=1$. The left side is the mirror image, $p'_{l'}$, and $\omega=p_lp'_{l'}$. Raised limits in $R$: at each end the level's room to the *upper* limit and the far room $2-r_l$ of the change; four, $t_b=1$, so $\delta=\frac14$. The end of the year is an end with $p=1$. *Loss from $\omega$:* $e$ moves only the $r_l$ of its own two ends, so per side it is $u\sum_l\varphi'(r_l)\prod_{j<l}(1-\varphi(r_j))$. Terms with $r_l\ge\frac18$: $\varphi'\le8\gamma\varphi$, together $8\gamma u$. Terms with $r_l<\frac18$: $\varphi'\le2\gamma4^{1-\gamma}=2\gamma/n$, at most $n$ of them, $2\gamma u$. Both sides: $20\gamma u\le\frac1{16}=\frac\delta4$. *Price:* outside $R$ are the rooms $r_l$, $\sum p_l/r_l\le8+2$ per side, and the levels between: lower rooms at least half their distance from $i$, upper rooms at least half their distance from the end, together at most $8(1+\ln n)$. Times $u_0$ this is below $0.1$; so $P\le3$.
*(2) A change,* $r=1-(x_i-x_{i-1})$. Raise a block $[i,i+l]$ if $E-x_i\ge\frac34$, lower $[i-1-l,i-1]$ if $E-x_i\le\frac14$, in between a mixture linear in $x_i$ (loss at most $2r$). In the second case $x_{i-1}\ge E-1-\frac34\ge\frac14$. Passed changes now lead *away* from the limit that the block approaches, so its rooms there are at least $\frac14+\frac k2$. $R$ has two members per end, one end: $\delta=\frac12$. The rest as in (1).
*(3) Who moves whom.* A level $x_t$ is moved by a level limit $i<t$ only if all changes from $i$ to $t$ go the same way by more than $\frac12$ away from that limit, and $x_i$ is near it: there is at most one such $i$ on each side, and $t$ itself. By a change $i\le t$ only if $i=t$ or all changes after $i$ up to $t$ go one way and $i$ is near its limit the other way: at most two per side. So at most 7 for a level, 14 for a change: $\Lambda\le14$. *(4)* Prop. 91 (c), (d): $16\cdot4^2\cdot3\cdot14=10\,752$. $\square$

*Checked* (`scripts/check_one_store.py`, 4 seeds, below 1 s each): 8 600 near limits on 160 paths full of touches and of changes at full power, $E$ from 2 to 14, up to 89 steps, up to 24 levels moved by one field. Limits within $1/(160\gamma)$. Gain (by difference quotients) at least **0.49** where $\frac18$ is needed, price at most **1.00** of 3, largest eigenvalue of $\sum z_az_a^\top$ **1.41** of 42. With these $4\cdot1.41/0.49^2\approx23$ for $A$. The integral inequality itself was not computed. `scripts/check_twins.py`: the first version, companions of a change raised in proportion.

**What it gives for one store.** The far limits are paid by $\Gamma$: with $\theta''=1/(u(1+u^3))$ for levels and $1/u$ for changes, $p_a^2\le\frac2{u_0}$ times its part for $u_0<u_a\le1$, and $u_a^{-2}p_a^2\le2$ times its part beyond. So with the weights $\pi_a=\min(1,u_a^{-2})$ the hypothesis of Prop. 69 holds with $A$ a number and $B=O(\max(\ln E,C_0))$. *And the two halves now have the same law at the ends of the year:* the endless year of Prop. 70 has the density $h(x_1)h(x_T)=e^{-\psi}$ there. This is not a linear cost: $\mathbb E(Lu)^2=\mathbb E\|H\|^2+\mathbb E\,q^\top\nabla^2\psi\,q$. But $\psi$ is convex (21 §21.2), so $\mathbb E\|H\|^2\le\mathbb E(Lu)^2$, the direction needed (review 17). And $|(\ln h)'|\le8$ for $E\ge4$ (computed 2.2 to 2.4), which adds to $C_0$ and does not change $u_0$. With $\lambda_1\ge1/K$ there:
$$\mathrm{Var}\,g\ \le\ (A+BK)\;\mathbb E\,\nabla g^\top G_\pi^{-1}\nabla g,\qquad A+BK=O(\ln E),\ \text{ for every }T:\ \text{one store at flat prices, endless year, }E\ge4.$$
- This closes the gap noted at the end of §31.27 (local constant not proved; different laws at the ends). It is a proof with a useless number; for one store the recursion of §31.18 gives 53. **Its worth is that nothing in it is a recursion in the level,** so it carries over to many stores and to a grid (§31.36).
- *With prices* Theorem 92 holds; Prop. 70 does not (the gap then needs the store's own pace, §31.27, computed only).
- *Assumed as before:* $u$ smooth up to the walls (§31.23).
- *It replaces* Props. 85, 88 and 90 for one store, and the shares with several balances of §31.25 are not needed.

## 31.36 A grid over a year: constants that know neither its size nor its length
Added 2026-12-27. *Question:* does the averaged inequality hold for many nodes, stores and steps with constants that do not grow with their number? *Answer:* yes, for grids with links (no voltage law), units, stores that can charge, shedding and dump at every node, at fixed capacities and weather, with costs. The reason: whatever a limit's move does to the balance of a node, shedding or dump of the *same* node and step can take it up by gaining room. *What the theorem does not give is a usable number:* the constants are astronomical. It is a statement about growth only.

*History.* The first version was refereed ([reviews/17](reviews/17_one_direction.md)) and **did not stand as stated**: shedding near 0 at every step of a run at full power sent a block through the run from each of them, and $A$ grew with the length of the run, $\frac E{\eta m}$, the hours of storage over the length of a step (table below, "old"). Steps (6) and (9) are new and leave its logarithm only. They were refereed in turn ([reviews/18](reviews/18_new_steps.md)): right, but for one missing argument in (6d), which is now in.

**Setting.** Node $i$, step $t$: units $0\le g\le\bar g$; shedding $s\ge0$ at a positive price; links $|f_l|\le F_l$; a store with charge $0\le h\le\bar h$, release $0\le r\le\bar r$, level $0\le x\le E$, $x_t-x_{t-1}=c_t=\eta h-r/\eta$, cyclic year; dump $d=\sum g+s+\sum(r-h)+\sum f_{\rm in}-\sum f_{\rm out}-\text{load}\ge0$. Law: flat times $e^{-\beta\,\text{cost}}$. $\theta_b''=w_b/u_b$ with fixed weights ($\theta_a''\ge\frac12w_a/u_a$ is enough near the limit).
- $m=\min(\bar h,\bar r)$, $E\ge3\max(\eta\bar h,\bar r/\eta)$; the year is longer than twice the longest block, $\frac{8E}{\eta m}$ steps.
- $n$: the largest number of elements at a node, neighbours counted; $\hat p$: the largest price of the system (shedding) times the length of a step; $\rho$: the largest $w_b/w_a$ among limits that one field moves together.
- $\delta=\frac{\eta^2}6$, $\gamma=1+\log_4\max(2+\frac{8E}{\eta m},n+2)$, $K=(1+\frac8\delta)^2$, $C_1=\frac{96\gamma}{\eta^2\delta}$, $G=16\,C_1K^2$.
$$u_0=\min\Big(\frac{\eta^5m}{960\,\gamma},\ \frac{\eta^2m}{4\,C_1K},\ \frac{\delta\,\eta^2}{96\,\beta\hat p}\Big).$$

**Theorem 93.** *For every number of nodes and steps*
$$\mathbb E\sum_{a:\,u_a\le u_0}p_a^2\le A\,\mathbb E\|H\|^2+B'\,\mathbb E\,\Gamma(u),\qquad\sum_{a:\,u_a>u_0}w_au_a\,p_a^2\le\Gamma(u),$$
*with $A$ and $B'$ depending on $n$, $\eta$, $\rho$, $\min w$, on $m$ and $\beta\hat p$ through $u_0$, and on the hours of storage only through $\gamma$: $A$ grows like $\ln^2\frac E{\eta m}$, $B'$ like its third power. Neither the number of nodes nor the length of the year enters.*

*Proof.* Fields of Prop. 91, dump follows from the balance.
*(1) Units.* $g$ falls, $s$ rises: dump stays. $\bar g-g$ falls: dump rises. *(2) Links.* A link from $i$ to $j$ carries more: $s_i$ and $d_j$ rise; the other way round likewise. In (1), (2) no other room falls, there is one direction, and $\sum_Rt_b\le3$.
*(3) Store: doors.* A block of levels moves as in Theorem 92. Where it ends, a change has to rise or fall, and each can be done in two ways, taken one after the other as *doors*: rise: release falls (scale $\sigma=\min(\frac{\eta^2\bar h}4,\frac{\bar r}2)$), or charge rises ($\sigma=\frac{\bar h}2$); fall: charge falls ($\min(\frac{\bar r}{4\eta^2},\frac{\bar h}2)$), or release rises ($\frac{\bar r}2$). Share of a door $\min(1,(u/\sigma)^\gamma)$. If both are not fully open, the change is above $\frac14\eta\bar h$, or below $-\frac14\bar r/\eta$: so a passed change leads away from the limit that the block approaches, by at least a quarter of full power, and at most $n_d=2+\frac{8E}{\eta m}$ doors have a share. The loss per side is $\frac{5\gamma u}{\eta\sigma}\le\frac{20\gamma u}{\eta^3m}$ by the count of Theorem 92; both together at most $\frac\delta4$. (For the blocks of (5), which move by up to $1/\eta$, a door's room moves at up to $1/\eta^2$; one side then loses at most $\frac{20\gamma u}{\eta^2m}$, still below $\frac\delta4$ with the mixture: review 17.) At a door the supply of the node changes: if it falls, $s$ rises; if it grows, the dump rises. *(4) Limits of a level:* two ends, raised at each the level's far room (1), the door's far room and $s$ or $d$ (at most $1/\eta$ each): $\sum t_b\le2+\frac4\eta$. *(5) Limits of charge and release:* the change falls ($h$ or $\bar r-r$ lowered, dump rises) or rises ($\bar h-h$ or $r$ lowered, $s$ rises), and a block on one side of it moves, by at most $1/\eta$, on the side where the level is at least $\frac E6$ from the limit it approaches (mixture linear in the level). $\sum t_b\le2+\frac1\eta+\frac2{\eta^2}$. In all cases $\sum t_b\le1/\delta$.

*(6) Shedding and dump themselves.* Let $s\le u_0$ at $(i,t)$. For every element $b$ there (unit, link, charge, release) let $v_b$ be the *smaller* of its two rooms.
- *(a) Who can pay.* The balance gives $s\,p_s=d\,p_d+\sum_b\pm v_b\,p_{v_b}$ at every state: the two rooms of an element have opposite $n$, so either may be used. If $d\le s$ and all $v_b\le Gs$, then $p_s^2\le(n+3)\big(p_d^2+G^2\sum p_{v_b}^2\big)$, and $s$ needs no field.
- *(b) The field.* Threshold $\sigma=C_1s\,e^y$, $y$ in $[0,\ln K]$ with the density $g(y)=\frac{e^{-y/2}}{2(1-K^{-1/2})}$. Share of a room $v$ at scale $\sigma$: $\varphi(\frac v\sigma)$, $\varphi(r)=\frac{(\min(1,r)^\gamma-4^{-\gamma})_+}{1-4^{-\gamma}}$, which is 0 up to $\frac14$ and 1 from 1 on. One after the other, at scale $16K\sigma$: units and links ($s$ falls, the element brings more: (1), (2)), then charge ($h$ falls), then release ($r$ rises). For the last two a block moves as in (5), but its doors have the scale $\sigma$, not that of full power. What share is left goes to the direction $D$: $s$ and $d$ fall together, everything else stands still, with the factor $\chi=\min(1,(2\frac ds-1)_+)$.
- *(c) Gain.* Raised at the end of a block: the level's far room, the door's far room, $s$ or $d$; $\sum t_b\le\frac3{\eta^2}\le\frac1\delta$. $D$ has $f=s$ and gain 1. Losses: the rooms that a direction itself moves, by $\varphi'\le4\gamma\varphi+\frac{2\gamma}{n_d}$ on at most $n_d$ rooms with a share: $\frac{6\gamma}{\eta^2C_1}=\frac\delta{16}$; the levels in the choice of the side and the costs, $\frac\delta{16}$ each. *The new term:* all shares depend on $s$ itself, over the common threshold. But for $\omega_k=\int g(y)P_y(k)\,dy$, $P_y(k)$ the share at a fixed $y$, integration by parts gives $s\,\partial_s\omega_k=\frac12\omega_k+g(\ln K)P_{\ln K}(k)-g(0)P_0(k)$. The loss is $\sum_ky_k\,s\,\partial_s\omega_k$, $y_k=\frac{f_k}s\le1$. The first part takes at most half of the gain, since the gain of direction $k$ is at least $2y_k-y_k^2\ge y_k$; the last part helps; the middle one is at most $g(\ln K)=\frac1{2(\sqrt K-1)}=\frac\delta{16}$. *However many doors there are.* $\chi$ loses at most $2(1-\frac ds)\le1$, only if $d<s$ and a share is left for $D$, that is $v_b\le16K\cdot C_1K\,s=Gs$ for all $b$: these are states of (a). So the gain is at least $\frac\delta2-4\cdot\frac\delta{16}=\frac\delta4$ except where (a) pays, and there at least $-\frac32$; $\mathbb E1\{s\le u_0\}p_s^2\le\frac{64}{\delta^2}\mathbb E|Hz_s|^2+\frac{16}\delta\,\mathbb E1\{\text{(a)}\}\,p_s^2$.
- *(d) No circle.* The same for $d$, with $s$ and $d$ exchanged. At every state only the larger one of the two is paid by the other. That is not enough: the payer's inequality is an average over a region, and it must hold *on the states where it pays*. It does: on $Q_s=\{s\le\min(d,u_0)\}$ the shares add up to 1, and the field of $s$ does not leave $Q_s$, since every direction lowers $s$ and leaves $d$ of the same node and step alone, or ($D$) lowers both at the same speed. So $\mathbb E1_{Q_s}p_s^2\le\frac{64}{\delta^2}\mathbb E|Hz_s|^2$ without the term of (a), the same for $d$ on $\{d\le\min(s,u_0)\}$, and with (a)
$$\mathbb E1\{s\le u_0\}p_s^2\le\tfrac{64}{\delta^2}\mathbb E|Hz_s|^2+\tfrac{16(n+3)}\delta\Big(\tfrac{64}{\delta^2}\mathbb E|Hz_d|^2+G^2\sum_b\mathbb E1\{\text{(a)}\}\,p_{v_b}^2\Big).$$
  The $p_{v_b}$ have the fields (1), (2), (5) at every state; those with $v_b>u_0$ are paid by $\Gamma$.

*(7) Costs:* a direction changes the cost by at most $6\hat p/\eta^2$. *(8) Price* at most $3\rho$ as in Theorem 92; $D$: $1+\frac sd\le3$; door rooms at scale $\sigma$: $\sum p_l\frac s{u_l}\le\frac{5}{C_1}$.

*(9) Who moves whom.* For all fields but those of (6) that use the store: a room at $(i,t)$ is moved by limits of the same node or a neighbour at $t$, or through the store by limits at the start of the run that contains $t$, one step per side: $O(n)$, and Prop. 91 (d). *For the fields of (6) through the store* the count is not bounded, but their sizes fall geometrically. Let the block of $t$ pass the step $t'$, both sending. Passed means that the two doors at $t'$ are not fully open at the largest threshold: the room of the charge and the release (or the charge and the room of the release) are at most $C_1Ku_t$, so $v_h,v_r\le C_1Ku_t$ at $t'$. That $t'$ sends means that one of them is above $\frac14\cdot16K\cdot C_1u_{t'}$. Hence
$$u_{t'}\le\tfrac14u_t .$$
All senders on one side that reach a given room pass each other, so their $u$ are a geometric sequence. *Weighted form of Prop. 91 (d):* let $c_{ab}$ be the part of $z_a$ along limit $b$. If $\sum_bc_{ab}^2/\omega_{ab}\le P'$ and $\sum_a\omega_{ab}\le\Lambda'$, then $\sum_a|Hz_a|^2\le P'\Lambda'\|H\|^2$ (Cauchy and Schwarz; if a field reaches a room in several kinds, $b$ runs over pairs of room and kind). For a raised room at the end of a block $c_{ab}^2\le2\rho\,q^2\min(\xi,\frac1\xi)$, $\xi=t_b^2u_a/u_b$, $q$ the share of that end; take $\omega_{ab}=\min(\xi,\frac1\xi)^{1/2}$: over a geometric sequence of $u_a$ it adds up to at most 4 for each of at most 16 kinds (shedding or dump, charge or release, side, door), and $\sum_bc_{ab}^2/\omega_{ab}\le6\rho$. For the levels in between $\omega_{ab}=(u_a/u_0)^{1/2}$, for the doors' own rooms $(C_1u_a/4u_b)^{1/2}$: at most 2 per kind, the other sum small by (8). So these fields together cost a number times $\rho$. $\square$

*Checked, the new steps* (`scripts/check_long_runs.py`, 4 seeds, 20 s), **with the constants of the proof**, $\eta=0.9$, $K=3\,631$, $C_1=878\gamma$: one node, a run of $L$ steps from empty to full, tiny shedding at every step. "Equal": all shedding $10^{-17}$, room of the charge $10^{-3}$, the case that a door scale of full power cannot separate.

| steps in the run | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| largest eigenvalue of $\sum z_az_a^\top$, equal, **old** | 0.8 | 1.3 | 2.3 | 4.3 | **8.3** |
| the same, **new** | 0.85 | 1.04 | 1.14 | 1.18 | **1.19** |
| all rooms $10^{-13}$, old | 0.4 | 0.7 | 1.2 | 2.1 | 4.1 |
| the same, new | paid, no field | | | | |

In all cases (also stairs, where every step sends and is passed by all before, and random rooms over 30 decades): new eigenvalue at most 1.37, gain at least 0.97 where all shares are used ($\frac\delta4=0.034$ needed), price at most 1.00. The gain contains the common change of the threshold and the four doors with the largest share, not the sender's own $v_b$. With smaller constants ($C_1=40\gamma$, $K=400$) the same, gain at least 0.56. *By the referee, own code:* also the dump as sender, the release, $D$ and a unit, $\eta=0.5$ to 1, $\bar h/\bar r=\frac15$ to 5, runs of 6 to 24 steps, 2 100 fields: gain at least 14 times $\frac\delta4$ where the shares are full, price at most 1.97, eigenvalue at most 3.8, no growth with the run. *Not checked:* (6) on a grid with links nearby.

*Checked, the rest* (`scripts/check_grid.py`; ring with chords, two units, a store at every node, nearly everything at its limit, 5e-9 to 1e-4 of the widths; flat weights at single states; **fields of the first version**): 18 600 near limits.

| nodes × steps | 3 × 16 | 8 × 24 | 3 × 48 | 8 × 48 | 16 × 24 |
|---|---|---|---|---|---|
| gain, in $\delta$ of the direction ($\frac14$ needed) | 1.00 | 1.00 | 1.00 | 1.62 | 1.00 |
| price (3) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| largest eigenvalue of $\sum z_az_a^\top$ | 1.89 | 1.94 | 1.69 | 1.86 | 1.65 |

No growth *with nodes and steps*. The script draws stores of 3 to 4.8 steps of full power at every size, so it could not see the growth with $\frac E{\eta m}$; the referee's own runs give 1.6, 2.4, 3.6, 5.9, 10.6 at $\frac E{\eta m}=4,8,16,32,64$ for the first version. (Other seeds: eigenvalue up to 2.01. Few states at the larger sizes.) *The integral inequality itself was not computed.*

**What follows for the number of rounds.** Take $w_b=1/\bar u_b$, $\bar u_b$ the mean room. Then the hypothesis of Prop. 69 holds with $\pi=1$, $\kappa=1$, this $A$ and $B=B'+\max\bar u/u_0$:
$$c_p\ \le\ \big(\sqrt A+B\sqrt{C_K\,\lambda}\,\big)^2,$$
$\lambda$ the crowding number of §31.1 (the largest eigenvalue of the correlations of all limits under the law), $C_K$ the constant of Kannan, Lovász and Simonovits, at most of the order $\log(TN)$ by what is known. **Two numbers of the law are left:**
- **$\lambda$.** On the real runs 4 to 9 at 40 and 256 nodes, except for seasonal motions: reservoirs 194 and more; the rest of the seasonal band 5.0 at 40 nodes (one run 17) and 3.8 at 256 (one run 63), not settled (§31.9). Those runs have the voltage law, so strictly they are another class. Not proved to be bounded on a grid.
- **The ratios of mean rooms** (settled in §31.38: local). With these weights $\rho$ is the largest $\bar u_a/\bar u_b$ among limits moved together, e.g. the level of a store (about $\frac E2$) against shedding at the end of its block (about $1/\beta\hat p$, 0.01 MW), and $\min w=1/\max\bar u$ enters $B'$. I had overlooked this; review 17 found it. That they do not depend on the number of nodes and steps is plausible, since every room can be opened by a local move of bounded cost, but not proved.

If both stay bounded, the constant is $O(\log TN)$ times powers of $\ln\frac E{\eta m}$.

**How far this carries, honestly.**
- *The numbers are useless.* At $\eta=0.9$, $n=10$ already $G$ is about $10^{12}$, and $A$ contains $G^2$; the first version had $A\sim10^{14}$ (with $\rho=1$) and $B\sim10^{16}$. That comes from paying across scales, and from paying shedding prices for every move. The checked eigenvalues, prices and gains are all of the order 1.
- *Voltage law:* §31.37.
- *Reservoirs without pumps: not covered.* Through a dry season nothing opens a door. The weights that follow the store's own pace (Lemma 71) are the likely cure.
- *Dump without burning ($2^s$ dump limits):* a direction exists (corollary in §31.35), with entries up to 1/(1/η − η); not written out. *Standing losses* should only help as long as they are small against full power over a run.
- *Capacities as variables:* the fields of the operational limits hold the capacities fixed, so their overlap stays as above. Missing are only the limits of the capacities themselves (their lower and upper bounds), whose fields move something at every step. (An earlier version said that $\Lambda$ would be $T$ for all; too pessimistic.)
- *Assumed as before:* $u$ smooth up to the walls. The polytope is unbounded ($s\ge0$); the law exists because shedding has a price.

**Next.** $\lambda$ on a grid over time; reservoirs.

## 31.37 The voltage law: turn the angles of a group of nodes
Added 2026-12-27, refereed the same day ([reviews/18](reviews/18_new_steps.md)): stands after three repairs, worked in here (the region over which a line's field is integrated; $\min b$ instead of $\max b$ in (3); the order of the definitions). *Question:* the same with lines whose flows follow the voltage law, $f_k=b_k(\vartheta_i-\vartheta_j)$: no line can carry more by itself. *Answer:* yes, with one more number: the size of the largest group of nodes joined by lines that are at their limits *at the same time*. It takes the place of the length of a run. On our grids this group is small in saved states. **Over all states that are possible it is not:** with shedding and dump at every node any angles are allowed, so also those that fill long paths through the whole grid. Such states are very rare; the theorem does not use that.

**Setting.** As in §31.36, and lines $k$ with $|f_k|\le F_k$, angles free. For a line carrying from $i$ to $j$, $r_k=(F_k-f_k)/b_k$: the angle by which it can still turn. First fix $\sigma_0$ with $\sigma_0b_k<\frac12F_k$ for all lines, e.g. a quarter of the smallest $F_k/b_k$. $S$: the largest number of nodes in a connected set of lines with $r_k<\sigma_0$ in the direction of their flow, over all states; $q$: the largest number of lines at the edge of such a set; $\hat\beta=\max b/\min b$; $D$: the largest number of independent loops in such a set. These give $\delta$, $K$, $C_1$ below, and then $u_0$ is the minimum of its value in §31.36 and $\frac{\sigma_0\min b}{C_1K}$. Of parallel lines between the same two nodes only the one that is full first counts; the others are redundant, $p_l^2\le p_k^2$.
$$\delta=\frac1{3q\hat\beta}\ \text{(or }\tfrac{\eta^2}6\text{ if smaller)},\qquad K=\Big(1+\frac8\delta\Big)^2,\qquad C_1=\max\Big(\frac{16\,S}\delta,\ \frac{96\gamma}{\eta^2\delta}\Big).$$

**Theorem 94.** *Theorem 93 holds with lines under the voltage law, with $A$ and $B'$ depending in addition on $S$, $q$, $\hat\beta$, $D$ and the largest degree, $B'$ also on the smallest $F_k/b_k$: polynomially in $S$, $q$, $\hat\beta$ for fixed $D$. The number of nodes and the length of the year enter only through $S$ and $D$.*

*Proof.* *(1) A line at its limit,* $u_l=F_l-f_l\le u_0$, from $i$ to $j$, $r=u_l/b_l$. Threshold $\sigma=C_1r\,e^y$ with the law of $y$ of §31.36 (6). $W_\sigma$: the nodes that are reached from $i$ along lines $k\ne l$, in the direction of their flow, with $r_k<\sigma$. If $j\notin W_\sigma$: the angles of $W_\sigma$ rise together by $1/b_l$. $u_l$ falls at speed 1; the lines leaving $W$ fall too, but $r_k\ge\sigma$ there; lines that carry into $W$ gain room; lines inside do not change. At the nodes of $W$ on the edge more flows out: $s$ rises; outside more flows in: $d$ rises. Raised: these $s$, $d$ and the lines into $W$, $\sum t_b\le3q\hat\beta=\frac1\delta$.
*Loss.* As $\sigma$ grows the sets are nested, with critical values $\varrho_1<\varrho_2<\dots$, at most $S$. The share of a set is the probability of $y$ between two of them. The direction of $W$ moves only the upper one, at the speed of $r$: loss at most $\frac r{\varrho}\le\frac1{C_1}$ each, together $\frac S{C_1}\le\frac\delta{16}$. The common change of the threshold costs at most half of the gain and $\frac\delta{16}$, as in §31.36 (6c). *Price:* the lines leaving $W$ add at most $\frac{q\hat\beta}{C_1}$, lines parallel to $l$ at most $2\hat\beta$. *Costs:* up to $\hat p\,q\hat\beta$ per direction, with the same share and speed as the gain, so a small part of it.
*(2) Ties.* Let $j\in W_\sigma$ for the largest $\sigma$: a path $P$ from $i$ to $j$ of lines with $r_k<C_1Kr$. Around the loop the angles add up: $r=\sum_Pr_k+$ a number, so $p_l=\frac1r\sum_Pr_k\,p_k$ and $p_l^2\le S(C_1K)^2\sum_Pp_k^2$: paid. *No circle:* integrate the field of $l$ only over $U_l=\{u_l\le u_0$, $l$ not tied at the largest $\sigma\}$. It does not leave $U_l$: along it no ratio $r_k/r_l$ falls (lines inside $W$ stand still, lines into $W$ gain, lines out of $W$ fall as fast as $r_l$ and have $r_k>r_l$), so $W$ at the largest threshold only shrinks. There the shares are full: $\mathbb E1_{U_l}p_l^2\le\frac{64}{\delta^2}\mathbb E|Hz_l|^2$. At a tied *state* replace $p_l^2$ by the lines of $P$, those that are tied by theirs, and so on, until only untied lines and lines with $u_k>u_0$ are left. All flows on $P$ go the same way, so each of its lines has a strictly smaller difference of angles than $l$, and the next loop does not contain $l$: the loops met are independent, at most $D$; a factor $(1+S(C_1K)^2)^D$.
*(3) Shedding and dump.* In §31.36 (6) one more door comes after units and links and before the store: the angles of $W$ fall together, $W$ the nodes from which $i$ is reached along lines with $r_k<\sigma$, $\sigma=C_1\frac s{\min b}e^y$. The angles turn at the speed $\frac1{B_i}$, $B_i\ge\min b$ the sum of $b$ over the lines at $i$ whose other end is outside $W$; that is why $\min b$ is needed. Then more flows into $W$: $s_i$ falls, $d$ rises at the other nodes of $W$, $s$ outside. This needs a line at $i$ whose other end is outside $W$. *If there is none,* every line $k$ at $i$ leads to a node $j$ from which a path $P$ of nearly full lines comes back to $i$, and by the loop $n_k\cdot q=\mp b_k\sum_Pr_{k'}p_{k'}$: in the balance the term of $k$ is replaced by lines with small rooms. So (a) there still holds, with $\hat\beta C_1K$ in place of $C_1K$ for the lines: whatever share is left, $s$ is paid. *(4) Who moves whom:* a node or line is moved by the fields of the groups it belongs to or borders on, at most (degree + 1) times those of one group. The fields of units, links, stores hold the angles still. $\square$

- *Order of paying:* shedding by lines, a line by lines with smaller differences of angles, never back.
- *A free choice that makes $W$ smaller:* instead of the nodes ahead of $i$ the nodes behind $j$ can fall together. In a chain of full lines both sets are single nodes.

*Checked* (`scripts/check_line_fields.py`, 4 seeds, 3 s each; one step; all lines, shedding and dump at rooms between $10^{-12}$ and $10^{-11}$, or $10^{-40}$ and $10^{-6}$; ties occur by themselves; constants of the proof, with $q$ at most three times the largest degree): 72 000 fields, 4 700 not or not fully used.

| largest eigenvalue of $\sum z_az_a^\top$, $S=$ | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| chain of full lines | 2.2 | 2.2 | 2.2 | 2.2 |
| meshed | 2.5 | 2.4 | 2.5 | 2.5 |
| tree of full lines, ends go on with room to spare | 2.5 | 2.3 | 2.9 | 4.3 |
| star | 2.7 | 3.1 | 4.4 | 6.2 |
| *$\sum t_b$, chain / meshed / tree* | 14 / 16 / 13 | 13 / 35 / 40 | 14 / 59 / 67 | 14 / 90 / 139 |

Gain at least 1.0 times $1/\sum t_b$ of the widest set of the limit ($\frac14$ needed), price at most 2.0. *Very unequal lines* (the referee's case, a chain of 30 full lines with two lines of $b=\beta$ at its far end; field of the shedding at the near end), gain in $\delta$ at $\beta=1$, 100, 1 000: with $\min b$ in (3) 2.5, 3.1, 23, with $\max b$, as first written, 2.5, **−0.2**, **−24**. *Not varied:* the number of steps, costs. So the overlap grows with the number of lines at one node, not with $S$ in chains and meshes; $S$ comes in through $\sum t_b$, the number of nodes that have to take something up. *The integral inequality itself was not computed.*

**How large the groups are in states of the real runs** (`scripts/check_line_clusters.jl`; daily steps, capacities fixed at a near-optimal plan; $W$ for lines with less than 25 % of their capacity left):

| nodes | states | lines within 2 % of the limit, per step | nodes in $W$, mean | 99 % | largest | lines at its edge, at most |
|---|---|---|---|---|---|---|
| 40 | 10 | 3.6 | 1.96 | 6 | **10** | 19 |
| 256 | 6 | 8.7 | 1.50 | 6 | **10** | 23 |
| 1 730 | 3 | 25.7 | 1.29 | 7 | **14** | 27 |

*This is the size at a threshold one would use, not at that of the proof:* there 25 % of the capacity belongs to a $u_0$ of about $10^{-11}$ of it. At 50 % the largest are 22, 28, 40, at 10 % 5, 6, 6. So with a threshold of 25 % or less the groups hardly grow from 40 to 1 730 nodes. Few states, and daily steps smooth the peaks. A tie occurs in 0.2 to 1.5 % of the cases.

**What is open here: rare large groups.** That many given lines are full at once is unlikely: rooms are log-concave, so for $m$ limits with standard deviations $\mathrm{sd}_k$ and correlation matrix $R$
$$P(u_k\le\varepsilon_k,\ k=1..m)\ \le\ \det R^{-1/2}\prod_k\frac{C\varepsilon_k}{\mathrm{sd}_k},$$
$C$ a number (the density of a log-concave law in standard position is at most $C^m$: the slicing problem, solved by Klartag and Lehec; from memory). At a node of degree $\Delta$ there are at most $(e\Delta)^m$ connected sets of $m$ lines. So if $R$ is not nearly singular, groups larger than about $\ln(NT)$ over the logarithm of $\frac{\mathrm{sd}}{\varepsilon}$ do not occur in practice. *But the averaged inequality needs all states,* and Prop. 69 does not allow smaller weights at rare ones (it needs $\pi_b\ge(u_b\theta_b'')^2/\kappa h_b$ everywhere). What would close it: a bound of a higher moment of the $p_a$, or a form of Prop. 69 for bounded functions with a small error. Not done.

**Where the full model now stands** (fixed weather):

| piece | averaged inequality, constants without $N$ and $T$ |
|---|---|
| units, links, shedding, dump, costs | proved |
| stores that can charge | proved (hours of storage as a logarithm) |
| lines with the voltage law | proved, with the size of groups of full lines, which is not bounded over all possible states |
| reservoirs without pumps; several stores or a dump without burning at one node | not written out / open |
| limits of the capacities themselves | open |
| from there to the number of rounds | needs $\lambda$ bounded (§31.38): measured in part, not proved |
| the sampler's own steps (Gaussian step, refusals, early stops) | §§31.12, 31.14, 31.15, by their own assumptions |

**Next.** Rare large groups; reservoirs; $\lambda$.

## 31.38 Mean rooms are local, so the crowding number decides
Added 2026-12-27, refereed the same day ([reviews/18](reviews/18_new_steps.md)): stands; wording corrected. *Question:* the second of the two numbers left in §31.36, the ratios of the mean rooms of limits that one field moves together. *Answer:* bounded above and below by data of the node, for every number of nodes and steps. *What follows is more than the repair:* for the grids of §31.36 the crowding number $\lambda$ bounds the relaxation constant **from both sides**, up to local constants and the logarithm of the size. So far a small $\lambda$ proved nothing (§31.1).

**Lemma 95 (mean rooms).** *Setting of §31.36. $w_a$: the width of the element of limit $a$ ($\bar g$, $2F$, $\bar h$, $\bar r$, $E$). $p_i$: the price of shedding at the node per step, dumping is free. $u_*=\min\big(\frac{\eta^5m}{960\gamma},\frac{\delta\eta^2}{96\,\beta\hat p}\big)$. Then for every limit of a unit, link or store, and for shedding and dump at a node with load $\ell_i$ and total width $W_i$*
$$0.2\,\min(w_a,u_*)\ \le\ \bar u_a\ \le\ w_a,\qquad\frac1{\beta p_i}\ \le\ \bar u_s,\,\bar u_d\ \le\ \frac1{\beta p_i}+W_i+\ell_i .$$

*Proof.* *Shedding and dump.* Move $s$ and $d$ up together by $\tau$: this maps the polytope into itself, keeps volume and costs $p_i\tau$. So $P(s\ge\tau)\ge e^{-\beta p_i\tau}$, the same for $d$. Given $s-d$ and everything else, $\min(s,d)$ has the density $\propto e^{-\beta p_i\tau}$, mean $\frac1{\beta p_i}$, and $|s-d|\le W_i+\ell_i$.
*The others.* If $P(u_a>\frac{w_a}2)>\frac12$, then $\bar u_a\ge\frac{w_a}4$. Otherwise let $B=\{u_a\le\frac{w_a}2\}$, $P(B)\ge\frac12$, and $\tau=\min(\frac{w_a}2,u_*)$. The fields (1) to (5) of §31.36 lower a limit; the other limit of the same element is lowered by a move that *raises* $u_a$, at speed 1, everything it lowers besides being a door room or a level at least $\frac E6$ from the limit it approaches. Take these directions $e_k$ with their shares $\omega_k$, the shares of the doors with $\varphi$ of step (6) at the scales of full power, $\sigma\ge\frac{\eta^2m}4$: then a door with a share has room at least $\frac\sigma4$, more than it loses. **Random shift:** from $x\in B$ go to $x+\tau e_k$ with probability $\omega_k(x)$. It stays in the polytope and ends in $\{u_a\ge\tau\}$. With $\mu$ the law,
$$\tfrac12\le P(B)=\sum_k\int\omega_k(x'-\tau e_k)\,\mu(x'-\tau e_k)\,dx'\ \le\ e^{6\beta\hat p\tau/\eta^2}\,\sup_{x'}\sum_k\omega_k(x'-\tau e_k)\;P(u_a\ge\tau).$$
The exponential is at most 1.02. A direction moves only the room of its own door, by at most $\frac\tau{\eta^2}$, that is by $\zeta\le\frac1{240\gamma}$ in units of $\sigma$; with $\varphi'\le4\gamma\varphi+\frac{2\gamma}{n_d}$ the sum over the at most $n_d$ doors of one side is at most $e^{4\gamma\zeta}(1+2\gamma\zeta)$, both sides at most $e^{12\gamma\zeta}\le1.06$; the choice of the side adds at most $\frac{6\tau}{\eta E}$. So $P(u_a\ge\tau)\ge0.4$. $\square$

*The idea in words:* no room can be small on average, because a random local move opens it at little cost, and the random choice of the end spreads the shifted law so evenly that it nowhere gets denser. It is the same count as the loss in the fields.

*Checked* (`scripts/check_mean_rooms.py`, 3 s): the sum over the shares after the shift, worst case by hill climbing over up to 200 doors, both sides: 1.016 to 1.022 (bound 1.05). One node with one unit by quadrature, six cases: all bounds hold; the lower one is far from sharp ($10^{-6}$ where the mean is $10^{-3}$ to 1).

**Theorem 96 (the crowding number decides).** *For the grids of §31.36 (links, units, one store per node that can charge, shedding, dump, linear costs, fixed capacities) let $c_*$ be the best constant in $\mathrm{Var}f\le c_*\,\mathbb E\nabla f^\top G^{-1}\nabla f$, $G=\sum_an_an_a^\top/u_a^2$ over all limits, and $\lambda$ the largest eigenvalue of $\mathrm{Cov}(u_a/\bar u_a)$. Then*
$$\frac\lambda2\ \le\ c_*\ \le\ \big(\sqrt A+B\sqrt{C_K\lambda}\big)^2,$$
*$A$, $B$ from local data ($n$, $\eta$, widths, load, $m$, $\gamma$, $\beta p$), taken at the worst node: the narrowest element, the smallest full power, the longest storage; and from no number of nodes or steps; $C_K$ the constant of Kannan, Lovász and Simonovits, at most of the order of the logarithm of the dimension.*

*Proof.* Below: §31.1. Above: Theorem 93 with $w_b=1/\bar u_b$, so that $\rho$ and $\min w$ are local by Lemma 95; far limits $p_a^2\le\frac{\bar u_a}{u_0}\,w_au_ap_a^2$; Prop. 69 with $\pi=1$, $\kappa=1$. $\square$

- **Meaning.** In a family of such grids with common bounds on the local data, *$c_*$ grows with the grid or the year, beyond logarithms, only if $\lambda$ grows.* And $\lambda$ is a number of variances and correlations: it can be measured on a run (§§31.2, 31.9), and it can be studied without any dynamics. For exact rounds, and as a statement about growth: at our sizes the constants leave everything open, so a slow mode need not show in $\lambda$.
- **What it does not say.** $A$ and $B$ are astronomical. So for a given system a measured $\lambda$ of 5 does not prove a useful number of rounds; the statement is about growth. $\lambda$ is not proved to be bounded: with the voltage law, equal costs and free lines it can grow like $N$ (§31.7), and for reservoirs it is large (§31.9).
- *With the voltage law* the same with $S$ and $D$ of §31.37 in the constants; since $S$ is not bounded over all possible states, that would say nothing about growth with the number of nodes. For the mean room of a line the group of nodes that turns is closed under lines nearly full, never contains the other end (the flows would run in a circle), and its random threshold spreads the shift as the doors do. Not written out.
- *Assumed as before:* $u$ smooth up to the walls (§31.23).

**Next.** $\lambda$ itself for a grid over time: a statement about the law only. Theorems 36, 37, 53 have it for one balance, trees, and the levels of one store.

## 31.39 Does the crowding number grow with the grid? Blocks of growing size
Added 2026-12-27. *Question:* by Theorem 96 growth of the rounds is a question about $\lambda$. §31.9 has it at 40 and 256 nodes. At 1 730 nodes there are about 40 000 limits per step and some 440 saved states of one start: the largest eigenvalue would be noise. *Way out:* a crowding that grows with the system must come from limits far apart that fluctuate together, so it must show in *sums over large blocks*. For a block of nodes and steps and each kind of limit $\kappa$ take
$$S_\kappa=\frac1{\sqrt{\#}}\sum_{a\in\text{block, kind }\kappa}\frac{u_a}{\bar u_a},$$
its covariance matrix over the kinds (about 28), averaged over all blocks of one size, and its largest eigenvalue. Each value is a lower bound of a mean over blocks of $\lambda$; if it does not grow from small to large blocks, no mode that is smooth over the grid or the year is crowded. Kinds are the names in the data, used for the measurement only. Lines and links: with the sign of their direction along the two slowest waves of the grid, as in §31.7. Blocks of nodes by repeated halving of the grid. All three sizes treated alike: one run, two halves, direction from one, judged on the other.
*What it does not see:* modes that change sign from node to node and are still long (they would need another pattern), and crowding of single nodes or weeks (§31.4, worst block below).

*Predictions, written before the script existed.* (1) Without levels the largest value at each grid is found at a single step or at blocks of at most 16 nodes, not at the whole grid (70 %). (2) Without levels, 1 730 nodes: from blocks of about 14 nodes to the whole grid no growth beyond 1.3 times (65 %). (3) Lines alone grow with the block but stay below 2 at 1 730 nodes (65 %). (4) At the same block of about 14 to 16 nodes and one step the three grids agree within 1.5 times (65 %). (5) Hydrogen and battery levels: growth with the length in time, up to 5 to 30 for a season; from one node to the whole grid not more than 1.5 times (55 %). (6) Whole grid and whole year, all but reservoir levels, 1 730 nodes: below 10 (55 %).

**Result: no growth.** (`scripts/check_crowding_blocks.jl`, daily steps, 166 + 166 states per run; 33 s at 40, 3.5 min at 1 730 nodes on 16 threads.) Mean over the blocks of one size, judged on the other half, start A (start B at 40 and 256 nodes differs by at most 0.4, for levels over the year by at most 1.5):

| kinds, block | 40 nodes: 1 step / 64 steps / year | 256 nodes | 1 730 nodes |
|---|---|---|---|
| no levels, one node | 3.4 / 3.5 / 3.4 | 2.7 / 2.8 / 2.7 | 2.7 / 2.7 / 2.7 |
| no levels, 10 to 16 nodes | 3.5 / 3.7 / 3.3 | 2.8 / 2.8 / 2.8 | 2.7 / 2.8 / 2.7 |
| **no levels, whole grid** | 3.2 / 3.1 / 3.1 | 2.6 / 2.2 / 2.4 | **2.5 / 2.5 / 2.0** |
| lines and links, whole grid | 1.0 / 1.0 / 0.8 | 0.8 / 0.8 / 0.8 | 0.4 / 0.4 / 0.4 |
| hydrogen, battery, pumped storage levels, one node | 0.7 / 3.7 / 4.7 | 0.7 / 3.9 / 5.2 | 0.7 / 4.1 / 5.6 |
| the same, whole grid | 0.7 / 4.0 / 3.2 | 0.7 / 4.2 / 6.1 | 0.7 / 3.1 / 3.9 |
| **all but reservoirs, whole grid** | 3.2 / 4.2 / 3.6 | 2.6 / 4.2 / 6.0 | **2.5 / 3.1 / 3.5** |
| with reservoirs, whole grid | 3.2 / 17 / 93 | 2.6 / 13 / 72 | 2.5 / 5.7 / 30 |

The largest single block, chosen on one half and judged on the other: at most 10 without levels, 12 with levels but without reservoirs, 214 to 232 with reservoirs, at all three sizes alike.

- **What crowds is local:** the branches of one node's dump, one hydrogen store over a season, one reservoir over the year. Put together over any number of nodes they do not add up. From 40 to 1 730 nodes, 43 times as many, nothing grows. By Theorem 96 that is where growth of the rounds would have to show, for motions of these shapes.
- **Reservoirs** are slow each by itself (about 220 over a year), for the known reason: the level shifts as a whole. The sampler has an exact draw for that, and thinned levels take it out of the count (§31.10).
- *It is a measurement at three sizes, one weather year, daily steps, and at 1 730 nodes one start.* It does not see modes that change sign from node to node, and it proves nothing for larger grids.

*Predictions:* (1) right at 40 and 1 730 nodes; at 256 just missed (2.89 at 32 nodes and a year against 2.81 at 16). (2) right, 1.03 times. (3) half wrong: lines stay below 2, but they do not grow with the block at 1 730 nodes (0.40 to 0.43, at most 0.57). (4) right, 1.27 times. (5) space right (at most 1.2 times), time: 3.7 to 4.2 for 64 steps, just below what I had said, 4.7 to 5.6 for the year. (6) right, 3.5.

**A trap, and how it was found.** The first evaluation said the opposite: without levels 2.4 at one step and 19.9 for the whole grid and year at 1 730 nodes, growing in proportion to the number of limits. Three things did not fit: every pair of steps was correlated by the same 0.016, a day apart or half a year; the *median* limit did not change; and the sum jumped exactly where the averaging of the mean rooms began. The cause was the evaluation. If the mean $\hat u_a$ is taken over the same states, each state is correlated with its own divisor, by $\frac1K\sum_jC(k,j)$, the share of its own memory in the average. That is tiny, but the *same* for all limits, and it changes whenever the chain moves faster or slower; summed over $2\cdot10^6$ limits it looks like one mode of everything. *Cure:* divisors from the other half of the run, with a gap. The false part is proportional to the number of limits in the sum (10.6 at $2\cdot10^6$), so about 0.2 at $3\cdot10^4$: the sums over single stores, nodes and bands of §§31.2 and 31.9 are not affected.

**Two exact tests of the sampler's law that came out of it.** Both need saved states only.
- *Ranks along coordinates* (`scripts/check_exact_lines.jl`, 25 s at 40, 2.5 min at 1 730 nodes). Along one coordinate the conditional law is known, $e^{-rt}$ on an interval. For coordinates that share no limit these are independent given all the rest. So the sum of the ranks, centred and divided by the root of their number, has mean 0 and variance exactly 1 *in every state*, whatever else is correlated. With up to 630 000 coordinates at once this is sharp. Measured for 13 sorts of coordinates in five runs: variances 0.68 to 1.36, means within their error, at all three sizes. One exception, shedding at 1 730 nodes, mean $-2.1$: ranks off by 0.0008, where rooms of 0.01 MW meet states saved with 7 digits. *My prediction, that at 1 730 nodes some sort would fail (60 %), was wrong.*
- *Total cost* (`scripts/check_total_cost.jl`): for any such law $\mathrm{Var}(\beta c^\top x)\le n$, the number of dimensions. Measured 0.58, 0.63 (40 nodes), 0.53, 0.61 (256), 0.61 (1 730) times $n$. The spread of the cost behaves like that of the law and does not depend on the size.
- *Spread of a slow sum* (`scripts/check_exact_spread.jl`): $\mathrm{cov}(\beta c\cdot V-\mathrm{div}V,S)=\mathbb E[V\cdot\nabla S]$ for fields that vanish at the walls. All coordinates together: 0.6 to 1.2 with errors of 0.2 to 0.5 instead of 1. Consistent, but a weak test.

## 31.40 Units, shedding and dump replace each other: they cannot crowd
Added 2026-12-27, **refereed the same day ([reviews/19](reviews/19_reverse_rule.md)): Theorem 98, the corollary and Lemma 97 are correct; three gaps in their use are repaired here.** *Occasion:* §31.39 finds 2 to 3.5 without levels at every size. A reason would be a proof for that part of $\lambda$. *Result:* **on every network of links and stores, any size, any year, any costs, two resources never rise together, and so all of them together have a crowding number of at most 2 per limit used.** Without the voltage law and without losses.

**Setting.** A graph with the nodes $(i,t)$ and one more, 0 (ground). *Edges:* links, with their limits; **resources**, from 0 to $(i,t)$: every unit, shedding, and dump with the sign $-$. *A store* has a node of its own for each step: the power is the edge from $(i,t)$ to it, the level the edge from it to its next step, as in §31.3; in an open year the free first and last level are edges to 0, in a cyclic year the last step is joined to the first. Flows are conserved at every node; demand is a fixed injection. The capacities are fixed. Density $\prod_ew_e(f_e)$, all $w_e$ log-concave: linear costs and limits are of this kind, also with the exponential factors that Theorem 35 needs for limits of a single flow.

*Notation.* $M(\xi)$ is the integral of $\prod w_e$ over all flows with injection $\xi_a$ at node $a$, $\sum\xi_a=0$, and $V=-\log M$, convex (Prékopa). $\partial_{ac}$ is the derivative along $e_a-e_c$: one more unit in at $a$ and out at $c$.

**Theorem 98 (reverse rule).** *For every such network, all nodes $a,b,c$ and every $\xi$:* $\partial_{ac}\partial_{bc}V(\xi)\ge0$. *(Where $V$ is not smooth: as an inequality of differences.) In words: a unit more from $c$ to $a$ makes one more from $c$ to $b$ dearer, never cheaper.*

*Proof.* Induction on the number of edges, over all graphs. If two of the nodes coincide it is convexity or trivial. Let $c=0$, $a=i$, $b=j$ be different (any three nodes will do). Work in the part of the graph that contains the three nodes; if they are not connected there is nothing to show. *Weights:* smooth with $\epsilon\le(-\log w)''\le\frac1\epsilon$, a class that (1) and (2) do not leave, so all integrals converge like Gaussian ones and all derivatives exist; walls and kinks are limits (Moreau envelope, a narrow Gaussian, and $\epsilon f^2$ added).

**(1) Even weights, at $\xi=0$, are enough.** In $M(\xi+\zeta)M(\xi-\zeta)$ take the half sum $s$ and the half difference $D$ of the two flows: it is an integral over $s$ of $M^s(\zeta)=\int_{\mathrm{div}D=\zeta}\prod_ew_e(s_e+D_e)\,w_e(s_e-D_e)$, networks on the same graph with even log-concave weights. Twice differentiated at $\zeta=0$ the left side is $-2M^2\,\partial_{ac}\partial_{bc}V(\xi)$, and the right side the sum of $\partial_{ac}\partial_{bc}M^s(0)$. So we need $\partial_{i0}\partial_{j0}M(0)\le0$ for even weights.

**(2) Take out one edge at $j$,** $e=(j,l)$, weight $e^{-c(z)}$, $c$ even and convex. Let $V$ now belong to the graph *without* $e$. By induction it obeys the theorem at all points and for all triples of nodes, and it is even. With the flow $z$ on $e$ (sign so that $z$ enters the rest at $j$ and leaves it at $l$)
$$-\partial_{i0}\partial_{j0}M(0)=\int(r-pq)\,e^{-\varphi-c}\,dz,$$
all taken at the injection $z(e_j-e_l)$: $\varphi=V$, $p=\partial_{i0}V$, $q=\partial_{j0}V$, $r=\partial_{i0}\partial_{j0}V$.

**(3) Four signs,** each the theorem for the smaller graph; $'$ is $\frac d{dz}=\partial_{jl}$:
- $r\ge0$ (nodes $i,j$ against 0).
- $p'\le r$: $\partial_{i0}\partial_{jl}=\partial_{i0}\partial_{j0}-\partial_{i0}\partial_{l0}$, and the last is $\ge0$ ($i,l$ against 0).
- $q\ge0$ for $z\ge0$: $q(0)=0$ since $V$ is even, $q'=\partial_{j0}\partial_{jl}V=\partial_{0j}\partial_{lj}V\ge0$ ($0,l$ against $j$).
- $\varphi'\ge q$ for $z\ge0$: $\varphi'-q=\partial_{0l}V$, zero at 0, with derivative $\partial_{0l}\partial_{jl}V\ge0$ ($0,j$ against $l$).

**(4) Sum.** The integrand is even; take $z\ge0$. Where $p\le0$: $r-pq\ge0$. The rest are at most countably many intervals $(z_0,z_1)$ with $p>0$ and $p(z_0)=0$ (also at $z_0=0$, since $p$ is odd). There, with $\tilde\varphi=\varphi+c$ and $c'\ge0$,
$$\int_{z_0}^{z_1}(r-pq)e^{-\tilde\varphi}\ \ge\ \int_{z_0}^{z_1}(p'-pq)e^{-\tilde\varphi}\ =\ \big[p\,e^{-\tilde\varphi}\big]_{z_0}^{z_1}+\int_{z_0}^{z_1}p\,(\tilde\varphi'-q)\,e^{-\tilde\varphi}\ \ge\ 0.$$

**(5) Edges to ground and bridges.** $l=0$: then $q=\varphi'$, $p'=r\ge0$, and the integral is $\int p\,c'e^{-\varphi-c}\ge0$. $l=i$: (3) holds, with convexity for $i,l$ against 0. If $e$ is the only connection between two parts, its flow is given by the injections, $V$ is a sum of a convex function of that flow and the $V$ of the two parts, and the claim is the theorem or convexity for a part. If $j$ or $i$ is not connected to the rest there is nothing to show. $\square$

*What the proof says:* $p$ and $q$ are prices at $i$ and $j$ relative to ground. Along the flow on one edge at $j$ the price at $j$ keeps its sign. The price at $i$ need not, but where it opposes that of $j$ there is no danger, and where it agrees it rises no faster than $r$, which pays for it. The dual statement for optimal flows (cold systems) is classical: resources at a node are substitutes (Gale and Politof 1981; Granot and Veinott 1985). *The theorem says that this survives at every temperature,* with walls.

**Corollary (joint laws).** *Integrating out all other resources and flows, the joint density of any two resources is $w_i(x)w_j(y)\,m(x,y)$ with $m(x{+}a,y{+}b)\,m(x,y)\le m(x{+}a,y)\,m(x,y{+}b)$. Given one, the other falls stochastically as the first rises (dump with its sign: dump and generation rise together).* (Take the two resources out of the graph; two at the same node: $m(x+y)$, log-concave.)

**Lemma 97 (replacing means no crowding).** *Let $\mathrm{Cov}(r_a,r_b)\le0$ for any two resources. Then the largest eigenvalue of $\mathrm{Cov}(u_a/\bar u_a)$ over the rooms of all resources, whole grid and year, is at most 2 with one limit per resource and at most 4 with two.*
*Proof.* Let $C$ be the correlation matrix of the $r_a$ and $N=1-C$. $N\ge0$ entry by entry and $1-N\succeq0$, so the largest eigenvalue of $N$ is at most 1. By Perron and Frobenius no eigenvalue of $N$ is larger in size, so $C=1-N\preceq2$. Each room is log-concave on a half line, so $\mathrm{Var}\,u_a\le\bar u_a^2$. With two limits the coefficients of one resource add: $(|c_1|+|c_2|)^2\le2(c_1^2+c_2^2)$. $\square$

**Lemma 97b (all functions).** *$\Gamma\le2$ for functions of the resources, and $\Lambda\le2h=34$ if only the limits of the resources get a variable. No number of nodes, steps or units enters, and no cost.*
*Proof.* Given $r_b=y$, every other resource falls stochastically as $y$ rises. All edges at ground together carry the demand: resources, and in an open year the free end levels, which fall as well. So the other resources fall by at most 1 per MW in total. For a law that moves in one direction the transport distance is the change of the mean, so $\sum_{a\ne b}R_{ab}(y)\le1$, and Theorem 36 (1) with $w=1$ gives $\Gamma\le2$. The laws $\pi_{s,r}$ of Theorem 35 are in the same class; then the Lemma of §31.2. $\square$

This is Theorem 36 (2) with any network in between. As there, and as in Theorem 37 for levels, the count of rounds is for an *exact* second step: links, levels and the power of stores get no variable.

**What follows for $\lambda$.** The largest eigenvalue of a covariance matrix is at most the sum of those of its diagonal blocks. So $\lambda\le4+\lambda_{\rm links}+\lambda_{\rm power}+\lambda_{\rm levels}$, power that of the stores: *in this setting growth with the grid or the year can come from links and stores only.* §31.42 says how.

**Numbers.**
- *The statement* (`scripts/check_substitutes.py`, exact counts of whole-number flows; predictions before the first run: no violation at three nodes, 65 %, right; a violation at four, 50 %, **wrong**; eigenvalue at most 2.2, 75 %, right): about 180 000 random log-concave laws on five small networks and about 2 million with symmetric boxes on 3, 4 and 5 nodes, all joined: no violation, largest eigenvalue 2.000. *This supports a neighbouring statement:* the proof is for continuous flows, half sums and differences of whole numbers are not whole.
- *The induction step* (`scripts/check_reverse_rule.py`, three and four nodes, 2 800 random networks with the edge taken out): all four signs of (3), and the sum of (4) up to every $|z|\le b$, not negative beyond rounding ($-5\cdot10^{-7}$ of the largest $r$; it falls with the cut in the tails). The price at $i$ has either sign, in about half the networks each.

**What it does not cover.** (i) *Links, store power and levels themselves.* Along a chain of transit lines flows are equal, so they do crowd; levels crowd over time. That fits §31.39: hydrogen over a season, reservoirs. (ii) *The voltage law:* there the rule is wrong (§31.7: free lines and equal costs, $\lambda$ like $N$). Our grids have it for the AC lines. (iii) *Losses of stores and links, and conversion* (heat pumps, electrolysis). Ground, $j$ and $l$ no longer have equal roles, and the third and fourth sign in (3) fail in general. Sampled (2 nodes, 2 cyclic steps, efficiency 0.4 to 0.95, about 14 000 laws): no positive correlation above its error, eigenvalue at most 2.13; so perhaps true, not proved *(now proved where the links form a tree, and tested much harder: §31.43)*. With losses it also matters whether a store may charge and discharge at once; without them its net power is an ordinary edge. (iv) *Limits that contain several flows:* the $2^s$ branches of the dump, reserves, ramps. (v) *Free capacities:* a limit $x\le gC$ shared by all steps is no edge of this network. (vi) *Units that are not convex* (minimum load, commitment).
- *What a new kind of unit may do:* anything with a log-concave law of its own power at one node and step is covered without change. Something that ties two resources together (heat and power from one plant, a limit on emissions) is not.

*How it was found, since it saves detours:* first for trees and triangles by heights of faces, then for rings by §31.41. For general networks I tried to take out an edge anywhere, for which one would need that $r-pq$ changes sign only once along $z$. That held in all 164 000 small cases, but it should fail for steep, kinked weights. Taking out an edge *at $j$* needs nothing of the kind. *(The first version of this section, in the repository for an hour, listed rings as proved by the heights; that was wrong and is repaired by Theorem 98.)*

## 31.41 A second proof for two parts, and a fact about convolutions
Added 2026-12-27, not refereed. Found on the way to Theorem 98 and *not needed for it*. It is kept because the class is wider: the parts need not be networks.

**The class $\mathcal K$.** Densities $f=e^{-V}$ on the plane with, for the three directions $e_1$, $e_2$, $e_1-e_2$,
$$V_{xy}\ge0,\qquad V_{xx}\ge V_{xy},\qquad V_{yy}\ge V_{xy}$$
(as differences where $V$ is not smooth; walls allowed). $V$ is then convex. In a network with the terminals 0, $i$, $j$, injection $x$ at $i$ and $y$ at $j$, this is the reverse rule for every pair of the three; in the heights $\phi$ with $x=\phi_1-\phi_2$, $y=\phi_2-\phi_3$ it is one condition, total positivity of $f$. A star, $w_1(x)w_2(y)w_3(x+y)$ with log-concave $w$, is in $\mathcal K$. The class does not change when the terminals are permuted.

**Theorem 99.** *If $f,g\in\mathcal K$ are integrable, then $f*g\in\mathcal K$.*

*Proof.* **(1) Smooth.** Convolution with a narrow Gaussian along $e_1$, $e_2$ or $e_1-e_2$ is an extra edge between two terminals; in the heights it integrates out one of them, and total positivity survives that (Karlin and Rinott 1980). So let $f,g>0$ be smooth, with decaying derivatives, and take limits at the end. By symmetry one inequality is enough: $h\,h_{xy}\le h_xh_y$ for $h=f*g$.
**(2) Symmetrise.** With $u,v=m\pm d$
$$h(z+\zeta)h(z-\zeta)=4\int dm\int F_m(d)\,G_{z-m}(\zeta-d)\,dd,\qquad F_m(d)=f(m+d)f(m-d),$$
$G$ the same with $g$. The derivative $\partial_{\zeta_x}\partial_{\zeta_y}$ at 0 is $2(hh_{xy}-h_xh_y)$ on the left. $F_m,G_n$ are in $\mathcal K$ and *even*. So it is enough that for even $F=e^{-V}$, $G=e^{-W}$ in $\mathcal K$
$$I=\int F_xG_y=\int V_xW_y\,FG\ \ge\ 0.$$
**(3) On a line.** Fix $y$ and take means over $x$ with density $\propto FG$, total weight $m(y)$. $V_x$ and $W_y$ both rise with $x$, since $V_{xx}\ge0$, $W_{xy}\ge0$. So their covariance is not negative. With $\kappa(y)=\mathbb E[V_x|y]$, and $\mathbb E[W_x|y]=-\kappa(y)$ because the two add up to a total derivative,
$$\mathbb E[V_xW_y|y]\ge\kappa(y)\,\mathbb E[W_y|y],\qquad\mathbb E[V_yW_x|y]\ge-\kappa(y)\,\mathbb E[V_y|y].$$
**(4) The means have a sign:** $\mathbb E[W_y|y]\ge0$ and $\mathbb E[V_y|y]\ge0$ for $y>0$. Pair the points $P=(s-y,y)$ and $P'=(-s-y,y)$, $s>0$. *Weight:* $U=V+W$ as a function of $s=x+y$ and $y$ has the mixed derivative $U_{xy}-U_{xx}\le0$, so $U(P)\le U$ at $(s,-y)$, which is $-P'$, and $U$ is even: $P$ has at least the weight of $P'$. *Size:* $P=y(e_2-e_1)+se_1$, and $W_y$ rises along $e_2-e_1$ (rate $W_{yy}-W_{xy}$) and along $e_1$; so $W_y(P)\ge0$, and $W_y(P')=-W_y(se_1-y(e_2-e_1))\ge-W_y(P)$. Together the pair contributes at least 0. The same for $V$.
**(5) Exchange where $\kappa$ has the wrong sign.** $F_xG_y-F_yG_x=(FG_y)_x-(FG_x)_y$. Over a strip $y_0<y<y_1$ the first term gives nothing and the second $-\big[\int FG_x\,dx\big]_{y_0}^{y_1}=-\big[\kappa m\big]_{y_0}^{y_1}$. So on strips that end at zeros of $\kappa$, or at infinity, $\int F_xG_y=\int F_yG_x$. $\kappa$ is odd. Keep $F_xG_y$ where $\kappa(y)\,y\ge0$, take $F_yG_x$ where $\kappa(y)\,y<0$. By (3) and (4) the first gives at least $\kappa\,\mathbb E[W_y|y]\,m\ge0$, the second at least $-\kappa\,\mathbb E[V_y|y]\,m\ge0$. $\square$

*In words:* $F_x$ is the price at $i$ as the first part sees it, $G_y$ the price at $j$ as the second part sees it. The theorem says that the two never go against each other on average. It is enough to know on which side the price at $i$ is set, and to ask the other part for the price at $j$.

*Checked* (`scripts/check_convolution.py`). *Search for a violation* on whole-number functions of $\mathcal K$, up to 16 points each, random starts and then uphill by linear programmes: 7 500 starts, some 60 000 steps, largest value 0 up to rounding (my prediction before the run, 75 %: none). Equality occurs, so there is no room to spare. *The steps of the proof* on 860 random pairs of even potentials and three grids: (3), (4) to rounding; (5) with an error that falls with the grid (0.012, 0.006, 0.0015), while a cut at another place is wrong by up to 0.4. $\kappa$ does change sign for $y>0$ in one case out of seven, so step (5) is needed.
*Literature:* the version for cold systems is closure under infimal convolution (Murota, M♮-convex functions). Inequalities between the two components of plane rotators are the statement of Theorem 98 for one special weight (Messager, Miracle-Solé and Pfister 1978, from memory, not read).

## 31.42 Links and stores: crowding is how many limits a MWh passes
Added 2026-12-27, **refereed the same evening ([reviews/20](reviews/20_way_length.md)): Theorems 101 to 103 are correct;** the sharper form of 103 is the reviewer's, two conclusions were too strong and are corrected here. Same setting as §31.40: any network of links and stores, fixed capacities, no voltage law, no losses.

**Theorem 101 (all edges of a node together).** *Let $Y_0,\dots,Y_m$ be the flows on edges at one node $k$, all counted outwards, that carry together a fixed injection. For every function $\varphi$ that rises in each of its arguments, $\mathbb E[\varphi(Y_1,\dots,Y_m)\,|\,Y_0=y]$ does not rise with $y$. So if one MW more enters at $k$, the outflows can be coupled so that none of them falls.*

*Proof.* For whole matroids this step is due to Feder and Mihail (1992). *What is used:* Theorem 98 with $k$ as the third node: given $Y_0=y$, $P(Y_a\ge c)$ does not rise with $y$, also if each $Y_b$ is confined to an interval, since a log-concave weight cut to an interval is log-concave. Weights and all other edges smooth and positive, $\varphi$ continuous; the rest is a limit.
If the graph without $k$ falls into parts, the sum of the $Y_a$ into a part not reached by edge 0 is fixed and independent of $y$: average $\varphi$ over those first; it still rises in the others. Fix $y<y'$ and a bounded box of intervals (at the end it grows). For a smaller box $W$ let $\Psi(W)=\mathbb E[\varphi|y',W]-\mathbb E[\varphi|y,W]$. Suppose its maximum $\delta$ over all boxes in which both values are possible is positive. ($\Psi$ is continuous there, also where intervals shrink to points, and the set of these boxes is compact.) Among the boxes with $\Psi=\delta$ take one with the smallest sum of lengths. In it $\sum_{a\ge1}Y_a=-y'$ is fixed under $y'$, so
$$0=\sum_{a\ge1}\mathrm{Cov}(\varphi,Y_a|y')=\sum_{a\ge1}\int\mathrm{Cov}\big(\varphi,1\{Y_a\ge c\}\,\big|\,y'\big)\,dc .$$
So there are $a$ and $c$, inside the interval of $Y_a$, with $\mathrm{Cov}\ge0$: with $A'_1,A'_0$ the means of $\varphi$ given $y'$ on the two halves $Y_a\ge c$ and $Y_a<c$, $A'_1\ge A'_0$. Let $\pi',\pi$ be the weights of the upper half under $y'$ and $y$, $\pi'\le\pi$. Then
$$\mathbb E[\varphi|y']=\pi'A'_1+(1-\pi')A'_0\le\pi A'_1+(1-\pi)A'_0,\qquad\text{so}\quad\delta=\Psi(W)\le\pi\,(A'_1-A_1)+(1-\pi)(A'_0-A_0).$$
Each bracket is a $\Psi$ of a smaller box, so at most $\delta$, and one with positive weight must equal $\delta$: a contradiction to the choice of $W$. (If $\pi=1$ only the first bracket is there. If all $Y_a$ are fixed under $y'$, they sit at the lower corner of $W$, or only one of them is free to move and is larger under $y$; both ways $\Psi\le0$.) The coupling is Strassen's theorem. $\square$

**Theorem 102 (a MW travels on a simple path).** *Let $f$ and $f'$ be flows of the network for two demands that differ by $\tau$ MW more in at $k$ and out at $g$. They can be coupled so that $f'-f=\sum_P\alpha_P\chi_P$, $\alpha_P\ge0$, $\sum\alpha_P=\tau$, over paths $P$ from $k$ to $g$ that visit no node twice.*
*Proof.* Induction on the number of nodes, for smooth weights; the rest is a weak limit. Couple the outflows at $k$ by Theorem 101, with the injection as the flow $Y_0$ on an extra edge from $g$; they rise by $\eta_a\ge0$, together $\tau$. An edge to $g$ is a path. Given its outflows, take $k$ out of the graph: the rest is a network of the same kind, with $\eta_a$ more in at each neighbour $a$. Carry these to $g$ one after the other, each by the statement for the smaller network, and glue the couplings. The paths never return to $k$. (If a neighbour is cut off from $g$ once $k$ is gone, the flow into that part is fixed and $\eta_a=0$.) $\square$

*The same for a flow that is fixed:* raising $f_e$ on $e=(a,b)$ by one MW puts one more in at $b$ and out at $a$ in the network without $e$. **So all other flows answer along simple cycles through $e$.** No edge moves by more than one MW.

**Theorem 103 (crowding is a way length).** *For a limit $a$ let $v_a=\mathrm{Var}u_a/\bar u_a^2\le1$, its closeness. For an edge $e$ let $\langle\cdot\rangle_e$ be the mean over the cycles on which the network answers to $f_e$ (any choice allowed by Theorem 102), and over $y=f_e$ with the weight $K(y)\ge0$ for which $\mathrm{Cov}(f_e,\phi(f_e))=\int K\phi'$, divided by $\int K=\mathrm{Var}f_e$. Then for any set of limits, for example all of them or those with a variable, over whole grid and year,*
$$\lambda\ \le\ \max_e\ \Big\langle\sum_{a\text{ on }C}v_a\Big\rangle_e\ \le\ 2\max_e\langle n\rangle_e,$$
*$n(C)$ the number of edges of $C$, with $e$, that have a limit of the set.*
*Proof.* A symmetric matrix $A$ has no eigenvalue above $\max_a\sum_b|A_{ab}|w_b/w_a$, $w>0$. Take $A_{ab}=\mathrm{Cov}(u_a,u_b)/\bar u_a\bar u_b$ and $w_a=\mathrm{Var}u_a/\bar u_a$: the row of $a$, a limit of the edge $e$, is $\sum_bv_b\,|\mathrm{Cov}(f_e,f_b)|/\mathrm{Var}f_e$, $f_b$ the flow that $b$ limits. By Theorem 102 the conditional means change by at most one MW per MW, and $\sum_bv_b|\mathrm{Cov}(f_e,f_b)|\le\int K(y)\sum_bv_b\big|\tfrac d{dy}\mathbb E[f_b|f_e=y]\big|dy\le\int K(y)\,\mathbb E\big[\sum_{b\text{ on }C}v_b\,\big|\,y\big]dy$. Last, $\mathrm{Var}u\le\bar u^2$. $\square$
With equality for a chain of equal flows. In the reviewer's 9 911 random cases the sum over a row was on average 1.13 times $\lambda$.

**Theorem 37 holds on every network,** with the same constants: $\Lambda\le h\,\max(3,\theta(1+4\ell))$, $\ell$ the largest mean number of links, power edges and levels with a variable that one MW passes until resources take it up, over all laws of the class, also with one flow fixed. In its proof the tree was needed only for the couplings that Theorem 102 now gives; for a line take two of them, from one end to ground and from ground to the other end (possible for every demand if shedding and dump are not bounded).

**In words: crowding is at most the number of limits that a MWh passes on its way,** each counted by its closeness, from the unit that gives it to the unit that takes it, through lines and through time. *The number of nodes, the number of steps and the costs do not enter by themselves.* An idle limit hardly counts. With variables on resources only, $n=2$, and Lemma 97 comes back.
- *It fits what was measured.* A MWh that stays 5 days in a store passes 5 levels at daily steps and 120 at hourly ones. So the bound allows hydrogen to slow down with finer steps, as X34 found, and it falls when implied level limits lose their variable ([26](26_skipping_walls.md)). *This is an explanation that fits, not a proof:* a bound from above does not say that something is slow, and hydrogen has conversion losses, which the setting leaves out. X39c tests it at 256 nodes.
- *It names what to look at:* long ways through limits that are all near. In a grid that is long transit along lines near their limits.
- *It is an upper bound.* Flows on one way need not fluctuate together, and the sum over absolute values can be far too large.

**What this says about growth.** By Theorem 96 the rounds grow with the grid or the year, beyond logarithms, only if $\lambda$ over *all* limits does; by Theorem 103 that happens only if MWh travel ever further, counted in limits near enough to matter. (Both together: one store per node, charge and release without loss, fixed capacities, no voltage law.) *Open is whether local data bound this way:* does a node, or the nodes around it, take up an extra MW itself? The mean belongs to the law of the whole network. With shedding and dump at every node one expects yes, at a price, but it is not proved.

**Checked** (`scripts/check_paths.py`, exact, whole-number flows, three and four nodes with ground, random skewed weights, all demands): 133 000 pairs of laws; mass that cannot be coupled upwards at a node below $10^{-15}$; distance of the mean answer from the mixtures of simple paths below $10^{-13}$. As in §31.40 whole numbers are a neighbouring case.

**A sharper form, open and not needed.** *Is $\mathrm{Cov}(f)=\sum_C\kappa_C\chi_C\chi_C^\top$ over simple cycles with $\kappa_C\ge0$?* Theorem 102 gives each column of the matrix such a form, with weights that may differ from column to column. On trees it holds: $\kappa_{ab}=-\mathrm{Cov}(r_a,r_b)$, by Theorem 98 (**Prop. 100**), and $\langle n\rangle_e$ is then a mean over pairs of resources that can be read off a run. For Gaussian weights it holds (a mean over spanning trees with one extra edge). In 84 000 random laws it always did (`scripts/check_cycles.py`; predicted, 60 %).
*Not true:* that the mean answer has no circles. From four nodes on it can contain one, of up to 0.07 (`scripts/check_journey.py`; I had given 50 %), because it mixes different paths.

**Do local data bound the way? Only so weakly that it is of no use** (added 2026-12-28, not refereed). *Example.* A chain of levels, or of lines in a row, $x_i\in[-c,c]$, and at every link a resource that takes up or gives a MW at a price: density $\prod_i e^{-a|x_i-x_{i-1}|}$, $1/a$ the size of a typical answer of the resource. Everything local is the same everywhere and harmless: every node can take up every MW itself. The kernel has the eigenvalues $2a/(a^2+\omega^2)$ with $\omega\tan\omega c=a$ or $\omega\cot\omega c=-a$; for large $ac$ the first two are $\omega=\pi/2c,\ \pi/c$. So the correlation of $x_i$ falls like $e^{-j/L}$ with
$$L\approx\frac{4}{3\pi^2}(ac)^2=0.135\,(ac)^2,$$
and the crowding number of the limits is about $0.07\,(ac)^2$ (`scripts/check_local_way.py`: 10.7 at $ac=10$, 72 at 30). *Why:* one MW more is taken up only where the walls press back, and the level reaches a wall like a random walk, after $(ac)^2$ steps.
*What follows.* (1) The number does not grow with the length of the chain, but a bound from capacities, costs and $\beta$ alone is at least this: for a line of 1 GW and answers of 10 MW it allows 700, where the runs show 4 to 9 (reservoirs apart, §31.9). So the theorem one could prove here would not help to plan a run. (2) *My reading, not shown:* what keeps the ways short in the real grid is not local. Prices that differ between hours and places press the levels and lines to a limit or hold them away from it. In the example all prices are equal, the case of a store that has nothing to do. (3) *So the crowding number has to be measured, and blocks of the real grid are the way to do it* (§31.39: no growth from 40 to 1 730 nodes). I stop looking for the local bound.

**Next.** The voltage law, where Theorem 98 is wrong as it stands. Losses: §31.43.

## 31.43 With losses and conversion: the reverse rule on trees, and a hard test beyond
Added 2026-12-27, evening, *not refereed*. Setting of §31.40, but a link may lose or convert: flow $z$ takes $\alpha z$ from one node and brings $\beta z$ to another, $\alpha,\beta>0$, different for every link. Charging and discharging are then two links between the same two nodes (electricity and store of that step), a standing loss is a level edge with $\beta<\alpha$, a heat pump a link between two carriers. *Statement to prove:* **(R)** $\partial_i\partial_jV\ge0$ for all nodes $i\ne j$, $V=-\log M$, one MW more injected at each: two resources never rise together. Ground is no longer a node like the others, so the proof of Theorem 98 does not carry over.

**Cases that are free.** If the gains multiply to 1 around every ring of links (ground does not count), new units at the nodes remove them, and Theorem 98 holds as it is. That covers conversion chains, not a lossy store together with anything that closes a ring.

**Theorem 104.** *(R) holds for all gains if the links form a forest, where any number of links with different gains may join the same two nodes. All weights log-concave, any injection.*

*One region with one lossy store in an open year is of this kind,* for any number of steps, with charge, discharge and level limits, standing losses and any units, shedding and dump. So is a tree of carriers in one step.

*Proof.* Give every node a ground edge with a smooth positive weight (a narrow one where there is no resource; limits at the end). Step (1) of Theorem 98 did not use the gains: (R) at every injection follows from $-\partial_i\partial_jM(0)\ge0$ for all *even* weights on the same graph. Induction on the number of links; without links $M$ is a product and $\partial_i\partial_jV=0$.

**(A) A link between $i$ and $j$ may be added.** Let $z$ bring $\beta z$ to $i$ and take $\alpha z$ from $j$, let $V$ belong to the network without it, and on the line of the flow $\varphi=V$, $p=\partial_iV$, $q=\partial_jV$, $r=\partial_i\partial_jV\ge0$. Then $\varphi'=\beta p-\alpha q$ and $p(0)=q(0)=0$. An even log-concave weight is a mixture of boxes $|z|\le R$, and the claim is linear in it. So let $I(R)=\int_0^R(r-pq)e^{-\varphi}dz$, to be shown $\ge0$. Integrating $(q\,e^{-\varphi})'$ and $(p\,e^{-\varphi})'$ gives
$$\beta\,I(R)=\alpha\,T_j+q(R)e^{-\varphi(R)},\qquad\alpha\,I(R)=\beta\,T_i-p(R)e^{-\varphi(R)},\qquad T_k=\int_0^R(\partial_k^2V-(\partial_kV)^2)e^{-\varphi}dz.$$
$T_k=-\frac12\partial_k^2M(0)\ge0$ for the network with the box, since its $M$ is even and log-concave (Prékopa). So $I(R)\ge0$ whenever $q(R)\ge0$ or $p(R)\le0$. Otherwise $q(R)<0<p(R)$, so $r-pq\ge0$ there: go back from $R$ to the last point $R_0\ge0$ with $q\ge0$ or $p\le0$. $I(R_0)\ge0$, and the integrand is not negative in between.

**(B) A single node $l$ that separates $i$ and $j$.** Let $F(x,s)$ belong to the part with $i$, injection $x$ at $i$, $s$ delivered to $l$; $G(y,t)$ to the part with $j$; $g$ the ground weight of $l$. Each part has fewer links, so by (R) for $(i,l)$ $\partial_x\partial_s\log F\ge0$, and with evenness $F_x(0,s)$ is odd in $s$ and $\ge0$ for $s\ge0$; the same for $G$. Hence
$$-\partial_x\partial_yM(0)=-\iint F_x(0,s)\,G_y(0,t)\,g(s+t)\,ds\,dt=2\iint_{s,t>0}F_x(0,s)\,G_y(0,t)\,\big[g(s-t)-g(s+t)\big]ds\,dt\ \ge0,$$
because $g$ is even and falls with $|\cdot|$.

In a forest two nodes are in different trees ($M$ a product), or neighbours (A), or separated by a node (B). $\square$

*(A) and (B) hold in every network.* So for general graphs the open case is a pair that no single node separates once the links between the two are taken out: **rings**. A ring closes with two stores in one region, with two regions that each have a store, or with a cyclic year.

**Consequence.** Lemma 97 uses nothing but $\mathrm{Cov}\le0$: the resources have a crowding number of at most 2 (one limit each) or 4 (two) here too, *whatever the losses*. Lemma 97b and Theorem 103 do not follow.

**What is lost: Theorem 101.** With losses one MW more at a node can *lower* the flow on one of its edges. Two nodes, ground weights $e^{-r^2/2}$, a link each way that delivers 0.9, weights $e^{-z^2/20}$: one MW more at $j$ raises the link $j\to l$ by 0.71 and also the link $l\to j$ by 0.20. The extra MW drives a circle. So "a MWh travels a simple path" needs another form with losses, if there is one.

**Test beyond trees** (`scripts/check_losses.py`; exact volumes, no prediction was written before the runs). By (1) and mixtures of boxes, (R) is equivalent to $f(x,y)\le f(x,-y)$ for $x,y\ge0$, $f$ the volume of the flows within symmetric limits with injections $x$ at $i$ and $y$ at $j$. Gains and limits random over several orders of magnitude:

| Network | cases | largest violation |
|---|---:|---:|
| three nodes, 4 and 5 limits | 8.2 million | $10^{-10}$ (rounding) |
| four nodes in a ring and with a chord, 5 and 6 limits | 7.5 million | $8\cdot10^{-10}$ (rounding) |
| two parts in parallel, each any symmetric polygon with sides that do not fall (3 or 4 pairs) | 2.9 million | $5\cdot10^{-13}$ (rounding) |

I expect (R) to hold for every network with losses. The last row says more, and would settle rings whose two halves have one inner node each: *are log-concave functions on the plane with $\partial_x\partial_yV\ge0$ closed under convolution?* That is Theorem 99 without two of its three conditions. Step (4) of its proof uses them; an exact rearrangement without them is
$$\tfrac12\int V_xW_y\,e^{-V-W}=\int_0^\infty\!\big[\mathrm{Cov}(V_x,W_y|y)\,L_V(y)+\mathrm{Cov}(V_y,W_x|y)\,L_W(y)\big]dy,\qquad L_V(y)=\int_{y'>y}\!V_y\,e^{-V-W},$$
with covariances $\ge0$, but $L_V$ or $L_W$ can be negative (already for Gaussian weights, where the sum is still positive). So this is where it stands.

**A second way: two energies** (added 2026-12-27, night; not refereed). Let $h=f*g$, $f=e^{-V}$, $g=e^{-W}$ log-concave and smooth on the plane, $\partial_x\partial_yV,\partial_x\partial_yW\ge0$, and $\pi_z(u)\propto f(u)g(z-u)$: how $z$ is shared between the two parts.

*Lemma 107.* $-\partial_e^2\log h(z)=J(e):=\min_\theta\ \mathbb E_{\pi_z}\big[\theta^{\mathsf T}V''\theta+(e-\theta)^{\mathsf T}W''(e-\theta)+|\nabla\theta|^2\big]$ over all vector fields $\theta(u)$, $V''$ at $u$, $W''$ at $z-u$. *Hence $-4\,\partial_x\partial_y\log h=J(1,1)-J(1,-1)$.*
*Proof.* $-\partial_e^2\log h=\mathbb E[e^{\mathsf T}W''e]-\mathrm{Var}(B)$, $B(u)=\partial_eW(z-u)$, $\nabla B=-W''e$. By Helffer and Sjöstrand $\mathrm{Var}(B)=\mathbb E[\nabla B\cdot\omega]$, $(L+V''+W'')\omega=\nabla B$ with $L=-\Delta+\nabla(V+W)\cdot\nabla$ on each component, which is the maximum of $\mathbb E[2\nabla B\cdot\theta-|\nabla\theta|^2-\theta^{\mathsf T}(V''+W'')\theta]$ over all fields. Change the sign of $\theta$. $\square$
$\theta_1$ is the share that the first part takes of one more unit in $x$, $\theta_2$ of one more in $y$. For a claim about signs one needs only a good field for $(1,-1)$, made from the best one for $(1,1)$.

*Proposition 108.* *Let $\theta$ be the best field for $(1,1)$. If it avoids the two corners $\{\theta_1>1,\theta_2<0\}$ and $\{\theta_1<0,\theta_2>1\}$, then $\partial_x\partial_y(-\log h)(z)\ge0$. In the first corner it is enough that $V_{xy}\,|\theta_2|\le V_{xx}$ and $W_{xy}\,(\theta_1-1)\le W_{yy}$; in the second the same with $x$ and $y$ exchanged.*
*Proof.* Take $(\rho(\theta_1),-\rho(\theta_2))$ with $\rho(t)=-t,\ t,\ 2-t$ for $t<0$, $0\le t\le1$, $t>1$: a reflection at 0 and at 1, so $|\nabla\rho(\theta_i)|=|\nabla\theta_i|$. A positive $2\times2$ matrix with entries $\ge0$ is a sum of $vv^{\mathsf T}$, $v\ge0$. So one has to compare $|\rho(\theta_1)-\lambda\rho(\theta_2)|$ with $|\theta_1+\lambda\theta_2|$, and $|1-\rho(\theta_1)-\lambda(1-\rho(\theta_2))|$ with $|1-\theta_1+\lambda(1-\theta_2)|$, for all $\lambda\ge0$: in each of the seven regions outside the corners the first is at most the second (up to exchange, $\theta_1=1+c$ or $-c$ or inside, $\theta_2$ the same). In the first corner, $\theta_1=1+c$, $\theta_2=-d$, the energy density changes by $-4c\,(V_{xx}-V_{xy}d)-4d\,(W_{yy}-W_{xy}c)$. $\square$

*Proposition 109 (simpler, and with a remainder).* *Let $\theta$ be the best field for $e=(1,0)$ alone. Then*
$$-\partial_x\partial_y\log h(z)\ \ge\ \mathbb E\big[(V_{xy}\theta_1+V_{yy}\theta_2)\,\mathbf 1_{\theta_2>0}\big]+\mathbb E\big[(W_{xy}(1-\theta_1)+W_{yy}|\theta_2|)\,\mathbf 1_{\theta_2\le0}\big].$$
*So it is $\ge0$ if $\theta$ avoids $\{\theta_1>1,\theta_2<0\}$ and $\{\theta_1<0,\theta_2>0\}$, and otherwise at least $-\mathbb E[W_{xy}(\theta_1-1)^+\mathbf 1_{\theta_2\le0}+V_{xy}\,\theta_1^-\,\mathbf 1_{\theta_2>0}]$.*
*Proof.* Put $P=V''\theta$, $Q=W''(e_1-\theta)$. The equation of $\theta$ is $L\theta=Q-P$, and $-\partial_x\partial_y\log h=\mathbb E[Q_2]$ (the polar form of $J$). For a smooth rising $\varphi$, $\mathbb E[(Q_2-P_2)\varphi(\theta_2)]=\mathbb E[\varphi'(\theta_2)|\nabla\theta_2|^2]\ge0$. So $\mathbb E[Q_2]\ge\mathbb E[P_2\varphi(\theta_2)+Q_2(1-\varphi(\theta_2))]$; let $\varphi\to\mathbf 1_{\theta_2>0}$. $\square$
*In words:* one more MW at $i$; $\theta_1$ of it goes into the first part. Where the first part also draws from $j$, ask it for its price at $j$, else ask the second part. The answer has the right sign unless a part takes more than the whole MW and returns some at $j$, or gives MW back at $i$ and draws at $j$. *With constant $V''$, $W''$* the corners are empty if the ranges of exchange ratios $[V_{xy}/V_{xx},\,V_{yy}/V_{xy}]$ and $[W_{xy}/W_{xx},\,W_{yy}/W_{xy}]$ meet ($\theta_1>1$ means $V_{xy}W_{xy}>V_{xx}W_{yy}+\det V''$, $\theta_1<0$ means $V_{xy}W_{xy}>V_{yy}W_{xx}+\det W''$); without losses both contain 1. In the extreme case, each part with a single ratio of its own, the corner is all there is and the derivative is 0.

*What the corner means:* more than the whole extra unit goes into the first part at $i$, and it gives some back at $j$: the extra MW drives a circle through both parts. That is the effect that spoils Theorem 101. So a ring keeps (R) as long as these circles are not strong. *In the corner no field made point by point can do:* the only one allowed for all $V''$, $W''$ is $\frac{2-\theta_1-\theta_2}{\theta_1-\theta_2}(\theta_1,\theta_2)$ in place of $(\rho(\theta_1),-\rho(\theta_2))$, and it enlarges gradients. A proof there has to use where the corner lies.
*Special cases that hold without condition:* $g$ a product (composition formula, Karlin); $g$ any Gaussian with $W_{xy}\ge0$ (along the heat flow $c=V_{xy}$ obeys a linear equation with the source $\rho(V_{xx}V_{yy}+c^2)\ge0$, $-\rho\le0$ the covariance, so it stays $\ge0$).
*Checked* (`scripts/check_plane_energy.py`, 30 s): 14 random pairs, both sides of the lemma agree to $7\cdot10^{-4}$ (grid); the bound of Prop. 109 holds in all and is mostly within a few percent, its corners carried no weight in any of them; those of Prop. 108 did: weight up to 0.9 in half of them, and even there the folded field was never worse. *Search among norms,* $V=\sum\nu_i|x+\lambda_iy|$, where the integral is one-dimensional and exact: smallest value 0 (rounding), reached for one term each. No counterexample, no proof.
