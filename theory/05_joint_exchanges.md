# 5. Kirchhoff's voltage law: joint exchanges that hold the binding lines

Second obstruction of [04_open.md](04_open.md) (§4.2), worked on 2026-12-23. Status: the statements below are proved here unless marked; nobody else has read them. A search (2026-12-23) found no earlier sampler built from simplex-tableau directions, which does not prove there is none.

**In short.** With the voltage law, pair exchanges really can be slow, and a formula says when (§5.3). The right moves are joint exchanges: one unit moves, the price-setting units compensate and hold the binding lines still. With them the voltage law, losses and hard walls cost nothing at low temperature
(Theorem 3, $n\log n$). For smooth walls a rule for the basis removes the network from the bound altogether (Theorem 6, §5.5), and a test on the extracted grids confirms it (§5.7). A partial result at any temperature (§5.6). Hard-walled steps in which a price-setting unit or a further line is itself close to a limit, which is common, are the subject of [06_near_degenerate.md](06_near_degenerate.md).

## 5.1 Setting

One step, weather and capacities fixed, no losses in the lines: outputs $g\in\mathbb R^N$ (gas units, shed load, stores at their momentary value of energy) with $\sum_ig_i$ fixed, flows $f=Pg+f^0$, cost $\sum c_ig_i$, limits $0\le g_i\le K_i$, $|f_l|\le F_l$. Law $\pi\propto e^{-\beta\Delta t\sum c_ig_i}$ on this polytope.
Write $\hat\beta=\beta\Delta t$ and

$$W=\{(z,Pz):\textstyle\sum z_i=0\}\subset\mathbb R^{N+E},\qquad n=\dim W=N-1 .$$

**Basis.** Take a vertex at which $r$ lines bind. Then $r+1$ units are strictly between their limits (the *price-setting* or marginal units), and the other $N-1-r$ units sit at a limit. *Nonbasic* coordinates $t_1,\dots,t_n\ge0$: the distances of those units from their limits and the slacks of the $r$ binding lines. *Basic* coordinates: the $r+1$ price-setting units and
the lines that do not bind. Every basic coordinate is a linear function of $t$,
$$x_b=x_b^*+\sum_ka_{bk}t_k ,\qquad\text{cost}=C^*+\sum_k\bar c_kt_k ,$$
with $\bar c_k$ the *reduced costs* (the price of a line, for its slack). This is the simplex tableau.

**Joint exchange $\rho_k$:** raise $t_k$ alone. If $k$ is a unit, it moves by 1 MW, the $r+1$ price-setting units compensate, and the $r$ binding lines keep their flow: at most $r+2$ units. If $k$ is a line, its flow is released and the price-setting units take the difference. These are elementary vectors of $W$ (§4.2), and the edges of the polytope at the vertex.

In a transport network the $r$ binding arcs cut the grid into price zones with one price-setting unit each. $\rho_k$ is then the pair exchange of $k$ with the price setter of its zone, or a loop flow, and $a_{bk}\in\{0,\pm1\}$. With the voltage law the price at a node is a mixture of the $r+1$ price setters' costs, and $\rho_k$ involves all of them.

## 5.2 What the papers give

| source | statement used |
|---|---|
| Ekbatani, Natura, Végh [2108.03616](https://arxiv.org/abs/2108.03616), Lemma 2.1 | every $z\in W$ is a sign-consistent sum of elementary vectors (at most $\dim W$ of them, by Carathéodory) |
| the same, Prop. 3.1 | *circuit imbalance* $\kappa_W$ = largest $\lvert a_{bk}\rvert$ over all bases; nonzero entries lie in $[1/\kappa_W,\kappa_W]$ |
| the same, Theorem 3.4 (Cederbaum) | $\kappa_W=1$ exactly for regular spaces; transport networks are regular |
| the same, §4 (Theorem 4.3, Tunçel) | approximating such measures within a polynomial factor is NP-hard |
| Anari et al. [2106.04105](https://arxiv.org/abs/2106.04105), Theorem 5 | fractionally log-concave laws: modified log-Sobolev inequality for walks that exchange several blocks at once |

*Circuit imbalance* turned out to be the wrong final quantity: it is a worst case over all bases and has no bound when the loadings of two lines are nearly parallel. What enters below are the entries $a_{bk}$ of one tableau, which can be computed. *Fractional log-concavity:* I found no way to verify it for the DC power flow; not pursued.

## 5.3 When pair exchanges are slow

**Proposition 1.** Pair $\{k,i\}$ is drawn with probability $p_{ki}$, exact draw along the line. Then for every unit $k$

$$\mathrm{gap}\ \le\ \frac1{\mathrm{Var}_\pi(g_k)}\sum_ip_{ki}\,\min\Big\{\frac1{\hat\beta^2(c_k-c_i)^2},\ \min_l\frac{F_l^2}{(P_{lk}-P_{li})^2},\ \frac{K_i^2}4\Big\}.$$

*Proof.* The gap is at most the Rayleigh quotient of $g_k$, and only pairs with $k$ move it: $\mathrm{gap}\le\sum_ip_{ki}\mathbb E[\mathrm{Var}(g_k\mid\text{line }ki)]/\mathrm{Var}(g_k)$ (01 §1.6). Along the line the density is $e^{-\hat\beta(c_k-c_i)g_k}$ on an interval. A truncated exponential has at most the variance of the full one, and any law on an interval of length $\ell$ at most
$\ell^2/4$; line $l$ allows $\ell\le2F_l/|P_{lk}-P_{li}|$. $\square$

It reads: $k$ is slow if its output ranges widely while every partner's exchange is stopped, by a price difference or by a narrow line. Two cases:

- **A sharp corner.** Near a vertex $g_k$ has the spread $1/(\hat\beta\bar c_k)$, but a pair sees the bare cost difference. *The slowdown is at least of the order (cost difference / reduced cost)²*, without limit as $\bar c_k\to0$, until the capacity stops it at $(\hat\betaK_k|c_k-c_i|)^2/12$. For a unit of 1 000 MW and 50 EUR/MWh, with $\beta_v=4\cdot10^{-5}$/EUR and 24 h, that is about 200.
- **Equal costs, narrow lines.** With equal costs the first term is void. What counts is the width of the line against the unit behind it: slowdown up to $(K_k|P_{lk}-P_{li}|/F_l)^2/12$. In the model gas units have only a few cost levels (fuel and CO₂ per vintage), so this may be the more frequent case; I have not examined which one occurs.

In a transport network the bound gives no slowdown in the first case, as long as every price setter is drawn as a partner: there $\bar c_k$ *is* the cost difference to one of them. With the voltage law $\bar c_k=c_k-\sum_b w_{kb}c_b$, which can vanish while every single difference is large.

*Exact check* (`scripts/check_corner.py`, 4 s): three units, one binding line, unit 3 at zero; draws to relax (1/gap):

| cost difference / reduced cost (two partners) | pairs | bound of Prop. 1 | pairs + joint exchange | the two directions $\rho_k$ alone |
|---|---|---|---|---|
| 2, 0.5 | 8.7 | 0.7 | 3.1 | 2.0 |
| 3, 2 | 33 | 8.3 | 3.7 | 2.0 |
| 5, 5 | 124 | 38 | 3.9 | 2.0 |
| 9, 11 | 479 | 146 | 4.0 | 2.0 |
| 17, 23 | 1 874 | 561 | 4.0 | 2.0 |

With several units many partners are available, and one of nearly equal loading and cost relaxes $k$. The proposition also holds for the total output of a group of units instead of $g_k$, and such collective modes are where I expect the slowness on the real grid.

## 5.4 Low temperature: $n\log n$ with the voltage law, losses and hard walls

Now any linear program, not only a power grid: minimise a linear cost over a polytope, $x^*$ a nondegenerate vertex and the unique optimum, tableau as above with $B$ basic coordinates. Let $\tau_k=1/(\hat\beta\bar c_k)$, and $d_b^+,d_b^->0$ the distances of $x_b^*$ from its two walls. With $a^\pm$ the positive and negative parts,
$$M_b^\pm=\sum_ka_{bk}^\pm\tau_k,\qquad V_b=\sum_ka_{bk}^2\tau_k^2,\qquad A_b=\max_k|a_{bk}|\tau_k .$$

**Theorem 3.** One step: $k$ uniformly from $1,\dots,n$, exact draw along $\rho_k$, all walls respected. Let $m=\lceil n\log(3n/\delta)\rceil$, $\ell=\log(3B(m+1)/\delta)$ and
$$d_b^\pm\ \ge\ M_b^\pm+\max\{2\sqrt{V_b\ell},\,4A_b\ell\}\qquad\text{for every basic }b. \tag{M}$$
Then after $m$ draws from $x^*$ the total variation distance to $\pi$ is at most $\delta$.

*Proof.* Let $\nu$ be the law with the walls of the basic coordinates removed: the $t_k$ are then independent, exponential with mean $\tau_k$, cut off at the other limit of $t_k$. Its Gibbs chain $Y$ redraws independent coordinates. Let $G$ be the event that all basic coordinates respect their walls; $\pi=\nu(\cdot\mid G)$.
*(1) Coupling.* The draw of the true chain $X$ is that of $Y$ conditioned on $G$. Propose $Y$'s draw, take it if it lies in $G$, otherwise draw $X$ from the conditioned law. So $X=Y$ as long as $Y$ stays in $G$.
*(2) $Y$ stays in $G$.* After any number of draws, $t_k$ is 0 or a fresh draw, independently over $k$ given the choices, hence below independent full exponentials $E_k$. So $x_b-x_b^*\le\sum_ka_{bk}^+E_k$. From $-\log(1-u)-u\le u^2$ for $0\le u\le\frac12$,
$\mathbb P(\sum_ka_{bk}^+E_k>M_b^++s)\le\exp(-\min\{s^2/4V_b,\,s/4A_b\})$, and under (M) this is at most $e^{-\ell}$; the lower wall likewise. Over $m$ draws and the final law $\nu$: at most $2B(m+1)e^{-\ell}=2\delta/3$ in all.
*(3) $Y$ is mixed* once every coordinate was drawn: fails with probability at most $n(1-1/n)^m\le\delta/3$.
Sum: $\lVert X_m-\pi\rVert\le\mathbb P(Y\text{ left }G)+\lVert Y_m-\nu\rVert+\nu(G^c)\le\delta$. $\square$

*What it says.*
- $n\log n$ draws, whatever the voltage law, proportional losses (they only change $a_{bk}$), the number of binding lines, the sharpness of the corner and the hardness of the walls. $\beta$ enters through (M) only, and helps: every nondegenerate program satisfies (M) once $\beta$ is large enough.
- The same corner can make pair exchanges arbitrarily slow (§5.3). So the obstruction is one of the *moves*, not of the target.
- Under (M) the law is close to a product, so one could draw the $t_k$ directly. The content is that the coordinates are right and that a Gibbs chain in them is safe, not that this regime is hard.
- It covers a whole year with storage, taken as one linear program: $n=O(TN)$, and $\rho_k$ then also reaches the price setters of other steps through the stores.

*What it does not say.* (M) must hold for **every** basic coordinate. At $\beta_v=4\cdot10^{-5}$/EUR and 24 h, $\tau_k\approx1040\,$MW$/(\bar c_k$ in EUR/MWh$)$: 0.35 MW for a wall of 3 000 EUR/MWh, 21 MW for 50, 208 MW for 5. For forty units at 50 EUR/MWh $M_b$ is about a gigawatt. Large units and strong lines have that margin, many do not, and over a
year of steps some violation is certain. Units whose cost is nearly that of the price setters are not at a limit at all; their law is flat over the whole range.

## 5.5 Any temperature: only the basic walls must be smooth

**Theorem 4** (corollary of Ascolani, Lavenant, Zanella, Theorem 3.2). Let $U=\sum_k\varphi_k(t_k)+\sum_b\psi_b(x_b^*+a_b\cdot t)$ with $\varphi_k-\frac{h_k}2t^2$ convex, hard walls allowed, and $\psi_b$ convex with $\psi_b''\le L_b$. Drawing uniformly among the $n$ directions $\rho_k$ contracts the relative entropy by $1-\lambda$ per draw with
$$\frac1\lambda\ \le\ n\Big(1+\max_k\frac1{h_k}\sum_bL_ba_{bk}^2\Big).$$

*Proof.* In the coordinates $t$ the moves are single coordinates. Take $U_0=\sum_b\psi_b+\sum_k\frac{h_k}2t_k^2$ and $U_k=\varphi_k-\frac{h_k}2t_k^2$. Then $U_0$ has coordinate smoothness $L_k=h_k+\sum_bL_ba_{bk}^2$ and is $\min_k(h_k/L_k)$-convex in $\sum L_kt_k^2$. Their Assumption B asks for finite convex $U_k$; hard walls are the limit of steep finite ones, the constant does not see them, and
the inequality passes to the limit by lower semicontinuity as in their §5. $\square$

- Against Theorem 1: of the $N+E$ walls all but those of the basic coordinates may be hard, and neither the voltage law nor losses matter. For the $B=E+1$ basic ones the condition number remains, about $10^5$ with real walls. The gain is one of kind, not yet of numbers.
- *Any* basis of $W$ may be used, not only the optimal one, and there is a best rule:

**Theorem 6 (choice of the basis).** Let every coordinate have a term $\varphi_i$ with $\varphi_i''\ge h_i>0$, the basic ones also $\varphi_b''\le\kappa h_b$. Measure each coordinate in its own width, $\tilde x_i=\sqrt{h_i}\,x_i$, and take a basis whose determinant in these units no exchange of one coordinate increases. Then all weighted tableau entries satisfy $|\tilde a_{bk}|\le1$ and
$$\frac1\lambda\ \le\ n\Big(1+\kappa\max_k\sum_b\tilde a_{bk}^2\Big)\ \le\ n(1+\kappa B).$$

*Proof.* Exchanging nonbasic $k$ for basic $b$ multiplies the determinant by $|\tilde a_{bk}|$ (Cramer), so at a local maximum none exceeds 1. In Theorem 4, $L_ba_{bk}^2/h_k\le\kappa\tilde a_{bk}^2$. $\square$

No network, no margin, no number of binding lines, no imbalance $\kappa_W$: in the smooth setting near-degenerate steps cost nothing. For a quadratic energy $\kappa=1$. The rule in words: *tight coordinates are moved one at a time, wide ones compensate*. It must be the volume: taking simply the tightest independent coordinates first gives nearly dependent bases (tried: $10^4$ to $10^6$ sweeps in the test of §5.7, with the templates' loops only).
Such a basis is found by a pivoted QR factorisation and a few exchanges. Drawing the basis at random, by volume, removes the factor $B$ (08, Prop. 5).

## 5.6 A bound without temperature and curvature, up to a geometric factor

§4.1 found that the entropy argument needs linear splittings and the walls need sign-consistent ones. For the *variance* the two can be reconciled, by walking from $x$ to $y$ along elementary vectors.

**Setting.** $\pi\propto e^{-\sum_i\varphi_i(x_i)}$ on $x^0+W$, $\varphi_i$ convex, $+\infty$ outside the limits. Cut $W$ into simplicial cones, each inside one orthant and generated by elementary vectors (possible: the cones $W\cap$ orthant have elementary vectors as edges and can be triangulated without new edges). Fix an order of the generators in each cone. For $y-x=\sum_m\alpha_mc_m$ in a cone $\sigma$ let
$z_m=x+\sum_{j\le m}\alpha_jc_j$, a path from $z_0=x$ to $z_n=y$. For independent $x,y\sim\pi$ let $\rho_m$ be the density of $z_m$ relative to $\pi$, and $\Gamma=\sup_{m,z}\rho_m(z)$.

**Proposition 2.** (i) All $z_m$ lie within the limits. (ii) With $E_cf$ the average of $f$ over the line through $z$ along $c$,
$$\mathrm{Var}_\pi f\ \le\ n\sum_c\mathbb E_\pi\big[M_c\,(f-E_cf)^2\big],\qquad\sum_cM_c=\sum_{m=1}^n(\rho_{m-1}+\rho_m)\le2n\Gamma ,$$
so the sampler that draws direction $c$ with probability $p_c\propto\sup_zM_c$ has $\mathrm{gap}\ge1/(nS)$ with $S=\sum_c\sup_zM_c$.

*Proof.* (i) All $c_j$ of a cone have the signs of $y-x$, so each coordinate moves monotonically from $x_i$ to $y_i$. (ii) $\mathrm{Var}f=\frac12\iint(f(y)-f(x))^2\pi\pi$. Write $f(y)-f(x)$ as the sum of its $n$ steps and use Cauchy–Schwarz. The two ends of step $m$ lie on one line along $c_m$, so the squared step is at most $2(f(z_{m-1})-E_{c_m}f)^2+2(f(z_m)-E_{c_m}f)^2$. For fixed $\sigma$ and
$m$ put $w=x+y-z_m$. The map $(x,y)\mapsto(z_m,w)$ is linear with $|\det|=1$ (it keeps $x+y$ and reflects $m$ coefficients of $y-x$), so the integral over $(x,y)$ becomes $\mathbb E_\pi[\,\cdot\,\rho_{\sigma,m}(z)]$ with $\rho_{\sigma,m}(z)=\frac1{\pi(z)}\int\pi(x)\pi(y)\,dw$. Collect the terms by direction: $M_c$ is the sum of $\rho_{\sigma,m-1}+\rho_{\sigma,m}$ over the
cones $\sigma$ in which $c$ is the $m$-th generator, and $\sum_\sigma\rho_{\sigma,m}=\rho_m$. $\square$

*Why it may be useful.* No smoothness, no curvature, no $\beta$, no condition number, no special form of $W$. Moreover each single cone contributes at most 1: $z_{m,i}$ and $w_i$ lie between $x_i$ and $y_i$ and have the same sum, so convexity gives $\pi(x)\pi(y)\le\pi(z_m)\pi(w)$ and $\rho_{\sigma,m}\le\int\pi(w)dw\le1$. What is left is $S$, i.e. how strongly the paths of different cones pile up and where.

*What is missing.*
- **Neither $\Gamma$ nor $S\ge2n$ is bounded from above.** For independent coordinates $\Gamma=1$, $S=2n$ (then the bound is $1/(2n^2)$ against the true $1/n$). Counting cones does not suffice: already for one energy balance, with sources matched to sinks in a fixed order, exponentially many cones can share a point $(z,w)$, although by 02 §2.1 that chain is fast. Test case for a better argument: this one.
- Cauchy–Schwarz over a path of $n$ steps loses a factor $n$: at best $n^2$ draws. That is a factor $N$ within one step (steps without storage are independent) and $TN$ for a year with storage.
- It sums over *all* elementary vectors, of which there are far too many; one would have to show that few of them suffice.

## 5.7 What it suggests for the sampler

**Basis exchanges.** For every step choose a basis by the rule of Theorem 6 (§5.5), from the widths of the units and lines in a pilot state or a prediction. It may adapt to the state if it is then held for a few sweeps; choosing it anew from the current dispatch at every draw changes the target (06 §6.3). Use the directions $\rho_k$ of that basis, next to the existing pairs. Each is a straight line, so the exact line draw applies as for
pairs. Adding directions with fixed probabilities never makes the target wrong, and a wrong prediction costs only efficiency. For steps between two bases use both; the gap is at least that of each set times its share of the draws.

- *Operations.* $\rho_k$ moves $r+2$ units and leaves the $r$ binding lines alone. Of the other lines only those whose slack is within reach need checking; (M) says what "within reach" is. At 76 nodes 2 to 13 of 130 lines are within 5 % of their limit in a step. Whether that keeps a sweep inside the scaling rule is not worked out; a dense update of all lines would not.
- *Relation to the cells of the ladder.* A response-shaped cell whose halo takes up the change is the same idea with the halo chosen by distance. Here it is chosen by price: the compensating units are those that are free to move.

**Test on the extracted grids** (`scripts/joint_check.py`, the quadratic proxy of 03 with *all* loops, dump held, 180 steps each; the basis of Theorem 6 from the proxy's widths). Sweeps of the slowest mode over the steps, and $\tau_{100}$ of the export over the AC lines and of the net export:

| moves per step | draws | 40 nodes: median / 90 % / max | lines, net | 76 nodes: median / 90 % / max | lines, net |
|---|---|---|---|---|---|
| $N$ pairs + every loop | $N+K$ | 3.8 / 10 / 5 600 | 3.1, 3.5 | 16 000 / > 10⁶ / > 10⁷ | 18, 7.7 |
| $4N$ pairs + every loop | $4N+K$ | 3.1 / 10 / 5 400 | 2.0, 1.4 | the same | 18, 4.9 |
| **joint exchanges**, basis from the same mean state | 46, 97 | **2.5 / 3.0 / 4** | 3.1, 2.5 | **3.5 / 5.9 / 10** | 2.4, 2.7 |
| the same, basis from one earlier state | 46, 97 | 3.0 / 5.1 / 11 | 3.5, 3.1 | 5.0 / 12 / 37 | 2.8, 3.3 |
| the same, bases from two earlier states | 92, 194 | 1.3 / 1.8 / 3 | 1.8, 1.6 | 1.7 / 2.5 / 16 | 1.4, 1.7 |
| one earlier state + $N$ pairs + loops | 86, 173 + $K$ | 1.3 / 1.9 / 6 | 1.6, 1.7 | 2.0 / 3.5 / 21 | 1.5, 1.9 |

- *Loops drawn one by one are not enough.* The links are wide (15 GW), the lines they cross can be tight (a few MW): only combinations that leave the tight lines alone move far. The basis finds them. More pairs do not help.
- *A joint exchange is mostly a pair with the right partner*, 90 % of the gas moves shift 2 units; the DC links re-route to hold the tight lines. The basis holds 3 lines and 4 links at 40 nodes, 15 and 9 at 76.
- *One predicted basis is somewhat fragile*, two, or one with pairs, are not. (At 40 nodes the earlier state is one of the five that make up the mean, which flatters the prediction; at 76 one of many.)
- *The margin (M) is indeed not there*: in the median step 30 (40 nodes) and 57 (76 nodes) of the 81 and 136 compensating coordinates can be carried to a limit by the others, 1 and 2 of them gas units. What the proxy confirms is Theorem 6, not Theorem 3.
- *It does not solve the cost in operations*: a gas move changes the flow on 72 of 130 lines by more than 1 % (54 of 79 at 40 nodes). As built here it is as dense as a pair over the whole grid.
- With the dump as a second kind of unit, and as a definition ready to build: [07_dump_exchange.md](07_dump_exchange.md).
- Limits: a quadratic proxy, one step at a time, no storage; a prediction, not a measurement.

## 5.8 Open

1. **Near-degenerate steps**, where (M) fails: worked on in [06_near_degenerate.md](06_near_degenerate.md). One critical wall is solved if all units press on it; in general the simplex basis can lose a factor $n$.
2. **Flat directions**: units with nearly equal costs. Without lines solved in 06 (Theorem 5, case ii); cut by several lines open.
3. $S$ for one energy balance.
4. Joint exchanges whose compensating units and lines stay local, without losing the bound of Theorem 6.
