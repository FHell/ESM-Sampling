# 44. The proof: what is claimed, what is proved, what is missing
*Begun 1 January 2027, 13:22; §44.5 added 16:57, §44.6 17:05; **refereed 17:12 ([reviews/24](reviews/24_own_walls.md)) and repaired 17:15.** The user: "Mathematically proving the sampler is also a goal." One place for the whole chain of argument; the pieces are in the notes named. Status of every line is given. The repairs themselves, §44.6 and what is marked "new" have not been seen by a referee.*

**In short.** There are two samplers and they need different proofs.
- **For the study of places** ([43](43_places.md) §43.4) the systems are drawn *independently*: hidden costs at random, then the best system for them. There is no mixing to prove. What has to be proved is that each computed system is what it claims to be, and that is complete: **Theorem 168**, for every sector, the voltage law, losses and limits over the year, with a certificate for each single system.
- **For the sampler of the dispatch** (rounds at fixed capacities) exactness is proved for every model (Theorem 30). *Speed:* **crowding does not grow with the grid or the year** (§44.5, **Theorem 170, Corollary 171**), for links with any losses or conversion, units, and any number of stores that can charge. Hence, for the narrower class of 31 §31.36 (one store a node, links without losses) **the number of rounds from a warm start grows only with the logarithm of the size** (**Theorem 169**), if the functions involved are smooth up to the walls, which is assumed there. From a cold start the bound is useless, of the order $(NT)^2$.
- *Missing:* the strict voltage law; reservoirs without pumps; **the form of the density that runs** (no charging and releasing at once, *with a price on the dump*), which is not log-concave; with a free dump it is, and the bound on crowding holds (Corollary 171 b). *The sector model has charging and releasing as separate variables, as PyPSA does: there a price on the dump does no harm.* And constants of a useful size: they are astronomical.
- **For the law of capacities** (§44.5, **Theorem 173**): with exact forces the continuous dynamics relaxes in a time without the number of capacities, for models in which more capacity never hurts, any sectors and the voltage law included, *if every capacity has a ceiling, or what links its place to others has one* (review 25). Not the chain as it runs.
- *Drawing one variable at a time* (**Theorem 172**): a bounded number of sweeps from a warm start, with a constant of the same kind, for grids without stores, or with stores whose power limit gives way at a price.

## 44.1 What each proof is for
| question | needs | state |
|---|---|---|
| what each computed system costs more than the best | Theorem 168 (1), (3) | proved here |
| in what share of the draws a place has at least $a>0$ | Theorem 168 (2), (5) | proved as an interval; its width needs a second solve per statement and draw |
| who steps in, what a refusal costs | 43, Prop. 167 (3), with finite surcharges | proved up to $\varepsilon$ per solve |
| prices, scarce hours, spread of the dispatch at a given system | Theorem 30 (exact), Theorem 169 (speed) | exact: proved; speed: growth only, for a class without voltage law (§44.3, §44.5) |
| the law of capacities at a slack $W$ (H112, X84) | a bound for the chain's held forces and step | with exact forces in continuous time: Theorem 173; as it runs: measured only (27, 34) |

## 44.2 Systems with a certificate
**Setting.** $\Phi(\kappa)=K\cdot\kappa+Q(\kappa)$, $Q$ the least cost of operating the capacities $\kappa$: a linear program with any sectors, networks, stores and limits over the year, feasible for every $\kappa\ge0$ (load can be shed, at a price) and bounded below. Every $K_i>0$. Then $\Phi$ is convex and continuous. Hidden costs $\xi$: random with a density, $\xi_i\ge-\frac12K_i$. $F(\xi)=\min_\kappa[\Phi(\kappa)+\xi\cdot\kappa]$. For draws $\xi^1,\dots,\xi^n$, independent, a solver returns $\hat\kappa^j$ and prices that prove
$$\Phi(\hat\kappa^j)+\xi^j\cdot\hat\kappa^j\ \le\ F(\xi^j)+\varepsilon .$$
Any prices give such a bound, also from a solver stopped early, after they have been scaled so that no capacity without a ceiling earns more than it costs (16, Prop. 15 and the points after it). Distances in money: $|\kappa-\kappa'|_K=\sum_iK_i|\kappa_i-\kappa_i'|$.

**Theorem 168.** *(0) For almost every $\xi$ the best system $\kappa(\xi)$ is unique.*
*(1) For every $\lambda>0$ and every $j$ there are hidden costs $\xi'$ and a system $\kappa'$ with*
$$|\kappa'-\hat\kappa^j|_K\le\lambda,\qquad|\xi'_i-\xi^j_i|\le\frac\varepsilon\lambda K_i\ \text{ for all }i,\qquad\kappa'\ \text{exactly optimal for}\ \xi' .$$
*(2) For $J$ statements about systems ("at least $a$ stands at place $i$"), with probability $1-p$ all $J$ counted shares are within $\sqrt{\ln(2J/p)/2n}$ of the probabilities for a computed system.*
*(3) The true cost of $\hat\kappa^j$ exceeds the optimum by at most $\xi^j\cdot(\kappa^*-\hat\kappa^j)+\varepsilon$, $\kappa^*$ the optimum without hidden costs.*
*(5, new) Call a draw decided for a statement if the proved lower bound of the cost of all systems on one side lies above the proved cost of a system on the other. If $y$ of $n$ draws are decided for "yes" and $o$ for "no", then with probability $1-p$, for all $J$ statements, the probability that the* best *system says yes lies between $\frac yn-\delta$ and $1-\frac on+\delta$, $\delta=\sqrt{\ln(4J/p)/2n}$.*
*(4) With exact linear solves a draw costs $O\big(\sqrt m\,\ln\frac{mC}{\varepsilon}\big)$ Newton steps, $m$ the number of limits, $C$ the scale of the costs.*

*Proof.* (0) $F$ is concave and finite, so differentiable almost everywhere (Rademacher), and at such points the minimiser is unique, since every minimiser is a supergradient. (1) The assumption says $-\xi^j\in\partial_\varepsilon\Phi(\hat\kappa^j)$. The theorem of Brøndsted and Rockafellar (1965), for the norm $|\cdot|_K$, whose dual is $\max_i|\xi_i|/K_i$, gives $\kappa'$ and $-\xi'\in\partial\Phi(\kappa')$ with these distances. (2) Hoeffding for each statement, and the sum over all. (5) "Decided for yes" implies that the best system says yes, and is a function of $\xi$; Hoeffding for both counts. (3) As 43, Prop. 167 (2). (4) Path following (Nesterov and Nemirovskii 1994; for the centre used here 16 §16.1). $\square$

- *In words:* every computed system is, up to $\lambda$ of misplaced capital, **the best possible system for hidden costs that differ a little from the drawn ones.** Nothing has to be assumed about flat directions, which usually make the distance to the optimum impossible to bound.
- *What does not appear:* mixing, warm starts, crowding, the shape of the grid, the temperature of the capacities. The number of places enters only through the work of a solve and a logarithm in (2).
- *How good must a solve be?* (Corrected by the referee.) The costs move by $\frac\varepsilon\lambda$ **of the capital cost**, and the hidden costs are only 10 to 20 % of that. Europe's capital is some 51 bn EUR a year. With $\lambda=1$ bn, $\varepsilon=20$ M EUR means 2 % of the capital cost, a tenth to a fifth of the hidden costs; for 2 % of the hidden costs it takes **$\varepsilon=2$ to 4 M EUR**, 0.005 % of the cost. Today's centre at 40 nodes proves 92 M EUR ($NT/\beta$) plus the slack of the capacities. So the last step has to run some 25 to 50 times colder than the sampler, all at one temperature (16, 28), or the centre is finished by a step to the corner.
- *Shares need more than small $\varepsilon$.* Two technologies with equal costs in the mean at 400 places differ by some 50 M EUR from draw to draw: at $\varepsilon=20$ M EUR 31 % of the draws are undecided, at 3 M EUR 5 % (referee). So for every statement that is published: (5), a second solve per draw with the statement turned round.
- *Limits of (5) (review 25):* "something stands here" can never be decided for "no", since the least cost over $\kappa_i>0$ is the optimum itself: a threshold $a>0$ is needed. Both sides have to be convex ("at least $a$", "at most $a$", sums; "at one of two places" is split). The $J$ statements are fixed before the draws are seen, or $J$ counts all that were looked at.
- *Weak point of (1):* $\lambda$ is a sum over Europe. It does not exclude that all of it sits at one place. A statement about one place should be checked by asking for it: a surcharge there (43, Prop. 167 (3)).
- *How many draws?* For one share 100 draws give ± 10 points (two standard errors), 400 give ± 5. For all of 40 000 statements at once, with $p=0.05$: ± 27 points at 100 draws, ± 13 at 400.
- *Two halves of a place with the same $\xi$* share a best system in many ways; (0) needs a density of all $\xi_i$ together.
- *Not covered:* impedances that follow the capacity of a line (13), whole units, start-up costs: $\Phi$ is then not convex.
- *The price of the proof:* these are best systems for random costs, not draws from a law at a temperature. They sit at corners: a place has nothing, or all its room, or what a limit elsewhere leaves. For a share per place that is what one wants to know.

## 44.3 The rounds: one theorem from the pieces
**Setting.** The grids of 31 §31.36: links with limits and no losses, units, at every node shedding at a positive price, dump, and one store that can charge, $E\ge3$ steps of full power; linear costs, *charging and releasing at once allowed* ("with burning"); fixed capacities; a cyclic year of more than twice $\frac{8E}{\eta m}$ steps (hourly: stores up to some 500 hours of power). Functions smooth up to the walls, as assumed in 31. $\pi$ the flat law at $\beta$. Every limit has a variable. Every $q$-th round is *plain* ($\alpha=0$, all variables drawn anew, exact solve); in between any steps that leave $\pi$ invariant, such as rounds with reflections, unfinished solves with their test, shifts, pairs.

**Theorem 169.** *Start with a density of at most $B$ relative to $\pi$. Let $k\ge c_0\ln\frac{mBR}\delta$ and*
$$R\ \ge\ (1+c_*k)\,\ln\frac{2\sqrt B}\delta ,\qquad \frac\lambda2\le c_*\le\big(\sqrt A+B\sqrt{C_K\lambda}\,\big)^2 .$$
*Then after $R$ plain rounds the law of the state is within $\delta$ of $\pi$ in total variation. $\lambda$ is the largest eigenvalue of $\mathrm{Cov}(u_a/\bar u_a)$ over all limits. $A$, $B$ ($B=B'+\max\bar u/u_0$ of 31) come from local data and contain neither the number of nodes nor of steps; $C_K$ is at most of the order of $\ln(NT)$.*
*Proof.* *One plain round with an exact draw* contracts the standard deviation of every function by $\frac{c_*J}{1+c_*J}$, $J\le k$ (22, Theorem 16 (2)); steps that leave $\pi$ invariant do not increase it. After $R$ plain rounds the distance is at most $\frac12\sqrt{B}\,\big(\tfrac{c_*k}{1+c_*k}\big)^R\le\frac\delta2$ for the chain with exact draws. *The real round:* a density of at most $B$ relative to $\pi$ stays so under every step that leaves $\pi$ invariant, so Theorem 16 (3) applies to each plain round and costs at most $\frac\delta{2R}$ with a suitable $c_0$. Together $\delta$. The bounds on $c_*$: 31, Theorem 96. $\square$

So up to logarithms and local constants **the number of rounds grows with the grid and the year only if $\lambda$ does, and then it must.** *By §44.5 it does not, and $C_K$ is not needed either. All this from a warm start: cold, $\ln B$ is of the order $NT$.*

**What is known about $\lambda$:**
| part | bound | status |
|---|---|---|
| units, shedding, dump, all networks without losses | at most 2 per limit used | proved (Theorem 98) |
| the same with losses and conversion | the same on trees; rings open, 18 million exact cases without a violation | Theorem 104, not refereed |
| links and stores, no losses | the number of near limits an extra MWh passes on its way | proved (Theorem 103) |
| links, units, stores that can charge, with losses and conversion | a number of local data (useless in size), for every number of nodes and steps | **Corollary 171**, refereed |
| voltage law; reservoirs without pumps | – | **open** |
| measured on the real grids | 2 to 3.5 without levels, 3 to 6 with, from 40 to 1 730 nodes; reservoirs about 220 each | 31 §31.39 |

**What separates Theorem 169 from the sampler as it runs:**
| | in the theorem | in use | gap |
|---|---|---|---|
| **charging and releasing at once** | allowed | not allowed, and the dump costs 5 EUR/MWh: a factor $e^{a|d|}$, $a>0$, not log-concave | open; *with a free dump* the crowding is bounded (Cor. 171 b), the fields of 31 would have to be redone |
| start | warm, $\ln B$ small | the end of the preparation | cold: closed for a neighbouring law by building it up balance by balance, $NT$ times a power of the logarithm (Theorem 182, §44.7), *with another sampler, single draws; as a start for these rounds it would not do*; otherwise a bound of the order $(NT)^2$ |
| smooth up to the walls | assumed | – | shown for simple polytopes (review 15); the general case by moving the bounds a little, to be written out |
| losses and conversion in links, short stores | not in Theorem 93, in Corollary 171 | in | open for the rounds, probably only work |
| $k$ | $c_0\approx256$ times a logarithm | 32 to 50 | the theorem's numbers are useless, only growth is proved |
| voltage law | not in | in | Theorem 94: with the size of groups of full lines, not bounded over all states |
| reservoirs without pumps | not in | in | open |
| several stores at a node | not in Theorem 93, in Corollary 171 | in | open for the rounds, probably only work |
| solves | exact in the plain rounds | stopped early, with the test | Prop. 50: costs a factor 2 at an absolute error of one over the logarithm of the rounds; for a fixed polynomial, not for conjugate gradients |
| implied limits without a variable | not in | in some runs | Theorem 47, Prop. 49 |
| capacities | fixed | moving | Theorem 173 for exact forces; held forces open |

## 44.4 Order of work on the proof
1. ~~Referee for 43 §43.4, Lemmas 164, 165, Theorems 168 to 173.~~ *Done, review 24.* **New first point: a log-concave density in all new models.** Either charging and releasing are two variables (then any price on the dump is allowed; the reader of the sector model does this), or they are netted and the dump is free. *(Corrected 17:30: I had asked for a free dump in the sector model. Not needed, and wrong at the balance of CO₂ in the air, where a free dump would remove emissions for nothing.)* And every balance needs both ways out at a finite price, which also holds every price between the two.
2. **Theorem 168 in use:** X85 gets the certificate as a number per draw; the rung S1 of 43 is its first test with all sectors.
3. ~~The way of an MWh: is there a family of grids with bounded local data on which $\lambda$ grows?~~ *Answered in §44.5: no, for grids without the voltage law.*
4. **Voltage law:** a local move that brings a line to its limit. It is missing when the lines around are full over long distances.
5. Reservoirs without pumps.
6. The chain of capacities with held forces.
7. Constants: from "does not grow" to a number that means something. *Better moves alone cannot do it:* the inequality for $\partial_j\phi$ alone is really exponential (referee: $10^6$ on a square). What is thrown away is the curvature of the kinks, $\mathbb E\nabla\phi^\top V''\nabla\phi$: where a unit sets the price, it pays. The way length (Theorem 103) and the measured $\lambda$ of 3 to 6 say that the truth is small.

## 44.5 A wall of its own for every variable: crowding is bounded
*1 January 2027, afternoon, written down 16:57. Question 3 above. Refereed (review 24), repaired 17:15.*

**The idea.** Let $u$ be any function of the state, and $\phi$ the solution of $-L\phi=u-\mathbb Eu$, the potential of the flow that evens $u$ out. Nothing flows through a wall. So at a wall that belongs to one variable $j$ alone, $\partial_j\phi=0$. If from *every* state a local move of bounded cost leads to that wall, $\partial_j\phi$ cannot be large anywhere unless its derivatives are, and for a convex law these are paid by the variance itself. Each variable pays from its own row of the Hessian, so nothing adds up over the grid.

**Theorem 170.** *$P\subset\mathbb R^n$ a bounded convex polytope, $V$ convex on $P$ (it may grow without limit at a wall), $\mu\propto e^{-V}$. For every coordinate $j$ let there be a target $z^j$ and weights $a^j\in[0,1]^n$, $a^j_j=1$, $a^j_s<1$ for $s\ne j$, such that for every $x\in P$ the point $x'$ with $x'_s=(1-a^j_s)x_s+a^j_sz^j_s$ lies in $P$, on a face with normal $\pm e_j$. Put $D_j^2=\sup_x\sum_s(a^j_s)^2(z^j_s-x_s)^2$ and $\Delta_j=\sup\,[V(x_\theta)-V(x)]$ over $x$ and the points $x_\theta$ between $x$ and $x'$. Then for every $u$*
$$\mathrm{Var}(u)\ \le\ \sum_jC_j\,\mathbb E(\partial_ju)^2,\qquad C_j=4D_j^2\,e^{\Delta_j}\prod_{s\ne j}\frac1{1-a^j_s}.$$
*A further coordinate $m\ge0$ that appears only as a cost $b\,m$ may be added, with $C=4/b^2$.*

*Proof.* Let $V$ be smooth: else take $V_k(x)=\inf_yV(y)+k|x-y|$, which is convex, rises to $V$ and keeps every $\Delta_j$ because $S_\theta$ brings points closer together; smooth it; then $k\to\infty$. Let $\phi$ solve $-L\phi=u-\mathbb Eu$, $L=\Delta-\nabla V\cdot\nabla$, no flow through the walls. Then $\phi\in H^2$ ($P$ is convex; Grisvard), $\mathrm{Var}u=\mathbb E\nabla u\cdot\nabla\phi$, and by Bochner's formula, where a convex domain and a convex $V$ contribute with the right sign, $\mathbb E\|\nabla^2\phi\|^2\le\mathbb E(L\phi)^2=\mathrm{Var}u$.
Let $f=\partial_j\phi$, zero on the faces with normal $e_j$, and $S_\theta x=x+\theta a\circ(z-x)$. $S_1x$ is such a face point, $S_\theta x\in P$ by convexity, so
$$f(x)=-\int_0^1\sum_sa_s(z_s-x_s)\,\partial_sf(S_\theta x)\,d\theta .$$
By Minkowski $\|f\|\le\int_0^1D_j\,\big\|\,|\nabla f|\circ S_\theta\big\|\,d\theta$. $S_\theta$ shrinks each coordinate by $1-\theta a_s$ and raises $V$ by at most $\Delta_j$: $\big\|\,|\nabla f|\circ S_\theta\big\|^2\le e^{\Delta_j}\prod_s(1-\theta a_s)^{-1}\,\mathbb E|\nabla f|^2$, where the product is at most $(1-\theta)^{-1}\prod_{s\ne j}(1-a_s)^{-1}$. Since $\int_0^1(1-\theta)^{-1/2}d\theta=2$,
$$\mathbb E(\partial_j\phi)^2\le C_j\,\mathbb E\sum_s(\partial_s\partial_j\phi)^2 .$$
Oblique faces that meet the wall do no harm: $S_1$ maps $P$ one to one in the other coordinates, so their edges are hit with probability 0. Summed: $\sum_j\mathbb E(\partial_j\phi)^2/C_j\le\mathbb E\|\nabla^2\phi\|^2\le\mathrm{Var}u$. Hence $\mathrm{Var}u=\sum_j\mathbb E\,\partial_ju\,\partial_j\phi\le\big(\sum_jC_j\mathbb E(\partial_ju)^2\big)^{1/2}(\mathrm{Var}u)^{1/2}$. An $m$ with its own law $e^{-bm}$: $\mathrm{Var}u\le\mathbb E\mathrm{Var}_mu+\mathbb E\mathrm{Var}_{\rm rest}u$. $\square$

**Corollary 171 (grids over a year).** *Nodes and steps in any number. Units; links with limits, any losses, gains or conversion, any number of ends; at every node and step shedding at a price $p$ and a dump, free or at a price $q$; at every node any number of stores that can charge: charge $0\le h\le\bar h$, release $0\le r\le\bar r$, level $0\le x\le E$, $r=\eta^2h-\eta(x_t-x_{t-1})$, $E\ge P=\min(\eta\bar h,\frac{\bar r}\eta)$; the first and last level equal or free; linear costs; any load and weather; no voltage law. Then Theorem 170 holds with constants from local data: widths, prices, $\beta$, and for stores the hours $E/P$ and the ratio of charging to releasing power. So the crowding number $\lambda$ has a bound that knows neither the number of nodes nor of steps.*

*Proof.* *Shedding and dump.* $s$, $d$ at a node and step, $z=s-d$ the lack there, given by the other variables. Take $m=\min(s,d)$ in place of $s$: $s=m+z^+$, $d=m+z^-$. This keeps volume, $m\ge0$ is free with cost $\beta(p+q)m$, and $V=\beta(\text{costs}+(p+q)m+pz^++qz^-)$ is convex, since $z$ is linear. (Below for $q=0$; else read $\max(p,q)$ for $p$.) What is left are the limits of units, links and stores.
*Units and links* go to a wall alone, all other weights 0: $C=4w^2e^{\Delta}$, $w$ the width, $\Delta\le\beta\hat p\,w$ times the number of ends (with the gains).
*A level $x_t$ goes to $E$:* $\varepsilon=\frac P{8E}$, $a_s=(1+\varepsilon)^{-|s-t|}$, $z_s=\max(\frac E2,E-\frac P4|s-t|)$; the charge of step $s$ has the same weight $a_s$ and the target $\tilde h=\frac12\min(\bar h,\frac{\bar r}{\eta^2})$, only at $t$ the weight $1-\frac P{8\eta\bar h}$. The new release is $(1-a_s)r_s+a_sR_s$, where
$$R_s=\eta^2\tilde h-\eta(z_s-z_{s-1})-\eta\frac{a_s-a_{s-1}}{a_s}(z_{s-1}-x_{s-1}),\qquad\eta^2\tilde h=\tfrac12\eta P .$$
The second term is at most $\frac14\eta P$, the third at most $\eta\varepsilon E=\frac18\eta P$, and the smaller weight at $t$ adds at most $\eta^2\bar h\frac P{8\eta\bar h}=\frac18\eta P$. So $0\le R_s\le\eta P\le\bar r$. Levels and charges lie between two allowed values.
*A charge $h_t$ goes to 0:* $\varepsilon=\frac P{4E}$, levels with weight $\kappa(1+\varepsilon)^{-\mathrm{dist}}$, $\kappa=1-\frac P{4\eta\bar h+P}$, distance 0 for $t-1$ and $t$, target $\frac E2$, only $\frac E2-\frac P4$ at $t$; other charges as before. At $t$ the release is $-\eta(1-\kappa)(x_t-x_{t-1})+\frac14\kappa\eta P\ge-\eta(1-\kappa)\eta\bar h+\frac14\kappa\eta P=0$. At $t+1$ the two terms are at most $\frac14$ and $\frac3{16}$ of $\eta P$, elsewhere $\frac18$.
*Costs and constants.* Charge and release of step $s$ change by at most $a_s\bar h$ and $a_s\bar r$, so $\Delta\le\beta p(\bar h+\bar r)(1+\frac{16E}P)$; (a price on charging, releasing or the level is added to $p$); $D_j^2\le\sum_sa_s^2(E^2+\bar h^2)$; the product over the weights is a number of $E/P$ and $\eta\bar h/P$. *$\lambda$:* put $u=\sum_av_au_a/\bar u_a$ into Theorem 170; each variable enters a bounded number of limits. *Mean rooms from below* (referee, for the whole class): if $S_\theta$ raises $u_a$ to at least $c$ from every state, then $P(u_a\ge c)\ge\mu(S_\theta P)\ge e^{-\Delta}\prod_s(1-\theta a_s)$. Units and links go half-way; one move with weights $\frac12(1+\frac P{8E})^{-|s-t|}$ towards $\frac E2$ and $\tilde h$ opens all six limits of a store at $t$; shedding and dump are at least $m$, mean $\frac1{\beta p}$. $\square$

**Corollary 171 b (no charging and releasing at once, free dump; new).** *The same if a store is described by its level alone: the bus gives $w(\Delta)=\max(\frac\Delta\eta,\eta\Delta)$ for a change $\Delta=x_t-x_{t-1}$, $-\frac{\bar r}\eta\le\Delta\le\eta\bar h$.*
*Proof.* $w$ is convex, so the lack $z=\text{load}-\sum g-\sum f+\sum w$ is convex in all variables together, and with $s=m+z^+$, $d=m+z^-$ the law is $e^{-\beta(\ldots+pm+pz^+)}$, convex. The move of a level to $E$ is the one above without charges: the new change is $(1-a_s)\Delta_s$ plus $a_s$ times something of size at most $\frac38P$, inside its limits. *Mean rooms (review 25):* with $a_s=\frac12(1+\frac P{8E})^{-|s-t|}$ towards $\frac E2$ the new change is half the old one plus at most $\frac P{16}$, so both power limits keep at least $\frac7{16}P$. $\square$
*With a price $c>0$ on the dump* $cz^-$ is added, which is not convex in the level: that is the factor $e^{a|d|}$ of the density that runs.

**What follows for the rounds (Theorem 169 without $\lambda$).** In 31, Prop. 69, the inequality for all functions enters at one place only: $\mathrm{Var}u\le S(AX+B\,\mathbb E\Gamma)$, $S=C_K\kappa\lambda$ by way of the constant of Kannan, Lovász and Simonovits. Theorem 170 gives the same with a local $S$: back in the variable $s$, $\mathrm{Var}u\le\mathbb E\,\nabla u^\top D\,\nabla u$ with $D$ diagonal and local ($D_j=(q_j+1)C_j$ for a variable that enters $q_j$ balances, $D_s=\frac4{(\beta p)^2}+\sum_j(q_j+1)C_jc_{sj}^2$, $c_{sj}$ the coefficient of $j$ in the balance), and $\nabla u=\sum_bc_b\sqrt{h_b}n_b$ with $\sum c_b^2\le\sum p_b^2$, so $S=\|D^{1/2}\sum_bh_bn_bn_b^\top D^{1/2}\|$, a matrix with a bounded number of local entries per row. Hence, **for the grids of 31 §31.36:**
$$c_*\le\big(\sqrt A+B\sqrt S\,\big)^2\ \text{ with local numbers only},\qquad R=\mathcal O\Big(\ln\frac{NT\,B}\delta\;\ln\frac B\delta\Big)\ \text{plain rounds from a start of density at most }B .$$

**Theorem 172 (one variable at a time).** *Let $P$ be a box, half-lines allowed where $C_j$ is finite, $V$ convex with $|\partial_jV|\le L_j$, $C_j$ that of Theorem 170. Then $\mathrm{Var}(u)\le\sum_jK_j\,\mathbb E\,\mathrm{Var}_j(u)$, $K_j=2(1+L_j^2C_j)$, $\mathrm{Var}_j$ the variance over coordinate $j$ with all others held.*
*Proof.* $\phi$ as above, $g_j=\partial_j\phi$. Since $g_j$ is zero at both walls of $j$, $-\partial_jg_j+V_jg_j$ has mean 0 over coordinate $j$. So $\mathrm{Var}u=\mathbb Eu(-L\phi)=\sum_j\mathbb E(u-\mathbb E_ju)(-\partial_jg_j+V_jg_j)$, and $\mathbb E(-\partial_jg_j+V_jg_j)^2\le2(1+L_j^2C_j)\,\mathbb E\sum_s(\partial_sg_j)^2$. Cauchy and Schwarz over $j$, and Bochner. $\square$
- So drawing random single variables from their exact conditional law forgets the start after a number of *sweeps* that does not depend on the size: work proportional to $NT$ per independent state, $NT\ln$ for an accuracy $\delta$ from a warm start. For this class that is the scaling the project asked for, proved, **from a warm start and with a factor like $e^{\beta pw}$.** A draw costs $\mathcal O(1)$: an exponential law in pieces. The variables drawn are outputs, flows and $m$, *with shedding and dump following*; holding the shedding while an output is drawn is another chain.
- It holds for units and links of any shape of the network. Stores are in if their power limit gives way at a price (then levels and charges form a box). With hard power limits the walls of neighbouring levels are coupled, and a single level can be stuck: open.
- *Starting cold* ($\ln B\propto NT$) the bound needs $NT$ times as many draws. §44.7 removes that by building the law up balance by balance.

**Theorem 173 (the law of capacities; repaired).** *(a) $\rho(\kappa)\propto e^{-\beta_kK\cdot\kappa}Z(\kappa)^r$ on $\prod[0,\bar\kappa_i]$, $r>0$, $Z$ the sum over all dispatches of a linear model with log-concave density at capacities $\kappa$. Let raising $\kappa_i$ to its ceiling, from every $\kappa$ and all else held, raise $-r\log Z$ by at most $\delta_i\ge0$. Then $\mathrm{Var}(u)\le\sum_iC_i\mathbb E(\partial_iu)^2$ with $C_i=4\bar\kappa_i^2e^{\beta_kK_i\bar\kappa_i+\delta_i}$. If more capacity only relaxes limits and any excess is free, $\delta_i=0$. The same for $e^{-\beta_k\Phi}$.*
*(b, new) For $e^{-\beta_k\Phi}$ a capacity without a ceiling may have instead: least cost $Q$ falls by at most $R_i$ per MW, and not at all beyond $\kappa_i^\circ$, the most its place can use* whatever the other capacities are. *Then $C_i=4\big(\kappa_i^\circ+\frac1{\beta_kK_i}\big)^2e^{\beta_kR_i\kappa_i^\circ}$.*
*Proof.* (a) $\log Z$ is concave (Prékopa). Moving $\kappa_i$ alone to $\bar\kappa_i$ costs at most $\beta_kK_i\bar\kappa_i+\delta_i$; Theorem 170 with all other weights 0. (b) $f=\partial_i\phi$ vanishes at $\kappa_i=0$. All else held, $W=\beta_k\Phi$ is convex in $\kappa_i$ with slopes of at least $-\beta_kR_i$, and exactly $\beta_kK_i$ beyond $\kappa_i^\circ$. Muckenhoupt: $\int f^2e^{-W}\le4B\int f'^2e^{-W}$, $B=\sup_r\int_r^\infty e^{-W}\int_0^re^W\le(\kappa_i^\circ+\frac1{\beta_kK_i})^2e^{\beta_kR_i\kappa_i^\circ}$, since for $q\le r\le s$ $W(q)-W(s)\le\beta_kR_i\kappa_i^\circ$, less $\beta_kK_i(s-\kappa_i^\circ)$ beyond $\kappa_i^\circ$ (half the earlier exponent, review 25). The domain is unbounded: a wall at $\kappa_i=N$, where $f=0$ too, then $N\to\infty$. This replaces the integral along $S_\theta$. $\square$
- *"Any linear model" was wrong* (referee): with must-run output and a price on the excess, more capacity can cost. Converters in a ring at full load push each other along, and a bound without $\delta_i$ fails from 48 of them on. For wind with a paid dump $\delta_i$ is $\beta_k$ times dump price times full-load hours, some 8 % on top of $K_i$.
- So the *continuous* dynamics with exact forces, each capacity in units of its ceiling or of $\kappa_i^\circ$, relaxes in a time without the number of capacities, when the grid grows at fixed local data. **That covers (b) only if everything that links a place to others has a ceiling (review 25):** beside lines or pipes without one, $\kappa_i^\circ$ is what the whole grid can take (a cheap unit in the middle of a star of $n$ places: $n$), and for a store beside a charger without one it grows with the length of the year. So for gas, batteries and hydrogen in general it is *not* shown. That is a gap in the argument, not a sign that the dynamics is slow. With a fixed slack and ever finer maps it stays for kinds with a ceiling (there $\beta_k\bar\kappa_i$ is constant). This answers an earlier question of the user (can the capacity step be studied for its mixing?) for the law itself. Steps of finite size and momentum are not covered.
- The exponent is large: $e^{40}$ for a place whose ceiling costs 1 bn a year.
- *Limits on capacities together* (volume of lines): not covered; as a price per MWkm they are.
- (b) for the law with $Z^r$ needs $rT<1$ (here 0.09), because $Z$ vanishes like $\kappa_i^T$ at 0; not written out.

**Not covered.** *(0)* The density that runs (dump at a price); a cold start; standing losses, inflow into a store, charging that is not available at every step, a given first level (the last four probably only need gentler slopes). *(a) Voltage law in the dispatch:* angles have no wall of their own; only differences of $\partial\phi$ vanish at a full line, and there is no local move to a line's limit when the lines around are full over long distances. Theorem 94 with its condition stays. *(b) Reservoirs without pumps:* the move to "full" must wait for the inflow, so the constant grows with the longest dry spell. Not written out. *(c) Numbers:* $\beta p$ is 11 per MW, so $e^{\beta pw}$ is beyond all use. Only the absence of growth is proved.

**Checks** (`scripts/check_local_bound.jl` 21 s, `scripts/check_own_walls.py` 7 s).

| largest eigenvalue of the covariance of flows (in units of the limit) or levels (in hours of power) | sizes | values |
|---|---|---|
| ring, price × limit $=1$ | 8, 32, 128, 512 nodes | 0.44 at all |
| ring, 3 | | 0.65 at all |
| ring, 10 | | 1.24, 1.43, 1.43, 1.43 |
| ring, 30 | | 1.56, 2.30, 2.32, 2.32 |
| torus, 3 | 4², 8², 16² | 0.40, 0.46, 0.52 to 0.55 |
| one store of 4 hours, price 1; 3 | 24, 96, 384 steps | 5.8, 5.9, 6.0; 5.1, 5.2, 5.0 |

All level off, far below the bounds. Store moves: 18 000 random and extreme states, none outside a limit; 2 000 moves of Corollary 171 b in cyclic years of 2 to 59 steps, none; referee, own code: every corner for 600 stores, cyclic years of 1 to 24 steps, $E=P$ included, none. Theorems 170 and 172 in two variables with kinks in $V$: all nine cases hold (170: best constant 0.3 to 0.8 where the bound is 3 or much more).

**Nearest in the literature:** Klartag ([1208.1125](https://arxiv.org/abs/1208.1125)): convex $V$ on a cube with $\partial_{ii}V\le M$ has concentration without the dimension, constant $e^{\mathcal O(M\ell^2)}$, and no better dependence than exponential is possible in that generality. Here $V$ has kinks (only slopes are bounded), the walls of the stores are coupled, and single-variable draws are added. I have not found these statements elsewhere; the search was short.

## 44.6 The voltage law at a price
*1 January 2027, 17:05. Refereed: reviews 25 and 26, no error in the corollary.*

The law for the flows that Theorem 170 cannot handle is the strict one: around every mesh $c$ of the lines $\sum_{l\in c}\pm x_lf_l=0$. Load need not be served, at a price; suppose the same here: **a mesh may be out of balance, at a price** $p_c$ per MW of $e_c=\sum_{l\in c}\pm x_lf_l$. Then every flow is a variable of its own again.

**Corollary 174.** *Grids as in Corollary 171, and a set of meshes, each line in at most $k$ of them, with the further cost $\sum_cp_c|e_c|$. Then Theorem 170 holds with constants that depend in addition on $k$ and $\beta p_cx_lF_l$ only: crowding is bounded for every number of nodes and steps. Without stores, or with soft power limits, Theorem 172 holds too: a bounded number of sweeps of single-variable draws, from a warm start.*
*Proof.* The further cost is convex and a flow that goes to its limit alone changes it by at most $2F_lx_l\sum_{c\ni l}p_c$. All other moves leave it. The mean room of a flow: given all else its density on $[-F,F]$ is log-concave with a slope of at most $\Lambda$, so its mean room is at least $0.4\min(2F,\frac1\Lambda)$. $\square$

- *Is such a law acceptable?* The linear voltage law is itself an approximation (losses, reactive power), phase shifters and DC lines bend it in practice, and the user allows a changed law if it answers questions as well. A price at which the mean lack of a mesh stays at a few per cent of a line's limit would be below that error. **The sampler need not be changed for this:** it is a statement about a neighbour of our law.
- *What it does not give:* the limit $p_c\to\infty$. The bound grows like $e^{2\beta x_lF_l\sum_{c\ni l}p_c}$. For the rounds (Theorem 169) the two halves of $e_c$ would need fields as shedding and dump have them (31 §31.36, step 6); not written out.

**What it is worth, measured** (`scripts/check_voltage_price.jl`: $n\times n$ torus, equal lines, equal units; $L$ price of shedding, $q$ price of a mesh, both times $\beta F$; largest mean square of the slowest waves of the flows, per flow, in units of the limit; two halves of each run agree within 10 % unless marked ~):

| $L$, $q$ | 4² | 8² | 16² | 32² | mean lack of a mesh |
|---|---|---|---|---|---|
| 3, 3 | 1.3 | 1.5 | 1.6 | 1.5 | 0.31 |
| 3, 30 | 1.6 | 2.2 | 2.4 | 2.5 | 0.03 |
| 10, 3 | 2.3 | 4.6 | 6.8 | 7.5 | 0.32 |
| 10, 30 | 3.3 | 9.3 | 23 | ~49 | 0.03 |
| 3, strict | 0.34 | 0.87 | ~1.8 | ~1.7 | 0 |
| 10, strict | 0.06 | 0.21 | ~0.74 | ~0.8 | 0 |

- Three of the four rows with a price level off; all must at some size, the bound does not say at which. In the fourth, with both prices high, crowding still doubles with every doubling of the side at 1 024 nodes: **the bound exists, but it is reached only on grids larger than any we care about.** Here every node is alike and every unit costs the same, which is probably the worst case; the real grids with the strict law have 3 to 6 from 40 to 1 730 nodes (31 §31.39).
- So for the voltage law the useful statement is not "bounded" but "how fast does it grow for unequal costs". Different prices at different nodes pin the flows: lines are full or the units are at their limits. That is the next question.

## 44.7 From nothing: the law is built up balance by balance
*1 January 2027, 23:23. Refereed ([review 26](reviews/26_cold_start.md): theorem and corollary correct, the parts around them too wide, too narrow or wrong in places), repaired 23:35.*

Everything above starts warm. Cold, the bounds cost a factor of the order $NT$, because the start is wrong everywhere at once. **The way out is never to be wrong in more than one place.** Start where all balances are switched off: the outputs, flows, levels are then independent and drawn exactly. Switch on one balance (one node, one step). The law changes by a bounded factor that depends on a few variables only, so it can be mended in a small neighbourhood. Then the next balance.

**Setting.** Variables $x_j\in I_j$, $j\le n$, intervals. $\mu_0$ a product law with linear costs. $V=\sum_{a\le M}V_a$, each $V_a$ convex, a function of at most $s$ variables $S_a$, every variable in a bounded number of $V_a$, its largest and smallest value at most $\omega$ apart. $\mu_i\propto\mu_0e^{-V_1-\dots-V_i}$, $\mu=\mu_M$. Two variables are neighbours if they occur in one $V_a$; each has at most $D\ge1$. $B_r(a)$: the variables less than $r$ steps from $S_a$; at most $b\,r^d$ of them (a map and time: $d=3$). $K=\max_jK_j$ of Theorem 172, computed with the sums over all $V_a$ of slopes and differences, so that it holds for every $\mu_i$.

**Theorem 182.** *Number the balances colour by colour, two of one colour more than $2r$ steps apart. $\delta\le1$. Draw $x$ from $\mu_0$. For $i=1,\dots,M$: for a time $t$ draw every variable of $B_r(i)$ at rate 1 from its exact conditional law under $\mu_i$, all others stand still. With*
$$t=K\Big(\frac\omega2+\ln\frac M\delta\Big),\qquad r=\lceil e^2Dt+\ln s\rceil$$
*the law of the result is within $\delta$ of $\mu$ in total variation. It takes $M\,t\,b\,r^d=\mathcal O\big(NT\,(\ln\frac{NT}\delta)^{d+1}\big)$ single draws in the mean. With a processor for every variable they can be done, with probability $1-\delta$, in $\mathcal O\big((\ln\frac{NT}\delta)^{d+1}\big)$ steps one after another, and the law is exactly the same.*

*Proof.* *One balance.* $f=d\mu_{i-1}/d\mu_i$ is $e^{V_i}$ times a number: a function of $S_i$ alone, $0\le f\le e^\omega$, mean 1, so $\mathrm{Var}f\le e^\omega$. Let $P^t$ be the dynamics that draws *all* variables at rate 1, $P_B^t$ that of $B=B_r(i)$ alone. Both are reversible for $\mu_i$, so the density after the time $t$ is $P_B^tf$. By Theorem 172 $\|P^tf-1\|_2\le e^{-t/K}e^{\omega/2}$.
*The far variables do not matter.* Run both with the same clocks and the same random numbers from the same state. They differ on $S_i$ at the time $t$ only if a difference has wandered in from outside $B$, over at least $r$ neighbours drawn one after the other. There are at most $s\,D^{r-1}$ such ways, and the chance that the clocks ring in this order is at most $t^r/r!$ each. So
$$\|P^tf-P_B^tf\|_\infty\le e^\omega s\Big(\frac{eDt}r\Big)^r\le e^{\omega}s\,e^{-r}.$$
*Sum.* $\|\mu_{i-1}P_B^t-\mu_i\|_{TV}=\frac12\mathbb E_{\mu_i}|P_B^tf-1|$ is at most $\frac12\big(e^{\omega/2-t/K}+e^\omega s\,e^{-r}\big)\le\frac\delta M$, since $K\ge2$, $D\ge1$ give $r-\ln s\ge2e^2(\frac\omega2+\ln\frac M\delta)$. Later steps do not enlarge a distance, so the errors add up to $\delta$.
*Side by side.* $\mathcal O(r^d)$ colours do. For $i'<i$ of one colour what one changes, up to $r-1$ steps away, is not read by the other, up to $r$ steps away, and $V_{i'}$ enters no conditional law in $B_r(i)$, nor the other way round. So their steps commute and may run at the same time. Inside the balls a draw waits only for earlier draws of its neighbours and of itself. A chain of $k$ draws that wait for each other exists somewhere with probability at most $n(D+1)^{k-1}t^k/k!$, so with probability $1-\delta$ none is longer than $e^2(D+1)t+\ln\frac n\delta$: a logarithm per colour. $\square$

**What it covers** (rewritten after review 26). Any number of nodes and steps, *if every balance has a bounded number of participants*: units; links with limits, losses, conversion and a bounded number of ends; load not served and dump at a price (the part $m$ common to both is independent of all else and drawn at the start); the voltage law at a price, for meshes of bounded length; capacities fixed; limits for the whole year (CO₂, biomass) as prices.
- **Stores with hard limits, reservoirs without pumps, inflow, standing losses** are in, if the *balance of the level* gives way at a price (referee): charge, release and level are then a box, and $\beta(p_xz^++q_xz^-)$ with $z=x_t-kx_{t-1}-\eta h+\frac r\eta-\text{inflow}$ is one more $V_a$ with four variables. The sector model has such ways out at every balance already. The price should be at least $2p$: a MWh from nowhere in the store is worth up to $\eta p$. My first form, a power limit that gives way, also works, but it softens *both* ends of the release, and below 0 the store would be filled through the release side.
- **Not in: a bus for all of Europe.** Oil, methanol and CO₂ in the air have one bus each; then everything is everybody's neighbour. Theorem 172 does not mind, Theorem 182 does. Either such a balance becomes a price, or a bus per region with pipes of finite width.

**As a statement about growth, the question this folder began with has the answer yes for these laws, from nothing: $NT$ times a power of the logarithm, and it can be spread over as many processors as there are variables.**

**What is still wanting.**
- *The constant.* $K$ contains $e^{\beta pw}$, for a store $e^{c\beta pE}$ with its *energy*. Even with the smallest $K=2$, and $D=10$, $\omega=10$, a ball has $r=4\,100$: the whole map and most of the year. The theorem speaks about grids far larger than any we care about; nothing in it can be used as it stands.
- *Is the law with prices close to the hard one?* Exact sums for single stores (referee, 42 cases): a power limit that gives way at $2p$ is exceeded by 0.02 to 0.86 of $\frac1{\beta p}\approx0.1$ MW in the worst hour. Proved only for a price of some 300 $p$ and more ([review 26](reviews/26_cold_start.md), finding 4, seen by nobody else).
- *The strict voltage law* as in §44.6. *Capacities that move:* a capacity touches all hours, nothing is local there. *Limits for the whole year* as limits.
- *Grids with many long links:* if a ball has $e^{cr}$ variables, it is the whole grid for any $c>\frac1{15D}$, and the work is $(NT)^2\ln$ as before: nothing gained.

**Corollary 183 (influence ends).** *Under the same assumptions let $g$, $h$ depend on variables $A$, $B$ that are at least $2r$ steps apart. Then*
$$|\mathrm{Cov}_\mu(g,h)|\ \le\ e^{-2r/(e^2DK)}\,\mathrm{sd}(g)\,\mathrm{sd}(h)+4\,(|A|+|B|)\,e^{-r}\,\|g\|_\infty\|h\|_\infty .$$
*Proof.* $t=r/(e^2D)$. $\mathbb E\,gh=\mathbb E\,P^t(gh)$. Up to the chance that something wanders $r$ steps, $g$ and $h$ at the time $t$ depend on clocks in disjoint balls, so given the start they are independent: $P^t(gh)=P^tg\,P^th$ up to $4(|A|+|B|)e^{-r}\|g\|\|h\|$. And $|\mathrm{Cov}(P^tg,P^th)|\le e^{-2t/K}\mathrm{sd}(g)\,\mathrm{sd}(h)$. $\square$
- This is the classical "a gap gives decay of correlations" (Holley and Stroock 1976, Stroock and Zegarlinski 1992, Martinelli 1999; from memory). New is only the gap.
- *In words:* with capacities given, what happens at one place and hour says nothing about places and hours far enough away, and "far enough" does not depend on the size of the continent.
- *A region with a rim around it* (referee): switch off the $m$ balances at the outer edge one by one; each changes the mean of $g$ on the region $A$ by $\mathrm{Cov}(g,f_i)$, $f_i\le e^\omega$. So for a rim of $2r$ the law on $A$ is wrong by at most $m\big(e^{\omega/2}e^{-2r/(e^2DK)}+4(|A|+s)e^\omega e^{-r}\big)$, also for given values at the edge. The width needed grows with the logarithm of edge times steps, not with the continent. That is what cutting the system into pieces with boundary variables needs (36 §36.8, §36.9).
- **In time the reach grows with the square of a store's duration, not with the duration** (my first sentence was wrong; the referee computed it): a store alone that is half full wanders. Hours of full power 16, 32, 64: reach 26, 101, 402 hours at price × power 1, and 54, 251, 1 083 at 3. A store of 100 hours reaches over months, a seasonal one over more than the year. Cuts in time need the level at the cut as a variable, as 36 has it; waiting for its influence to end does not help.

**Measured** (`scripts/check_growing_start.py`, no random numbers: the whole law is carried along). A line of 61 balances with random loads and units, 20 lines; what a new balance in the middle leaves behind, however long one draws, if only $r$ flows on each side move (mean distance in total variation):

| price × limit | $r=1$ | 2 | 4 | 8 | 16 | 24 | falls per step by |
|---|---|---|---|---|---|---|---|
| 1 | 0.035 | 0.005 | $2\cdot10^{-4}$ | $1\cdot10^{-7}$ | $1\cdot10^{-13}$ | – | 6 |
| 3 | 0.23 | 0.08 | 0.013 | $3\cdot10^{-4}$ | $1\cdot10^{-7}$ | $1\cdot10^{-10}$ | 2.7 |
| 10 | 0.75 | 0.49 | 0.20 | 0.03 | $5\cdot10^{-4}$ | $1\cdot10^{-5}$ | 1.6 |
| 30 | 0.98 | 0.84 | 0.56 | 0.16 | 0.01 | $5\cdot10^{-4}$ | 1.45 |

The reach is 0.6, 1.0, 2.0, 2.7 steps, and 3.2 at a price of 100 (referee): it levels off, where the bound grows exponentially. *But a line has a finite reach at every price, so this could not fail.* It says nothing about maps, where the table of §44.6 (crowding doubles with the side at $L=10$, $q=30$) warns of a much longer reach, nor about time. Loads and units are random, units run at their cheapest. The full procedure on lines of 5 to 9 balances comes out as it must: the distance falls with $t$ *and* $r$ together, and stands still if only one of them grows.

*Nearest in the literature (from memory, not read for this):* repairing a sample after a local change of the model: Feng, Vishnoi, Yin, *Dynamic sampling from graphical models* (STOC 2019); differences that wander at finite speed: Hayes and Sinclair (2005); samples grown piece by piece under decay of influence: Anand and Jerrum (2021). Also Feng, Guo and Yin (perfect sampling from spatial mixing) and, for quantum systems, Brandão and Kastoryano (2019), patch by patch (referee, from memory). New here is only that the energy system with prices fits, by Theorem 172.
