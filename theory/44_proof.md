# 44. The proof: what is claimed, what is proved, what is missing
*Begun 1 January 2027, 13:22; §44.5 added 16:57. The user: "Mathematically proving the sampler is also a goal." One place for the whole chain of argument; the pieces are in the notes named. Status of every line is given. §44.2, the assembly in §44.3 and §44.5 are new and not refereed.*

**In short.** There are two samplers and they need different proofs.
- **For the study of places** ([43](43_places.md) §43.4) the systems are drawn *independently*: hidden costs at random, then the best system for them. There is no mixing to prove. What has to be proved is that each computed system is what it claims to be, and that is complete: **Theorem 168**, for every sector, the voltage law, losses and limits over the year, with a certificate for each single system.
- **For the sampler of the dispatch** (rounds at fixed capacities) exactness is proved for every model (Theorem 30). The speed was proved up to one number of the law, the crowding $\lambda$ (**Theorem 169**). **Since this afternoon $\lambda$ is bounded too** (§44.5, **Theorem 170, Corollary 171**): for grids of links, units and stores that can charge, of any number of nodes and steps, the number of rounds grows with the logarithm of the size and with nothing else. Missing: the voltage law, reservoirs without pumps, and constants of a useful size (they are astronomical).
- **For the law of capacities** (§44.5, **Theorem 173**): with exact forces the chain relaxes in a time that contains neither the number of capacities nor the network nor the year, for any sectors and with the voltage law. What is not proved is the chain as it runs, with forces from a dispatch that has not fully settled.
- *Drawing one variable at a time* (**Theorem 172**): a bounded number of sweeps, so work proportional to the size, for grids without stores, or with stores whose power limit gives way at a price.

## 44.1 What each proof is for
| question | needs | state |
|---|---|---|
| which places, what share, who steps in, what a refusal costs | Theorem 168 | proved here |
| prices, scarce hours, spread of the dispatch at a given system | Theorem 30 (exact), Theorem 169 (speed) | exact: proved; speed: proved for grids without voltage law (§44.5) |
| the law of capacities at a slack $W$ (H112, X84) | a bound for the chain's held forces and step | with exact forces: Theorem 173; as it runs: measured only (27, 34) |

## 44.2 Systems with a certificate
**Setting.** $\Phi(\kappa)=K\cdot\kappa+Q(\kappa)$, $Q$ the least cost of operating the capacities $\kappa$: a linear program with any sectors, networks, stores and limits over the year, feasible for every $\kappa\ge0$ (load can be shed, at a price). Then $\Phi$ is convex and continuous. Hidden costs $\xi$: random with a density, $\xi_i\ge-\frac12K_i$. $F(\xi)=\min_\kappa[\Phi(\kappa)+\xi\cdot\kappa]$. For draws $\xi^1,\dots,\xi^n$, independent, a solver returns $\hat\kappa^j$ and prices that prove
$$\Phi(\hat\kappa^j)+\xi^j\cdot\hat\kappa^j\ \le\ F(\xi^j)+\varepsilon .$$
Any prices give such a bound, also from a solver stopped early (16, Prop. 15 and the points after it). Distances in money: $|\kappa-\kappa'|_K=\sum_iK_i|\kappa_i-\kappa_i'|$.

**Theorem 168.** *(0) For almost every $\xi$ the best system $\kappa(\xi)$ is unique.*
*(1) For every $\lambda>0$ and every $j$ there are hidden costs $\xi'$ and a system $\kappa'$ with*
$$|\kappa'-\hat\kappa^j|_K\le\lambda,\qquad|\xi'_i-\xi^j_i|\le\frac\varepsilon\lambda K_i\ \text{ for all }i,\qquad\kappa'\ \text{exactly optimal for}\ \xi' .$$
*(2) For $J$ statements about systems ("at least $a$ stands at place $i$"), with probability $1-p$ all $J$ counted shares are within $\sqrt{\ln(2J/p)/2n}$ of the probabilities for a computed system.*
*(3) The true cost of $\hat\kappa^j$ exceeds the optimum by at most $\xi^j\cdot(\kappa^*-\hat\kappa^j)+\varepsilon$, $\kappa^*$ the optimum without hidden costs.*
*(4) With exact linear solves a draw costs $O\big(\sqrt m\,\ln\frac{mC}{\varepsilon}\big)$ Newton steps, $m$ the number of limits, $C$ the scale of the costs.*

*Proof.* (0) $F$ is concave and finite, so differentiable almost everywhere (Rademacher), and at such points the minimiser is unique, since every minimiser is a supergradient. (1) The assumption says $-\xi^j\in\partial_\varepsilon\Phi(\hat\kappa^j)$. The theorem of Brøndsted and Rockafellar (1965), for the norm $|\cdot|_K$, whose dual is $\max_i|\xi_i|/K_i$, gives $\kappa'$ and $-\xi'\in\partial\Phi(\kappa')$ with these distances. (2) Hoeffding for each statement, and the sum over all. (3) As 43, Prop. 167 (2). (4) Path following (Nesterov and Nemirovskii 1994; for the centre used here 16 §16.1). $\square$

- *In words:* every computed system is, up to $\lambda$ of misplaced capital, **the best possible system for hidden costs that differ from the drawn ones by a few per cent at most.** Since hidden costs are an assumption of size 10 to 20 %, an error of 1 or 2 % in them is of no interest. So nothing has to be assumed about flat directions, which usually make the distance to the optimum impossible to bound.
- *What does not appear:* mixing, warm starts, crowding, the shape of the grid, the temperature of the capacities. The number of places enters only through the work of a solve and a logarithm in (2).
- *How good must a solve be?* Europe's capital is some 51 bn EUR a year. $\lambda=1$ bn (2 %) and 2 % of the hidden costs need $\varepsilon=20$ M EUR, 0.03 % of the cost. Today's centre at 40 nodes proves 92 M EUR ($NT/\beta$) plus the slack of the capacities. So: one temperature for everything (16, 28), five times as cold. On the full grid the same relative gap; the number of variables does not enter (30, Prop. 31).
- *Weak point of (1):* $\lambda$ is a sum over Europe. It does not exclude that all of it sits at one place. A statement about one place should be checked by asking for it: a surcharge there (43, Prop. 167 (3)).
- *How many draws?* For one share 100 draws give ± 10 points (two standard errors), 400 give ± 5. For all of 40 000 statements at once, with $p=0.05$: ± 27 points at 100 draws, ± 13 at 400.
- *Not covered:* impedances that follow the capacity of a line (13), whole units, start-up costs: $\Phi$ is then not convex.
- *The price of the proof:* these are best systems for random costs, not draws from a law at a temperature. They sit at corners: a place has nothing, or all its room, or what a limit elsewhere leaves. For a share per place that is what one wants to know.

## 44.3 The rounds: one theorem from the pieces
**Setting.** The grids of 31 §31.36: links with limits, units, at every node shedding at a positive price, dump, and one store that can charge; linear costs; fixed capacities; any year. $\pi$ the flat law at $\beta$. Every limit has a variable. Every $q$-th round is *plain* ($\alpha=0$, all variables drawn anew, exact solve); in between any steps that leave $\pi$ invariant, such as rounds with reflections, unfinished solves with their test, shifts, pairs.

**Theorem 169.** *Start with a density of at most $B$ relative to $\pi$. Let $k\ge c_0\ln\frac{mBR}\delta$ and*
$$R\ \ge\ (1+c_*k)\,\ln\frac{2\sqrt B}\delta ,\qquad \frac\lambda2\le c_*\le\big(\sqrt A+B'\sqrt{C_K\lambda}\,\big)^2 .$$
*Then after $R$ plain rounds the law of the state is within $\delta$ of $\pi$ in total variation. $\lambda$ is the largest eigenvalue of $\mathrm{Cov}(u_a/\bar u_a)$ over all limits. $A$, $B'$ come from local data and contain neither the number of nodes nor of steps; $C_K$ is at most of the order of $\ln(NT)$.*
*Proof.* *One plain round with an exact draw* contracts the standard deviation of every function by $\frac{c_*J}{1+c_*J}$, $J\le k$ (22, Theorem 16 (2)); steps that leave $\pi$ invariant do not increase it. After $R$ plain rounds the distance is at most $\frac12\sqrt{B}\,\big(\tfrac{c_*k}{1+c_*k}\big)^R\le\frac\delta2$ for the chain with exact draws. *The real round:* a density of at most $B$ relative to $\pi$ stays so under every step that leaves $\pi$ invariant, so Theorem 16 (3) applies to each plain round and costs at most $\frac\delta{2R}$ with a suitable $c_0$. Together $\delta$. The bounds on $c_*$: 31, Theorem 96. $\square$

So up to logarithms and local constants **the number of rounds grows with the grid and the year only if $\lambda$ does, and then it must.** *By §44.5 it does not, and $C_K$ is not needed either.*

**What is known about $\lambda$:**
| part | bound | status |
|---|---|---|
| units, shedding, dump, all networks without losses | at most 2 per limit used | proved (Theorem 98) |
| the same with losses and conversion | the same on trees; rings open, 18 million exact cases without a violation | Theorem 104, not refereed |
| links and stores, no losses | the number of near limits an extra MWh passes on its way | proved (Theorem 103) |
| links, units, stores that can charge, with losses and conversion | a number of local data (useless in size), for every number of nodes and steps | **Corollary 171**, not refereed |
| voltage law; reservoirs without pumps | – | **open** |
| measured on the real grids | 2 to 3.5 without levels, 3 to 6 with, from 40 to 1 730 nodes; reservoirs about 220 each | 31 §31.39 |

**What separates Theorem 169 from the sampler as it runs:**
| | in the theorem | in use | gap |
|---|---|---|---|
| $k$ | $c_0\approx256$ times a logarithm | 32 to 50 | the theorem's numbers are useless, only growth is proved |
| voltage law | not in | in | Theorem 94: with the size of groups of full lines, not bounded over all states |
| reservoirs without pumps | not in | in | open |
| several stores at a node | not in Theorem 93, in Corollary 171 | in | open for the rounds, probably only work |
| solves | exact in the plain rounds | stopped early, with the test | Prop. 50: costs a factor 2 at an absolute error of one over the logarithm of the rounds; for a fixed polynomial, not for conjugate gradients |
| implied limits without a variable | not in | in some runs | Theorem 47, Prop. 49 |
| capacities | fixed | moving | Theorem 173 for exact forces; held forces open |

## 44.4 Order of work on the proof
1. **Referee** for 43 §43.4 (Lemma 166, Prop. 167), Lemmas 164, 165, Theorems 168 to 173.
2. **Theorem 168 in use:** X85 gets the certificate as a number per draw; the rung S1 of 43 is its first test with all sectors.
3. ~~The way of an MWh: is there a family of grids with bounded local data on which $\lambda$ grows?~~ *Answered in §44.5: no, for grids without the voltage law.*
4. **Voltage law:** a local move that brings a line to its limit. It is missing when the lines around are full over long distances.
5. Reservoirs without pumps.
6. The chain of capacities with held forces.
7. Constants: from "does not grow" to a number that means something. The way length (Theorem 103) and the measured $\lambda$ of 3 to 6 say that the truth is small.

## 44.5 A wall of its own for every variable: crowding is bounded
*1 January 2027, afternoon, written down 16:57. Question 3 above. Not refereed.*

**The idea.** Let $u$ be any function of the state, and $\phi$ the solution of $-L\phi=u-\mathbb Eu$, the potential of the flow that evens $u$ out. Nothing flows through a wall. So at a wall that belongs to one variable $j$ alone, $\partial_j\phi=0$. If from *every* state a local move of bounded cost leads to that wall, $\partial_j\phi$ cannot be large anywhere unless its derivatives are, and for a convex law these are paid by the variance itself. Each variable pays from its own row of the Hessian, so nothing adds up over the grid.

**Theorem 170.** *$P\subset\mathbb R^n$ a convex polytope, $V$ convex on $P$, $\mu\propto e^{-V}$. For every coordinate $j$ let there be a target $z^j$ and weights $a^j\in[0,1]^n$, $a^j_j=1$, $a^j_s<1$ for $s\ne j$, such that for every $x\in P$ the point $x'$ with $x'_s=(1-a^j_s)x_s+a^j_sz^j_s$ lies in $P$, on a face with normal $\pm e_j$. Put $D_j^2=\sup_x\sum_s(a^j_s)^2(z^j_s-x_s)^2$ and $\Delta_j=\sup\,[V(x_\theta)-V(x)]$ over $x$ and the points $x_\theta$ between $x$ and $x'$. Then for every $u$*
$$\mathrm{Var}(u)\ \le\ \sum_jC_j\,\mathbb E(\partial_ju)^2,\qquad C_j=4D_j^2\,e^{\Delta_j}\prod_{s\ne j}\frac1{1-a^j_s}.$$
*A coordinate $m\ge0$ that appears only as a cost $b\,m$ has $C=4/b^2$.*

*Proof.* Let $V$ be smooth (else approximate it evenly by smooth convex functions) and $\phi$ solve $-L\phi=u-\mathbb Eu$, $L=\Delta-\nabla V\cdot\nabla$, no flow through the walls. Then $\phi\in H^2$ ($P$ is convex; Grisvard), $\mathrm{Var}u=\mathbb E\nabla u\cdot\nabla\phi$, and by Bochner's formula, where a convex domain and a convex $V$ contribute with the right sign, $\mathbb E\|\nabla^2\phi\|^2\le\mathbb E(L\phi)^2=\mathrm{Var}u$.
Let $f=\partial_j\phi$, zero on the faces with normal $e_j$, and $S_\theta x=x+\theta a\circ(z-x)$. $S_1x$ is such a face point, $S_\theta x\in P$ by convexity, so
$$f(x)=-\int_0^1\sum_sa_s(z_s-x_s)\,\partial_sf(S_\theta x)\,d\theta .$$
By Minkowski $\|f\|\le\int_0^1D_j\,\big\|\,|\nabla f|\circ S_\theta\big\|\,d\theta$. $S_\theta$ shrinks each coordinate by $1-\theta a_s$ and raises $V$ by at most $\Delta_j$: $\big\|\,|\nabla f|\circ S_\theta\big\|^2\le e^{\Delta_j}\prod_s(1-\theta a_s)^{-1}\,\mathbb E|\nabla f|^2$, where the product is at most $(1-\theta)^{-1}\prod_{s\ne j}(1-a_s)^{-1}$. Since $\int_0^1(1-\theta)^{-1/2}d\theta=2$,
$$\mathbb E(\partial_j\phi)^2\le C_j\,\mathbb E\sum_s(\partial_s\partial_j\phi)^2 .$$
(For a free $m$: Hardy's inequality for $f(0)=0$ under $e^{-bm}$, constant $4/b^2$.) Summed: $\sum_j\mathbb E(\partial_j\phi)^2/C_j\le\mathbb E\|\nabla^2\phi\|^2\le\mathrm{Var}u$. Hence $\mathrm{Var}u=\sum_j\mathbb E\,\partial_ju\,\partial_j\phi\le\big(\sum_jC_j\mathbb E(\partial_ju)^2\big)^{1/2}(\mathrm{Var}u)^{1/2}$. $\square$

**Corollary 171 (grids over a year).** *Nodes and steps in any number. Units; links with limits, any losses, gains or conversion, any number of ends; at every node and step shedding at a price $p$ and free dump; at every node any number of stores that can charge: charge $0\le h\le\bar h$, release $0\le r\le\bar r$, level $0\le x\le E$, $r=\eta^2h-\eta(x_t-x_{t-1})$, $E\ge P=\min(\eta\bar h,\frac{\bar r}\eta)$; linear costs; any load and weather; no voltage law. Then Theorem 170 holds with constants from local data: widths, prices, $\beta$, and for stores the hours $E/P$. So the crowding number $\lambda$ has a bound that knows neither the number of nodes nor of steps.*

*Proof.* *Shedding and dump.* $s$, $d$ at a node and step, $z=s-d$ the lack there, given by the other variables. Take $m=\min(s,d)$ in place of $s$: $s=m+z^+$, $d=m+z^-$. This keeps volume, $m\ge0$ is free with cost $\beta pm$, and $V=\beta(\text{costs}+pm+pz^+)$ is convex. What is left are the limits of units, links and stores.
*Units and links* go to a wall alone, all other weights 0: $C=4w^2e^{\Delta}$, $w$ the width, $\Delta\le\beta\hat p\,w$ times the number of ends (with the gains).
*A level $x_t$ goes to $E$:* $\varepsilon=\frac P{8E}$, $a_s=(1+\varepsilon)^{-|s-t|}$, $z_s=\max(\frac E2,E-\frac P4|s-t|)$; the charge of step $s$ has the same weight $a_s$ and the target $\tilde h=\frac12\min(\bar h,\frac{\bar r}{\eta^2})$, only at $t$ the weight $1-\frac P{8\eta\bar h}$. The new release is $(1-a_s)r_s+a_sR_s$, where
$$R_s=\eta^2\tilde h-\eta(z_s-z_{s-1})-\eta\frac{a_s-a_{s-1}}{a_s}(z_{s-1}-x_{s-1}),\qquad\eta^2\tilde h=\tfrac12\eta P .$$
The second term is at most $\frac14\eta P$, the third at most $\eta\varepsilon E=\frac18\eta P$, and the smaller weight at $t$ adds at most $\eta^2\bar h\frac P{8\eta\bar h}=\frac18\eta P$. So $0\le R_s\le\eta P\le\bar r$. Levels and charges lie between two allowed values.
*A charge $h_t$ goes to 0:* $\varepsilon=\frac P{4E}$, levels with weight $\kappa(1+\varepsilon)^{-\mathrm{dist}}$, $\kappa=1-\frac P{4\eta\bar h+P}$, distance 0 for $t-1$ and $t$, target $\frac E2$, only $\frac E2-\frac P4$ at $t$; other charges as before. At $t$ the release is $-\eta(1-\kappa)(x_t-x_{t-1})+\frac14\kappa\eta P\ge-\eta(1-\kappa)\eta\bar h+\frac14\kappa\eta P=0$. At $t+1$ the two terms are at most $\frac14$ and $\frac3{16}$ of $\eta P$, elsewhere $\frac18$.
*Costs and constants.* Charge and release of step $s$ change by at most $a_s\bar h$ and $a_s\bar r$, so $\Delta\le\beta p(\bar h+\bar r)(1+\frac{16E}P)$; $D_j^2\le\sum_sa_s^2(E^2+\bar h^2)$; the product over the weights is a number of $E/P$. *$\lambda$:* put $u=\sum_av_au_a/\bar u_a$ into Theorem 170. Each variable enters a bounded number of limits, and the mean rooms are bounded below by local data (31, Lemma 95, shown there for one store a node). $\square$

**What follows for the rounds (Theorem 169 without $\lambda$).** In 31, Prop. 69, the law enters at one place only: $\mathrm{Var}u\le S(AX+B\,\mathbb E\Gamma)$, $S=C_K\kappa\lambda$ by way of the constant of Kannan, Lovász and Simonovits. Theorem 170 gives the same with a local $S$: back in the variable $s$, $\mathrm{Var}u\le\mathbb E\,\nabla u^\top D\,\nabla u$ with $D$ diagonal and local ($D_j=(q+1)C_j$ for a variable that enters $q$ balances, $D_s=\frac4{(\beta p)^2}$ plus the same over the variables of the node), and $\nabla u=\sum_bc_b\sqrt{h_b}n_b$ with $\sum c_b^2\le\sum p_b^2$, so $S=\|D^{1/2}\sum_bh_bn_bn_b^\top D^{1/2}\|$, a matrix with a bounded number of local entries per row. Hence, **for the grids of 31 §31.36:**
$$c_*\le\big(\sqrt A+B'\sqrt S\,\big)^2\ \text{ with local numbers only},\qquad R=\mathcal O\Big(\ln\frac{NT\,B}\delta\;\ln\frac B\delta\Big)\ \text{plain rounds from a start of density at most }B .$$

**Theorem 172 (one variable at a time).** *Let $P$ be a box, half-lines allowed, $V$ convex with $|\partial_jV|\le L_j$. Then $\mathrm{Var}(u)\le\sum_jK_j\,\mathbb E\,\mathrm{Var}_j(u)$, $K_j=2(1+L_j^2C_j)$, $\mathrm{Var}_j$ the variance over coordinate $j$ with all others held.*
*Proof.* $\phi$ as above, $g_j=\partial_j\phi$. Since $g_j$ is zero at both walls of $j$, $-\partial_jg_j+V_jg_j$ has mean 0 over coordinate $j$. So $\mathrm{Var}u=\mathbb Eu(-L\phi)=\sum_j\mathbb E(u-\mathbb E_ju)(-\partial_jg_j+V_jg_j)$, and $\mathbb E(-\partial_jg_j+V_jg_j)^2\le2(1+L_j^2C_j)\,\mathbb E\sum_s(\partial_sg_j)^2$. Cauchy and Schwarz over $j$, and Bochner. $\square$
- So drawing random single variables from their exact conditional law forgets the start after a number of *sweeps* that does not depend on the size: work proportional to $NT$ per independent state, $NT\ln$ for an accuracy $\delta$ from a warm start. **For this class that is the scaling the project asked for, proved.** A draw costs $\mathcal O(1)$: an exponential law in pieces.
- It holds for units and links of any shape of the network. Stores are in if their power limit gives way at a price (then levels and charges form a box). With hard power limits the walls of neighbouring levels are coupled, and a single level can be stuck: open.
- *Starting cold* ($\ln B\propto NT$) the bound needs $NT$ times as many draws. An inequality for the entropy would remove that; not attempted.

**Theorem 173 (the law of capacities).** *$\rho(\kappa)\propto e^{-\beta_kK\cdot\kappa}Z(\kappa)^r$ on $\prod[0,\bar\kappa_i]$, $r>0$, $Z(\kappa)$ the sum over all dispatches of any linear model (sectors, networks, voltage law with fixed impedances, limits over the year) at capacities $\kappa$. Then $\mathrm{Var}(u)\le\sum_i4\bar\kappa_i^2e^{\beta_kK_i\bar\kappa_i}\,\mathbb E(\partial_iu)^2$. The same for $e^{-\beta_k\Phi}$, $\Phi$ the least cost.*
*Proof.* $\log Z$ is concave (Prékopa) and grows with every $\kappa_i$. So moving $\kappa_i$ alone to $\bar\kappa_i$ costs at most $\beta_kK_i\bar\kappa_i$, and Theorem 170 applies with all other weights 0. $\square$
- So Langevin steps on the capacities, each in units of its ceiling, with exact forces, relax in a time at most $4e^{\beta_kK_i\bar\kappa_i}$, whatever the number of capacities. With a fixed slack $W=n/\beta_k$ and ever finer maps $\beta_k$ grows like $n$ and $\bar\kappa_i$ falls like $1/n$: the bound stays. This answers an earlier question of the user (can the capacity step be studied for its mixing?) for the law itself.
- Ceilings are needed: for kinds without one (gas, batteries) put one where the capital alone has made the law negligible.

**Not covered.** *(a) Voltage law in the dispatch:* angles have no wall of their own; only differences of $\partial\phi$ vanish at a full line, and there is no local move to a line's limit when the lines around are full over long distances. Theorem 94 with its condition stays. *(b) Reservoirs without pumps:* the move to "full" must wait for the inflow, so the constant grows with the longest dry spell. Not written out. *(c) Numbers:* $\beta p$ is 11 per MW, so $e^{\beta pw}$ is beyond all use. Only the absence of growth is proved.

**Checks** (`scripts/check_local_bound.jl` 21 s, `scripts/check_own_walls.py` 7 s).

| largest eigenvalue of the covariance of flows (in units of the limit) or levels (in hours of power) | sizes | values |
|---|---|---|
| ring, price × limit $=1$ | 8, 32, 128, 512 nodes | 0.44 at all |
| ring, 3 | | 0.65 at all |
| ring, 10 | | 1.24, 1.43, 1.43, 1.43 |
| ring, 30 | | 1.56, 2.30, 2.32, 2.32 |
| torus, 3 | 4², 8², 16² | 0.40, 0.46, 0.52 to 0.55 |
| one store of 4 hours, price 1; 3 | 24, 96, 384 steps | 5.8, 5.9, 6.0; 5.1, 5.2, 5.0 |

All level off, far below the bounds. Store moves: 18 000 random and extreme states, none outside a limit. Theorems 170 and 172 in two variables with kinks in $V$: all nine cases hold (170: best constant 0.3 to 0.8 where the bound is 3 or much more).

**Nearest in the literature:** Klartag ([1208.1125](https://arxiv.org/abs/1208.1125)): convex $V$ on a cube with $\partial_{ii}V\le M$ has concentration without the dimension, constant $e^{\mathcal O(M\ell^2)}$, and no better dependence than exponential is possible in that generality. Here $V$ has kinks (only slopes are bounded), the walls of the stores are coupled, and single-variable draws are added. I have not found these statements elsewhere; the search was short.

## 44.6 The voltage law at a price
*1 January 2027, 17:05. Not refereed; not part of review 24.*

The law for the flows that Theorem 170 cannot handle is the strict one: around every mesh $c$ of the lines $\sum_{l\in c}\pm x_lf_l=0$. Load need not be served, at a price; suppose the same here: **a mesh may be out of balance, at a price** $p_c$ per MW of $e_c=\sum_{l\in c}\pm x_lf_l$. Then every flow is a variable of its own again.

**Corollary 174.** *Grids as in Corollary 171, and a set of meshes, each line in at most $k$ of them, with the further cost $\sum_cp_c|e_c|$. Then Theorem 170 holds with constants that depend in addition on $k$ and $\beta p_cx_lF_l$ only: crowding is bounded for every number of nodes and steps. Without stores, or with soft power limits, Theorem 172 holds too: a bounded number of sweeps of single-variable draws.*
*Proof.* The further cost is convex and a flow that goes to its limit alone changes it by at most $2F_lx_l\sum_{c\ni l}p_c$. All other moves leave it. The mean room of a flow: given all else its density on $[-F,F]$ is log-concave with a slope of at most $\Lambda$, so its mean room is at least $0.4\min(2F,\frac1\Lambda)$. $\square$

- *Is such a law acceptable?* The linear voltage law is itself an approximation (losses, reactive power), phase shifters and DC lines bend it in practice, and the user allows a changed law if it answers questions as well. A price at which the mean lack of a mesh stays at a few per cent of a line's limit would be below that error. **The sampler need not be changed for this:** it is a statement about a neighbour of our law.
- *What it does not give:* the limit $p_c\to\infty$. The bound grows like $e^{4\beta p_cx_lF_l}$. For the rounds (Theorem 169) the two halves of $e_c$ would need fields as shedding and dump have them (31 §31.36, step 6); not written out.

**What it is worth, measured** (`scripts/check_voltage_price.jl`: $n\times n$ torus, equal lines, equal units; $L$ price of shedding, $q$ price of a mesh, both times $\beta F$; largest mean square of the slowest waves of the flows, per flow, in units of the limit; two halves of each run agree within 10 % unless marked ~):

| $L$, $q$ | 4² | 8² | 16² | 32² | mean lack of a mesh |
|---|---|---|---|---|---|
| 3, 3 | 1.3 | 1.5 | 1.6 | 1.5 | 0.31 |
| 3, 30 | 1.6 | 2.2 | 2.4 | 2.5 | 0.03 |
| 10, 3 | 2.3 | 4.6 | 6.8 | 7.5 | 0.32 |
| 10, 30 | 3.3 | 9.3 | 23 | ~49 | 0.03 |
| 3, strict | 0.34 | 0.87 | ~1.8 | ~1.7 | 0 |
| 10, strict | 0.06 | 0.21 | ~0.74 | ~0.8 | 0 |

- Three of the four rows with a price level off, as they must. In the fourth, with both prices high, crowding still doubles with every doubling of the side at 1 024 nodes: **the bound exists, but it is reached only on grids larger than any we care about.** Here every node is alike and every unit costs the same, which is probably the worst case; the real grids with the strict law have 3 to 6 from 40 to 1 730 nodes (31 §31.39).
- So for the voltage law the useful statement is not "bounded" but "how fast does it grow for unequal costs". Different prices at different nodes pin the flows: lines are full or the units are at their limits. That is the next question.
