# 6. Steps near a change of basis, equal costs, and adaptive bases

Continues [05_joint_exchanges.md](05_joint_exchanges.md) (2026-12-23). Theorem 3 there needs every price-setting unit and every free line to keep a margin to its limits. Here: what happens without the margin. Status: proved here, read by nobody else.

**In short.**
- The guess of 05, a loss that depends only on *how many* coordinates are near a limit, is **false** for the simplex basis: one is enough to lose a factor $n$ (§6.1). The basis has to follow the widths, not only the optimum.
- One balance whose partner unit is at its limit mixes in $n\log n$ with hard walls, for all capacities and costs, as long as all other units press the same way (§6.2, Theorem 5). The same proof covers units of **equal cost and arbitrary capacities**.
- Bases that adapt to the state are covered if a basis is held for a few sweeps before it is chosen again (§6.3).

## 6.1 One critical wall can cost a factor $n$

**Proposition 3.** $n$ units at zero with outputs $y_k$; one cheaper unit at its maximum, lowered by $z$; the price-setting unit has output $b=z-\sum_ky_k\ge0$ and is itself exactly at zero in the optimum. All reduced costs 1 in units of $1/\hat\beta$: law $e^{-\sum y_k-z}$ on $y,z,b\ge0$. The joint exchanges of the optimal basis (one $y_k$ or $z$ alone, $b$ compensates), chosen uniformly, have
$$\mathrm{gap}\le\frac4{(n+1)(n+4)} .$$
After one pivot (basic: $z$; directions: $y_k$ with $z$ following, or $b$ with $z$ following) the coordinates are independent and $\mathrm{gap}=\frac1{n+1}$.

*Proof.* Insert $z=b+\sum y_k$: the law is $e^{-2\sum y_k-b}$, a product; that is the second claim. Hence $\mathrm{Var}(z)=1+n/4$, while $\mathrm{Var}(z\mid y)=1$. Only the draw of $z$ moves $z$; it has probability $1/(n+1)$. Rayleigh quotient of $z$. $\square$

*Reading.* $z$ must range over $\sqrt n$ and can only follow the others by steps of 1, once per sweep. The remedy is the rule of 05 §5.5: among the coordinates tied by a constraint the *widest* must be the compensating one. Here $b$ has width 1 and $z$ width $\sqrt{1+n/4}$. At the optimum both bases are equally good for the linear program; for sampling they differ by a factor $n$.
Using the exchanges of both bases also works: at least half of the better gap.

Exact gaps on a lattice (`scripts/check_onewall.py`), 1/gap for $n=1,2,3$: 3.8, 6.8, 10.3 in the first basis, $n+1$ in the second.

## 6.2 One balance: hard walls, any capacities, at the limit

**Setting.** Units $y_k\in[0,K_k]$, $k=1,\dots,n$, density $\propto e^{-\sum\varphi_k(y_k)}$, and a **partner** $y_0=S-\sum_ky_k$ that carries no cost of its own. One step: $k$ uniform, exact draw of $y_k$ given all others, $y_0$ compensates. Two cases:

- **(i)** $y_0\ge0$ is the only limit of the partner that matters; $\varphi_k$ convex and *nondecreasing*;
- **(ii)** $0\le y_0\le K_0$ with $K_0\ge\max_kK_k$, and no costs: $\varphi_k=0$.

**Theorem 5.** Couple two chains by the same $k$ and the same quantile. With $\Delta$ the difference of the states and $\lVert\Delta\rVert^2=\sum_{k\ge1}\Delta_k^2+\frac12\Delta_0^2$,
$$\mathbb E\lVert\Delta'\rVert^2\le\Big(1-\frac1{2n}\Big)\lVert\Delta\rVert^2 .$$
So $2n\log(D^2/\epsilon^2)$ draws bring a start within $\epsilon$ in $W_2$ ($D^2$ its expected squared distance to a draw from $\pi$), and $\mathrm{gap}\ge1/(4n)$: **a relaxation time of at most four sweeps, whatever the capacities, the costs, the temperature and the position of the limits.**

*Proof.* Update $k$. Let $s=y_k+y_0$ (kept), $f=e^{-\varphi_k}$ with distribution function $F$, and $U$ the quantile.

*Step 1, shares.* Let $\theta=dy_k/ds$ at fixed $U$.
Case (i): $y_k\in[0,\min(s,K_k)]$. If $s>K_k$, $\theta=0$. If $s<K_k$, differentiate $F(y)=UF(s)$: $\theta=U\,f(s)/f(y)$. Since $f$ is nonincreasing, $0\le\theta\le1$. As a function of $U$, $h=1/f(y(U))$ has $h'=F(s)\,\varphi_k'(y)\,e^{2\varphi_k(y)}$, nonnegative and nondecreasing, so $h$ is nondecreasing and convex, and so is $\theta=f(s)\,U\,h(U)$, with $\theta(0)=0$, $\theta(1)=1$.
Case (ii): the interval is $[\max(0,s-K_0),\min(s,K_k)]$. Because $K_k\le K_0$, at most one of its ends moves with $s$, so $\theta\in\{U,\,1-U,\,0\}$.

*Step 2, lemma.* $\theta$ convex on $[0,1]$, $\theta(0)=0$, $0\le\theta(1)\le1$, $\theta\geq0$ $\Rightarrow$ $\mathbb E\theta^2\le\frac23\mathbb E\theta$. Indeed $\theta$ is a mixture, of total weight $\theta(1)\le1$, of the functions $\theta_c=(U-c)_+/(1-c)$; each has $\mathbb E\theta_c^2=\frac{1-c}3=\frac23\mathbb E\theta_c$; Cauchy–Schwarz for the mixture. In case (ii) the inequality is immediate. For two states with different $s$ the share $\bar\theta$ is the average of $\theta$ over the values of $s$ in between, and $\mathbb E\bar\theta^2\le$ average of $\mathbb E\theta^2\le\frac23\mathbb E\bar\theta$.

*Step 3, one update.* $\Delta_k'=\bar\theta(\Delta_k+\Delta_0)$, $\Delta_0'=(1-\bar\theta)(\Delta_k+\Delta_0)$, so
$$\mathbb E\big[\Delta_k'^2+\tfrac12\Delta_0'^2\big]=\big(\tfrac12-\mathbb E\bar\theta+\tfrac32\mathbb E\bar\theta^2\big)(\Delta_k+\Delta_0)^2\le\tfrac12(\Delta_k+\Delta_0)^2 .$$
The weight $\frac12$ of the partner is what makes the bound the same for every $k$, however different the units are.

*Step 4, sum.* $\sum_k\big[\frac12(\Delta_k+\Delta_0)^2-\Delta_k^2-\frac12\Delta_0^2\big]=-\frac12\sum_k\Delta_k^2+\Delta_0\sum_k\Delta_k=-\frac12\sum_k\Delta_k^2-\Delta_0^2\le-\frac12\lVert\Delta\rVert^2$, because $\sum_{k\ge1}\Delta_k=-\Delta_0$. Divide by $n$.

*Gap.* $W_2$ contraction by $\sqrt{1-1/2n}$ bounds the spectrum of the reversible chain on Lipschitz functions, which are dense: $\mathrm{gap}\ge1-\sqrt{1-1/2n}\ge1/4n$. $\square$

*Check* (`scripts/check_onewall.py`): about 4 000 random pairs of states in each case (one to eight units, capacities and costs over orders of magnitude): no violation; the bound is attained when $\Delta_0=0$ and the shares are uniform. Outside the hypotheses it fails, as it should: costs that push towards the wall (24 % of the pairs), a partner that is not the largest unit (78 %), costs with both walls of the partner (14 %).

**What it covers.**
- **Case (i): a price-setting unit at its limit.** Take a critical basic coordinate $x_b$ of 05 §5.4 and $y_k=|a_{bk}|t_k$. Its distance to the wall is the partner. Hypothesis: every $t_k$, when raised, moves $x_b$ *towards* that wall. Example: all other units of the price zone are at zero and the price setter runs close to zero. The reduced costs are nonnegative, so $\varphi_k$ is nondecreasing.
- **Several critical walls**, if every $t_k$ moves at most one of them: the norms add, the constant stays. In a transport network that is one price setter per zone.
- **The other basic coordinates** keep the margin (M) of Theorem 3: each draw still lies below a fresh exponential with the same quantile, so the coupling argument there goes through, with $m$ the number of draws needed here. Theorem 3 then holds with $W_2$ in place of total variation for the critical part.
- **Case (ii): units of equal cost**, the flat directions of 05 §5.8, without lines: $n\log n$ with *arbitrarily unequal* capacities, if every exchange is with the **largest** unit. With random pairs this was open (02 §2.1: the constant there degenerates).

**What it does not cover.** Units that press on the wall together with units that relieve it (Prop. 3 has one of the latter, and there the claim is false in this basis); two critical walls moved by the same unit, which is the typical effect of the voltage law; a partner with costs and two limits. I expect the statement for one balance to hold in general if the partner is the *widest* coordinate; not proved.

## 6.3 Adaptive bases

May the basis follow the state? Let $P_J$ be the sampler with basis $J$; every $P_J$ leaves $\pi$ invariant and contracts the relative entropy by $1-\lambda_J\le1-\lambda$ (Theorems 1 and 4, Theorem 6 in 05 §5.5).

**Exact, nothing to add:**
1. The choice depends only on what the draws do not change: weather, capacities, other steps held fixed, or an independent pilot chain.
2. The choice adapts during burn-in and is then frozen.
3. The choice has probability $p_J(x)$ at the current state $x$, and the draw along the line uses the density $\pi(y)\,p_J(y)$ instead of $\pi(y)$. Detailed balance: $\pi(x)p_J(x)\cdot\pi(y)p_J(y)/Z_{\rm line}$ is symmetric. The price is to evaluate the choice along the line. The rates of the theorems do not apply to this chain.

**Proposition 4 (choose, then hold).** Let $J$ be chosen by any rule from the state $X$ and the past, and then used for $L$ draws. With $\mu$ the law of $X$ and $I(J;X)$ the mutual information,
$$\mathrm{KL}(\text{law after }L\text{ draws}\,|\,\pi)\le(1-\lambda)^L\big(\mathrm{KL}(\mu|\pi)+I(J;X)\big),\qquad I(J;X)\le\log\#\{\text{bases in use}\}.$$

*Proof.* Given $J$ the state has a law $\mu_J$, and the $L$ draws use fresh randomness. Convexity and contraction: $\mathrm{KL}(\sum_Jp_J\mu_JP_J^L|\pi)\le(1-\lambda)^L\sum_Jp_J\mathrm{KL}(\mu_J|\pi)$. The chain rule gives $\sum_Jp_J\mathrm{KL}(\mu_J|\pi)=\mathrm{KL}(\mu|\pi)+I(J;X)$. $\square$

Repeating it, the bias settles at no more than $\frac{q}{1-q}\log\#$, $q=(1-\lambda)^L$. There are at most $2^{n+B}$ bases, so $\log\#=O(TN)$ for a year, and holding a basis for $L=\frac1\lambda\log(\log\#/\epsilon)$ draws, i.e. **of the order of $\log(TN/\epsilon)$ relaxation times**, makes it smaller than $\epsilon$. The bound says what matters: not how often the basis changes, but how much the choice reveals about the present state. A choice from the
state many sweeps ago, or from other chains, reveals little.

*Not covered:* a new basis from the present state at every draw, without the weight of point 3. That has a different stationary law. Two ways to follow the state at every draw and stay exact, without a weight, are in [08_full_model.md](08_full_model.md) §8.7: choose the basis from an auxiliary variable, or choose the held coordinates one after another.

## 6.4 Open

1. One balance with units pressing both ways, partner = widest coordinate; and with it 02 §2.1 for unequal boxes and costs.
2. Two critical walls moved by the same units (voltage law). Step 3 needs one partner per unit. *Solved in 08 (Theorem 7) for an ensemble whose density vanishes at the limits; open for the flat one.*
3. A temperature-free version of Theorem 6: there only the compensating coordinates pay a condition number, but they still pay it.
