# Review 9: the price function and random weights (29), the capacity block (28), pairs of chains (25 §25.6)

2026-12-24. Independent check by re-derivation, plus one one-thread script of a few seconds (scratchpad `referee09/`, not kept in the repository). The repository's check scripts were not run. The measured tables of 29 and 28 were not checked. Nothing else changed.

## In short

| statement | verdict | severity |
|---|---|---|
| Prop. 26 (1), convexity and prices | **holds**; attainment of the minimum not argued | minor |
| Prop. 26 (2), both bounds | **holds**; but the lower bound is very weak, and a much better one is one line | the text after it over-claims; moderate |
| Prop. 26 (3), affine maps, constancy | invariances **hold**; "so constant whenever the sets are affine images" is **false as written** | real error, easy repair |
| Prop. 26 (4) | **holds** | none |
| Barvinok–Hartigan at the plain centre | **holds up to a constant** $n+(m-n)(1-\tfrac12\log2\pi)$ | minor, say it |
| Prop. 27 (1), (2) | **holds** | minor: state a non-empty interior |
| Prop. 27 (3), "exactly where $J$ depends on $p$ only" | "where": **holds**; "exactly": **not proved** | moderate, one word |
| gamma recipe, corners and intervals without cost | **holds** for the dispatch, not for the law of the prices | minor |
| "shapes of near-equal limits add up to those of one limit" | **false** once their total leverage exceeds ½ | moderate (it motivates the recipe) |
| Prop. 24 | **holds**; positive definiteness of $A$ to be stated | minor |
| Prop. 25 | **holds**; say that the $\omega_t$ are i.i.d. | minor |

## 1. Proposition 26

### (1) holds
- With $z=\dot u/u$, $\dot z=-z^2$: first derivative $-\sum\sigma_iz_i$. $\dot\sigma_i=-2z_i\sigma_i+2\sum_jP_{ij}^2z_j$, so the second is $3\sum\sigma z^2-2z^\top(P\circ P)z$.
- $P^2=P=P^\top$ gives row sums of $P\circ P$ equal to $\sigma_i$. $\Sigma-P\circ P$ is then a graph Laplacian, so $\ge0$. Second derivative $\ge\sum\sigma z^2\ge0$, jointly in $(x,\kappa)$ on a convex domain. Partial minimisation and the envelope give the rest.
- **Missing: the minimum exists.** Feasible interior non-empty and $Z<\infty$ give $c\cdot d>0$ for every $d\ne0$ with $Ad\ge0$, so $c\cdot x$ grows linearly on the set while $\log\det$ falls at most like a logarithm; at a finite wall $\log\det\to\infty$. It is unique, because $\sum\sigma z^2=0$ forces $A\delta=0$. (The lower bound of (2) holds at every $x$, so $V$ is bounded below, but that alone does not give attainment.)

### (2) holds
- Below: $|U^{-1}A\delta|\le1$ implies $|a_i\cdot\delta|\le u_i$, so the ellipsoid is feasible; Jensen on a symmetric set.
- Above: $Q^\top Q=1$, $\sum\sigma_i\hat q_i\hat q_i^\top=Q^\top Q=1$, $f_i(\hat q_i\cdot h)^{\sigma_i}=e^{-\sigma_iQ_i\cdot h}$ on $Q_i\cdot h\ge-1$, $\int f_i=e/\sqrt{\sigma_i}$. The geometric Brascamp–Lieb inequality applies: unit vectors, weights resolving the identity, non-negative integrable $f_i$. No boundedness of the set is needed (the right side is finite, so it even implies $Z<\infty$ at any stationary point).
- $\sigma_i=0$ means $a_i=0$: drop the factor, $0\log(1/0)=0$. $\sigma_i=1$ is harmless.
- **The lower bound is weak.** $\log\mathrm{vol}(B_n)\approx-\frac n2\log\frac n{2\pi e}$, so the gap between the two bounds grows like $n\log n$. "The two are rigorously tied together" is not supported in any useful sense.
- **Repair (better bound, same proof).** The body $\{h:|Q_i\cdot h|\le1\ \forall i\}$ is also feasible and symmetric. It is a central section of the cube $[-1,1]^m$ by an $n$-dimensional subspace, so by Vaaler's theorem (1979) its volume is at least $2^n$. Jensen then gives
$$\log Z+V\ge n\log2\qquad(\text{at }x^*;\text{ indeed at every }x).$$
With this the bounds are $0.69\,n\le\log Z+V\le n+\frac n2\log\frac mn$: linear in $n$ for bounded $m/n$. It also covers a good part of the open "$\log Z+V\ge n$".
- "The upper bound exceeds $n$ only through limits that are neither binding nor irrelevant": true in the sense $0<\sigma_i<1$, but many small leverages add up (all $\sigma=n/m$ gives $\frac n2\log\frac mn$).

### (3) the invariances hold, the conclusion needs a condition
- $x=Ty+s$ adds $-c\cdot s+\log|\det T|$ to both $V$ and $-\log Z$; scaling a row leaves $U^{-1}A$ and the set; block structure adds. All correct.
- **The sentence "so constant whenever the feasible sets of all $\kappa$, with their costs, are affine images of each other" is false.** $V$ depends on the list of limits, not only on the set. Set $[0,1]$, $c=0$, plus a redundant limit $x\le\kappa$, $\kappa>1$: $Z=1$ for all $\kappa$, but $V=1.180,\ 1.067,\ 1.040$ at $\kappa=1.1,2,10$.
- **Repair:** "… whenever an affine map $x\mapsto Tx+s$ takes the limits of one $\kappa$ to those of the other one by one, $u_i(Tx+s;\kappa')=\lambda_i\,u_i(x;\kappa)$ with $\lambda_i>0$, and $T^\top c=c$ (the cost changes by a constant only)." The listed examples (corners, intervals and simplices without cost, products) satisfy this, so nothing else in the note changes.

### (4) holds
Envelope; $x^*$ solves $c+\nabla\tfrac12\log\det=0$ with Hessian $F=A^\top U^{-1}(3\Sigma-2P\circ P)U^{-1}A$, so $\partial x^*/\partial c=-F^{-1}$.

### The statements around it
- **Barvinok–Hartigan.** Slacks: $\{u\ge0:N^\top u=N^\top b\}$, $N$ an orthonormal basis of $\ker A^\top$. Their Gaussian maximum-entropy estimate at the analytic centre (with the cost as a linear tilt, which I added by the same argument; I did not open the paper), together with $\det(N^\top U^2N)=\prod u_i^2\,\det(A^\top U^{-2}A)/\det(A^\top A)$, gives
$$\log Z\approx-\Big(c\cdot x+\tfrac12\log\det(A^\top U^{-2}A)\Big)+n+(m-n)\big(1-\tfrac12\log2\pi\big).$$
So the two agree as functions of $\kappa$ and in all prices, not as values: "$n$" versus "$n+0.081\,(m-n)+\dots$". **Repair:** "up to a constant independent of $\kappa$".
- On the interval: $\log Z+V\in[1.000,1.040]$, with the plain centre $[1.000,1.054]$. "At most 0.04 instead of 0.055 off" is right as distance from $n=1$ (not from the Barvinok–Hartigan constant 1.081).
- "On an interval its price for the length is twice the true one": only **without cost**.
- Simplex values $n+0.04$ ($n=1$) and $\to n+1-\frac12\log2\pi=n+0.081$: confirmed by algebra.

## 2. Proposition 27

### (1), (2) hold
- For $g>0$ and any $p_0\in D$, $c\cdot x-\sum g\log u=\sum(p_{0i}u_i-g_i\log u_i)-p_0\cdot b$: coercive and strictly convex. So **existence follows from $D\ne\emptyset$ and a non-empty feasible interior** (then $Z<\infty$ is automatic). The interior condition should be stated.
- $\sum g=c\cdot x+b\cdot p$; the Jacobian $[\mathrm{diag}(p)A,\ \mathrm{diag}(u)N]$ and the block-triangular reduction are right. "Volume on $D$" is the $(m-n)$-dimensional Lebesgue measure of the affine set $D$, in the coordinates $p=p_0+Ns$ with $N$ orthonormal; that is consistent with $J$.

### (3): "exactly" is not proved
The law of $x$ is $e^{-c\cdot x}\int_De^{-b\cdot p}J(x,p)\,dp$. It is flat iff **the integral** is independent of $x$. $J$ independent of $x$ is sufficient; that it is necessary is not shown (by Cauchy–Binet $J$ is a sum of positive terms in $p$ times products of $u_i(x)$, and only their weighted sum must be constant). **Repair:** "in particular where".
- Corner ($J=\prod p_i|\det A|$), simplex ($J=q^nW\cdot$const), intervals, products: confirmed.
- Interval with cost: $J=(W-x+qW)/\sqrt2$, $dp=\sqrt2\,dq$, weight $e^{-qW}$; integrates to $(1+W-x)/W$. Confirmed.

### The gamma recipe
- Corners: $\sigma_i=1$, shape 1, mean 1: the exact weights. Intervals without cost: $\sigma=\frac12$, two exponentials of mean $\frac12$, $x/W$ uniform. **Holds for $x$.** The law of the prices is *not* that of Prop. 27 (the mean price is $1/W$, with unit weights $2/W$). It also is exact for simplices without cost and products of these and corners.
- "The centre with the mean weights is the volumetric centre": holds (stationarity and strict convexity).
- **"The shapes of near-equal limits add up to those of one limit": false in general.** $k$ copies of one limit have total leverage $\sigma_{\rm tot}$ and summed shape $2\sigma_{\rm tot}$ (for $2\sigma_{\rm tot}/k\le1$), which equals the shape of one limit, $\min(1,\cdot)$, only if $\sigma_{\rm tot}\le\frac12$. And copies move the volumetric centre towards them. On $[0,1]$ without cost, $k=10$: summed shape 1.37; $k=2920$: 1.87 instead of 1. **Repair:** "add up to twice their total leverage, at most 2", or drop the clause.

## 3. Proposition 24 (28)
Holds. $R_t$ maps a tile's variables to the same tile, so the block part commutes with the sum; $\Lambda$ is inside the blocks; $\hat F_t\le K_tF_t$ and $F_t\le p_t\hat F_t$ add, with $K,p\ge1$ for $\Lambda\ge0$; $p_t\le$ number of tiles for $F_t\ge0$.
- **To state:** $A$ (the whole matrix) is positive definite and $F_t\ge0$; the proof uses both.
- "$T$ does not appear": true of the formula. $K$ and $p$ are maxima over the steps, so they are independent of $T$ only if the worst step is.

## 4. Proposition 25 (25 §25.6)
Holds. $X_0$ is independent of $(Y_0,\omega)$, hence of $Y_t$, and $Y_t\sim\pi$; the two cross terms are $(\mathbb E_\pi f)^2$; $\mathbb E\Delta_0^2=2\mathrm{Var}f$; Cauchy–Schwarz gives the bound. No reversibility needed.
- **To state:** the $\omega_t$ are independent and identically distributed, $\mathrm{Var}f>0$ for the correlation.
- A common $t_0$ with reflections (state $(x,t)$, $t$ independent of $x$) is indeed harmless **for functions of $x$ only**; for this the two full states are not independent, so it is an extension of the statement, not a case of it. Say "$f$ of $x$ only" there.
- "One curve bounds all": right in expectation, $\mathrm{rms}\,|\mathrm{corr}|\le(\mathbb E D_t^2/2)^{1/2}$. One run gives a sample of $D_t^2$, not the expectation. The note already flags the tilted starts.

## 5. Claims beyond what is proved
1. 29.1, "the two are rigorously tied together": see §1; with the present lower bound the slack is of order $n\log n$. Even with the repaired bound, (2) bounds values, not prices or means.
2. 29.1, (3) "so constant whenever … affine images": false as written.
3. 29.1, Barvinok–Hartigan: equality only up to a constant; the cost term is not something I can attribute to the paper.
4. 29.1, "its price is twice the true one": without cost only.
5. 29.3, Prop. 27 (3) "exactly where".
6. 29.3, "the shapes … add up to those of one limit".
7. 29 "In short": "the density of the draws is known exactly". Known is the joint density of $(x,p)$ (for exponential weights in Prop. 27; for the gamma weights by the same Jacobian). The density of the draws $x$ is an integral over $D$.
8. 29 "In short": draws "could hardly be told from long runs" with "spreads within 7 %": the table has total cost up to 0.60 spreads off and ratios down to 0.90. The next bullet on limits says so; the headline should too.
9. 29.6, "this cannot [be wrong by not having arrived]": true, but it can be wrong by an unknown bias; "independent check" holds to the accuracy of §29.2 only.
10. 28 "In short" and 28.5 item 2, "the joint draw at one temperature at any size": tested to 256 nodes with a slow growth the note itself reports.
11. 28.5 item 1, "known gap … near $n/\beta$": what the barrier centre certifies is $m/\beta$ ($m$ limits). $n/\beta$ is what is typically observed.
