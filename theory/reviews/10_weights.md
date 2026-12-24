# Review 10: which weights (29 §29.8) and the exact weights (29 §29.9)

2026-12-24. Independent re-derivation of Propositions 28 and 29 and the remarks after them, plus one few-second script (curvature of 28 (1) against finite differences, a second fixed point, 29 on an unbounded 2-d polyhedron; scratchpad `referee10/`, not kept in the repository). The measured tables were not rerun. Nothing else changed.

## In short

| statement | verdict |
|---|---|
| Prop. 28 (1) | **correct after repair**: $w$ is not unique as defined (zero weights also solve); attainment needs one line. Formulas and bounds are right |
| Prop. 28 (2) | **correct** |
| Prop. 28 (3) | **correct after repair** (wording: a ratio of responses; the ball is a continuum limit) |
| Prop. 29 (1) | **correct after repair**: false if one facet is listed twice |
| Prop. 29 (2) | **correct after repair**: $p_i=0$ and uniqueness with zero weights not argued |
| Prop. 29 (3) | **correct** (with the convention of (1)) |
| remarks | several are estimates or toy measurements worded as facts; the last two need a rewording |

## Proposition 28

### (1) correct after repair
- **Gap.** For $0<e<1$, $w_i=0$ solves $w_i=w_i^e\,a_i^\top M^{-1}a_i/u_i^2$ whatever $a_i$ is. So "let $w$ solve" does not fix $w$ (checked: a second solution with $w_1=0$ and a smaller $\det M$). Uniqueness holds for the maximiser, i.e. the solution positive on every $a_i\ne0$.
- **Gap.** "The rest as in 26" hides the walls: $w$ depends on $x$ and could a priori shrink where $u_i\to0$.
- Checked and right: $\sum w=n$; $\frac d{dt}\frac12\log\det M=-\sum w\eta$ (also at $e=0$); $[(1-e)+eR]\,\omega=-2(1-R)\eta$; $W^{-1/2}(P\circ P)W^{-1/2}\succeq0$ (Schur product) with $R$ row-stochastic, so spectrum in $[0,1]$; bounds $1$ and $\frac{3-e}{1-e}$; the curvature (equals $3\Sigma-2P\circ P$ form at $e=0$); convexity of $V_e$.
- **Repair** (statement): "for $0\le e<1$ let $w=w(u)$ be the solution, **positive on every limit with $a_i\ne0$**, of … (limits with $a_i=0$ do not depend on $x$: drop them)."
- **Repair** (first lines of the proof): "For $e=0$, $w_i=a_i^\top M^{-1}a_i/u_i^2$ is explicit. For $0<e<1$, $F(w)=\log\det(\sum_iw_i^ea_ia_i^\top/u_i^2)-e\sum_iw_i$ is strictly concave on $w\ge0$ and tends to $-\infty$ at infinity, so it has one maximiser. There $w_i>0$, since $\partial F/\partial w_i\to+\infty$ as $w_i\to0$; its stationarity is the equation of $w$, and every positive solution is stationary, hence the maximiser."
- **Repair** (attainment, add before "the rest as in 26"): "Comparing $F(w)$ with its value at $w_i=n/m$ gives $\log\det M\ge\log\det(A^\top U^{-2}A)+en\log(n/m)$. So $V_e$'s objective is at least that of $e=0$ minus a constant: it grows at the walls and along unbounded directions, and the minimum is attained. It is unique, since the second derivative is at least $\sum w\eta^2>0$ for $\delta\ne0$."

### (2) correct
$|v_i|^2=w_i^{1-e}$, $\sum w_i\hat v_i\hat v_i^\top=M^{-1/2}MM^{-1/2}=1$, $c\cdot\delta=\sum w_iv_i\cdot h$, each factor integrates to $\mathrm e/|v_i|$; Brascamp–Lieb gives the bound. No lower bound is claimed (the $n\log2$ of 26 (2) does not carry over as it stands).

### (3) correct after repair
- Re-derived: cube $R\eta=0$, simplex $R\eta=\frac{n-1}n\eta$, ball $R\eta=0$ ($R$ becomes $\eta\mapsto n\,\mathrm E_\phi[(\theta\cdot\phi)^2\eta(\phi)]$, even in $\theta$). Ratios of $H^{-1}$ to the covariance: cube $\frac{3(1-e)}{3-e}$, simplex $\frac{(n-e)(n+2)}{n(n-e+2)}$, ball $\frac{(1-e)(n+2)}{3-e}$, all as stated.
- "Exact" means: the derivative of the centre in $c$ at $c=0$ equals minus the covariance. It says nothing at finite $c$. "Too small by $X$" reads as a difference.
- With infinitely many tangent planes $M$ and $w$ need a measure on the limits; the statement holds for the uniform one (the limit of evenly spread planes).
- **Repair:** "3. *Response to a small cost* ($H^{-1}$, $H$ the curvature at $c=0$, against the covariance of the flat law): on cubes and simplices $H^{-1}$ equals the covariance for $e=0$, and otherwise is $\frac{3(1-e)}{3-e}$ and $\frac{(n-e)(n+2)}{n(n-e+2)}$ times it (<1). On a ball (all tangent planes as limits, uniformly weighted: sums over limits become integrals) it equals the covariance for $e=\frac{n-1}{n+1}$, i.e. $p=n+1$, and is $\frac{n+2}3$ times it for $e=0$."

## Proposition 29

### (1) correct after repair
- **Gap.** If two limits cut the same facet ($u_j=\lambda u_i$), both distances have positive density at 0 and the facet is counted twice: $A^\top p=c$ fails. If they coincide only at one $\kappa$ with different $b$, $\log Z$ has no derivative there.
- Fine: redundant limits and limits touching only a face of lower dimension have density 0 at 0; unbounded polyhedron: $Z<\infty$ forces exponential decay, so the far boundary term vanishes and all moments are finite ("finite mean" is automatic); $A$ does not depend on $\kappa$ by 29.1.
- **Repair** (after the definition of $p_i$): "$p_i$ is the limit at $0^+$ of the density of $u_i$; it is 0 for limits that do not cut a facet, and for $a_i=0$. Each facet is counted once: of several limits cutting the same facet, one carries $p$ and the others 0 (or they share it; $p_iu_i$ summed over them is the same). The derivative in $\kappa$ is for $\kappa$ at which no two limits with different $b$ cut the same facet." In the proof add: "(the integrals over a large sphere vanish, by the exponential decay)".

### (2) correct after repair
- The log-concavity step is right for $p_i>0$ (concave $\log g-\log(p_ie^{-p_iu})$, 0 at $0^+$, so one sign change from $+$ to $-$; both integrate to 1, hence mean $\le1/p_i$). For $p_i=0$ the logarithm is undefined, but $w^*_i=0$ trivially. $\bar u>0$ as $E[x]$ is interior.
- **Gap.** 29.3 defines the centre for positive weights; here some vanish. It is still unique and attained. **Repair** (add): "For $p_i=0$, $w_i^*=0$. The limits with $p_i>0$ are the facets; they describe the same set, which contains no line, so their rows have full column rank. Hence $c\cdot x-\sum_{w_i^*>0}w_i^*\log u_i$ is strictly convex on the interior of the same set, and $E[x]$, being a stationary point there, is its one minimiser."

### (3) correct
The field $(x-x_0)e^{-c\cdot x}$ at $x_0=0$: $n-c\cdot E[x]=p\cdot b$; $p\ge0$, $A^\top p=c$, dual value $-p\cdot b$.

## Remarks: proved, measured, or estimated
- After 28, "few limits want $e=0$, many nearly equal ones $e$ near 1": three symmetric examples; on the ball $e$ follows the **dimension** (infinitely many limits at every $n$). **Repair:** "… neither end is right in general: cubes and simplices want $e=0$, a ball in high dimension $e$ near 1; so do many copies of one limit, which $e=0$ over-counts." "The best exponent grows with the number of limits per variable": the table also shows growth with dimension at 2 per variable; say "with size and with limits per variable". "At the right one the mean … comes out to 0.04 spreads": add "(measured, random polytopes up to 20 dimensions)".
- Hot capacities, "a start … and a check": nine to 25 nodes only, sums off 0.2–0.6 spreads, and §29.9 shows that such errors grow with size. **Repair:** "So on the toys the averages … come from one convex problem too: a start … ; whether it serves as a check at size is open (§29.9)." The weights $r\sigma+\tau$ are a recipe, not derived in the note.
- Valley argument: the bound $\frac14\sum a_j^2$ is proved (Popoviciu) only if the forces of the kinks are independent, i.e. separate units with one capacity; in a network every force depends on all weights. "Vanishes against the curvature" assumes the curvature stays while the slope is split. **Repair:** "*Why, in a model with one capacity and separate units:* … variance at most $\frac14\sum a_j^2$; with the total slope and the curvature fixed, this vanishes when the slope is split into many kinks. That the same holds in a network, and that a common random force is the cure, is an inference."
- "$\varepsilon\sqrt n$": for the total cost it is rigorous as a lower bound (the variance of $c\cdot x$ under a flat law is at most $n$, varentropy bound), given the offset $\varepsilon n$. For other sums it needs errors of one sign and a spread growing like $\sqrt n$. **Repair:** "A local error $\varepsilon$ of one sign is of order $\varepsilon\sqrt n$ spreads …; no recipe with such an error can be a check at growing size."
- "$\log(10\,\varepsilon\sqrt n)$ relaxation times": an estimate (one exponential with prefactor 1; a spectral gap alone gives a far larger prefactor), not measured. The numbers follow with $n\approx10^9$ at $N=T=10\,000$. **Repair:** "… if the error decays like one exponential with the relaxation time $\tau$, about $\ln(10\,\varepsilon\sqrt n)\,\tau$ are needed: about 3 here, 7 to 8 at $N=T=10\,000$ ($n\approx10^9$). An estimate; X22 tests it."
- Measuring $w^*$: the conclusion stands, the wording understates it. With round stiffness $K=100k$, the force has **variance** $K$, and in the Gaussian two-block case its average reaches 0.1 spreads after about $100\,K/k$ rounds, i.e. 100 relaxation times, against a few for burn-in. It is an estimate for this estimator. **Repair:** "… has in every round a variance of about the stiffness of the round, a hundred times that of the coordinate; its mean to 0.1 spreads so needs of the order of a hundred relaxation times, far more than waiting (estimate)."
- "The error of a slow coordinate is $\sum(w_i-w_i^*)(a_i\cdot v)/u_i$ over its stiffness": add "to first order, for an eigendirection $v$ of the curvature".
- By-product (bound on the optimum): right by 29 (3) and weak duality; only the mean cost is needed, not the prices. It bounds the optimum of the problem that was sampled ($n$ counts its free variables), and only for an arrived run: an unarrived one has too high a mean cost and can give a false bound. **Repair:** "… so an arrived run bounds the optimum of the sampled problem from below by its mean cost minus $n/\beta$ (up to the noise of that mean), without a linear program; before arrival the number is not a bound."
