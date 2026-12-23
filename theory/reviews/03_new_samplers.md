# Review 3: other ways to sample the dispatch, with proofs where possible

2026-12-23. Search for samplers that are *not* Gibbs steps along directions. Nineteen ideas were written down before any project note was read. Marks: **[T]** published theorem, **[P]** proved here, read by nobody else.

## Answer

1. **Best idea: draw all units independently, then solve one convex problem that restores all balances.** The result is one independent sample, for any network, voltage law and temperature: no chain, no mixing time. Its density is known in closed form: $e^{-\beta C}J(x)$ with an explicit, slowly varying $J$. **[P]**
2. Its price: it is not the flat density. On two recorded 40-node steps cost, gas and dump agree with the flat law to within the sampling error (6 % of their spread); line flows are typically 10–25 % narrower and lines sit at their limit 25–45 % less often.
3. **Its free energy is a closed formula**, convex and smooth in the capacities. So the capacities can be sampled without any dispatch sampling, hence without lag and noise: about $L\sqrt d$ convex solves, $d$ capacities, $L$ a curvature number. **[P]+[T]**
4. Long stores are the weak spot: as plain variables their level is pinned like $1/\sqrt T$. An exact step in time cures that, with a proof for one store in a meshed grid; many stores are open.
5. For the flat density I have no new proof beyond one store at one node. There the new sampler gives independent starts.

| idea | rung with proof | rung as conjecture | cost per sample | where it breaks |
|---|---|---|---|---|
| **A. Independent draws + one convex solve** | 1–5, density $e^{-\beta C}J$ | flat density after a few ordinary sweeps from this start | about 10 Newton steps, each $O(TN^{3/2})$ without stores on a near-planar grid | $J$ pins long stores; not flat |
| **B. Closed free energy for the capacities** | 6; 7 for a fixed set of weather years; law of A | the same capacities as with the flat density | $\tilde O(L\sqrt d)$ convex solves of the year | $L$ (curvature against spread) not bounded in $N$ |
| **C. Exact in space × exact in time** | 4, and 5 with one store | 5 with all stores, drawn in turn | $T\times$ (grid of levels) small solves | several stores that replace each other |
| D. Face heights and monotone coupling from the past | 4 with one store; one step on an outerplanar grid without voltage law; flat | – | polynomial, not near-linear | two power-limited stores plus generation at one node; any voltage law |
| E. LP cost instead of the free energy | 6 (dispatch at zero temperature) | – | $\tilde O(M^2/C_{\rm PI})$ LP values | known here as "option A"; kinks |
| F. LP basis: independent exponentials, reject | 1–5 when very cold; flat | – | one tableau product per try | acceptance 0–4 % for a *single* 40-node step |

## A. Independent draws and one convex solve

**Setting.** Variables $0<x_j<u_j$ with cost $c_j$ (units, shed, dump, flows, store powers, levels), equations $Ax=b$ with full row rank $k$ (balances, voltage law on loops, store equations), and a point strictly inside.

**Algorithm.**
1. *Once:* prices $\pi$ that minimise $\Psi(\pi)=\pi\cdot b+\sum_j\log z_j$, where $z_j=\int_0^{u_j}e^{-r_jx}dx$ and $r_j=\beta c_j+a_j\cdot\pi$ ($a_j$ is column $j$ of $A$). At the minimum the means $m_j$ of the laws $f_j=e^{-r_jx}/z_j$ satisfy $Am=b$.
2. Draw $y_j\sim f_j$, all independent.
3. Fix a positive function $\tau_j(x)$ that vanishes linearly at both limits, and $\varphi_j''=1/\tau_j$. Return the minimiser of $\sum_j\varphi_j(x_j)-\varphi_j'(y_j)\,x_j$ subject to $Ax=b$.

I use $\tau_j=s_j\,x(1-x/u_j)$ with $\mathbb E\tau_j=\mathrm{Var}f_j$. Then $x_j=u_j\,\sigma\big(s_j(\varphi_j'(y_j)-a_j\cdot\lambda)\big)$, $\sigma$ the logistic function. Only $\lambda\in\mathbb R^k$ is unknown: Newton's method with $A\,\mathrm{diag}(\tau)A^\top$, as in an interior-point solver.

**Theorem A [P].** The output has density proportional to $e^{-\beta C(x)}J(x)$ on the dispatch polytope, with
$$J(x)=\det\!\big(A\tau(x)A^\top\big)\int_{\mathbb R^k}\prod_j\frac{q_j(\varphi_j'(x_j)+a_j\cdot\lambda)}{q_j(\varphi_j'(x_j))}\,d\lambda,\qquad q_j(\varphi_j'(x))=f_j(x)\tau_j(x).$$
With this $J$ the partition function is $Z_J=e^{\Psi(\pi)}$, up to a factor that depends on $A$ only.

*Proof.* Let $g_j=\varphi_j'(y_j)$; since $\tau_j$ vanishes linearly, $g_j$ ranges over $\mathbb R$, with density $q_j$. The minimiser exists, is unique and lies inside, because $\varphi_j'\to\mp\infty$ at the limits. Its optimality condition is $g=\varphi'(x)+A^\top\lambda$ with a unique $\lambda$ (full rank). So $g\leftrightarrow(x,\lambda)$ is a smooth bijection of $\mathbb R^n$ onto (interior) $\times\,\mathbb R^k$. With $D=\mathrm{diag}(1/\tau)$ and $E$ an orthonormal basis of $\ker A$ the Jacobian is
$|\det[DE,A^\top]|=\det D\,\det(AD^{-1}A^\top)\,\det(AA^\top)^{-1/2}$. Multiply by $\prod q_j(g_j)$, use $q_j(\varphi_j'(x_j))/\tau_j=f_j(x_j)$ and integrate over $\lambda$. Finally $\prod f_j(x_j)=e^{-\beta C(x)}e^{-\pi\cdot b}/\prod z_j$ on $Ax=b$. $\square$

**How flat is it?**
- *Exactly flat* for one sum constraint on $x\ge0$ with equal rates and $\tau=x/r$: then $x_j=y_j/\sum y$, the classical construction.
- If $\tau_j$ is the Stein kernel of $f_j$ (mine is close to it), then $\partial_g\log q_j=-(x-m_j)$ and $\partial_g^2\log q_j=-\tau_j$. The linear terms cancel because $Ax=Am$, and to leading order $J\propto\det(A\tau(x)A^\top)^{1/2}$. This varies only with the *total* freedom in a balance; the factor $\prod u_a^b$ of note 08 acts on every single limit.
- *Test of the theorem.* $\mathbb E[1/J]$, suitably normalised, must be the density of $\sum y$ at $b$. Equal boxes, half full: 0.7476 ± 0.0019 (exact 3/4, $n=3$), 0.6656 ± 0.0016 (2/3, $n=4$), 0.4796 ± 0.0007 (151/315, $n=8$).

*One recorded step at 40 nodes*, voltage law, hard line limits, given storage: 237 variables, 81 equations. 300 samples against 120 sweeps of exact flat line draws (started from the samples; its second quarter and last half agree). Mean (standard deviation):

| | day 200, new | flat | day 300, new | flat |
|---|---|---|---|---|
| excess cost, MEUR/day | 2.35 (0.25) | 2.33 (0.24) | 2.70 (0.25) | 2.71 (0.26) |
| gas, GW | 2.63 (0.55) | 2.59 (0.54) | 22.96 (0.05) | 22.96 (0.06) |
| lines at a limit (within 2 %) | 0.25 | 0.46 | 0.31 | 0.41 |
| spread of a line flow, new/flat, 10/50/90 % | 0.75 / 0.88 / 1.22 | | 0.70 / 0.77 / 0.92 | |

About 10 Newton steps and 2.4 ms per sample on one thread (cold start, dense algebra).

**Where it breaks.**
- *Long stores.* If the levels of $T$ steps are tied together, the solve averages $T$ independent draws, so the common level spreads like $1/\sqrt T$: the defect of 11 §11.2. At $T=12$ and a store of size 8: 0.94, flat about 1.4 or more. Larger $s_j$ on levels repairs only part of it.
- *An accept test for the flat density* fails: for a single 40-node step the logarithm of the weight has standard deviation 5 to 6 (effective sample size about 1 %).
- *Relatives.* Randomise-then-optimise ([Bardsley et al. 2014](https://dspace.mit.edu/handle/1721.1/92545), density in [2002.06358](https://ar5iv.arxiv.org/html/2002.06358)) uses the same change of variables with Gaussian noise. I found no version with hard limits and the closed $Z_J$, in a brief search.

**Does the change earn its place?** Against the factor $b$: yes. It is closer to flat and has no mixing time. Against the flat density: as an independent check and a start, yes; as a replacement only if narrower line flows are acceptable.

## B. Capacities without dispatch sampling

**Theorem B1 [P].** If $u_j$ and $b$ are affine in the capacities $K$ and $A$ is fixed (frozen impedances), then $F_J(K)=-\frac1\beta\log Z_J(K)$ is convex. Its gradient needs only the prices: $-\beta\,\partial_KF_J=\pi\cdot\partial_Kb+\sum_jf_j(u_j)\,\partial_Ku_j$.

*Proof.* $-\log Z_J=\max_\pi\big[-\pi\cdot b-\sum_j\log z_j\big]$. For fixed $\pi$, $\log z(r,u)$ is concave in $u$ (its second derivative is $-e^{-ru}/z^2$), so the bracket is convex in $K$, and so is a maximum of such functions. The gradient is the envelope theorem. $\square$

The score of a unit is thus the closed number $f_j(u_j)$, a smooth scarcity price. *Check* on day 200: for the seven units above 200 MW with a noticeable score, 0.98 to 1.08 times the score measured under the flat law. On day 10 (scarce) twelve such units agree within 0.3 %. **Two price-setting units do not:** in units of 1/capacity 1.2 against 5.7 (12 GW) and 1.3 against 1.1 (3.7 GW). I did not determine the statistical error there.

**Theorem B2 [T, hypotheses checked].** Let $\rho(K)\propto\exp(-\beta_k[\text{capital}(K)+F_J(K)])$ in $d$ dimensions, with $K+\kappa_0$ in place of $K$ and a smooth convex price outside the box. In coordinates where the covariance is 1, let $L$ bound the second derivative of $-\log\rho$. Then the proximal sampler reaches total variation $\delta$ in $\tilde O(L\sqrt d)$ evaluations of $F_J$.
*Why.* [Fan, Yuan, Chen 2023](https://arxiv.org/abs/2302.10081), Prop. 4 with $\alpha=1$, needs smoothness and a Poincaré inequality and gives $\tilde O(L\sqrt d/C_{\rm PI})$, with $O(1)$ function values per step. Klartag 2023 gives $1/C_{\rm PI}=O(\log d)$ for a log-concave law with covariance 1.

- One evaluation is one convex solve over the year, some ten factorisations of the size counted in note 10 §10.4.
- *Consequence:* no lag, no score noise, no averaging argument (problem D of the handover). Given $K$, the dispatch is drawn by A.
- *Weather:* with the mean of $F_J$ over $M$ fixed weather years convexity and proof stay. The error of $M$ years against the full prior is not bounded here.
- *Distance to the flat ensemble.* $\log Z-\log Z_J\approx-\frac12\log\det(2\pi AVA^\top)$, $V=\mathrm{diag}(\mathrm{Var}f_j)$. It enters $\rho$ with the factor $\beta_k/\beta=10^{-3}$. Per unit of $\log K$ its direct effect is at most $10^{-3}$ times the number of steps in which that unit sets the freedom: at most 0.4 at $T=365$, 9 at hourly steps, where the term should be added. An estimate, not a bound.
- An early requirement excluded one LP per weather sample. This is one smooth solve per capacity step and year; it must beat the present sweeps.

## C. Exact in space, exact in time

Fix the store levels $e_t$. The steps separate, and by A each has the closed partition function $Z_{J,t}(e_{t+1}-e_t)$, one small solve per value. The levels then follow
$$\rho(e)\ \propto\ \prod_tZ_{J,t}(e_{t+1}-e_t)\ \mathbf 1[0\le e_t\le E],$$
where each factor is log-concave (proof of B1, with $b$ in place of $K$).

**Theorem C [P].** One store anywhere in a meshed grid, shed and dump unlimited at every node, the store's power limits priced, first level given. Let $s$ bound the slope of all $\log Z_{J,t}$. With $G\ge8sTE$ grid cells, forward–backward sampling of the cell-constant kernel, followed by one accept test, is an **exact** sampler of $\rho$ with acceptance at least $e^{-1/4}$. Cost: $O(TG\log G)$ plus the solves for $Z_{J,t}$ on the grid.
*Proof.* Moving both ends inside their cells changes $e_{t+1}-e_t$ by at most $h=E/G$ from its value at the cell centres, so each factor changes by at most $e^{\pm sh}$ and the product by $e^{\pm sTh}$. The envelope $e^{sTh}\hat\rho$ is accepted with probability at least $e^{-2sTh}\ge e^{-1/4}$. $\square$ Then the dispatch: one draw of A per step.

- The level is not pinned here: its limits are treated exactly. The assumptions keep $s$ finite; a hard power limit would need smaller cells near its edge.
- $m$ stores at once cost $G^m$.
- The project's trajectory move (`ehmm.jl`) draws a store path given everything else but its node's gas unit. Here the whole grid is integrated out, so the store sees the network's price response.
- *Open:* stores drawn in turn. Two stores that replace each other need a draw along "one up, the other down" for the whole year.

## D. Where monotone methods end [P]

Without voltage law and losses the year is one flow on a graph of nodes × steps plus a ground node. If it is planar, flows are differences of face heights $h$, and the density $\prod g_a(h_l-h_r)$ with log-concave $g_a$ is log-supermodular. So single-face heat baths are monotone and coupling from the past gives samples of the *flat* density to any tolerance.
- *Planar:* one store at one node; one step on an outerplanar grid.
- *Not planar:* two power-limited stores and generation at one node, $T\ge3$. Contract each store's chain: with the ground they form $K_{3,3}$ with three steps. The voltage law removes the loops and with them the heights.
- Speed is that of local moves, so for one store C wins.

## Killed or parked, one line each

- **LP basis with rejection (F):** acceptance 0.04, 0, 0, 0 on four steps, 37 to 81 of the 81 basic variables violated in more than 1 % of the draws. Partial rejection ([Guo, Jerrum, Liu](https://arxiv.org/abs/1611.01647)) needs rare violations.
- **Sampling prices instead of quantities:** monotone for every loss-free network, but a law of prices, not of dispatch; equal prices form large rigid clusters.
- **Prices as auxiliary variable for the flat law:** needs negative or complex weights, since a positive mixture of exponentials is log-convex and our factors are log-concave.
- **Benders cuts as rejection envelope for the capacities:** exact, but the number of cuts is unknown and the inner sampler remains; B is smoother.
- **Random costs, then LP:** independent samples, but only corners. **Softened limits with Pólya–Gamma variables:** the project's Gamma rounds in other clothes.
- **Event chain, zig-zag:** no rate for polytopes with many limits. **Worm algorithms:** need loops, which the voltage law removes.
- **Particle filters in time, tree decomposition, low-rank messages:** exponential in the number of stores or cut lines, no rank bound.

## First thing to try

**Compute the closed capacity scores for one whole recorded year at 40 nodes and compare them with the scores of the equilibrium run.** One convex solve, no sampling. *Kill criterion:* units above 200 MW differ by more than the run's own error. If they agree, B can replace the dispatch in the capacity step at fixed weather.
Second: start the present sampler from whole years drawn by A and see whether cost and gas move.

*Checks.* About 105 s on one thread in all, more than the agreed minute. Scripts are in the session's scratch folder (`review3/`), not in the repository. Hard limits, shed and dump as separate variables, storage fixed.

## Addendum: check by the author of the notes (2026-12-23)
- **Theorem A holds.** Bijection, determinant and closed $Z_J$ re-derived; by quadrature the total mass is 1.000, 1.000 and 0.997 (three variables in boxes, one equation, three sets of prices; the last one at the accuracy of the grid). The formula holds for *any* prices $\pi$; the minimiser of $\Psi$ only makes $J$ flatter.
- **Theorem B1 holds.** What it says in plain words: $F_J$ is the optimal cost of the dispatch, smoothed at the temperature $1/\beta$ ($-\log Z_J=\max_\pi[\dots]$ is the dual of the linear program with an entropy term for every variable). It is close to "option A", without its kinks.
- *Not checked:* Theorem B2 (the paper of Fan, Yuan, Chen), Theorem C beyond reading it, section D.
- **The comparison on single steps was repeated** (`../scripts/check_solve_sampler.py`, state of 40 nodes, 300 samples, 80 sweeps of reference), with two further days:

| day | excess cost, MEUR: new / flat | gas, GW: new / flat | lines at a limit: new / flat | spread of line flows, new/flat, 10/50/90 % |
|---|---|---|---|---|
| 10 (scarce) | 2.64 (0.26) / 2.64 (0.25) | 155.12 / 155.12 | **0.03** / 0.20 | 0.74 / 0.85 / 0.97 |
| 80 | 2.65 (0.26) / 2.65 (0.25) | 62.38 / 62.38 | **0.06** / 0.20 | 0.72 / 0.81 / 0.91 |
| 200 | 2.35 (0.25) / 2.34 (0.24) | 2.63 / 2.60 | 0.25 / 0.46 | 0.75 / 0.88 / 1.22 |
| 300 | 2.71 (0.26) / 2.71 (0.26) | 22.96 / 22.96 | 0.35 / 0.44 | 0.71 / 0.81 / 0.92 |

- So cost and gas agree on all four days, but "25 to 45 % less often at a limit" is too favourable: it is 20 to 87 %.
- Capacity scores: units that are plainly scarce agree within 2 %. Units near the price-setting one do not: 1.34 against 1.10 (3.7 GW), 0.89 against 1.08 (6.1 GW) on day 10, 0.31 against 0.20 on day 80. These are the units whose capacity is hardest to judge, so the year has to be compared, not single scarce days.
- *Together with [02](02_sparsity.md):* the method needs solves with $A\,\mathrm{diag}(\tau)A^\top$, not directions. There the loss factor $K$ enters only through the number of iterations, roughly as $\sqrt K$.
