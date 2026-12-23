# 1. Entropy contraction of Gibbs steps along arbitrary directions

Status: Theorem 1 is proved here (regularity step repaired after a review, see "Regularity"), and
checked numerically by `scripts/check_theorem1.py`. It has not been read by anyone else yet. A search (2026-12-22) found no
earlier statement for sampling; the counterpart in convex optimisation is Jiang, Park, Xu (2507.01415).

## 1.1 What was known

Ascolani, Lavenant, Zanella (2410.00858), Theorem 3.2: for $\pi\propto e^{-U}$ on $\mathbb R^d$ split into $M$ *coordinate blocks*,
with $\nabla^2U\succeq\lambda^*D$ and block smoothness $L_m$ ($D=\mathrm{diag}(L_m)$), the random-scan Gibbs sampler satisfies
$\mathrm{KL}(\mu P|\pi)\le(1-\frac{1}{\kappa^*M})\mathrm{KL}(\mu|\pi)$, $\kappa^*=1/\lambda^*$. So $O(\kappa^* M\log)$ draws. Non-smooth convex terms are
allowed if each depends on one block only.

Two things are missing for us. The moves of the sampler are not coordinate blocks: a pair exchange, a tilt cell or an `upair` line
is a direction $\varphi_j$, there are many more directions than dimensions, and they overlap. And in the coordinates of the
dispatch, $\kappa^*$ grows with $N$ and $T$: the slow modes are long waves, which single-coordinate moves relax in $N^{2/d}$ or $T^2$
sweeps. Their proof uses triangular (Knothe) maps, which fit coordinate blocks; their Remark 5.6 says that for optimal-transport
maps no sign can be found for the entropy term. The proof below finds the sign for a step of the right size.

## 1.2 Theorem

**Theorem 1.** Let $\pi\propto e^{-U}$ on $\mathbb R^n$, $U\in C^2$, $\nabla^2U(x)\succeq H>0$ for all $x$. Let $V_j=\mathrm{range}(E_j)$, $j=1,\dots,J$, be
subspaces ($E_j$ of full column rank), with
$E_j^\top\nabla^2U(x)E_j\preceq L_j$ for all $x$. Let $P_j$ draw exactly from $\pi$ on $x+V_j$, and $P=\sum_jp_jP_j$ with fixed probabilities $p_j$. If
the $V_j$ with $p_j>0$ span $\mathbb R^n$, then for every $\mu$

$$\mathrm{KL}(\mu P|\pi)\le\sum_jp_j\mathrm{KL}(\mu P_j|\pi)\le(1-\lambda)\,\mathrm{KL}(\mu|\pi),\qquad
\lambda=\lambda_{\min}\Big(H^{1/2}\,B\,H^{1/2}\Big),\quad B=\sum_jp_jE_jL_j^{-1}E_j^\top .$$

For lines, $B=\sum_jp_j\varphi_j\varphi_j^\top/\ell_j$ with $\ell_j\ge\varphi_j^\top\nabla^2U\varphi_j$. $B$ is the additive Schwarz (BPX) preconditioner of the
moves, and $1/\lambda$ the condition number of the preconditioned Hessian: **the theory of multilevel preconditioners applies to the
sampler as it stands.** For Gaussian $\pi$ ($\nabla^2U\equiv H$, $L_j=E_j^\top HE_j$) $\lambda$ is exactly the spectral gap of $P$. In general the gap is
at least $\lambda$ (linearise around $\mu=\pi$).

*Remarks.* (i) On a linear constraint set (energy balance) take $\mathbb R^n$ to be the constraint space. (ii) Scaling a direction changes
nothing. (iii) $m$ draws contract by $(1-\lambda)^m$; $\log(1/\epsilon)$ and the logarithm of the initial entropy (of order $\log n$ from a start whose
entropy is polynomial in $n$) come on top.

## 1.3 Proof

Write $M=B^{-1}$, so $H\succeq\lambda M$ (which is what the definition of $\lambda$ says), and $|z|_M^2=z^\top Mz$. $\lambda M\preceq\nabla^2U$ gives
$\lambda\,E_j^\top ME_j\preceq L_j$, hence $n=\mathrm{tr}(BM)=\sum_jp_j\mathrm{tr}(L_j^{-1}E_j^\top ME_j)\le\frac1\lambda\sum_jp_j\dim V_j$, i.e.
$\lambda\le\sum_jp_j\dim V_j/n\le1$ (for lines $\lambda\le1/n$: never fewer than $n$ draws).

**Step 1, variational form** (ALZ Lemma 2.2). $\mathrm{KL}(\mu P_j|\pi)\le\mathrm{KL}(\nu|\pi)$ for every $\nu$ with the same law as $\mu$ modulo $V_j$.

**Step 2, the comparison laws.** Let $T$ be the optimal map from $\mu$ to $\pi$ for the cost $|x-y|_M^2$. Then $M\,DT(x)=:S(x)$ is symmetric positive
semidefinite. Put $z=T(x)-x$ and

$$T_j(x)=x+s\,E_jL_j^{-1}E_j^\top M z(x),\qquad 0<s\le\lambda .$$

$T_j$ moves only along $V_j$, so $\nu_j=(T_j)_\#\mu$ is allowed in Step 1. And $\sum_jp_j(T_j(x)-x)=s\,BMz=s\,z$.

**Step 3, the potential.** By $E_j^\top\nabla^2UE_j\preceq L_j$,
$U(T_jx)\le U(x)+s\langle\nabla U,E_jL_j^{-1}E_j^\top Mz\rangle+\frac{s^2}2z^\top ME_jL_j^{-1}E_j^\top Mz$. Averaged over $j$ the last terms are $s\langle\nabla U,z\rangle$ and
$\frac{s^2}2z^\top MBMz=\frac{s^2}2|z|_M^2$. Convexity, $U(Tx)\ge U(x)+\langle\nabla U,z\rangle+\frac\lambda2|z|_M^2$, turns this into

$$\sum_jp_jU(T_jx)\le(1-s)U(x)+sU(Tx)-\tfrac{s}{2}(\lambda-s)|z|_M^2\le(1-s)U(x)+sU(Tx).$$

**Step 4, the entropy.** $DT_j=I+s\,E_jL_j^{-1}E_j^\top(S-M)$. Let $A=M^{-1/2}SM^{-1/2}\succeq0$ and $W_j=s^{1/2}L_j^{-1/2}E_j^\top M^{1/2}$. By the determinant identity
$\det(I+XY)=\det(I+YX)$,

$$\det DT_j=\det\big(I-W_jW_j^\top+W_jAW_j^\top\big).$$

$W_jW_j^\top\preceq I$: since $\lambda M\preceq\nabla^2U$, $W_jW_j^\top=sL_j^{-1/2}E_j^\top ME_jL_j^{-1/2}\preceq\frac s\lambda I$. So with $Q_j=(I-W_jW_j^\top)^{1/2}$ the pair $(W_j,Q_j)$ satisfies
$W_jW_j^\top+Q_jQ_j^\top=I$, and the operator Jensen inequality for the operator concave logarithm (Hansen, Pedersen) gives

$$\log(Q_jIQ_j^\top+W_jAW_j^\top)\succeq Q_j(\log I)Q_j^\top+W_j(\log A)W_j^\top=W_j(\log A)W_j^\top .$$

Taking traces, $\log\det DT_j\ge\mathrm{tr}(W_j^\top W_j\log A)$, and
$\sum_jp_jW_j^\top W_j=s\,M^{1/2}BM^{1/2}=s\,I$, so $\sum_jp_j\log\det DT_j\ge s\log\det A=s\log\det DT$. This is the sign that is missing for a
full step along an optimal map; it holds here because the step $s\le\lambda$ keeps $W_jW_j^\top\preceq I$.

**Step 5.** $\mathrm{KL}((T_j)_\#\mu|\pi)=\int\mu\log\mu+\int U(T_jx)\mu-\int\log\det DT_j\,\mu+\log Z$. ($T_j$ is injective: along $V_j$ its
derivative is a positive matrix up to a similarity.) Average over $j$ and use Steps 3 and 4:
$\sum_jp_j\mathrm{KL}((T_j)_\#\mu|\pi)\le(1-s)\mathrm{KL}(\mu|\pi)+s\,\mathrm{KL}(T_\#\mu|\pi)=(1-s)\mathrm{KL}(\mu|\pi)$. Take $s=\lambda$. $\square$

*Regularity.* The Brenier map is only differentiable almost everywhere (Alexandrov) in general. That is enough here (argument of [reviews/01](reviews/01_proof_check.md), checked). Let $U$ grow at most quadratically and take $s<\lambda$; $T=M^{-1}\nabla\varphi$, $\varphi$ convex.
On a coset of $V_j$, in the coordinate $\zeta=L_j^{1/2}\xi$, $T_j$ is the gradient of $\psi=\frac12|\zeta|^2+s(\varphi-\frac12|\cdot|_M^2)$. Since $sE_j^\top ME_j\preceq\frac s\lambda L_j$, $\psi-\frac12(1-\frac s\lambda)|\zeta|^2$ is convex.
So $T_j$ is injective with Lipschitz inverse, McCann's change of variables holds with Alexandrov's second derivatives, and step 4 is needed almost everywhere only. Then $s\to\lambda$.

*Numerical check* (`scripts/check_theorem1.py`): 4 000 random Gaussian cases with overcomplete directions, largest (contraction factor − bound)
= −0.012; the bound equals the exact Gaussian gap to 2·10⁻¹⁵; 60 non-Gaussian cases in the plane (soft walls) by quadrature, −0.127. No violation.

## 1.4 What it gives for the dispatch

Let $\pi(v)\propto e^{-\beta C(v)}$ at fixed weather and capacities, with two changes to the piecewise linear cost: every kink is rounded, and every gas unit, store release and link gets a small quadratic cost. The second is needed as well: a linear cost with
rounded kinks has no curvature between them, and Theorem 1 needs $\nabla^2U\succeq H>0$ everywhere. Write the
Hessian as $D_{\rm gas}+A^\top D_{\rm line}A+\dots$, $D_{\rm gas}$ between $h$ and $\kappa h$, line curvatures at most $\Lambda$.

**(a) Pair exchanges over all distances, one step.** Direction $e_i-e_j$ with its flows; $\ell_{ij}\le2\kappa h+\Lambda R_{ij}$, where $R_{ij}$ is the energy of the
flow that carries 1 MW from $j$ to $i$ (the effective resistance, on a grid with equal lines). With $p_{ij}\propto\ell_{ij}$,

$$1/\lambda\le(N-1)\Big(\kappa+\frac{\Lambda\bar R}{2h}\Big),\qquad\bar R=\text{mean of }R_{ij}.$$

$\bar R$ is $O(\log N)$ on a planar grid with equal lines, $O(N)$ on a path. So $O(N\log N)$ draws for a relaxation time and $O(N\log^2N)$ for mixing, on a
mesh. With uniform $p$ the mean is replaced by the maximum.

**(b) Nodes of very different size** (width $w_i$, no lines): choose the first node with probability $\propto w_i^2$ (its variance), the partner uniformly.
Then $p_{ij}/\ell_{ij}\propto w_i^2w_j^2$ and $1/\lambda=N-1$ exactly, whatever the widths; uniform pairs lose the ratio of the widths.

**(c) Exchanges between two steps through one store.** The state of charge $e_t$ (cyclic, $T$ steps) moves by $t$ on an interval of length $\ell$, the release $s=-\partial e$ changes at its two ends, the
gas unit of the node follows. Let the release and the gas together have curvature $a$, the energy box $1/E^2$, $aE^2\ge1$. A move costs $2a+\ell/E^2$. *Lengths drawn uniformly from the dyadic numbers $1,2,4,\dots$, start uniform, plus one
shift of the whole level per sweep: $T$ draws relax in $O(\log T)$ sweeps, uniformly in $E$.*

*Proof.* Everything is diagonal in Fourier space. At frequency $\omega\neq0$ take $\ell=2^k$ with $2^k|\omega|\in[\frac\pi2,\pi]$, so $|1-e^{i\omega\ell}|^2\ge2$. With $z=1-e^{i\omega}$ the preconditioned symbol of this length alone is
$$\frac{|1-e^{i\omega\ell}|^2}{|z|^2}\cdot\frac{a|z|^2+E^{-2}}{2a+\ell E^{-2}}\ \ge\ \frac{2a+2/(|z|^2E^2)}{2a+\ell/E^2}.$$
If $\ell\le aE^2$ this is at least $2/3$. If not, $|\omega|\le\pi/\ell<\pi/(aE^2)$ and $2/(|z|^2E^2)\ge2\ell^2/(\pi^2E^2)$, while the denominator is below $3\ell/E^2$: at least $2\ell/(3\pi^2)$, bounded below since $\ell>aE^2\ge1$.
Each length is drawn with probability $1/\log_2T$. $\omega=0$ is the level shift. $\square$

With uniform lengths the binding box costs up to a factor growing with $T$ (long intervals cost $\ell/E^2$ each).

**(d) Space and time.** Variables: gas $g_{n,t}$ and states of charge $e_{q,t}$; every step balances; each store has a gas unit at its node (at most $m$ stores per node). Split a change $x=(g,e)$ into
$$x=x_{\rm time}+x_{\rm space},\qquad x_{\rm time}=(-s\text{ at the stores' nodes},\,e),\qquad x_{\rm space}=(g+s,\,0).$$
The time part leaves every injection and so every flow unchanged; the space part balances within each step. Hence
$H(x_{\rm time})\le c_1H(x)$ with $c_1=1+m\,\max(\kappa h)/\min(h_{\rm store})$ and $H(x_{\rm space})\le2H(x)+2H(x_{\rm time})$: **a stable splitting whose constant contains neither $T$ nor $N$.** Since $B$ is a sum over the moves,
$x^\top B^{-1}x\le x_{\rm time}^\top B_{\rm time}^{-1}x_{\rm time}+x_{\rm space}^\top B_{\rm space}^{-1}x_{\rm space}$, and with (a) and (c)

$$\text{relaxation in }\ O\Big(\log T+\kappa+\frac\Lambda h\bar R\Big)\ \text{sweeps of }O(TN)\text{ draws},\qquad\bar R=O(\log N)\text{ on a planar grid,}$$

and $O(\log\mathrm{KL}(\mu_0|\pi)+\log\frac1\epsilon)$ times that to mix in relative entropy: $TN\log(TN)$ draws per independent sample, and one more logarithm from a start whose entropy is polynomial in $TN$. **This is the $TN\log$ statement for the dispatch with smooth, strongly convex terms, a loss-free grid with Kirchhoff's laws and loss-free stores.** Constants in front of $\log T$ depend on the
ratios of the curvatures. Efficiencies only change the ends of a storage move by constant factors ($\eta$ in $x_{\rm time}$); I have not carried them through.

*Check in the quadratic proxy* (`scripts/proxy_spacetime.py`, exact in Fourier space, compared with the assembled matrices for two small cases): dyadic lengths, half of the lines binding, $E=3$, sweeps for the slowest mode:

| | $T=64$ | 512 | 4096 |
|---|---|---|---|
| $N=16$ | 8.7 | 11.4 | 14.2 |
| 64 | 11.9 | 14.4 | 17.0 |
| 256 | 13.0 | 15.3 | 17.8 |

One sweep more per doubling of $T$, saturating in $N$, the same for a loose box ($E=1000$). Uniform lengths: 3–11 sweeps and flat for a loose box, 11 → 50 for the binding one. A mixture of the two is never worse than twice the better one.

**(e) A missing direction.** $\lambda$ is a minimum over $x$: one slow direction that the moves can only build from many large opposing pieces makes it small. The loop flows of
[03_certificate.md](03_certificate.md) §3.4 are the example that was found with it on the real grid.

**(f) DC links.** They add free flows $u_k$. Let $c_k$ be the loop "1 MW over link $k$, back over the AC lines and a fixed tree of links", one per independent loop, $\ell_k$ its curvature, $h_u$ the lower curvature of a link flow. Split off $x_{\rm loop}=\sum_ku_kc_k$ first; the rest is as in (d), with exchanges
routed over the tree links. One draw per loop and step has $x_{\rm loop}^\top B_{\rm loop}^{-1}x_{\rm loop}=\sum_k\ell_ku_k^2\le\frac{\max\ell_k}{h_u}H(x)$, and by Cauchy–Schwarz $H(x_{\rm loop})\le K\frac{\max\ell_k}{h_u}H(x)$ with $K$ the number of loops per step. So
the splitting stays stable, with a constant that grows with $K$ but not otherwise with $T$ or $N$ (beyond the $\log N$ in $\ell_k$). Without loop draws the bound is lost, which is what 03 §3.4 shows in practice.

## 1.5 What it does not give

- **The condition number $\kappa$ enters linearly**, and for the actual cost it is infinite. In numbers: a wall of 3 000 EUR/MWh over a 24 h step at $\beta_v=4\cdot10^{-5}$/EUR has the slope 2.9 per MW. Rounded over $\delta$ MW and with a quadratic cost that has the width $w$ of the unit,
  $\kappa\approx2.9\,w^2/\delta$: about $3\cdot10^5$ for $w=1\,000$, $\delta=10$ MW. The *scaling* in $T$ and $N$ is proved, the constant is useless as a prediction. I believe this is a defect of the proof, not of the sampler: the ladder and the hard-wall results of
  [02_hard_walls.md](02_hard_walls.md) point that way. Why it is hard to avoid: [04_open.md](04_open.md) §4.1.
- **It counts draws, not operations.** A pair over the whole grid re-routes all lines: $O(N)$ per draw, $O(N^2)$ per step.
- **Strong convexity has to be put in** (the quadratic cost above). ALZ §6 treats the case without it, with a polynomial instead of an exponential rate.

## 1.6 A bound from below, for the true target

Let $a^\top x$ be any linear observable and the moves lines with exact draws. For the chain in equilibrium its one-draw autocorrelation is, exactly,

$$1-\rho_1=\sum_jp_j\,(a^\top\varphi_j)^2\,\frac{\mathbb E_\pi[\mathrm{Var}(t\mid\text{line }j)]}{\mathrm{Var}_\pi(a^\top x)},\qquad
\tau_{\rm int}\ge\frac{1+\rho_1}{1-\rho_1}\ \text{ in draws}$$

(reversible chain with nonnegative spectrum, Jensen on the spectral measure). No smoothness, no convexity: walls included. Everything in it is logged by a run (the mean square
displacement per draw).

Consequence: take $a$ = the total output of a cell of $m$ units. Its variance is of the order $m$ (independent slots) and only draws that cross the cell's border
move it, each by $O(1)$. So **a cell needs of the order of $m$ crossing draws per sweep**. For the coarsest cells $m\sim N$. Whole-grid pairs with dense
re-routing cost $O(N)$ each, so a budget of $O(N\log N)$ per step pays for $O(\log N)$ of them, and then $\tau\gtrsim N/\log N$ sweeps. Under the scaling rule, single pairs
cannot do the coarse modes. The ways out are collective moves (a cell's units share the transfer, so one draw moves $a$ by $\sqrt m$), or making a long
exchange cheap (see [04_open.md](04_open.md)).
