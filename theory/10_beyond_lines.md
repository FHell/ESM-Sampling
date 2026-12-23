# 10. Sparsity, and moves larger than a line

2026-12-23. The project owner has accepted a density that vanishes at the limits (08 §8.2; $b$ still to be fixed, §10.5), and asked:
*is the counterexample of 08, Theorem 9, sparse with a low-dimensional structure? What about going beyond line draws?*

**Answers.**
1. *It is dense, and it cannot be drawn sparsely in low dimension.* It can be written with three variables per equation, so sparsity alone does not exclude it. But any cut through it must carry $\frac29n$ variables. Laid out on a grid times time it is therefore small, and gives no bound worse than one draw per variable.
2. *With hard limits and a flat density, larger blocks do not help it:* exact draws of $p$ coordinates at once gain at most a factor $p^2\log^2n$.
3. *With the accepted density the number of line draws is no longer the problem* (08, Theorem 8). The cost of a draw is, and the order: one after the other. Here sparsity helps: along an elimination tree **whole levels of directions are drawn at once, exactly**, in $h\ll n$ steps.
4. *Everything at once* costs one sparse solve. Exactly, it needs an accept test that sees all coordinates. Without the test the obvious version loses one power of the new factor at every limit.

Checks: `scripts/check_beyond.py` (23 s), `scripts/check_capacity.py` (1 s), `scripts/count_factor.py` (s).

## 10.1 The counterexample and sparsity

The body is $K=\{|s_i|\le1,\ |t_i|\le1\}$, $t=Hs/\sqrt n$. Every one of the $2n$ limits on $t$ contains all $n$ coordinates.

**Sparse it can be.** The fast Walsh–Hadamard transform computes $t$ in $\log_2n$ layers, $x^{(l+1)}_i=(x^{(l)}_i\pm x^{(l)}_j)/\sqrt2$. With the layers as variables every equation has three variables. The body and its lines are the same, so is the bound $16\,n^{-3/2}$. *A theorem that uses only "few variables per limit" cannot exclude it.*

**Low-dimensional it is not.** Place the variables of a sparse program on $\mathbb Z^D$, at most $q$ per site, each equation and limit within a range $R$. Let it represent $K$: the $2n$ coordinates $s,t$ are among its variables, and $s$ determines the rest.

**Proposition 7.** On a box with $V$ sites and longest side $\ell$: $\ n\le\frac92\,qR\,V/\ell\le\frac92\,qR\,V^{(D-1)/D}$.

*Proof.* Cut across the longest side with a slab $S$ of thickness $R$, so that on one side $A$, slab included, lie $\sigma\in[\frac23n,\frac43n]$ of the $2n$ coordinates; if that fails because the slab itself holds $\frac29n$ of them, we are done. Let $A$ hold $i$ of the $s$ and $j$ of the $t$, $i+j=\sigma$. *The cut carries the ranks:* if all $s$ in $A$ and all variables in $S$ vanish, then the solution restricted to $A$ and set to 0 elsewhere is again a solution with $s=0$, hence 0, so the $t$ in $A$ vanish. So
the block of $H$ from $s$ outside $A$ to $t$ in $A$ has rank at most $|S|$, and the opposite block likewise. *The ranks are large:* a block of $H$ with $x\times y$ entries has squared Frobenius norm $xy$ and spectral norm at most $\sqrt n$, so rank at least $xy/n$. Together
$2|S|\ge\frac1n\big(j(n-i)+(n-j)i\big)\ge\sigma-\frac{\sigma^2}{2n}\ge\frac49n$. $\square$

- In $V$ the bound of Theorem 9, $n^{3/2}/16$ draws, is at most of the order $V^{3(D-1)/2D}$: $V^{3/4}$ in the plane, $V$ for **planar grid × time**. *So this construction does not contradict $TN\log TN$ draws for the dispatch, even with the old density.*
- A year is long in time. A cut in time is crossed by the store levels only, and long DC links do not cross it. Such a body hidden in a dispatch has at most 9 times as many dimensions as a step has variables, whatever $T$ ($\frac92$ for one cut, twice that because the year is a cycle). With capacities as variables: [12](12_sparsity.md), Prop. 9.
- *What this is not:* a proof that sparse low-dimensional programs are harmless with the old density. It disposes of this construction. The general statement is open, and no longer needed.

## 10.2 Blocks instead of lines, with the old density

**Theorem 10.** For the body $K$ and every sampler of the uniform law made of exact draws on subspaces of dimension at most $p$, with fixed probabilities: $\ \mathrm{gap}\le C\,p^2\log^2n\;n^{-3/2}$.

*Proof.* Let $F$ be one of the subspaces and $\mathcal R(s)$ the largest distance from $s$ to the boundary of $K$ along a unit vector of $F$. *(1) Fixed direction:* $\mathbb P(\ell_+>\ell)\le e^{-\ell\lVert d\rVert_1/4}$ and $\lVert d\rVert_1\ge2n^{1/4}$ for $|s|_2=1$ (08, proof of Theorem 9). *(2) All directions of $F$:* the coordinates have density at most $\sqrt3$, so a ball of radius $\rho$ around $s$ lies in $K$ except with probability $4\sqrt3\,n\rho$. If it does and
$\mathcal R\ge\ell$, convexity gives $\ell_+\ge\ell/2$ for every direction within $\rho/\ell$ of the best one, so for one of a net of $(6\sqrt n/\rho)^p$. Hence $\mathbb P(\mathcal R\ge\ell)\le4\sqrt3n\rho+(6\sqrt n/\rho)^pe^{-\ell n^{1/4}/4}$, and with $\rho=n^{-3}$, $\mathcal R\le2\sqrt n$: $\mathbb E\mathcal R^2\le Cp^2\log^2n/\sqrt n$. *(3)* Two independent points of the same section are at most $\mathcal R(s)$ apart, so the trace of
the section's covariance is on average at most $\frac12\mathbb E\mathcal R^2$. Sum the Rayleigh quotients of the $2n$ coordinates: numerator at most $\mathbb E\mathcal R^2$, denominator at least $n/3$. $\square$

A block costs at least $p$ operations. Per $n$ updated coordinates the progress is at most $Cp\log^2n/\sqrt n$: **blocks smaller than about $\sqrt n$ do not rescue the old density in the worst case.** The barrier does.

## 10.3 Levels of a tree: many lines at once, exactly

Step 2 of a round (08 §8.3) asks for $x\sim\pi_r\propto e^{-\ell\cdot x}\prod_au_a^{b+k}$, with directions that are orthonormal for $M=\sum_a\frac{b+k}{v_a^2}a_aa_a^\top$. Any such set will do. Take a sparse one.

Let $G$ be the graph on the coordinates with $i\sim j$ if a limit contains both. Choose an elimination order, $M=LL^\top$ (Cholesky), and let $\mathcal T$ be the elimination tree, $h$ its height (longest path in coordinates). $W=L^{-\top}$, columns $w_j$.

**Theorem 11.**
1. $W^\top MW=I$, and $w_j$ moves only $j$ and its descendants in $\mathcal T$. $W$ has at most $nh$ entries.
2. For two coordinates $j\ne j'$ of the same depth no limit contains variables moved by both $w_j$ and $w_{j'}$. So **the exact draw of all directions of a level together consists of independent line draws, done in parallel**, with $O(n+m)$ operations per level for sparse limits.
3. In Theorem 8 replace a line by a level chosen uniformly from the $h$ levels. The relative entropy contracts by $1-\frac1{9h}$ per step instead of $1-\frac1{9n}$ per line.

*Proof.* (1) $L^\top w=e_j$ is solved from $j$ downwards; $L_{ik}\ne0$ only if $i$ is an ancestor of $k$. (2) If a limit contains $i$ from the subtree of $j$ and $i'$ from that of $j'$, then $i\sim i'$, so one is an ancestor of the other, say $i$ of $i'$. Then $j$ and $j'$ are both ancestors of $i'$ (or equal to it), and lie on one path; with the same depth they are equal. Hence the log-density along the level is a sum over its directions. (3) Theorem 1 holds for subspaces: with $H=\frac49M$ and $L_l=4$ on
the span of level $l$, $\lambda=\lambda_{\min}\big(\frac49\cdot\frac14\cdot\frac1h\sum_jw_jw_j^\top M\big)=\frac1{9h}$. $\square$

**What the directions are.** The leaves move alone. A node higher up moves with everything below it following in the way that costs least to second order. So the response of a grid to a store, the joint exchanges of 07 and the joint move of 09 §9.4 are all among them, for all steps and stores, without a table of cases.

**Height for a year.** Inside a step first, then the store levels by bisection in time: $h\le h_{\rm step}+N_s(\lceil\log_2T\rceil+1)$, $N_s$ stores (one extra cut opens the cycle of the year; an earlier version had a factor 2, and the counts in §10.4 still contain it), at fixed capacities; as variables they add their number ([12](12_sparsity.md) §12.3). So per independent sample, with §8.4,
$$O\big(h\,\log^2(TN)\big)\text{ parallel steps},\qquad O\big(TN\,h\,\log^2(TN)\big)\text{ operations},\qquad h=O(N_s\log T).$$

- *In time:* $T\log T$ up to the logarithms of the rounds. Within the rule.
- *Not counted above:* the factorisation $M=LL^\top$, new in every round: $O(TN_s^3)$ operations, $O(TN_s^3\log TN)$ per sample. For $N_s\propto N$ it is the larger term, a factor of about $N_s^2$ outside the rule. The number of draws is not affected.
- *In space:* a factor $N_s$ too much already in the draws. **Status: deviation.** It comes from the exact response, in which every store answers every other. Responses fade with distance; directions $\tilde W$ cut off with $\lVert M^{1/2}(\tilde W-W)\rVert\le\epsilon<1$ keep the sampler exact and cost only a factor $\big(\frac{1+\epsilon}{1-\epsilon}\big)^2$ in the rate. How far one can cut with distances to limits between 1 MW and 10 GW is open.
- *A line draw need not be exact.* One Metropolis step per line, with its own accept test, costs a constant factor in the rate (Secchi, Zanella 2025, for one coordinate at a time). The new line density $e^{-st}\prod(u_a+t\,d_a)^{b+k}$ is then easy to handle.

## 10.4 Everything at once

A Gaussian step for the whole year needs one factorisation and one solve. On the real networks (symbolic elimination; hydro and pumped stores; in brackets with batteries and hydrogen):

| | coordinates | factorisation, operations | factor | levels $h$ at most |
|---|---|---|---|---|
| 40 nodes, 365 steps | $7.9\cdot10^4$ | $1.6\cdot10^8$ ($4.0\cdot10^9$) | 0.02 GB (0.1) | 698 (2 134) |
| 76 nodes, 365 steps | $1.7\cdot10^5$ | $2.2\cdot10^9$ ($3.6\cdot10^{10}$) | 0.1 GB (0.6) | 1 685 (4 419) |
| 76 nodes, 2 920 steps | $1.3\cdot10^6$ | $1.8\cdot10^{10}$ ($2.8\cdot10^{11}$) | 0.8 GB (4.4) | 2 231 (5 877) |
| 256 nodes, 365 steps | $3.9\cdot10^5$ | $4.8\cdot10^9$ ($6.1\cdot10^{11}$) | 0.2 GB (3.5) | 2 236 (11 448) |
| 256 nodes, 2 920 steps | $3.1\cdot10^6$ | $3.9\cdot10^{10}$ ($4.8\cdot10^{12}$) | 1.4 GB (28) | 2 956 (15 240) |

Operation counts, not run times. They are small. The question is what one such step is worth.

- **With an accept test for the whole vector.** Propose from the Gaussian at the mode of $\pi_r$. The logarithm of the weight fluctuates with variance about $\frac53\sum_a\tau_a^3/(b+k)\le\frac53\frac n{b+k}$, $\tau_a$ the leverage of limit $a$, $\sum\tau_a=n$. So $k$ must be of order $n$, and with it the number of rounds. Smaller steps of Langevin type need of the order of $\sqrt n$ of them (known for well-conditioned densities). In both cases it is the test over all coordinates that costs. Theorem 11 avoids it: every line has its own.
- **With priced limits there is an exact version** (review, [reviews/02](reviews/02_sparsity.md) §4). `docs/system/ensemble.md` §6 prices every limit, no wall is hard. For a wall of slope $s$ and $w=s\cdot\text{overshoot}/2$: $e^{-2w_+}=\int_0^\infty N(w;-\gamma,\gamma)\,d\gamma$. Given one $\gamma$ per wall the whole year is exactly Gaussian: one solve per round, flat density, no accept test. But a coordinate with room $W$ needs about $sW/4$ rounds, some 700 for 1 GW. A complement where many tight lines meet, not a sampler by itself.
- **Without a test,** all coordinates move and the number of solves would be $O(k/b)$ per independent sample. *But the obvious version is wrong at leading order.* The mean of $\pi_r$ differs from its mode by $M^{-1}\sum_a\tau_aa_a/u_a$. That is of order $1/k$ per round, and a relaxation takes $k/b$ rounds.

**Proposition 8** (leading order in $1/k$, by the diffusion limit; not a full proof). Rounds with $N(\text{mode},M^{-1})$ in place of $\pi_r$ sample $\pi(x)\sqrt{\det G(x)}$, $G=\sum_aa_aa_a^\top/u_a^2$. At a single limit this is $u^{b-1}$ instead of $u^b$: **with $b=1$ the barrier is gone.** Finding the mode with $b+k+\tau_a$ in place of $b+k$ removes the error to this order.

*Check,* one limit, exact mean $b+1$: with $b=2$, $k=16/64/256$ the plain version gives 1.96 / 1.99 / 2.00 instead of 3, the corrected one 2.96 / 2.99 / 3.00; the exact round 3.000.
The leverages come out of the same factorisation. What remains is an error of order $1/k$ in local quantities; that it stays local, independent of $n$, is known for Langevin steps with sparse interactions (Chen, Cheng, Niles-Weed, Weare 2024; Lacker, Zhou 2025), not for this step. *Use:* burn-in and first tests, with Theorem 11 for the exact runs.

## 10.5 Questions of the other session

**Superseded in one point by [11](11_weights.md):** $b=2$ on level limits pins the stores; they get the weight $2/T$ per step.

**Which $b$ and $\beta$, and what excess cost?** From the identity in 08 §8.2 with $x^*$ in the middle of the optimal face: every coordinate pressed against a limit costs $(1+b)/\beta$ instead of $1/\beta$, flat ones nothing. So the excess is $(1+b)$ times that of the same program without the factor, and falls like $1/\beta$. The new form also has more coordinates: shed and dumped power as two variables per node, charging and releasing as two per pumped store. Each adds $1/\beta$ per step. With the measured 628 and 1 430 MEUR at
$\beta_0=4\cdot10^{-5}$ (estimates, MEUR):

| | 40 nodes | 76 nodes |
|---|---|---|
| now, within the steps | 628 | 1 430 |
| additional coordinates, at $\beta_0$ and $b=0$ | 557 | 1 085 |
| new form | $1\,185\,(1+b)\,\beta_0/\beta$ | $2\,515\,(1+b)\,\beta_0/\beta$ |
| $b=2$, $\beta=\beta_0$ | 3 600 | 7 500 |
| $\beta$ for today's excess, $b=1$ / $b=2$ | $1.5$ / $2.3\cdot10^{-4}$ | $1.4$ / $2.1\cdot10^{-4}$ |

- **Recommendation: $b=2$, $\beta\approx2\cdot10^{-4}$**, then set $\beta$ by the measured excess. $b=2$ gives the capacity score a finite variance ($b>1$ is needed) and a relaxation time of 5 rounds at $k=8$. The factor 4 at $b=1$ in 08 was the general bound; here it is $1+b$ and the extra coordinates.
- The theorems do not contain $\beta$: a colder ensemble costs no additional rounds.
- The factor needs hard limits. Shedding stays a variable with a price, so a feasible point always exists.

**What does the factor add by itself?** A unit pressed to zero runs at $(1+b)/(\beta\,\Delta t\,\bar c)$ on average, as today if $\beta=(1+b)\beta_0$, and less at the recommended value. Units smaller than that scale have a flat law on their box today and sit in its middle; that stays. So gas and surplus do not grow. *Unserved load does:* as a variable of its own it is never zero, $(1+b)/(\beta\cdot2\,880)$ per node and step, about 5 MWh, 0.14 TWh a year at 76 nodes (now 0.008). It can be avoided by keeping
shed and dump as one variable with a kink in the cost: Theorem 7 allows any convex cost, since its proof uses $\nabla^2(-\log\pi)\succeq bG$ only. The inner step stays exact, its rate (Theorems 8 and 11) is then not covered. Better: keep two variables and integrate the unserved load out where the kink is wanted (§10.6). Lines without a price are pushed towards the middle of their range; that costs nothing.

**How often is the factorisation renewed?** Once per round, since $r$ is new. Older directions stay exact and lose only speed.

**How do directions that depend on the state keep the target exact?** They depend on $r$, not on $x$: $u_a\approx k/r_a$. Given $r$, everything is fixed, and the line draws are heat baths for $\pi_r$. No accept step for the choice, nothing frozen.

## 10.6 Capacities and weather

Two further questions of the other session. Only gas, batteries, hydrogen, wind and solar are investable; wind and solar enter through the balance and have no box.

**How to normalise the factor.** A factor $J(k)$ does not change $\pi(v|x,k)$, only the capacity marginal ([ensemble.md](../docs/system/ensemble.md) §5). One box $0\le p\le k$ in MW contributes this power of $k$ to $Z$ per step (exact for the free case, leading order in $\beta\bar ck$ for the pressed one; checked by quadrature):

| factor | free in the box | pressed at 0 or at $k$ |
|---|---|---|
| today, $b=0$, physical measure | $1$ | $0$ |
| $p^b(k-p)^b$ | $1+2b$ | $+b$ |
| $p^b\,(1-p/k)^b$, i.e. $k^{-b}$ per box | $1+b$ | $\mathbf0$ |
| $(p/k)^b(1-p/k)^b$ | $\mathbf1$ | $-b$ |

**No normalisation is neutral for both.** $(u_a/k)^b$ on both limits, the obvious choice, keeps today's power for free coordinates but charges every idle or full step $b/k$. Without any, idle capacity is subsidised by $b/k$ a step.

- **Recommendation for power boxes** (units, charging, releasing): $p^b(1-p/k)^b$. Idle units feel no force, as today, and the score of a step is $\frac{b\,p}{k\,(k-p)}$: zero when idle, and with mean $\beta\bar c$, the scarcity price, when pressed at $k$.
- **For storage levels** $0\le e\le hk$: both limits relative to $hk$. A level has no coordinate of its own (it follows from charging and releasing), so inside its box it should contribute nothing. A full or empty instant then costs $b/k$. This matters for batteries and hydrogen only.
- *A wrong choice is bounded.* It changes the power by at most $b$ per box and step. Summed over all units, capacity times force is at most $b\,n_{\rm box}/\beta$, the size of the excess cost one has accepted. For one unit it is a subsidy of $bT/(\beta k)$: with $b=2$, $T=365$, $\beta=2.1\cdot10^{-4}$ about 3 500 EUR/MW a year at 1 GW and 35 000 at 100 MW, against 44 000 of capital cost for gas. So for small units it is not negligible, and the idle case should be neutral.
- *Finer steps.* The force $r\,T\,b/k$ grows with $T$ at fixed $\beta$, but so does the excess cost, today already. With $\beta$ set by the excess, $T/\beta$ is constant and so are the subsidies in EUR/MW.
- *Near $k=0$* a unit is always free and the marginal gets the power $rT(1+b)$, 0.2 at daily steps. The box must keep an interior: use $k+\kappa_0$, as today.
- For $b>0$ the density vanishes at the limits, so the score identity has no boundary terms (checked, $3\cdot10^{-11}$). Its variance is finite for $b>1$.

**What happens to the dispatch when weather or capacities change.** It never becomes infeasible, if two things are respected.

1. **Integrate the unserved load out.** At given residual $r$ (demand minus supply) shed $s$ and dump $d=s-r$ enter only through
$$\psi(r)=-\log\int s^b(s-r)^b\,e^{-\beta\Delta t\,(c_{\rm shed}s+c_{\rm dump}(s-r))}\,ds .$$
$\psi$ is convex (Prékopa), smooth and *finite for every $r$*, with the slopes $\approx-5$ and $3\,000$ EUR/MWh of today's kink far from 0. Weather enters through $r$ alone. So for the outer steps the balance is priced as it is now; afterwards $s$ is drawn given $r$, one number per node and step. This is exact, and Theorems 7, 8 and 11 keep their two variables in between.
2. **Hold the utilisation, not the output.** Every box of a unit or store scales with its capacity: output, charging, releasing, spill, level, and the inflow is proportional to the rating. So with $p'=p\,k'/k$ all distances scale, $u_a'=u_a\,k'/k>0$, and the storage equation still holds. Angles and links stay, so do all line flows. The difference goes into $r$ at the node. *This replaces "dispatchable units at fixed output", which fails when $k'<p$.*

The state after such a step has positive density and may be expensive, exactly as today. **What replaces the repair pass:** move the dispatch by the response to the change,
$$v\ \leftarrow\ v-\alpha\,H^{-1}\big[\nabla\Phi_{x',k'}(v)-\nabla\Phi_{x,k}(v_{\rm old})\big],\qquad\Phi=-\log\pi,\ H=\nabla^2\Phi_{x',k'}(v),$$
gradients in utilisations, $\alpha\le1$ at most 0.9 of the way to the nearest limit, one factorisation. Only the *change* of the gradient is used, so the fluctuations survive; for a Gaussian family with fixed $H$ the map is exact. It brings in the units that set the price, through the network, where today only the own node answers. Large changes in several pieces. Then rounds as usual.

*What stays as it is.* The following is a map towards the new equilibrium and does not leave the ensemble invariant, today as here (ensemble.md §4.4). The weather prior does not read the dispatch, so nothing is accepted or rejected. After a burst of new weather the start is far from equilibrium; Theorem 7 then gives a rate but no useful number of rounds, so the gate stays.

Checks: `scripts/check_capacity.py` (1 s). The response step is a proposal, not tested.

## 10.7 Open

1. The constants. $9h$ levels per unit of relaxation is a bound from the worst curvature within a round; how many passes over the levels a round needs at $k=8$ is to be measured, first on a small network.
2. Cutting the response in space (§10.3), to bring $N_s$ down to a logarithm.
3. Proposition 8 as a theorem, with an error that does not grow with $n$.
4. The response step of §10.6 on a small network, against the repair pass.
5. The averaging of the capacities over weather and dispatch, unchanged (04 §4.5).
