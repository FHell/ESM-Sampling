# Review 8: walls that are implied (26), long capacity steps (27 §§27.1–27.2), blocks for a region (26 §26.6 / 18 §18.1)

2026-12-24. Independent check by re-derivation, plus a few one-thread checks of seconds (scripts in the session scratchpad `referee8/`, not kept in the repository). No Slurm, nothing else changed.

## In short

| statement | verdict |
|---|---|
| Prop. 22 (1), exact for every rule, with reflections | **holds**; two hypotheses should be stated |
| Prop. 22 (2), never slower | **holds** for the integrated autocorrelation time and the gap; **not** for "the decay of every function" in other senses |
| Prop. 23, bound without $T$ | **holds**, constant $32C'/3$; $z<\sqrt{k_w}$ is enough; say that $k_w$ is the parameter of the walls' $g$ |
| remark after Prop. 23, "with all walls at least of order $T$" | **holds after repair** (needs a condition on $h$ and another argument) |
| 27 §27.2, noise of the prices | **holds** (prefactor right) |
| 27 §27.2, dispatch not arrived, $\varrho^n$ | **wrong** as written for a mean of $n$ prices; "a few rounds" is not derived |
| 27 §27.2, step length $\propto\epsilon^2$ | heuristic, fine; a remark on the velocity alarm |
| 27 §27.2, lag cools | sign **right** for this splitting; clashes with the formula cited from 23 §23.4 |
| formula for $F_{ij}$ (18 §18.1) | **holds** |
| "all needed entries lie in the pattern of the factor" | **wrong** for pieces of three along a separator; right for one leaf stored densely; the cost table stands |

(The task's "26 §26.6" for the regions is in 18 §18.1; 26 §26.6 is on circulations and was not reviewed.)

## 1. Propositions 22 and 23

### 22 (1): holds
- The set of $\rho_V$ on which the rule names $V$ (as an ordered list) is defined by the rule's reading of $(a_1,\rho_{a_1}),\dots$ only, so it does not depend on $x$. A random starting step (§26.2) is independent of $x$ and can be conditioned on. Drawing lazily, $(x,V,\rho_V)$ has the density $\pi(x)\prod_{V}u_ag(\rho_au_a)$ on that set. At $b=0$ the factors $u_a$ cancel, and step 3 is the Metropolis test of an independent (or AR) Gaussian proposal for Gaussian $\times w_V$.
- **Reflections.** With $t$ for all limits, iid $g$ and independent of $x$: apply to each $t_{a_i}$, when it is named, a kernel that preserves $g$. The choice of $a_i$ depends only on earlier, already updated values, so by induction the whole vector stays iid $g$ and independent of $x$. After the $x$-update, $(y,V,\rho_V)$ has the old joint law and $t_{\rm out}$ is independent of it given $V$. The map $(y,V,\rho_V,t_{\rm out})\mapsto(y,t)$, $t_V=\rho_Vu_V(y)$, is invertible ($V$ is what the rule names on $t/u(y)$), so $(y,t)\sim\pi\otimes g$. "Simply kept" is right; reflecting all $t$ before the rule, as `check_walls.py` does, is exact too.
- **To state:** (i) the rule names each limit at most once and stops; (ii) for every list it can name, $M$ is positive definite (else the Gaussian is improper), or such a draw is refused (exact, it depends on $\rho$ only). The rule of §26.2 always keeps one level wall, so (ii) holds there.

*Checked:* 6 steps, fixed path, lower and upper walls, loose rule ($z=2$, $k=12$), reflections 0.85 with the test: mean/$w$ 0.4999 (0.5), square/$w^2$ 0.3333 (0.3333). Keeping the $t$ used for the draw instead of $\rho u(y)$ for the named limits: 0.539.

### 22 (2): holds for the right $\tau_f$
The $x$-chain $x\to(V,\rho_V)\to x'$ is reversible and positive, Dirichlet form $\mathbb E\,\mathrm{Var}(f|V,\rho_V)$. $(V,\rho_V)$ is a function of $\rho$ (and independent randomness of the rule), so $P_V\le P_{\rm all}$ on $L^2_0(\pi)$. Hence:
- $\|P_V\|\le\|P_{\rm all}\|$ (positivity is used here);
- $(1-P_V)^{-1}\le(1-P_{\rm all})^{-1}$, so the asymptotic variance $\langle f,(1+P)(1-P)^{-1}f\rangle$, and with the same $\mathrm{Var}_\pi f$ the **integrated** autocorrelation time, is no larger;
- the lag-1 autocorrelation of every $f$ is no larger.

It does **not** follow for lag $n\ge2$ or for the exponential rate of one given $f$: $A\le B$, both positive, does not give $A^2\le B^2$ (e.g. $A=\binom{1\,1}{1\,1}$, $B=\binom{2\,1}{1\,1}$, vector $(1,-4)$). So replace "the relaxation time $\tau_f$" by "the integrated autocorrelation time $\tau_f$". The comparison is of ideal rounds (exact draw, $\alpha=0$) only; rows such as 19 against 14 in §26.4 (reflections, test, noise) do not contradict it.

### 23: holds
- $u_t\le q_ru_r$: correct, with $u_r/t_r=1/\rho_r$ (a constant bias correction of $\hat u$ only changes $c=1-z/\sqrt{k_w}$ to a multiple). Other witnesses (upper walls) only shrink $V$, so the inequality still holds between successive named lower walls.
- Independence: wall $i$ in the order of naming gets a fresh $t$, independent of the past. So the $i$-th named lower wall may use the $i$-th of an iid sequence.
- Count in $[y,2y)$: from the first named wall below $2y$ (a stopping time), the $n$-th successor is $\ge y$ only if $\prod q_+>\frac12$; since $q_+<1$ a.s., $\mathbb Eq_+^\lambda=\varrho<1$ and $C'\le2^\lambda/(1-\varrho)$. So $z<\sqrt{k_w}$ suffices; no condition on $\mathbb P(t\ \text{small or large})$ beyond $t<\infty$. But $C'$ depends on the law $g$ of the walls' $t$, so "$C$ depends on $z$, $k_w$ only" is true with $k_w$ **the parameter $k$ of the walls' law** (and $j=1$). Say so; $J$ is then $J(k_w)$.
- Sum: all $u_t\ge s$, shells $y=2^ms$, $\sum_m C'4^{-m}s^{-2}=\frac43C's^{-2}$. Right.
- Information: with random $V$ the scores are martingale differences, $I(s)=J\,\mathbb E\big[\sum_Vu_t^{-2}\,\big|\,s\big]$. Right.
- Hardy: $\int_0^{w/2}(f-f(w/2))^2\le4\int_0^{w/2}s^2f'^2$, hence $\mathrm{Var}f\le4\,\mathbb E\min(s,s')^2f'^2$; and $\min^2\le2/(s^{-2}+s'^{-2})$. Right.
- Result: $\mathrm{Var}\,h\le K(\mathrm{Var}\,\varphi-\mathrm{Var}\,h)$, $K=\frac{32}3C'J$. So $\|T\|^2\le\frac K{1+K}$, and that is the norm of the round $TT^*$: the factor $\frac{CJ}{1+CJ}$ for the standard deviation is right, $C=\frac{32}3C'$.
- Scope: exact draws given $\rho_V$, the unnamed walls as hard limits. Nothing here (and no analogue of Theorem 16 (3)) bounds how often the Gaussian round is refused when walls are skipped.

*Checked:* $s^2\,\mathbb E\sum_Vu^{-2}$ for $T=64,1024,16384$, flat / ramp / random-walk $h$, $(k_w,z)=(50,5),(8,2.5),(50,7)$: between 0.8 and 3.7, no visible growth in $T$; 1 to 11 lower walls named.

### The remark with all walls
"Information $\ge JT/E^2$" alone does not give a lower bound on the number of rounds (and $c_*$ large only weakens an upper bound). Direct argument: the law of $s$ given $\rho$ is log-concave times Gaussian, so by Brascamp–Lieb $\mathrm{Var}(s|\rho)\le1/(k\sum\rho_a^2)$, and the gap is at most $\mathbb E\,\mathrm{Var}(s|\rho)/\mathrm{Var}\,s$. For $h\equiv0$, $\rho_t=t_t/s$, $s\le w$, $\mathrm{Var}\,s=w^2/12$: gap $\le12\,\mathbb E\,[1/(k\sum t_t^2)]=O(1/(kT))$. The same whenever a fixed fraction of the steps has $u_t=O(w)$. Not for every $h$: if only one step is near each end of the range and $w\ll E$, more steps add almost nothing.

## 2. 27 §§27.1–27.2
Law, force $r(s-\beta_vK')$, convexity (Prékopa), $\sigma=(rH)^{-1/2}$ from the two spreads: right ($U''=rH$ takes $K$ linear). The splitting is BAOAB.

### Noise of the prices: holds
One force evaluation per step, used in both neighbouring half kicks: the velocity gets noise of variance $\epsilon^2\sigma^2r^2\mathrm{Var}\,\bar s$ per step, against $1-e^{-2\gamma\epsilon}\approx2\gamma\epsilon$. So $T=1+\frac{\epsilon^2\sigma^2r^2\mathrm{Var}\bar s}{2\gamma\epsilon}$, and with $\sigma^2=1/(rH)$, $\mathrm{Var}\,\bar s\le\tau_sP/n$ the second form. Lyapunov recursion for a harmonic force ($\gamma=1$): position variance 1.101 at $\epsilon=0.2$ (formula 1.100), 1.211 at 0.4 (1.200). "$P$ bounds the variance of one price" means of one price *sum*, up to the test terms of Prop. 20, with unclipped prices; there $\mathrm{Var}\,s=P-H$, so $P\ge H$, and $P$ can be infinite (coinciding limits).

### Dispatch not arrived: wrong as written
The Cauchy–Schwarz step and the prefactor $\sqrt{r/H}$ are right. The power is not.
- The first price is drawn from the state the drag left, with no relaxation. A **mean** of $n$ prices therefore has a bias of order $1/n$ of the single one for large $n$, not $\varrho^n$.
- Correct, for $\alpha=0$: with $n_0$ exact rounds discarded and then $n$ averaged, law $\nu$ at the start, $\varrho=\|P\|$ on $L^2_0$:
$$|\mathbb E\bar s-\mathbb E_\pi s|\le\sqrt{\chi^2\,\mathrm{Var}_\pi s}\;\varrho^{n_0+1/2}\,\frac1n\sum_{i=0}^{n-1}\varrho^i$$
($\sqrt\varrho$: $g(x)=\mathbb E[s|x]$ has $\mathrm{sd}\,g\le\sqrt\varrho\,\mathrm{sd}\,s$). In §27.1 $n_0=0$, $n=3$.
- With reflections the chain is not self-adjoint; $\varrho^n$ is then an asymptotic rate only.
- "A few rounds" needs $\chi^2$ of the law after the drag, which is not known. It can be huge: a start from a point (the noiseless drag) has $\chi^2=\infty$ before the first round, and one capacity step is $\delta^2H=\epsilon^2/r=40$ at $\epsilon=0.2$, $r=10^{-3}$, so without a drag $\chi^2$ would be of order $e^{40}$. That the drag delivers $\chi^2=O(1)$, independent of $r$, is an assumption. The numerical evidence (§27.3, one round as good as three) is what carries the statement. Say so.

### Step length
$\propto\epsilon^2$ is the order of BAOAB for smooth $U$; at the wall ($\epsilon\omega$ not small) it is not asymptotic, as the one-node table shows. Remark on the alarm: for a Gaussian target BAOAB has the **exact** position law, but the velocity at the end of a step has variance $1-\epsilon^2\omega^2/4$ (computed: 0.99, 0.96 at $\epsilon=0.2,0.4$, $\omega=1$; 0.91 at 0.2, $\omega=3$). So "must be 1" holds up to this, which can hide part of a heating; and 1.00 is no certificate (§27.3: mean off by 0.11 with squared velocity 0.99/1.02).

### The lag
For a price computed at the **new** capacity with a dispatch still near the old one, to linear order in a smooth model: $F_{\rm used}-F(\kappa)=-V_{\kappa x}V_{xx}^{-1}V_{x\kappa}\,(\kappa-\kappa_{\rm old})$, opposite to the motion. So it is a friction and it cools: right for the code (the distances $u$ contain the new $\kappa$). But 23 §23.4 (and review 7) give "variance widened by $1/(1-\frac12\sqrt{Jr}\,\tau_d)$", which is for a **stale** force, $F(\kappa_{\rm old})$: the opposite sign. §27.2 cites that bound ("at least $40\,\tau_d$") next to "cools". Say which lag is meant where. With reflections the error of the dispatch also alternates in sign from round to round, so the size of the effect is not derived; "nothing of it was seen" is what there is.

## 3. Blocks for a region (18 §18.1)
**$F_{ij}$: right.** It is the Schur complement: $d$-block $g_i^\top Wg_j$, cross terms $A^\top Wg_i$, inside block $M=A^\top WA$. It needs $M^{-1}$ between the supports of $A^\top Wg_i$ and $A^\top Wg_j$, the closed neighbourhoods $N[i]$, $N[j]$.

**The pattern claim: not as stated.** I rebuilt the elimination of `count_selected.py` and tested every needed pair against the factor of $M$ **without** the region cliques, $m\times m$ grids, $m=7,8,9,11,16,17,23,32,35,64,71$:

| region | dense blocks per leaf and separator (supernodal) | entry by entry |
|---|---|---|
| one leaf | all inside | fails (e.g. nodes (0,0) and (1,2) of a corner leaf) |
| pieces of 1 or 2 nodes | all inside | single nodes inside, pairs fail |
| pieces of **3** nodes along a separator line | **fail**, often most of them (738 of 810 at $m=64$, all at $m=11,23$) | fail |
| two leaves | fail, all | fail |

Why, as far as I see: a piece of three is in general not aligned with the leaf beside it; a needed pair then joins a node of one child piece to a separator node more than two lines from that piece, and there is no fill between them.

**The script itself adds the region cliques to the pattern** (`cl += [... for r in REG]`), so its identity test cannot see this. The cost column of the table includes the extra fill: (selected inversion on the enlarged pattern) + (enlarged factor − plain factor) gives $5.4\cdot10^5$ and $6.1\cdot10^6$, as printed. So **the numbers stand**; only the sentence is wrong. Repair: "the pattern of the factor is enlarged by one clique per region (the union of the neighbourhoods of its nodes); this costs 12 to 47 % more operations in the factor (less on larger grids), counted in the table." One leaf needs no enlargement if its front is stored densely. "Regions made of whole leaves" is right for *one* leaf per region (the text's wording), not for several.

## Not checked
Theorem 16 and Prop. 20 (refereed before); 26 §§26.2 (error estimates of the rule), 26.4, 26.6; 27 §§27.3–27.6 and their runs; whether `check_cheap_solver.py` uses the same regions as the counts; the operation counts at $N=T=10^4$ beyond the two rows above.
