# Review 13: near limits (31 §31.8) and grids with loops (31 §31.7)

2026-12-25. Re-derivation, plus scripts of a few seconds (scratchpad `referee13/`, not kept). Read: the statements in 2610.07728v3, 2610.05474v2, 2610.23775 (Lemma 3, Remark 2) and 2202.06386 (Theorem 4). The proofs of the KLS theorem were not checked. `check_near_limits.jl` was read, not run.

| item | verdict |
|---|---|
| 1. Theorem 41 | **correct**, 1 also by the direct argument; the Gamma version is correct but not new |
| 2. Theorem 43, steps 1, 2 | **gap, repaired below**; the condition on subsets can be dropped |
| 3. Step 3 | **correct** |
| 4. Lemma 42, step 4 | **correct**, dependent normals inside a group included |
| 5. Step 5, remark on single limits | **correct**; the remark is no longer needed |
| 6. Empty or circular? | **neither**; no counterexample; linear cost is essential; $1/\eta$ is not an artefact |
| 7. Conclusions | **several overstated**: $q$ is not measured, "do not percolate" fails on a plane grid, "polylogarithmic in the size" is not shown |
| 8. Prop. 40 | **wrong as stated** in two hypotheses, easy repair; formula and lower bound right |

**Theorem 43 stands**, given KLS. It does go around the conjecture of §31.6. What it does not yet do is say anything about a whole year of the real system.

## 1. Theorem 41: correct
- *KLS:* $\mathrm{Cov}(y)=M\Sigma M^\top$ with $M^\top M=\bar G$ has the same nonzero eigenvalues as $\bar G^{1/2}\Sigma\bar G^{1/2}$, so $\Sigma\le\lambda\bar G^{-1}$ with $\lambda$ over all limits. Applying KLS after the linear map $\Sigma^{-1/2}$ is right.
- *Proximal sampler:* their Theorem 4 gives $\chi^2$ a factor $(1+\alpha h)^{-2}$ per round, so $\|P\|\le1/(1+\alpha h)$ and $\mathrm{Var}f\le(1+C_K\tau\lambda)\,\mathbb E\mathrm{Var}(f|z)$.
- *Direct:* slope, $\langle f,(P-P^2)f\rangle$ and $1-P^2\le2(1-P)$ are right.
- **The 2 can be 1.** For $\varphi(z)$ and $h=\mathbb E[\varphi|x]$ the slope gives $\mathrm{Var}h\le C_K\tau\lambda(\mathrm{Var}\varphi-\mathrm{Var}h)$. That bounds the norm of the round directly; the paper is not needed.
- *Gamma:* the same way $\mathrm{Var}f\le(1+kc_*)\,\mathbb E\mathrm{Var}(f|r(k))$ for every $k>0$. This is the argument of 08 §8.3 and Theorem 16 (2) with $b=0$. Say so instead of presenting it as new.

## 2. Steps 1 and 2: one missing argument, one simplification
**Step 1** is right: $y_a$ has slope at most 1 in the metric $\bar G$, so under $\pi_z$ it deviates by $\frac\delta6$ with probability $m^{-C/72}$ at most.

**Gap: "the others have together at most the mass $m^{-2}$ beyond them."** Known is only that little mass of $\pi_z$ lies just *inside* the far limits; that little of $\mu$ lies *outside* needs a proof. *Repair:* $h=\min_{a\notin N}y_a$ is concave and has slope at most 1 in $\bar G$. So $L(t)=-\ln\mu(h\ge t)$ is convex and increasing (Prékopa), and $L(\frac\delta3)-L(0)\le2m^{-3}$. Hence the slope of $L$ on $(-\infty,0]$ is at most $6m^{-3}/\delta$.
- If $\mathbb E_\mu h=-H<0$, then $L(0)\ge\tau H^2/2$ by concentration, while $L(0)\le L(-H-\delta)+6m^{-3}(H+\delta)/\delta$ with $L(-H-\delta)\le m^{-3}$. With $\tau=C\ln m/\delta^2$ this forces $H\ll\delta$.
- Then $L(0)\le13m^{-3}\le m^{-2}$ for $m\ge13$.

**Simplification: no condition on subsets.** Let $q=P(N_\delta(x)$ not weakly coupled$)$ only. For all $z$ but a set of probability $2q$, $\pi_z(\text{bad})\le\frac12$, so there is a good state $x'$ with $N(z)\subset N_\delta(x')$. Use $N=N_\delta(x')$ in steps 2 to 5. Nothing there needs the members of $N$ to be near, only the others to be far. This matters for two reasons:
- the script tests the full set only, never its subsets;
- for groups the condition with a *fixed* grouping is not inherited. Example: $\beta=\{1,r\}$, hundred groups $\{p_i,q_i\}$, $J=1$ plus couplings $0.09$ between $1,p_i$ and between $r,q_i$. $B$ has the eigenvalue 0.9; after removing $r$ it has 1.39.

**Functions near far limits:** nothing is lost beyond the additive term. The slope of $\theta$ is at most a constant times the number of active cut-offs, of mean at most $Cm^{-3}$. After multiplication by $C_\ell/\eta$ this is below $\frac1m$ unless $\eta<\ell\ln m/m^2$, and there $16m$ is the better bound anyway. For unbounded $f$ the theorem says nothing, rightly ($p^2$ copies).

*Better error:* $\frac1m$ can be $m^{-p}$ with $C=C(p)$. As written, $\lambda\delta^{-2}B^2/m$ need not be small.

## 3. Step 3: correct
Same noise in both reflected diffusions, in coordinates where $J_\beta=1$: distances of the laws $\le(Bd)_\beta$. One random update gives the stated factor for squares, so a factor at most $1-\frac\eta{2n_g}$ for distances; reversibility makes it a gap; $\langle F,(1-P)F\rangle=\frac1{n_g}\sum\mathbb E\mathrm{Var}_\beta F$. The number of groups cancels. It needs the cut set to be a product over groups, which it is.

## 4. Lemma 42 and one group: correct
- *Lemma 42:* $2\cdot8.33\cdot2=33.3$, right for every centre.
- *Dependent normals inside a group:* $w_\beta$ is any basis of the span, of dimension $d_\beta\le\ell$. $B$ does not depend on the basis. Its only requirement is that the spans of *different* groups are independent. $D_\beta$ and the count $\ell+2d_\beta\le3\ell$ take repeated or parallel limits as they are.
- *Box:* put it around the mean of the *conditional law*, not the centre of the Gaussian, which may lie far outside. Its error is per group, so $n_g\frac2\eta m^{-4}$ in total.
- $16m$ holds for every log-concave law on the polytope (their Remark 2).

## 5. Step 5: correct
$LV=1$, $V^\top\Sigma^{-1}V=\tau J$ and $v_\perp^\top\Sigma^{-1}V=0$, so the bracket is block diagonal in $\ker L\oplus\mathrm{range}V$ and its inverse is as stated. The factor 2 for $J$ against its blocks uses $\|B\|\le1$. The passage from $F(w)$ to $f$ is Jensen, since $D_\beta$ depends on $w$ only. The remark on single limits is right (inserting the row of $s$ even leaves $\eta J_{as}^2/J_{ss}\,w_a$ over).

## 6. Attempts to break it
- **$p^2$ copies:** all near together with probability about $e^{-p(1-\delta)}$. That is $q$. Consistent.
- **Flat store, $E=4$:** $\lambda$, $\ell$, $1/\eta$ bounded, as is $c_*$. Consistent.
- **$u_a=x+v_a$:** $v_a\ge0$ is then a limit too, near together with $u_a$, and $u_a-v_a=u_b-v_b$ makes the normals of all pairs dependent. One group of about $2\delta N$ limits: the theorem is silent, rightly. **This is the test §31.6 failed.**
- **But with $x$ integrated out it would be false:** only the limits $u_a\ge0$ remain, $J=1$, $B=0$, $q=0$, $\lambda\approx1$, and the rounds are slow. The exponent is then convex, not linear. So *linear cost is essential*, not a convenience: no coordinate may be integrated out, and no smooth convex cost added, before counting groups. Say it next to the theorem.
- **Not empty:** for one balance with equal units the largest eigenvalue of $B$ is about the share of near units: 0.03, 0.11, 0.43 at shares 0.03, 0.1, 0.3.

**"The condition on $B$ is an artefact of step 3" is wrong.** Two walls cannot show it. Take $N$ walls of one cut Gaussian with a small common part, $u_a=d+x+v_a$, $v_a$ of width 1, $x$ of width $\sqrt{M/N}$: pair couplings about $1/N$, $\frac1\eta=1+M$. Computed for $N=10^8$, best $d$ (2 to 5 widths, so all are near):

| $1/\eta$ | 101 | 1 001 | 10 001 |
|---|---|---|---|
| $c_*(\pi_z)\ge\frac\lambda2$ | 3.2 | 23 | 186 |

So $1/\eta$ is needed up to about a logarithm. What two walls show is that a *single strong pair* costs nothing.

## 7. The conclusions
**(a) $q$ is not measured at all.** $N_\delta(x)$ is the set for the *whole year*, and $q$ must be small against $\delta^2/(\lambda\ln m)$: with $\lambda=234$, $\delta=0.03$ below $10^{-6}$, before the factor $B^{-2}$. One state holds 365 windows of one step. The table looks at 4 to 48 windows. "Cannot show $q$ below a few percent" is still too kind: the data allow that *every* state contains a bad window. Rare local clusters do occur somewhere in a long year, so $\ell$ must be expected to grow at least like $\ln m$.
*Also:* a window with fixed ends uses the conditional Gaussian and cuts all coupling through longer runs of levels.
*Repair:* all windows of a few states; then the largest group against the number of windows looked at. A straight line in the logarithm is what is needed.

**(b) "Rare points on a sparse network do not percolate" does not apply.** The network is sparse, $J$ is not. With the voltage law line couplings fall only like $1/r^2$ in the plane, so the row sums grow like $\delta\ln N$. Computed: $L\times L$ grid, $\bar G$ from lines ($F=1$; in brackets $F=0.4$) and units, near lines drawn *at random*, 5 sets, grouping as in the script (median; range):

| near share | | $N=64$ | 256 | 576 |
|---|---|---|---|---|
| 0.03 | eigenvalue, single | 0.25 (0.13) | 0.74 (0.50) | 0.95 (0.61) |
| | largest group | 1 (1) | 1 (1) | 1 to 6 (1) |
| 0.1 | eigenvalue, single | 0.97 (0.72) | 1.8 (1.3) | 2.3 (1.6) |
| | largest group | 1 to 5 (1 to 5) | 29 to 48 (5 to 19) | 81 to 108 (22 to 69) |

At share 0.1 nearly all near lines form one group. So $\delta$ has to fall like $1/\ln N$, at the price $\delta^{-2}$. That is affordable, but it has to be said. (At $N=1\,024$, share 0.03, $F=1$: groups up to 12.) Real near lines are not random points; this only shows that sparsity is no argument.

**(c) Finer time steps.** In a flat valley consecutive levels are near together, for about $(\delta E/P)^2$ steps ($P$ the largest change per step): the longest run in a state is 43 at $E/P=20$ and 260 at $E/P=100$ ($\delta=0.3$, exact chain, largest of 12), 7 and 19 at $\delta=0.1$. Taken as single limits they have $\frac1\eta$ up to $\frac12(E/P)^2$. So either $\ell$ grows or $\delta\sim P/E$. For a given store $E/P$ grows in proportion to the number of steps per year, so the bound grows *polynomially* under refinement. A longer horizon at fixed steps is harmless.

**(d) Sentences to change**
- "The conjecture is no longer needed *for a bound that is polylogarithmic in the size*": the bound is $\lambda\,\ell\,\delta^{-2}/\eta$. It is polylogarithmic *if* these are. That is easy for independent units and plausible for one balance (item 6), and shown for nothing else; §31.7 itself has $\lambda\sim N$.
- "Growth is governed by two things that can be read off a run": bounded by five ($\lambda$ of all limits, $\ell$, $\eta$, $\delta$, $q$). $\lambda$ of all limits and $q$ have not been read off.
- "At the price of the factor $\lambda$": $\lambda\ln m/\delta^2$.
- "For every network": with linear costs.
- "At $\delta=0.03$ the largest group has 4 limits, for all windows": for the 4 to 48 windows looked at.
- "The strongest pairs are *always* the branches of the dump… *Nothing else comes close*": the script prints one pair per $\delta$, that of the worst state. It cannot support either half.

**(e) The script.** The ridge $10^{-9}$ is sound. It equals independent noise on every room; inside a group the null directions decouple, and a dependent set split over two groups gets $B\to1$ and is refused. Test with three dependent and two parallel rooms: 0.6201737 with a basis, the same with ridge $10^{-9}$; split: 1.000. What is not covered: subsets (no longer needed, item 2).

## 8. Proposition 40
- **Wrong variance.** Units with density $\propto e^{-30p}$ on $[0,1]$ have variance 0.0011; under the balance $\sum p=\frac N2$ the common factor cancels and it is 0.084. The bound fails by a factor of about 40. *Repair:* $\sigma^2$ bounds the variances *under the balance* (that is what Theorem 36 (2) gives), or those after a common price that meets the demand.
- **$\bar f=0$ is a hypothesis,** not a convention. "Never bind" allows $\bar f_e$ near $F$, where $1/(F-|\bar f_e|)$ replaces $1/F$. State it, or put $\min_e(F-|\bar f_e|)$ for $F$.
- *Right:* the factor 2 for both limits of a line, $H^\top H=L^+$, the formula (4.3 at $N=256$ reproduced by hand), "no line binds" with a spread $\sigma\sqrt{\ln N}$.
- *Lower bound for the rounds:* right, $\ge k\lambda/2$, since the lines are a principal block of all limits. On a square grid $\mu_2\approx\pi^2/N$, so it is about $kN\sigma^2/(10F^2)$; give the 10.
- "Without the voltage law $\lambda$ stays below 1" (also in the summary): computed for the *longest waves* only. Say so; §31.4 finds 1.9 to 3.0 per step for all limits.
- The soft picture is right: $\mathrm{Cov}(y)$ is then a projection.

## The three most important corrections
1. **Say that nothing is known about $q$ for a whole year,** and take "the largest group has 4 limits" out of the summary until all windows of some states have been counted.
2. **Replace "polylogarithmic in the size" and "do not percolate":** on a plane grid with the voltage law $\delta$ must fall like $1/\ln N$, with finer time steps like $P/E$. Give the bound as $\lambda\,\ell\,\delta^{-2}/\eta$ and call each factor open.
3. **Repair the proof and its statement:** the argument for the mass beyond the far limits, no subsets, linear cost as an essential hypothesis, $1/\eta$ not an artefact; in Prop. 40 the variance under the balance and $\bar f=0$.
