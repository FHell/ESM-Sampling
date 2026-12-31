*Review by a fresh referee (subagent), 31 December 2026, 08:46 to 09:01; the author's answers are in the corrected notes. The scripts it names were small throw-away checks and are not kept.*

# Review 38: held forces, several years, full steps, capacities that replace each other, weeks

31 December 2026. Read: 34 §34.3, §34.8 (Prop. 126), §34.14; 38 §38.1–38.3; 27 §27.11, §27.14; 36 §36.1, §36.10, §36.11; for context 30 §30.1–30.3, 31 §31.40, 33 (memory), `prototype_weeks/README.md`, `check_held_heat.py`, `check_held_correction.py`, `check_held_work.jl`, `check_coarse_work.jl`, `barrier/gpu/src/{shares,capacity}.jl`. Every proof was re-derived by hand. Own small checks (numpy, seconds each) lie beside this file; "exact" below means second moments of a linear model from matrix exponentials, no random numbers.

## Verdicts

| result | verdict | main remark |
|---|---|---|
| Prop. 133 part 1 | correct | trivial |
| Prop. 133 part 2 | correct | needs only that the force computed in *every* step is a gradient that does not change in time; $h$ may be anything. The sampler meets this only nearly (line still learned, ways ended early) |
| Prop. 133 part 3 | correct, stronger than stated | exact at any size if $G$ is linear with a symmetric matrix |
| "What it means" (34 §34.14) | partly wrong / overstated | (i) independent scatter does heat; (ii) $v^2$ is not the error of the law: with long holds it hides most of it |
| 34 §34.3 | correct with a gap | "only the noise of the rounds [heats]" contradicts Prop. 133; its simulation cannot show the lag |
| 38 §38.1 (law, limit, force) | correct | conditions to add, small |
| 38 §38.2 (scatter $1/Y$, up to $Y$ times more rarely) | correct for scatter, not proved there; proof supplied | the part common to all years is what is seen in the runs |
| 38 §38.3 (a) | correct for the solver, incomplete for the round | whole-year shift of a store crosses the cards |
| 38 §38.3 (b), "In short" | overstated | 1.0 is not available in turns; measured 1.64 to 1.97 among the ways that arrived |
| Theorem 123, identity | correct | also with $g_a\ne1$ and inexact solves |
| Theorem 123, consequences | correct with a gap | bound gives exponent 3/2, not 2; "going too far costs nothing" is bookkeeping |
| Theorem 105 | correct, given Theorem 98 | units only; summaries say "capacities" |
| Prop. 126 | identity correct, reading wrong | "who knew on which side … would be there in one step" is false |
| Prop. 127 | correct | no ramps, no limits over the year |
| Prop. 128 | correct with a gap | not for the density without burning, which is the one sampled; same costs needed |
| Prop. 129 | correct with a gap | as defined it leaves out the rent of the level limits *at the cuts* |
| Prop. 130 | formula correct, recipe wrong | the week's own force does not integrate to $\log Z_w$; off by a factor of 2 in the simplest example |
| Prop. 131 | correct; reading had a gap | the bound is also the leading term; that closes it |
| Prop. 132 | correct | |

## 1. Proposition 133

**In my words.** A force that is computed in every step and has a potential does no net work over a period of the stationary law. Whatever is added and kept constant for a hold $H$ does the work $h\cdot\Delta z$. Friction must take it out, so the mean of $|v|^2$ stands above $n$ by that work over $\gamma H$.

**Proof, line by line.** Itô: $d\,\tfrac12|v|^2=v\cdot F\,dt-\gamma|v|^2dt+\gamma n\,dt+$ martingale. $F=-\nabla(U+\varphi)+h$. The first part integrates to $-[U+\varphi]_0^H$, mean 0 because the law returns. $\int h\cdot v=h\cdot\Delta z$. Right. Part 3: $E[h_0\cdot\Delta z]=E[z_H\cdot G_0]-E[z_0\cdot G_0]$, $-\tfrac12E[\Delta h\cdot\Delta z]=\tfrac12(E[G_H\cdot z_0]+E[G_0\cdot z_H])-E[G_0\cdot z_0]$. Equal if $E[z_H\cdot G(z_0)]=E[z_0\cdot G(z_H)]$. Underdamped Langevin with the normal law of $v$ is reversible after $v\to-v$, so the pair of positions is symmetric. Right. The same works for one direction $u$ and any function of the state.

**Reflection at the bounds and widths for sums do no harm:** a reflection keeps $|v|$ and the position is continuous (`drift!`), and $h\cdot\Delta z$ is the same number in any linear change of coordinates.

**Exact:** linear model, one and two coordinates, $\gamma=\frac12$, $H=2$ to 20: $v^2-1$ and the work agree to all digits, also for $\delta=0.1$ and with noise in $h$.

**Remark (part 3 is exact for linear $G$).** For $G=Bz$ with $B$ symmetric, $E[z_H\cdot Bz_0]=\mathrm{tr}(B\,E[z_0z_H^\top])=E[z_0\cdot Bz_H]$ for *any* law, no reversibility and no smallness needed. *So the table in §34.14 and the example with two capacities, all linear, test an identity of algebra and the step length. They cannot test "to first order", nor the reversal argument.* A test needs a $G$ that is not linear.

**What is assumed and not said.**
1. *The force computed in every step has a potential.* The text puts the condition on "all parts". What the proof needs is only the cheap force. If the held matrix is not symmetric it fails: held part $\begin{pmatrix}0&0.1\\-0.1&0\end{pmatrix}$, two coupled coordinates: $\sum v^2-2=+0.0173$, work $+0.0050$. This matters for **ways that are ended early** (34 §34.12, built in H114): their error depends on the start, that is on the last move, so it is no gradient, and a part of it that goes with $v$ heats or cools by $E[e\cdot v]/\gamma$, in *first* order. With $|e|$ of 0.02 to 0.025 widths that is at most 0.05 per capacity, five times the limit of 0.01, and the work of $h$ does not see it. §34.12's "only its scatter counts" is therefore not right. H114's chain passed; that is evidence, not a consequence of Prop. 133.
2. *It does not change in time.* The learned line is changed at every measurement (`learn!`), so $\varphi$ is another function in every hold and $E\varphi_k(z_{k+1})-E\varphi_k(z_k)$ does not cancel. The rest is of the order of the change of the slope, $1/n$ after $n$ measurements. Small late, not small early.
3. *One hold for all parts.* Years measured in turns (38 §38.2) have different periods. Then $\gamma\int(E|v|^2-n)=\sum_yE[h_y\cdot\Delta_yz]$ summed over one common period, each part with the move during its own hold. Same proof. To be stated.

## 2. What it means: two corrections

**(a) Independent scatter heats, and by a known amount.** "A held part of the same size that varies by itself does next to nothing (change 0.45: at most +0.02)." The number is the difference to a chain that is *already heated by the same outside force without holding*: exactly, for $c=0.5$ and a correlation time of 20 steps, $v^2-1=0.160$ without and 0.170 with holding ($c\,\mathrm{Var}z-1$: 0.320 and 0.345). The script says that Prop. 133 does not apply to this case; the text does not. For what matters, noise that is new at every measurement with standard deviation $\sigma$ and unknown to $z_0$, part 2 gives
$$v^2-1=\frac{\sigma^2(1-\varrho_H)}{c\,\gamma H}=\frac{\sigma^2\,E(\Delta z)^2}{2\gamma H}\qquad(\text{leading order}).$$
A change of 0.45 is $\sigma=0.32$: +0.129, +0.110, +0.061 for $c=0.5,1,2.7$ (exact: the same), six times what the sentence says. *Curious and useful:* in leading order noise of variance $\sigma^2$ acts exactly like a part that follows with $\delta=\sigma^2$, in $v^2$ and in $\mathrm{Var}z$.

**(b) The heat is not the error of the law.** $v^2-1\to0$ like $1/H$ for long holds, while the capacities stay wrong. For one sum, in leading order, with $a=\delta+\sigma^2$ and $\bar\varrho$ the mean of $\varrho_t$ over a hold,
$$c\,\mathrm{Var}z-1=\frac ac\Bigl[\frac{1-\varrho_H}{\gamma H}+1-\bar\varrho\Bigr]\ \xrightarrow{H\to\infty}\ \frac ac .$$
Exact numbers, in units of $\delta$, $v^2-1$ / $c\,\mathrm{Var}z-1$:

| | $H=2$ ($M=20$, $\epsilon=0.1$) | 5 ($M=50$, 0.1) | 7.5 ($M=50$, 0.15) | 20 |
|---|---|---|---|---|
| $c=0.1$ | 1.46 / 1.98 | 2.25 / 4.57 | 2.31 / 6.2 | 1.26 / 10.0 |
| $c=0.5$ | 1.28 / 1.77 | 1.10 / 2.66 | 0.57 / 2.44 | 0.21 / 2.19 |
| $c=1.5$ | 0.92 / 1.33 | 0.20 / 0.85 | 0.20 / 0.84 | 0.07 / 0.73 |
| $c=2.7$ | 0.61 / 0.93 | 0.15 / 0.50 | 0.09 / 0.45 | 0.04 / 0.41 |

At $M=20$ the variance is off by 1.4 times the heat, at $M=50$ by 2 to 5 times, later by 8 to 11 times. So "the work of the held values is −0.0005" at $M=50$ (X75) says less than −0.0018 at $M=20$ looks like, and a longer hold always looks better in this measure. The *Limits* paragraph names the means only; the variance belongs there too.
*Fix, no new data needed.* From $E[z\cdot v]$, the same way as part 2:
$$\overline{E[z\cdot\nabla U]}-n=\bigl(\overline{E|v|^2}-n\bigr)+\overline{E[(h-G(z_t))\cdot z_t]} ,$$
exact; the left side is the error in the positions (for a harmonic sum $c\,\mathrm{Var}z-1$). At the end of a hold the last term equals the work $w=E[h\cdot\Delta z]$ itself (to the order of part 3), *not* divided by $\gamma H$; within the hold it grows from 0. So report $w\,(1+\frac1{\gamma H})$ beside the heat $w/\gamma H$. Checked for $H=2$ to 20 and $c=0.3$ to 2.7, lag or noise: 0.9 to 1.6 times the true excess. With bounds that reflect, $z\cdot v$ jumps there, so take the difference to a reference.

**(c) Smaller.** "0.65 to 1.4 δ", "1.0 to 2.0 δ": the formula printed beside it gives 0.60 to 1.26 for the heat, and exactly 0.61 to 1.28 and 0.93 to 1.77 for small $\delta$; the text took the rows with $\delta=0.1$. — "Measured far more sharply than $v^2$ itself": true for the mean over all capacities. Not for a sum: H115's own numbers for the batteries' sum are +0.082 ± 0.029 for the work and +0.039 ± 0.022 for $v^2$ in pairs (NEXT_EXPERIMENTS, after X71). — "So the formula holds where it can be tested" (there): −0.0022 for −0.0018 and +0.0022 for +0.0014 are given without the errors of the measured ones; if a single run is known to 0.003, zero fits as well.

**(d) The two scripts compare different directions.** In `check_held_work.jl` and `check_coarse_work.jl` the work "into the sum" of a kind is taken along $u=(1,\dots,1)/\sqrt m$ in units of the widths, while $v^2$ "along it" is taken along $D/|D|$ (`a = sum(D .* v)/norm(D)`; `u = q.D .* P[:, j]`). In these coordinates the sum of the *capacities* is the second one. The two agree only if all widths of a kind are equal. All statements "into the sums of the kinds at most …" (34 §34.14, X65, X71 point 3, H115) are about the first. How much it changes: not verified, it needs the records. *Fix:* weights $D$ in both, i.e. `sum(D .* h) * sum(D .* d) / sum(abs2, D)`.

## 3. 34 §34.3, holding the correction

- The heat of the kick, $\frac{\epsilon}{2\gamma}\frac{1-p}p\delta^2$: right as the heat *put in* (added variance per step $\epsilon^2\delta^2\frac{1-p}p$ against a loss $2\gamma\epsilon$). In the author's own simulation at $p=1/20$ I find +0.28 and +0.34 along the sums where the formula has 0.46: part of it passes on to the single capacities at their walls. So "it heats *by*" is an upper figure there.
- **"A constant error of a kind gives no heat at all; only the noise of the rounds does."** The first half is right. The second is refuted by Prop. 133: the part of the correction that follows the capacities heats in *first* order. §34.3 was written before §34.14 and not corrected. *Proposed:* "…; the noise of the rounds does, and so does the part of the correction that changes with the capacities during a hold (§34.14)."
- **What the simulation can show.** `miss` is a constant per kind plus $zB$ with a random matrix of entries $0.05/\sqrt{400}$: own slopes of 0.0025, along a sum the same. It is not symmetric either, so it is no gradient. The lag it can produce is at most a few tenths of a per cent. So the table tests a constant error and the noise 0.03, not the lag, which is the only first-order danger. The errors of the variances are not given (I estimate 0.02 to 0.03, so 1.05 at "every 50th" means nothing either way).
- "Its mean is right for the place where it was measured. The shift grows with $M$. No proof": honest and still so. In the linear model the *mean* is not shifted at all, for any $H$; a shift needs a force or a correction that is not linear.
- Noise 0.05 and 0.025 at $M=20$, $\epsilon=0.15$: the formula of 2 (a) gives 0.0018 and 0.0005 for $c=1$ against 0.003 and 0.001 reported. Fits in size.

## 4. 38 §38.1, the law with $Y$ years: correct

- *Limit.* $\frac rY\log Z_y=\frac{\beta_k}Y\cdot\frac1{\beta_v}\log Z_y\to-\frac{\beta_k}YQ_y$ for a feasible set with inner points (Laplace); normalising is harmless for a convex goal that grows. At finite $\beta_v$ there remains $\frac{\beta_k}{\beta_v}\cdot\frac1Y\sum_y O(n\log\beta_v)$, which is not small by itself on a large grid (30, Prop. 31); "becomes" is about the limit only. It agrees with 36 §36.7 and docs/system/ensemble.md §3 with the mean over the given years in place of the expectation.
- *Alternatives excluded:* without $1/Y$ the dispatch cost would weigh $Y$ times; $\frac1Y\sum_yZ_y^{\,r}$ would be ruled by the cheap years.
- *Force:* $\frac rY\sum_y\partial_i\log Z_y=\frac{\beta_k}Y\sum_y\varrho_{iy}$ with $\varrho_{iy}=\partial_i\log Z_y/\beta_v$. Right. It is the mean.
- *Equal years:* trivial and right. *What X77 can show:* that the exponent and the mean are right. It cannot show a mix-up of years, since all are equal.
- *Conditions to add:* the same capacities are feasible in every year (shedding does that), and no limit runs over several years (a CO₂ budget over all years would couple them as a carried level does).
- Theorem 105 stays true for this law (a sum over years keeps the sign).

## 5. 38 §38.2, scatter

**The claim is right, but Prop. 133 as written does not contain it:** part 3 is for a force without noise. *Proof to add.* Held noise of year $y$, variance $\sigma^2/Y^2$ in the mean, independent of the state at its setting and of the other years. (1) Heat: by 2 (a) each year gives $\frac{\sigma^2}{Y^2}\frac{E(\Delta z)^2}{2\gamma H}$, together $1/Y$ of one year's. (2) Hold $YH$ in place of $H$: the increments are stationary, so by Minkowski $E(\Delta_{YH}z)^2\le Y^2E(\Delta_Hz)^2$, and the heat $\frac{\sigma^2}Y\frac{E(\Delta_{YH}z)^2}{2\gamma YH}\le\sigma^2\frac{E(\Delta_Hz)^2}{2\gamma H}$. (3) *Also for the variance of the capacities* and everything else that depends linearly on the force: a hold $YH$ is $Y$ holds $H$ with the same noise, $(\sum_{j\le Y}a_j)^2\le Y\sum a_j^2$. In turns or all at once makes no difference in this order. $\square$ Exact, $c=0.1$ to 10, $Y=2$ to 10: ratio at most 0.71 (heat), 0.94 (variance).

- So for scatter "up to $Y$ times" is on the safe side; equality holds only for holds short against the motion.
- **But scatter is not what the runs show.** The work measured so far is *negative* in the mean over the capacities (−0.0012, −0.0018, −0.0005); scatter can only add. So the part that follows the capacities, common to all years, is the larger one already for one year. By 2 (b) its effect on the capacities grows with the hold up to $\delta/c$ and more, while the heat falls. "At equal heat" is therefore the wrong measure for how rarely a year may be measured. *Proposed:* "at equal scatter in the capacities", and judge the rest by $w(1+\frac1{\gamma H})$.
- *X77 (d)*, "half the heat of the held scatter": with a total work of 0.0005 to 0.002 per capacity and $v^2$ of a run known to 0.003 this cannot be seen. A test needs two copies with rounds made poor on purpose.
- Times: 200 to 400 s for ten centres plus 28 to 280 s of rounds, 1 500 steps: 4 to 12 days. The 12 and 7 of the text are the upper ends. The seconds themselves are not verified.

## 6. 38 §38.3, one year in pieces

**(a)** Right for the solver. Eliminating the inside of a stretch towards its two ends is a Schur complement: the preconditioner is the same operator, so in exact arithmetic the iterates are the same; the ring has $P$ links in a cyclic year. Theorem 30 asks that $f$ depends on $(\rho,s)$ and fixed data only. Sums over cards in changing order do not break it: $f$ may also depend on randomness that is independent of $x$, since the same $f$ serves both directions. Round-off is outside Theorem 30.
- *Missing:* a round is more than its solve. Its **shift of a store's whole level path** (`round.jl`, `shift_kernel!`) needs the smallest room of the store over the whole year: two numbers per store collected over all cards before the draw. Cheap, but not local, and X78's list "step solves, limits, noise: local" leaves it out. The pairs in time (30 §30.2, step 1; not on the card today) would cross the cuts in earnest.
- "Memory close to $1/P$" stands beside "fills one more matrix per step and chain"; X78 itself predicts 0.60 and 0.35 for $P=2,4$. Say that.
- 60 ms, tens of kilobytes: not verified.

**(b) The headline is too good.** "The first answer (X68) is that this costs 1.0 to 1.6 times the work." The form with 1.04 begins with a full step of the *whole* year, which pieces in turns do not have (the note says so further down). The form that can be run in turns took **1.64 (12 pieces) and 1.97 (52)**, as a mean over the ways *that arrived*, 37 and 34 of 40; at 256 nodes 3 of 20 did not arrive with either number, and one group of five ways there had 2.39 and 2.47. It is a count in which every outer step is set equal to one full step, no time. It is for the centre only; the rounds are the larger half of a step on the full grid and open. *Proposed:* "…that this costs 1.6 to 2 times the work for the centre, and that some ways do not arrive; for the rounds nothing is known."

## 7. Theorem 123

**Proof checked.** $\hat p=p(1-\delta)$ is the balance of the parabolas at $s$, so $A^\top(\hat p-p^*)=0$. $[z(1+\delta)-1][\frac{1-\delta}z-1]=2-\delta^2-z-\frac1z-\delta(z-\frac1z)$. The two cases follow by the algebra given. Inexact: $A^\top\hat p=c+\varrho$ adds $-\alpha(\hat x-x^*)\cdot\varrho$. *400 random problems, random $g_a$, $\alpha=1,\frac12,\frac15$, half of them with inexact solves: largest relative error $4\cdot10^{-13}$.* Assumed, not said: the centre exists, $A$ has full column rank, $g_a>0$. Corollary 124: proof re-derived, correct.

**Consequences.**
- $\frac4{27}$ bound, factor 3.1 (exactly 3.146), $V<1.46$: right. *From anywhere* with $\alpha\le1/(V+2)$: right for $g=1$; in general $1/(V/g_{\min}+2)$. Nobody knows $V$ during the way, so this is existence, not a rule; the text says nearly that.
- **"Near the centre the errors are squared" does not follow from the reason given.** The bound gives $V^+\le\frac4{27}V^{3/2}$: an error $\epsilon$ becomes $\epsilon^{3/2}$. The statement is true ($V^+/V^2$ = 0.14, 0.16, 0.17 at errors 0.1, 0.01, 0.001) by another argument: put $z=1+\epsilon$, $u(\hat x)=s^*(1+\eta)$; the balance gives $A^\top\mathrm{diag}(p^*)\,\eta=-A^\top\mathrm{diag}(p^*)\,\epsilon^2+\dots$, so $\eta=O(\epsilon^2)$, and $z^+=1+\eta$ for $\delta\ge0$, $z^+=z^2/(2z-1-\eta)=1+\epsilon^2+\eta+\dots$ for $\delta<0$.
- **"Going too far costs nothing. Only limits that … stop short of it leave an error"** is a statement about terms of a sum, not about limits. $V^+$ contains the distance of *every* limit; the identity says that the terms of those that stop short add up to it. In a random example ($V=23.7\to V^+=34.8$, full step) one limit that moves *away* carries 98 % of $V^+$, and its term is −11; the bill is written to another one with +47. If no limit stopped short, $V^+=0$. So "no limit has to be stopped" is not proved; what is proved is the size of $V^+$. The author's own later finding ("a limit thrown too far is a sign, not the cause", 34 §34.8) fits this reading.

## 8. Theorem 105: correct, given Theorem 98

$\partial_{U_a}\log Z=f_a(U_a)$, $\partial_{U_a}\partial_{U_b}\log Z=f_{ab}-f_af_b$ at the corner. The corollary of Theorem 98 at $(x,y)\le(U_a,U_b)$, integrated over $x$ and $y$, gives $f_{ab}(U_a,U_b)\le f_af_b$; the direction is right. $f_{ab}\ge0$ gives the upper bound. Sum over steps with $\alpha\ge0$: right, also across steps. Entries of $\hat H$ in $[0,1]$ need in addition that $\log Z$ is concave (Prékopa). Theorem 98 itself was refereed in review 19; I did not repeat that.
*Own check:* triangle of links, two units, shedding and dump, derivatives in closed form under the integral over the flows: 150 random cases, $-\partial^2\log Z/\varpi_a\varpi_b$ between 0.0000 and 0.993. With lossy links 80 cases, none negative. With the voltage law 18 of 150 negative, down to −0.13: the assumption is needed, as the note says.
- *Points where the law is not smooth* (a limit that meets the end of what is possible): as differences, as in Theorem 98. One word would do.
- **"More of one capacity never raises the value of another" is for units, not for lines and stores.** The theorem says so; the heading of §27.11 ("Capacities replace each other at every temperature") and HANDOVER ("capacities only ever replace each other", "what makes sums of capacities stiff is a theorem") do not. Proved is the sign and that the stiffest direction has one sign; that its stiffness *grows* with the number of units needs entries that do not fall, which is measured.

## 9. Proposition 126

Identity correct, for any mix of branches limit by limit (checked to $10^{-8}$) and also for $\alpha<1$.
- **"Who knew on which side the goal lies would be there in one step": false.** One variable, $\min 5x-\log x-\log(1-x)$, distances off by (1.5, 0.8): $V=0.217$; the four choices of branches give $V^+=0.0020,\,0.017,\,0.050,\,0.065$, none 0. The reason is general: a limit with $z(1+\delta)<1<z/(1-\delta)$ falls short on one branch and goes too far on the other, and unless the start is the centre there is always at least one such limit (otherwise all terms could be made $\le0$ and $V^+$ would be 0).
- "Exact opposites": the bold branch also pays for a limit that moves *away* ($\delta>0$, $z>1$: $z^+>1$), the cautious one does not.
- No harm done, as the idea was dropped.

## 10. Propositions 127 to 132

**127 correct.** Say: no ramp limits, no limits over the whole year (four of them with all sectors, 38 §38.4).

**128 correct with two gaps.** (i) $\log Z$ is concave for the form *with* burning. The chain samples the form without, with $e^{+\eta|d|}$, which is not log-concave (30 §30.1). *Counterexample:* one step, surplus everywhere, both levels given, dump at a small price $q$: $\log Z=\text{const}+\beta q\max(\eta_{out}d,\,d/\eta_{in})$ in the change $d$ of the level, which is convex with a kink at $d=0$, so the "bound of every other week" fails around $d=0$. The violation is of the size of the dump's price. (ii) $Z$ is one function only if the *costs* of the units are the same in all weeks and years.

**129 correct with a gap.** With $\rho_{iw}=E[\partial_{\kappa_i}\log Z_w|\kappa]/\beta_v$ the range of the levels at the cuts, $0\le s\le E(\kappa)$, depends on the capacity of the store as well, and its end gives the term $E'(\kappa)\,p(s_w=E\,|\,\kappa)/\beta_v$ per cut, which is in no week. *Example* (one store, one cut, two smooth weeks): left side 1.2586, right side as defined 1.0741, with the term added 1.2586. In the sampler the rent is the sum of the prices of all limits, those at the cuts included, so nothing computed is wrong; the definition should say "the rent of the limits of week $w$, the level limit at its end included". Also: a lower bound above zero adds its own term.

**130: the formula is correct for functions of the capacities, the recipe below it is wrong.** $\partial_\eta\log\rho=r\,E[\log Z_w|\kappa]$ at $\eta=1$: right. But "$\log Z_w$ along a run is the sum of the week's own force times the steps" leaves out that the levels at the cuts move with $\kappa$: $d\log Z_w=\partial_\kappa\log Z_w\,d\kappa+\partial_{s}\log Z_w\cdot ds$. Over all weeks the second part cancels, for one week it is as large as the first. *Example:* $\log Z_1=-\frac\beta2(\kappa+s-1)^2$, $\log Z_2=-\frac\beta2s^2$. $E[\log Z_1|\kappa]$ rises by 25 from $\kappa=-1$ to 1 ($\beta=50$), the sum of the week's own force times the steps by 50; week 2 gets 0 in place of 25. So the influence of a week would be wrong by a factor of 2 here, and all of it would go to the week in which the capacity earns, nothing to those that store for it. *Fix:* add the price of stored energy at both ends times the change of the levels; both are at hand in a run. For whole *years* that close their own balance there is no such term and the recipe is right.

**131 correct.** (a) linear maps and Jensen. It needs stores without standing losses (with them the mean flow does not keep the level); tanks of an all-sector model have them. (b) Checked by hand and on a toy (0.006940 ≥ 0.006940; 0.17611 ≥ 0.17602; 4.291 ≥ 3.894). *Gap in "What it says":* a lower bound does not say where the difference is *small*. It can be closed: for data that vary by $\varepsilon$ within a step, $\Phi-\Phi_{\rm mixed}=J+O(\varepsilon^3)$, because the linear terms average out and the second derivative of a minimum of $-\sum\log u$ is $\sum(\Delta u/u)^2$. So $J$ is the leading term, not only a bound. (Without the limits on levels. That the *force* follows is then a derivative of the leading term, still not a bound.)

**132 correct.** $S^{1/2}R^\top(RSR^\top)^{-1}RS^{1/2}$ is an orthogonal projector; Weyl; $|\Pi x|\ge c|u|-|v|$; first case $\mu c^2/(1+c^2)$, second determinant over trace, $c^2\mu/(1+c^2+\mu)$. *3 000 random matrices:* smallest value over the bound 1.09, top eigenvalue rises by at most 1.0000. The remark on several windows holds too (windows that touch: at most 2, as they can be sorted into two sets). *To say:* the hypothesis is about every combination of the slow vectors and about the projection in energy; the table gives the share of each single one.

## Not reached, not verified
- 38 §38.4 and §38.5; 34 §34.11 to 34.13.
- Theorem 98 (taken from review 19), Theorem 104, Theorem 30 beyond what §6 needs.
- All measured numbers from runs (X64, X68, H112, H114 to H116) and all seconds and gigabytes: read, not recomputed.
- How much the mismatch of directions (2 d) changes the numbers of X65, X71 and H115.
- The size of the shift of the *means* by a held correction that is not linear: open in the notes, open here.
- The terms of order $\epsilon^2$ of the integrator in Prop. 133: only seen to be small in the author's own simulation, which I ran again with the same result.

Scripts beside this file: `held.py`, `held2.py`, `outside.py`, `virial.py` (Prop. 133, holds, scatter), `thm123.py`, `overshoot.py` (Theorem 123, Prop. 126), `thm105.py`, `props36.py` (129 to 132).
