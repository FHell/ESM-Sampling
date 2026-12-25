# Review 14: limits without a variable, and the rule (31 §31.9 end, §31.10, §31.11)

2026-12-25. Re-derivation, plus one script of a few seconds (scratchpad `referee14/`, not kept). Read: 26, `barrier/src/thin.jl`, `check_rule_counts.jl`, `check_crowding_bands.jl`, `check_adaptive_rule.py`; none of them was run. §§31.12 and 31.13 are not part of this review.

| item | verdict |
|---|---|
| §31.9 "Limits without a variable" | **correct** with the repair given in §31.11 (cut-offs in $G_{\rm on}+\tau\bar G$) |
| Lemma 44 | **correct**, constant $45.3\,\ell$ |
| 1. Theorem 45 | **correct**, singular $G_p$ included |
| 2. Lemma 46 | **correct**, constant 8.33; one detail of the localisation to be written down |
| 3. Theorem 47 | **correct in substance**; five lines missing or in the wrong order; condition 1 should be weakened, and can be |
| 4. Lemma 48 | **statement right, proof has two gaps** (short year, tail) and the unit is wrong for stores with inflow or spill; $C/\delta$ is sharp |
| 5. Measurements | **weaker than the hypotheses**; $\lambda$ and $M$ are taken with different weights |
| Conclusions, "In short" | "2 to 4" and "$\lambda$ about 4" **do not follow**; "inside the theorem" does, for an exact second step |

I found no counterexample to any of the numbered statements.

## 1. Theorem 45: correct
- *Orthogonality:* that $a$ is named is known before $t_a$ is drawn, and $S_a$ then has mean 0 and variance $J$ ($tg\to0$ at both ends for $b=0$). For $a\ne b$ split by which is named first; the later score has mean 0 given everything before. The order's random shift does not depend on $x$: condition on it. The region where the rule allows $(V,\rho_V)$ does not depend on $x$ either, so it adds no score.
- *Needed and not said:* a limit is named at most once.
- *$G_p$ singular:* harmless. $\nabla h$ lies in the span of the $a_a$ with $p_a(x)>0$, the range of $G_p$. Read $G_p^{-1}$ as the inverse there and $+\infty$ outside. The hypothesis is used for $h$ only.
- *Different $k$:* the largest $J$, right.

## 2. Lemma 46: correct
- *Localisation:* applicable to $\int F=0$ and $\int(F^2-C_0N_x^{*2}(\nabla F)-\epsilon)>0$. **Write the $\epsilon$:** the limit of the bisections keeps only "$\ge0$", and a small $\epsilon>0$ taken off beforehand gives the strict inequality on the needle. $F$ smooth and bounded first, then density.
- *Curvature on the needle:* the density is $\mu$ times a power of an affine function, which is log-concave. So the curvature is at least $|v|_H^2$.
- *The two widths:* $\min(Q,1-Q)/\psi$ is at most $1.2533/|v|_H$ and at most distance$/\ln2$. Since $1.2533<1/\ln2=1.4427$ the common constant is right. The distance to the nearer end is at most $u_a/|a_a\cdot v|$ for *every* $a$.
- *State-dependent weights:* allowed. The first claim contains no weights; the second follows from it at each $x$ separately.
- *Consequence* $c_p\le8.33\max_x\mathbb E|V|$: right (without $H$ the factor is $\ell$, not $1+\ell$).

## 3. Theorem 47
**Right:** conditioning on $z$; the stopped rule may depend on $z$, since for fixed $z$ it is a rule like any other and the full rule given $x$ does not see $z$; $p'\le p$; the slope of the cut-offs, $36P_a/(\delta_a^2\tau)\le1$; step 5.

**To repair (all short):**
- (a) *Stop just before the $(\ell+1)$-th limit of a group is named,* not "as soon as it has named $\ell$". Otherwise the stopped rule differs from the full one in allowed cases, and the loss is not in $q$.
- (b) *Second state.* For all $z$ but a set of small probability there is an $x'$ with $N(z)\subset N_\delta(x')$, weakly coupled, for which the rule run at an independent $x\sim\pi_z$ exceeds $\ell$ with at most twice its mean probability (Markov). So **$q$ is a probability over the pair $(x,x')$**: groups from one state, rule from the other. Define it so.
- (c) *Order in step 4.* $p'_a(x)$ depends on the whole state, not on $w_\beta$ only, so the second claim of Lemma 46 cannot be used inside a group and Jensen fails afterwards. Use the *first* claim for $F(w)$ (its norm contains no weights), then Jensen, then put in the weights at $x$.
- (d) *Additive errors in Theorem 45.* With $\mathrm{Var}h\le c\,\mathbb E\nabla h^\top G^{-1}\nabla h+e$ use $\mathrm{Var}h\ge(\mathrm{Var}f-D)^2/\mathrm{Var}f$, $D=\mathbb E\mathrm{Var}(f|V,\rho_V)$. This gives $\mathrm{Var}f\le(2+cJ)D+e$. So the errors add as written, up to the 2.
- (e) *$q$ is multiplied by the whole bound,* as the formula says, and by the square of the density of the start. With $k=32$, $\lambda=11$, $\ell=8$, $\eta=0.1$, $\delta=0.03$, $\ln m=13$ and all constants 1 the bound is $4\cdot10^8$: $q$ has to be below $10^{-9}$. "Not known below about 10 %" is far from that. $\frac1m$ must be $m^{-p}$, as in Theorem 43.

**Can condition 1 hold for every $x$?** Yes. A limit with $p_a=\bar p_a=1$ contributes at most $36\min(1,P_a)/\delta^2$ times $\bar G$, and all of them together $36/\delta^2$. So in the theorem's convention $M\ge36$ is to be expected, not 1. That costs only a constant beside $\ln m$. The levels are the problem (item 4).

**A better condition 1.** "Every $x$ with rooms above $\delta_a/6$" is much more than the proof needs. Use cut-offs on both sides, $|y_a(x)-y_a(x')|\le\frac{\delta_a}6$ for $a\notin N$ (same slope, inactive with the same probability). Then all far rooms are within a factor 1.2 of those of $x'$. And stop the rule also just before
$$\sum_{a\in V\setminus N}\frac{a_aa_a^\top}{u_a(x')^2}\le\frac M{\delta^2}\bar G$$
would fail. This can be seen from $V$ and $z$. Condition 1 then becomes "except with probability $q$, for the set really named", the same kind of statement as condition 2, and one a run can test.

## 4. Lemma 48
**Count per window: right, for every path.** Whether the changes in a window are well estimated depends on the power variables alone. Given that, each named level fails independently with $q_0$, and the first success ends the count. Other witnesses and the other wall only skip more. That the same estimated changes serve all levels of all windows does no harm, since only means are added. With $z=5$, $k_w=50$ one needs $r\lesssim0.05$, so $C$ is large.

**Gap 1: a year shorter than the window** ($T<c\,\bar u$). Then $\frac1{n_j}\sum_w$ is not available, only $\frac1T\sum$, and the proof as written loses a factor $\bar u/T$. I tried to turn this into a counterexample and failed: $P_a$ saves it. Computed with $T=16$: $M=36.0$ at mean rooms 1 000 and 10 000 ($P_a=31$, 312), one variable named. *Repair:* always $v_a^2\le P_a\bar u_a^2\,v^\top\bar Gv$, so a named level costs at most $36/\delta^2$, and $O(1)$ are named per scale. To add up over stores one needs that a constant shift of a store is seen by its own limits only. **So "$P_a>1$ only helps" is wrong as a remark: here it is needed.**

**Gap 2: the tail.** "Fails with probability $Ce^{-ca_j}$" is false for the estimate as written in 26 §26.2: if both $t$ of a step are small the error is unbounded, with $P(\text{error}>y)\sim y^{-2}$. Computed at $k=8$: $9.7\cdot10^{-4}$, $2.7\cdot10^{-4}$, $7.4\cdot10^{-5}$ at $y=4,8,16$; for sums over $n$ steps, off by $\frac n2$: 0.014, 0.0050, 0.0016, 0.0003 at $n=4,16,64,256$, that is like $1/n$. *Two repairs:* $C/a_j$ is enough, since a failure costs at most $n_j\le Ca_j$. Or say that estimates are cut to the possible range, as `estimate` does; then the exponential tail is right (Hoeffding). In both cases the bias (up to 2.6 % of full power) must be below $r/c$ or corrected by the table.

**Unit.** "Full power per step" has to be *the largest possible change of the level in a step*, inflow and spill included. A reservoir whose inflow or spill exceeds its release moves faster than the proof allows, both in "rooms in a window are of the order $a_j$" and in $\sum(\Delta v)^2$. The scripts take $E\,\Delta t/h$. Without an upper limit on spill the lemma says nothing.
*Harmless:* standing losses, where the extra term $l^2v^2$ is matched because reachable levels have $l\,u\le1$; the closed year, with windows on the circle and the last one up to $2n_j$ long.

**$C/\delta$ is sharp.** A level that stays at the room $\frac{\delta_a}6\bar u_a$ all year, toy version of the rule (flat price, $T=256$, estimates cut to the range, no bias table):

| $\delta$ | 0.1 | 0.03 | 0.01 |
|---|---|---|---|
| largest $M$ found, rooms $\ge\frac{\delta_a}6\bar u_a$ | 530 | 1 770 | 5 050 |
| largest $M$ found, rooms $\ge\delta_a\bar u_a$ | 2.5 | 8 | 25 |

So $M\delta\approx53$, and with Theorem 47 as stated the *proved* bound goes like $\delta^{-3}$, with $M\approx1\,800$ and not 1 at $\delta=0.03$. The better condition 1 of item 3 moves this to the second row and to typical states.

## 5. Do the measurements support the hypotheses? Something weaker
- **Two different weights.** $M\le1$ was measured with $\bar p$ = mean of the rule. The year and grid were measured with the weights of Lemma 48. The theorem needs one choice for both:

| weights | $\lambda$, worst store | $\lambda$, year and grid | $M$ |
|---|---|---|---|
| mean of the rule | 2.8 (8 for pumped storage) | not measured | 0.92 to 1.00, rooms $\ge\delta_a$, five states |
| Lemma 48 | 11 | bands, judged: 1.6 to 4.2 | proved $C/\delta$, not measured |

- **$\lambda$ of all limits is at least that of any store.** So in the second row it is 11, not "about 4", and in the first at least 8. (Both store values are from one run and contain noise.) The bands do not contradict this: "judged" is a lower bound, and the slowest band pools three frequencies, which turned 194 into 70 before.
- **$M$:** levels only, store by store; rooms above $\delta_a$, not $\frac{\delta_a}6$; $\bar p$ from the same 60 states, so a limit named in one state has $\bar p_a\ge p_a/60$ and $M$ cannot show rare cases. *Repair:* $\bar p$ from one run, $M$ on the other.
- **Two boxes per store** (`far`, line 32): the stiffness is taken as $\sum_bg_b/n_b^2$. Two boxes in parallel have $1/\sum_b\frac1{g_b}$, which is smaller: 0.0099 against 0.25 for $g=1,\,0.01$. So $\bar G$ is too large and $P_a$ too small wherever dump or spill and the power have unequal rooms. The effect on $M$ is not clear, since $\delta_a$ grows with $P_a$. Compute it again.
- **$\ell$:** 4.2, 2.1 and "2 variables on 117 levels" are *expected* numbers in a few states. The theorem needs a bound on the realised number with probability $1-q$. The count in Lemma 48 is geometric, so $\ell\sim\ln\frac1q$ should be provable per scale; print the largest realised number. $\ell\le8$ and $\eta\ge0.1$ come from the *fixed thinning* of §31.10 in two states, not from the rule.

## 6. Conclusions
- *"The rule is inside the theorem":* follows, for an exact second step.
- *"Year and grid together are then at 2 to 4 at every time scale":* does not follow. Say "judged from below 2 to 4 per band; a single reservoir has up to 11 with these weights".
- *"It does better than a fixed thinning (22)":* 11 against 22 with weights for which $M$ is bounded; 2.6 against 22 with weights for which $M$ was only measured.
- *Finer time steps:* the two sentences disagree. What is true for every store: $\lambda_{\rm levels}\le\sum\bar p_a\mathrm{Var}(y_a)\le T/\bar u$ for each wall, the number of times per year the store could be emptied. **This does not depend on the step.** The growth "like $E$" at a flat price stops at about $T/E$. This is a better statement than the present one; it needs $M$ under refinement, which Lemma 48 gives.
- *"All numbers counting limits by how often the rule names them":* with Lemma 48 they count by $1/\bar u$, which is more.

## The three most important corrections
1. **One set of weights for $\lambda$ and $M$.** Until then $\lambda\ge11$ (Lemma 48) or at least 8 with the whole grid unmeasured (mean of the rule). Take "2 to 4" and "about 4" out of the text and of "In short", and say that $\ell$ is an expected number and $q$ would have to be below $10^{-9}$.
2. **Weaken condition 1 of Theorem 47** by two-sided cut-offs and a rule stopped on the far limits too. As stated it forces $M\approx53/\delta$ and a bound like $\delta^{-3}$. In the same pass repairs (a) to (d).
3. **Lemma 48:** the case of a year shorter than the window (through $P_a$), the tail ($C/a_j$, or estimates cut to the range), and the unit with inflow and spill.
