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

---

# Second pass

2026-12-25, on 31 as of commit f17c914: §31.11 in its new form, §31.12, the new table, §31.13. One script of seconds (scratchpad); the Julia scripts were read, not run.

| item | verdict |
|---|---|
| Theorem 47, new form | **correct**; two words missing in the proof |
| Lemma 48, new form | **correct as written**, logarithms where you say; but the numbers "with the weights of Lemma 48" use another unit |
| Prop. 49 (1) | **correct**, choice of $V$ included; add that the round is a positive operator |
| Prop. 49 (2) | **correct after a repair of the statement**: a term and a condition on $k$ are missing |
| Conclusions of §31.12 | "no warm start", "no region" and "new variables each time" **do not follow**; 0.17 should be about 0.20 |
| New table, §31.11 | numbers support **most** of the sentences; "the same weights" holds up to a factor 2; the range "4 to 8" has the wrong lower end and no upper end in the seasonal band |
| §31.13 | the gain in the toy is shown; "no group stands out any more" is not |

## 1. Theorem 47 and Lemma 48
**The stopped rule is a rule within $\pi_z$.** $x'$ is chosen once for each $z$, so its rooms are constants there. Whether the next limit would break 1 or 2 depends on $z$ and the names so far, and the next name is known before its variable is drawn. Both conditions are monotone in $V$. Off the stop the data are those of the full rule. The order of step 4, the additive errors and the factor $1.44\le1.5$ are right.

*Missing words:*
- $x'$ must also have all its rooms within $\frac{\delta_a}{24}\bar u_a$ of their means under $\pi_z$ (true except with probability $m^{-p}$, so it fits into the same choice). Otherwise "$\theta=1$ except with probability $m^{-p}$" does not follow.
- "Of probability $Cq$" is $Cq_z$ for the given $z$, with mean $Cq$. Rooms of $x$ and $x'$ differ by a share $\delta_a/\sqrt{\ln m}$, not $\delta/\sqrt{\ln m}$.

**$P_a$ may be any upper bound.** It enters through the near limits and the slope and width of the cut-offs, and all three only improve. One set for the whole proof, chosen beforehand.

*"A run can test them":* a run gives $x$, not the pair. The scripts take $x'=x$. That differs only for limits close to the threshold; say so.

**Lemma 48.** The three places are right: the geometric number gives $\ln m$; scales below $C\ln m$ have windows of at most $C\ln m$ steps; above that Hoeffding is enough. The logarithm enters $M$ once. The short year is right, because "$P_a$ from the store alone" is at least the true one. The correction of the bias is not even needed: $c\le r/0.05$ does it.

**But the unit was changed in the lemma and not in the scripts.** `check_crowding_bands.jl` (weights=1) and `check_rule_counts.jl` take $E\,\Delta t/h$, without inflow and spill. With the lemma's unit the weights of reservoirs are larger, so "worst reservoir 11" and the seasonal band are too small. "With the weights of Lemma 48 (proved, not only measured)" is therefore not true at present. *Repair:* the summed widths of the store's boxes as unit.

## 2. Proposition 49
**(1) Correct.** $V$ belongs to what is conditioned on. Where the rule names $V$ does not depend on $x$, so $\pi_\rho$ is the Gaussian times $w_V$, cut by *all* limits (Prop. 22), and $w=w_V1_A\le1$. The error can be $\frac14\mathbb P(Z<\frac12)$. *Add:* the round is a positive operator, since $\min(w(x),w(y))=\int1[s<w(x)]\,1[s<w(y)]\,ds$. Only then does a lower bound for $\langle f,(1-P)f\rangle$ bound the rounds. As in Theorem 47 the error is multiplied by the whole bound.

**(2) The two steps one after the other: right.** $Z=G_\rho(w_V)\,\nu(A)$ is an identity. The first step uses only that $\nu$ is log-concave with curvature at least $M$; the second needs $\nu(\mathcal N>1)$ small, which the first supplies. To repair:
- *A term is missing.* On $\mathcal N\le1$ the proof of Theorem 16 (3) leaves $1-w_V\le m\,e^{-7k/4}$, and it needs $w_V\ge\frac12$ where $\mathcal N\le4$, that is $k\ge\ln2m$. For a single $\rho$ this is not covered by $\epsilon(\rho)$. State: for $\min(k,k_w)\ge\ln2m$, $\ 1-Z\le C\epsilon\sqrt{\ln\frac1\epsilon}+m\,e^{-7\min(k,k_w)/4}$. The root over $\epsilon$ is not needed.
- *$\sigma_a^2\ge\mathrm{Var}_{G_\rho}(u_a)$ is not what the code guarantees.* `estimate` sets the spread by the distance to the wall. If both $t$ of a step are small, the Gaussian's variance is larger by about $1/t^2$. *Repair:* allow $4\sigma_a^2\ge\mathrm{Var}$; the proof runs with $2\sigma_a$ and $\frac z2$.
- *As a number it says nothing:* $\mathbb P(|t-1|>\frac18)\approx e^{-k/128}$ asks for $k$ above 2 000. "This answers 26 §26.7" is true for the order $\ln m$ only.
- *"In short" leaves out the assumptions:* Gaussian tails of the corrected sums (assumed), $\alpha=0$, exact solves.

**"No warm start is needed any more": wrong.** It is right for the form with $\mathbb E[Z\,\mathrm{Var}]$. The form with $\mathbb P(Z<\frac12)$ has an additive error, and from there to a given start one needs a bounded density, as in Theorem 43.

**The remark on the mean refusal rate: right in substance, not in the number.** Markov's inequality needs $1-Z$, and the test refuses *less* than $1-Z$. For independent limits, computed:

| $Z$ | 0.95 | 0.915 | 0.8 | 0.5 | 0.3 |
|---|---|---|---|---|---|
| refused | 0.047 | 0.079 | 0.18 | 0.43 | 0.60 |

So 0.085 gives $\mathbb P(Z<\frac12)\le0.085/0.43=0.20$, and in general nothing (a constant small $w$ is never refused). The conclusion stays. "$2\ln$ of the factor" is right.

**The real rows:**
- *"New variables each time":* no. With $\alpha=0.85$ the scores are reflected (`gauss.jl`, line 137): correlation $-0.85$ with the last round, $+0.72$ with the one before. Rows of refusals can come from the state or from variables carried over; the data do not separate them. "Single *pairs* of state and variables" is what is seen.
- *"So there is no region where the sampler sticks":* does not follow. No such region was visited in 15 000 rounds. One that is rarely entered would not show.
- *"One in a thousand":* rests on five rows of four or more. Say so.
- *Toy, "right at $z=5$":* 0 of 864 gives below 0.35 % at 95 %; the prediction was 0.3 %. Not contradicted, rather than right.

## 3. The table with one set of weights
- **"The same weights":** $M$ and the groups use $\bar p$ of the other run, $\lambda$ the mean of both runs. The two differ by at most a factor 2 in the bad direction, so the conclusion holds up to 2. Simplest: $\bar p$ from run A for all three.
- **"$\lambda$ between 4 and 8":**
  - *Lower end:* §31.4 has a single step with a judged 7.8 (the largest of 365, so somewhat favoured by selection). A step is a principal block, so if the dump limits lead there, $\lambda$ is at least about 8, not 4.
  - *Upper end:* the seasonal 8.0 is pooled over three frequencies. A single one can have up to three times as much (194 against 70 before). For reservoirs one by one this is excluded (0.9), for all stores together not.
  - Write "about 8 at the worst step, 4 in the bands, seasonal at most 24".
- **"No longer any store":** right for reservoirs and hydrogen. For pumped storage and batteries the one-run values (7.1, 5.3) are mostly noise, but nothing excludes 4. In $\ell$ it is a tie: 8 for a kink, 7 for the spell.
- **Compare like with like.** The column "all levels" is one run, the bold numbers are judged. Judged on both sides (§31.4): reservoirs 234 → 0.9, hydrogen 8.0 → 1.2, pumped storage 1.3 → 1.3, batteries 0.9 → 0.8. That is the cleaner statement, and it shows that the rule matters for two kinds only. In "In short", 17 → 1 to 2 mixes the two.
- **"$M$ about 1":** per store and for levels only. Condition 2 is for all limits together. The limits that always have a variable add at most 1, so $M\le2.4$; harmless beside $\ln m$. Twelve states.
- **"$\ell\le8$, $\eta\ge0.1$":** four states, 25 draws each, $x'=x$. Supported for these.

## 4. §31.13
- *Shown:* exactness (Prop. 22), the count of named branches, the dump 1.9 to 2.5 times faster in the toy, the same at $\alpha=0$.
- *"What is thrown away relaxes twice as fast":* only with plenty of renewable output (1.8, 2.3); 1.1 in the short case.
- **"No group of limits stands out any more": not shown.** Judged values are lower bounds. One run alone the slow bands stand at 6.2 (40 nodes), 24 and 13 (256), and single steps, where 7.8 was found, were not counted again. "Halves the judged number" is right.
- **"What is left are $\ell$, $\eta$ and $\delta$":** $M$ and $\ell$ were not counted with this rule. The branches now have $\bar p_a<1$, so one that is named although it is far counts $\bar p_a^{-1}$ times. `ruled_` gives every branch a variable.
- The levels in this count have the weights of Lemma 48 (old unit), not $\bar p$; "as in §31.11" is ambiguous.

## The three most important corrections
1. **§31.12:** the missing term and $k\ge\ln2m$ in (2); take back "no warm start" and "no region"; put the assumptions into "In short".
2. **$\lambda$:** "about 8 at the worst step", judged against judged for the stores, and no "no group stands out" before single steps, $M$ and $\ell$ are counted with the branch rule.
3. **The unit of Lemma 48 in the two scripts.**

---

# Third pass

2026-12-25, on 31 as of commit efc8e2d. Read: §§31.11 to 31.15, `gauss.jl`, `thin.jl`, `cg.jl`, `real.jl`, the scripts. One toy of my own (one limit, scratchpad); no Julia script was run.

| item | verdict |
|---|---|
| Prop. 51, strict form | **correct**, constants included |
| "With small errors" | **correct**, constants included ($4F$ is the bound stated) |
| "Every round leaves the joint law invariant" | **true for the code at a fixed $\alpha$**, for one definition of the law (below); **false if $\alpha$ is set to 0 for single rounds** in the code as it is |
| What Prop. 51 covers | reflections, shifts, pairs, CG in between: **yes**. The kinks: **no** |
| Prop. 50 (1) | **correct**; as a bound on rounds one end of the spectrum is missing |
| Prop. 50 (2), test of Prop. 19 | **correct** |
| Rare pairs "taken out of the kernel" | **result right, argument wrong**; repair below |
| §31.12 repaired | **says what I meant** |
| §31.11, §31.13, "In short" | five sentences claim more than the numbers show |

## 1. §31.15
**The joint law.** Take as state $(x,z)$, $z$ the normal scores of *all* limits, named or not, with the law $\pi\otimes N(0,1)^m$: independent of each other. Not $(x,\rho)$ with $\rho$ kept.
- *The reflection* acts on all $z$ and does not see $x$.
- *The rule* reads the $\rho$ of a level limit only after naming it (`needed!`), so where it names $V$ depends on $\rho_V$ and the random start alone.
- *The step* keeps $\rho_V$ and the $t$ of the others. `draw!` and `draw_cg!` do that (`tn[a] = G.t[a]`), and `take!` rewrites the scores of the named ones only. So $V$ may change every round.
- *Refused:* the new scores stay. *Shifts and pairs* move $x$ and keep $z$. Both right.

In the proof let $\rho$ stand for $R=(V,\rho_V,t_{V^c},\text{start of the order})$. $\mathbb E[h|R]=\mathbb E[h|V,\rho_V]$ for $h(x)$, so nothing changes. Write this definition into the proposition; "state and variables" can be read the wrong way.

**A trap in the code.** `take!` rewrites $z$ only if `alpha > 0`. If a plain round is made by setting `G.alpha = 0` for one round, then after an accepted move $z$ is no longer independent of $x$, and the next reflected round uses it. Toy (one limit, cost $x$, $k=8$, exact mean 1):

| share of plain rounds | 0.02 | 0.1 | 0.5 |
|---|---|---|---|
| mean, scores rewritten | 1.000 | 1.000 | 1.000 |
| mean, scores left as `take!` leaves them | 1.001 | 1.005 ± 0.001 | **1.032** ± 0.002 |

*Repair:* rewrite the scores after every accepted round. (`check_kink_rule.py` does; its table is not affected.)

**The kinks are not covered.** §31.14 ("State of the proof") and §31.15 count the walls drawn at random among what the 49 other rounds may do. But the plain round has to leave the *same* $\pi$ invariant, and in the form without burning, the one of H60, $\pi$ has the factor $e^{a|d|}$, $a>0$: log-convex (22 §22.8). Theorems 41 and 47 assume linear costs, so they do not give the property of the *plain* round. Nor can Theorem 45 simply count the walls as further limits: $\mathbb E\,u^{-2}$ over the drawn wall is infinite. The effect is not small ($a\approx1.5\cdot10^{-3}$ per MW; walls held 9 to 18 % of a slow store's contrast in E65). *Repair:* state the result for linear costs, that is for the form with burning, and list the kink as open, also in "In short".

**Price.** In the form that is used (small errors) the rate is $\frac p4\gamma Z_0$, so the factor is $\frac4p=200$ against $\frac1{\gamma Z_0}$, not 100.

## 2. §31.14
**The density: right.** For the image under $1+B$ the Hilbert–Schmidt norm is enough: the first-order traces in $-\ln\det(1+B)$ and in the quadratic form cancel, the rest is $O(\|B\|_{HS}^2)$, and Hanson and Wright need only $\|Q\|_{HS}=O(\varepsilon)$. That $e$ depends on $v=\xi+g$ only gives $\|B\|_{HS}^2=2\|E\|_{HS}^2$, exactly the $\varepsilon^2$ of the statement. $\varepsilon$ depends on $\rho$: put the $\rho$ with $\varepsilon(\rho)>c$ into $p_b$.

**The test: right.** $x+y=(1+E)v+e_0$ in these units, so the Jacobian is a function of $x+y$ and cancels; what is left of Prop. 19 is $\pi_\rho(y)q(y,x)/\pi_\rho(x)q(x,y)$.

**Missing in (1):** with an inexact solve the round need not be a positive operator, so $\langle f,(1-P)f\rangle$ alone does not bound the rounds. Prop. 51 with $p=1$ does, after the next repair.

**The rare pairs.** Moving the exceptional set $S$ to the diagonal does not help: Prop. 51 uses $K_\rho\ge Z\pi_\rho$ from *every* $x$, and on $S$ this still fails. *Repair:* nothing is taken out. Let $S$ be symmetric, $s=\pi_\rho\otimes\pi_\rho(S)$, $M(x,dy)=\frac Z2\pi_\rho(dy)$ off $S$, $T$ the states with $\pi_\rho(S_x)>\frac12$, so $\pi_\rho(T)\le2s$; $\tilde g,\tilde f$ of mean 0 and at most 1 in size.
- $|\langle\tilde g,M\tilde f\rangle|\le\frac Z2s$, since without $S$ it would vanish.
- $K_\rho-M\ge0$ is symmetric with row sums at most $1-\frac Z4$ outside $T$; what touches $T$ gives at most $2\pi_\rho(T)$.

So $|\mathrm{Cov}_\rho(g,K_\rho f)|\le(1-\frac Z4)\,\mathrm{sd}_\rho(g)\,\mathrm{sd}_\rho(f)+5s$. The claim holds with $\frac{Z_0}4$ for $Z_0$ and an error linear in $s\le CZ^{-2}e^{-c/\varepsilon}$.

**"About one refusal in ten is the cheapest tolerance":** derived for iterations per *accepted* round. With $\alpha=0.85$ a refusal also turns the motion back; 22 §22.3 asks for refusals well below $1-\alpha=0.15$, all causes together. *Repair:* say "per accepted round, without reflections; with them less". The same in "In short".

## 3. Sentences that claim more than the numbers
- *"About 4 in every band, 8 at the worst single step"* ("In short"): judged values are lower bounds. One run alone gives 28 at the worst step and up to 8 in the bands. Write "at least".
- *"The conditions of Theorem 47 still hold in the counts"* ("In short", branch rule): $M$ and the number of near branches per node were counted. The groups and $\eta$ were not: with $\bar p_a<1$ for branches $\bar G$ is smaller and the couplings change. `ruled_` still gives every branch a variable.
- *"Occurs, rarely (99.9 % have at most 3)"*: per node and step. A state of a year has 14 600 of them at 40 nodes, so about 15 with more than 3. For $q$, which is per state, more than 3 is the rule.
- *"Bands from about 4 to below 2":* with $\bar p$. With the weights for which $M$ is proved the seasonal band stays at 3.3.
- *"With one plain round in 50 the bound holds for the whole sampler":* 200 times larger, for linear costs.

## The most important corrections
1. **Kinks:** the plain round has them too; the proof covers linear costs only.
2. **`take!`** must rewrite the scores also at $\alpha=0$ before plain rounds are mixed in; define the state as $(x,z)$ with all scores.
3. **The rare pairs of Prop. 50:** the estimate above in place of "fill up on the diagonal".
4. **"In short":** lower bounds as "at least", $\eta$ not counted with the branch rule, the tolerance without reflections.
