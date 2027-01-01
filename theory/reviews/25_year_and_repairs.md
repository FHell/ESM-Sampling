*Review by a fresh referee, 1 January 2027. Read: 43 §43.5 (all), 44 §44.2, §44.5, §44.6, review 24, the scripts `check_year_capacities.py`, `check_year_forms.py`, `check_step_basis.py`, `check_kept_factor.py`, `check_voltage_price.jl`, and `sectors/src/year.jl`, `centre.jl`, `sectors/README.md` where the notes lean on them. Formulas re-derived by hand; own small checks at the end. "Proved", "checked" (numbers) and "suspected" are kept apart.*

# Review 25: the year solved through time, and the repairs of 44

## Verdicts

| statement | verdict | one line |
|---|---|---|
| Lemma 175 | correct; **the sentence on the returning year is wrong** | the return costs $n$ more right sides, not "a few" (finding 4) |
| Lemma 176 | correct | all constants right (1.6404, 1.2832; 3.281, 1.711; 16, 10); capacities must be held |
| (d) recursion, which form loses what | correct | Kalman filter; the losses are argued and measured, not proved |
| Lemma 177: $W,P,X^+,M^+,C^+,p,m^+$ | correct | every term added to $C$ is $\succeq0$ |
| Lemma 177: $b^+$ | **wrong as stated** | the steps' own linear term in $K$ is missing; the code has it (finding 2) |
| Return of the year in (f) | correct with a gap | the linear term at the end is not given; $(C^{-1})_{KK}$ is not $(C_{KK})^{-1}$ (finding 1) |
| (f) formulas for $A_t$, $Q$, $B$ | correct | $A_t$ needs the term $\frac{h_1h_2}h(hi-lo)^2$ of the line above added |
| Lemma 178 | correct; second sentence does not help the first | $\lvert D_{ij}\rvert\le1$ does not bound $\|D\|$ usefully (finding 8) |
| Lemma 179 | correct | its use in (g) has an open point (finding 9) |
| Lemma 180 | correct | units, plane and constant right, if $C$ is the matrix with weights $1/s^2$; the solver's own matrix is another one (finding 1 c) |
| $\partial\kappa/\partial\xi=-C^{-1}$ | correct in cost units **for a $C$ with all limits**; wrong for the $C$ that is built | limits on sums of flows are not in it (finding 1) |
| $\mathbb E[C^{-1}]=-\partial\mathbb E[\kappa]/\partial\bar\xi$ | correct under the same condition | what is concluded from it is too strong (finding 5) |
| Cost table | count right; **table incomplete** | the answers $F-P$, the passes and the measured times are missing (finding 3) |
| Theorem 168 (5) | correct | never decides "no" for "something stands here" (finding 7) |
| Corollary 171 b | correct with a small gap | mean rooms of the power limits; supplied below |
| Theorem 173 (a) | correct | "from every $\kappa$, all else held", $\delta_i\ge0$ to be said |
| Theorem 173 (b) | correct; **the conclusion from it has a gap** | $\kappa_i^\circ$ must hold for all values of the other capacities (finding 6) |
| Corollary 174 | correct | $\lambda$ there is without the two halves of $e_c$ |

## Needs repair

**1. The matrix that is built does not answer "who steps in".** *Place:* §43.5, "What the last matrix says about replacing", and Lemma 180.

*(a) A limit on a sum of flows is left outside $C$* ((f), "Limits over the whole year"; `year.jl`: `sums(s, l) && continue`). Leaving the curvature $w$ of a limit out of the Hessian means that its force does not change when $\xi$ changes. So $C^{-1}$ is the response **with the biomass limit replaced by its price**, which is what Lemma 165 forbids. "Every drawn system brings this matrix with it" and $\mathbb E[C^{-1}]=-\partial\mathbb E[\kappa]/\partial\bar\xi$ are then false. *Checked* on a planning problem with wind, gas, a store, 6 steps and a limit on the year's fuel that binds:

| $\beta$ | own fall of wind, true | from $C$ without the limit |
|---|---|---|
| 30 | 0.090 | 1.51 |
| 300 | 0.018 | 2.13 |
| 3 000 | 0.006 | 2.64 |

*Repair:* with $U_K$ the capacities' part of the kept solves and $g$ the limit: $(C^{-1})_{\rm true}=(C^{-1})_{KK}-U_K\,(w^{-1}+g^\top U)^{-1}U_K^\top$. The solves $U$ and the small matrix exist already (`Limited`). For Lemma 180 the omission does no harm: it makes $C^{-1}$ larger, so the bound stays valid (proved: $C_{\rm less}\preceq C$; checked).

*(b) With a returning year the last matrix belongs to $(K,z)$.* What is needed is the block of the inverse, $(C^{-1})_{KK}$. The inverse of the block $C_{KK}$ holds the last levels fixed, is smaller (checked: down to 0.32 of it), and would make the bound of Lemma 180 too small. The note says neither.

*(c) Two units under one letter.* In "replacing" the cost has weight 1 and the logarithms $1/\beta$; then $\partial\kappa/\partial\xi=-C^{-1}$. In Lemma 180 the logarithms have weight 1; with that $C$ it is $\partial\kappa/\partial\xi=-\beta C^{-1}$ (checked to $10^{-8}$). The solver's weights are price over distance, so its matrix is that of "replacing". In Lemma 180 it gives $\frac\delta{1-\delta}\sqrt{(C^{-1})_{ii}/\beta}$. Write the factor into both places.

**2. Lemma 177: the linear term of the steps in $K$ is missing.** The statement gives $A_t$ for the curvature that a step has in $K$, but no linear term. With a linear term $-f_v^\top v$ on the flows (their costs) or a right side $a$ in the balances (load: always) the least cost of a step at free prices contains $-\beta_t^\top K$ with
$$\beta_t=\Phi^\top(f_v-A^\top l),$$
$l$ the balances' prices at free level prices and $K=0$ ($hu+A^\top l=f_v$, $Au=a$). It has to be added to $b^+$. *Checked* against one dense solve (5 steps, 3 levels, 5 capacities, cyclic and not): with $\beta_t$ the capacities agree to $10^{-15}$, by the lemma as stated they are wrong by 35 to 120 %. `year.jl` has the term (`back!(b, fv(t) .- s.A[t]' * l, ...)`). `check_year_capacities.py` has no costs on flows, so it cannot see this.
- Also missing: what $f$, $q$, $b$, $m$ stand for; that $f$ is the linear term of the *level*, while the limit at $\eta K$ also pulls on $K$ itself (that part belongs into the starting $b$); the prior $X_0$; $k$, which may change with the step.
- *At the return:* besides $(I_z-M)^\top X^{-1}(I_z-M)$ in $C$ there is $(I_z-M)^\top X^{-1}m$ in $b$.
- The rest of the proof is right. The handling of $f$ by "surprises" is exact: $(F-P)^\top(H^{-1}+W)^{-1}(p-H^{-1}f)$ has the right sign.

**3. The cost table leaves out the larger memory and all passes.** *Count* (Cholesky $\frac13n^3$, products as in the note, levels 1 369, capacities and last levels 8 343, balances 2 200): $3.6\cdot10^{11}$ to $3.8\cdot10^{11}$ per step at 90 regions, so 53 to 55 s a year; 4.1, 9.7, 19, 48 min at 150 to 340 regions. The column "capacities free" is confirmed, and so are $X$ (22 to 310 GB), the days and "nine tenths". But:
- *Answers of the capacities.* (e) says the right side needs $F-P$ of every step. With the last levels that is $n(n_K+n)\cdot8$ bytes a step: **267 GB at 90 regions** (not 220), 740 at 150, 1 320 at 200, 2 060 at 250, 3 800 at 340. That is *per draw*, and the table runs four draws on a node with 1.45 TB. Four fit at 90 only; at 150, and just at 200, one draw fits; from 250 none.
- *Made again instead of kept:* "together with the factorisation" serves one right side only. Every further pass needs $P$ and $M$ once more, some 30 % of a factorisation each ($Z_K$, $Z_C^\top Z_K$ and $XH(F-P)$: $1.1\cdot10^{11}$ of $3.7\cdot10^{11}$).
- *Passes.* A Newton step has two right sides (predictor, corrector), each with up to 13 applications (`solve` in `centre.jl`). Reading 267 GB at the note's own 50 GB/s takes 5 s per application. Ten of them are another minute at 90 regions.
- *"As it stands some 150 regions in a week on one node"* contradicts the measurement two lines above it. 3.4 min dense and 8 to 10 min sparse are 11 to 13 min a step where the table has 1: 90 regions take about two weeks. "Three times too low" is the dense part only. As an aim the sentence may stay; "as it stands" it is not.
- *Column "capacities fixed":* it is the pivot of Lemma 175 alone, 1.5 ms. Building $Q_t$ by (f) and the returning year come on top (my count: a third more at 150 and above; at 90 the card is far below $2\cdot10^{13}$ at this size, $4$ to $6\cdot10^{12}$ by the same timing).

**4. Lemma 175: "A year that returns to its start is closed by a few more solves".** Wrong. The last level is tied to the first by a block $-S_1k$ of full rank $n$. An exact closure takes $n$ right sides (1 369), which is the last level as a constant state of (f). With capacities held, work and memory grow by the answers of these $n$ columns: 44 GB at 90 regions on top of the 22. A few solves would do only for an iteration whose convergence nobody has shown. The off-diagonal blocks are $-S_tk$, not $-S_t$, when stores lose energy.

**5. What the mean of $C^{-1}$ can say.** The identity holds if $\xi=\bar\xi+$ noise with a law that does not change with $\bar\xi$ (the floor $-\frac12K_i$ of Theorem 168 moves along). Differentiation under the mean is allowed at every finite $\beta$: $\beta\,\kappa_i^2$ bounds the diagonal, and $K_i+\xi_i\ge\frac12K_i$ bounds $\kappa_i$. But:
- *"To be taken from the centre at 1 %"* gives the response of the average **1 % centre**, not of the average system that is reported. By (h) single places differ there by 7 to 9 GW and "single places need 0.01 %". The two sentences do not go together.
- *§43.4 (d): "Only its mean over the draws speaks about surcharges of 10 or 20 %".* It is a derivative at the mean surcharge 0. For a jump smoothed by a normal $\xi$ of spread $\sigma$, centred on the jump, the line overstates a surcharge of $1\sigma$ by 17 % and of $2\sigma$ by 67 %. With $\sigma=10\,\%$ a surcharge of 20 % is outside. Use draws with the surcharge in them.
- *A reach that can be computed* instead of read from a toy: after a change $\Delta\xi$ the old centre has the decrement $\delta=\beta\sqrt{\Delta\xi^\top C^{-1}\Delta\xi}$ (weights $1/s^2$). One full Newton step is the prediction; its own decrement is at most $(\delta/(1-\delta))^2$ (Nesterov), and Lemma 180 then bounds the error for every capacity. Trust $C^{-1}$ where $\delta$ is well below $\frac12$.

**6. Theorem 173 (b): local data are not given by themselves.** The inequality is right; the exponent can be halved (below). But $\kappa_i^\circ$ must be the most the place can use *for every value of all other capacities*, and those next to it often have no ceiling either.
- *Lines or pipes without a ceiling:* one cheap unit in the middle of a star of $n$ places with load 1. With wide lines $Q$ falls until $\kappa=n$. So $\kappa^\circ=n$, and $C_i$ contains $e^{2\beta_kRn}$.
- *A store next to a charger without a ceiling:* the energy capacity is useful up to what the rest of the year can take. $\kappa^\circ$ grows with $T$.

So "relaxes in a time without the number of capacities" follows for gas, batteries and hydrogen only if everything that links them to others has a ceiling. This is a gap in the conclusion; I do not claim that the dynamics is slow. *To be said in the theorem's conclusion and in "In short".*
- *Domain:* Theorem 170 is for a bounded polytope. Here put a wall at $\kappa_i=N$: $f=0$ there too, Muckenhoupt's number from the side of 0 only gets smaller, then $N\to\infty$. One line.

**7. Theorem 168 (5).** Right, also if the solver draws random numbers of its own for each draw. To be added:
- *"In what share of the draws a place is used"* (table of §44.1) cannot be decided for "no". The least cost over $\kappa_i>0$ equals $F(\xi)$, since $\Phi$ is continuous, and no system is cheaper. So $o=0$ always and the upper end is 1. A threshold $a>0$ is needed, as in (2).
- The lower bound over one side comes from a linear program only if that side is convex. "At least $a$", "at most $a$", sums: yes. "At one of two places": split it.
- The $J$ statements have to be fixed before the draws are seen, or $J$ counts all that were looked at.
- Two one-sided events per statement: $\ln(2J/p)$ is enough in $\delta$. As printed it is safe.

**8. Lemma 178: what bounds the loss.** From $|D_{ij}|\le1$ follows only $\|D\|^2\le$ number of entries. At 90 regions, 2 % full, some $3\cdot10^5$: five digits. That is a bound for every temperature, but no comfort beside a pivot of $2\cdot10^{-13}$. The largest entry on the real cut (1.2) says nothing about $\|D\|$. *Print $\|D\|^2$ per step* (a few products). If it is above $10^2$, it may explain part of the failure at 0.0001 % (suspected).
- "By adding only" is not exact: $B$ has two differences as well, and no bound is given. They do no harm. An error $e$ in $F-P$ enters $C$ as $e^\top Re$ and, by Cauchy and Schwarz, as at most $2\sqrt{q\,e^\top Re}$, with $q$ the true quadratic term and $R=(H^{-1}+W)^{-1}\preceq H$. At $H=10^{12}$ and $e=10^{-16}$: $e^\top Re\approx10^{-20}$.

**9. (g): the product with the new $C'$.** Conjugate gradients need $C'x$. Without the capacities' part of the new factorisation this is "direct curvature less the answer of levels and flows", the difference that (e) rejects for always full stores. The toy multiplies by an explicit $C$ and has no such store. *Suspected, not shown:* the iteration stalls in the flat directions. The adding form would need $F-P$ of every step, and then the saving is at most a factor 3. To be tried in `check_year_capacities.py` before (g) is built.

## Smaller

- **Lemma 180 makes the rule of (h) simpler.** Every capacity has the limit $\kappa_i\ge0$, so $C\succeq e_ie_i^\top/\kappa_i^2$ and $(C^{-1})_{ii}\le\kappa_i^2$ (proved; checked: ratio at most 0.31). With the floor $lo_i$: $\kappa_i-lo_i$. So **$\delta\le0.0099$ gives 1 % for every capacity**, without looking at $C$. The point must keep the balances exactly. In a primal-dual method the length of distance × price × $\beta-1$ bounds $\delta$ if prices and costs balance (proved). `centre.jl` asks for 0.01, but also stops when that number "no longer falls": then the rule is not met and should be reported as such.
- **Lemma 176** is for capacities held: with them free the upper limit ties level and capacity and the pull is not diagonal. And the row sums $\sum_j|W_{ij}|$ are those of the form from $S$, which (d) does not build; say where they come from.
- **Lemma 179:** weights that stay (ties, small curvatures) count as factor 1, so $a\le1\le b$.
- **$e_1+e_2$ as coordinate** (f): $H$ is then no longer diagonal if $e_2$ has limits, and $F=H^{-1}h_2\eta$, $\frac{h_1h_2}H\eta^2$ and $X$ change. It also needs equal losses $k$ and a flow that converts one to one. Not written down. The README describes another cure (a small curvature).
- **Corollary 171 b, mean rooms.** Supplied: levels with weight $\frac12(1+\frac P{8E})^{-|s-t|}$ to $\frac E2$. The new change at $t$ is half the old one plus at most $\frac1{16}P$, so both power limits have at least $\frac7{16}P$ (checked). Shedding $m+z^+$ and dump $m+z^-$ have local slopes (at most $\frac1\eta$ per level) although $z^-$ is not convex; only slopes are needed for $\lambda$.
- **Theorem 173 (b), exponent.** For $q\le r\le s$: $W(q)-W(s)\le\beta_kR\kappa^\circ$, less $\beta_kK(s-\kappa^\circ)$ beyond $\kappa^\circ$. This gives $B\le(\kappa^\circ+\frac1{\beta_kK})^2e^{\beta_kR\kappa^\circ}$: half the exponent. Checked on 400 convex $W$: at most 0.69 of this.
- **Corollary 174.** The factor 0.4 is right (exact: $1-\frac1{e-1}=0.418$, for every density with slope at most $\Lambda$; convexity is not needed). $e^{4\beta p_cx_lF_l}$ is for $k=2$ and equal prices. If the two halves of $e_c$ are counted as limits, as the rounds need, the number of lines in a mesh enters. "Three of the four rows level off, *as they must*": they must at some size; the bound for $L=q=3$ has an exponent of some 20 and says nothing at 32². The table shows a few waves, a lower bound of $\lambda$.

## What I computed
Own code, numpy, seconds each, two threads; not kept in the repository.
- *Lemmas 177, 178 with (f):* six random years (5 steps, 9 flows, 3 balances, 3 levels, 5 capacities; given start and cyclic) against one dense solve: $K$ to $10^{-15}$, $(C^{-1})_{KK}$ to $10^{-15}$, $Q(1+\|D\|^2)$ over $C_NH_N^{-1}C_N^\top$ at least 1.00.
- *Lemma 176:* 8 000 matrices of 2 to 6 rows over 4 decades: eigenvalues 0.61 to 1.640 for $\frac12$, 0.78 to 1.283 for $\frac14$. The upper bound is reached, the lower was not.
- *Lemma 180, the response, the limit left out:* planning problem with 4 capacities, 6 steps, cyclic store. 300 points at each of four temperatures: distance at most 0.03 of the bound. Response by differences of centres against $-\beta C^{-1}$.
- *Theorem 173 (b)* by sums on a line; *Corollary 171 b:* 20 000 cyclic years of 1 to 39 steps, $E=P$ included, both moves, no limit broken; *Corollary 174:* mean rooms. *Count of operations* for the five sizes.

*Not checked:* the iteration counts and eigenvalues of (a), the toys of (d), (e), (g) (read, not rerun), the real cuts, the runs of `check_voltage_price.jl`.
