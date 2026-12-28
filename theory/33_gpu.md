# 33. The round on a GPU: counts and choices

2026-12-28. The owner, this day: *"Go ahead with the full GPU work, your own judgement on implementation details and library usage. Eventually we will need every bit of speed and memory we can get."* The implementing session builds ([../docs/gpu_sampler.md](../docs/gpu_sampler.md), stages G0 to G5). Here: what the algorithm needs at full size, and answers to its five questions. Counted from the matrices or measured where it says so; the rest is estimate.

## 33.1 Sizes
Per time step, from the matrices (`LocalPlan`):

| nodes | own coordinates | stores | limits, with coordinates | factor $L$, numbers | height of the tree |
|---|---|---|---|---|---|
| 256 | 904 | 631 | 4 466, 3 204 | 9 474 | 75 |
| 1 730 | 5 548 | 3 664 | 25 465, 18 137 | 62 690 | **201** |

From 256 nodes × 3 h to 1 730 hourly the steps' factors grow 20 times (6.6 × 3), a coarse chain with fixed $r$ only 3 times.

## 33.2 What an iteration costs at full size
On the levels alone (X46), $r=240$ coarse vectors, blocks of 16 stores, chains in single precision:

| part | read per iteration | at 2.5 TB/s | at the speed measured at 256 nodes |
|---|---|---|---|
| two step solves | 17.6 GB | 7 ms | **about 70 ms** |
| coarse chain | 10 GB | 4 ms | 4.5 ms |
| blocks | 10 GB | 4 ms | about 5 ms |

**At full size the step solves decide, not the coarse chain.** At 256 nodes they run ten times below the memory speed of the card. (My first answer after X45, that a better tree is not worth it, holds for 256 nodes only and is withdrawn for the full grid.)

*Why they wait, and the way out.* A lower tree is not to be had: the uppermost separator is a nearly dense triangle (the longest column has 127 numbers), and there almost every level is one or two coordinates. In the upper 115 of the 201 levels sit 196 coordinates and 19 % of the numbers. **So take the top of the tree as dense blocks of about 64 coordinates, with the inverses of their diagonal blocks:** a few matrix products in place of 115 waits. If the top is stored as one full triangle that is 7 634 more numbers (12 %), less if its zeros are used. Below that most levels have 20 to 150 coordinates and are wide enough. cuDSS groups columns by itself; whether it does so well here is quickly measured: its solve at 1 730 nodes with a batch of 8 760 (any values). *Do this before G2,* because it decides between library and own kernel.

*Prediction before that measurement:* cuDSS 15 to 40 ms per solve there (65 %). *Measured by the implementing session, 2026-12-28 (E81, docs/gpu_sampler.md):* 32.7 ms, right. Own kernels with the top of the tree as dense blocks take 17.6 ms, without these blocks 67. `CUDSS_DATA_DIAG` gives the pivots of the first matrix of a batch only, so the caps need own kernels as well.

## 33.3 The five questions
**1. Set-up of the coarse chain: keep the split by steps.** Full products for all steps are 3.2 TFlop at 256 × 3 h, some 0.15 s on the card: do it that way in the first version. At full size they are 55 TFlop, 2 to 3 s per round. There: one batch with the cheap energies for all steps and the check of X44, then a second batch with the list of the steps that fail. Both in pieces of some 100 steps: $U$ alone is 70 MB per step.

**2. Single precision:** measured, see 33.4.

**3. Which limits to cap, from $\rho$ alone, without pivots: no safe rule.** A pivot is $\det H_j/\det H_{j-1}$, and by Cauchy and Binet each determinant is a sum over sets of $j$ limits of the product of their weights times a squared minor. It is small when the heavy limits depend on each other, and to see that one has to eliminate. A bound from each coordinate's own limits exists, but some flows have none (31 §31.17). So use the pivots. cuDSS can return the diagonal of the factor (`CUDSS_DATA_DIAG`; by a report in NVIDIA's forum the squares of the diagonal of $L$); whether for a uniform batch, and in which order, has to be tried on a known matrix. If not: an own factorisation kernel. It is cheap (62 690 numbers per step), gives the pivots, can cap in the same pass, and can work with twice the digits at all steps without a branch.

**4. Memory at 1 730 × 8 760:**

| kept through the round | GB |
|---|---|
| state $x$, centre, answer $f$ | 1.9 |
| rooms $u$, variables $\rho$ (all limits, double) | 3.6 |
| scores $z$ of the slow refresh (in single 0.9) | 1.8 |
| factors of the steps | 4.4 |
| coarse chain, $r=240$, single | 6.1 |
| blocks of 16, single | 6.2 |
| some 14 vectors of levels | 3.6 |
| answers of capped limits (guess) | 1 to 6 |
| work for set-up in pieces | 5 to 8 |
| **together** | **34 to 42** |

What makes the difference to 38 GB for state, limits and factors: *no vector over the limits lives through the solve except the weights.* $U$, the residual, the noise and the new rooms are made in pieces of the year in one pass at the start and one at the end; the noise comes again from its counter instead of being stored; a refused draw needs no copy, because an accepted one is applied in a second pass. The upper triangle of the diagonal blocks saves another 1 GB each in coarse chain and blocks.
*During the factorisation of the chains in double* only the half of the blocks that remains has to be in double; each eliminated half goes to single at once.

*Number of coarse vectors and size of blocks.* Rule: a change pays if (iterations) × (time per iteration) falls. Going from 240 to 480 vectors adds some 13 ms and 18 GB. If the step solves stay at 70 ms together, that pays from 15 % fewer iterations on; if they come down to 15 ms, only from about 35 %. So first the step solves, then this choice, at 1 730 nodes × 3 h with 64 and 128 zones. The iterations can be counted on the CPU.

**5. Four cards.** The year can be split with the same answer to round-off, so without more iterations: every card eliminates the inside of its quarter by cyclic reduction and keeps one block as separator; four blocks remain, solved on every card. Exchanged per iteration: the levels at the borders, four short right-hand sides, the scalar products; small beside the rest. It is the same elimination in another order, so `rounds` in `DenseRing` should be an input, not built in. **But first use four cards for four chains.** That gives four times the samples without any exchange, as long as a chain fits on one card. Splitting helps where one chain has to go fast: the way to the first centre, the burn-in, steps of the capacities.

## 33.4 Single precision in the chains
**Corrected 2026-12-28, 12:40: the coarse chain must not be in single as it stands.** I had found it good enough on one state (256 nodes × 3 h: 89 iterations, today 88; the blocks in single gave no answer) and recommended it. At 40 nodes hourly it breaks rounds: today's solver with that change alone has 1.245 times the iterations over 20 rounds, the solve on the levels 97, 174, 191, 96 on a state where it has 91, 92, 91, 91 with the coarse chain in double (NEXT_EXPERIMENTS X46). The reason is the one given next for the blocks. *Safe form: the difference form with the matrices in single and the vectors in double,* for the coarse chain as for the blocks. On a small ring against exact arithmetic (ties $10^{10}$, own energies $10^{-4}$), error in the norm of the matrix: today's form in double $8\cdot10^{-9}$, in single 0.44; difference form with matrices in single and vectors in double $4\cdot10^{-8}$.

**Measured in running chains, 13:10** (NEXT_EXPERIMENTS X46, 208 rounds): the coarse chain in the difference form, matrices in single and vectors in double, takes 1.00 to 1.03 times today's iterations, loses no answer, and makes a round on 32 cores 0.42 to 0.46 times as long at 40 nodes hourly and 0.66 at 256 × 3 h (coarse chain in double, present form: 0.78 to 0.82 and 0.73). So it is the form to use, on the card and on the processor.

**Why a chain can need more than single precision.** At a stiff step the levels $c_t,c_{t+1}$ of a store are tied with an energy $K(c_t-c_{t+1})^2$, $K$ up to $5\cdot10^{13}$, while a common move costs $10^{-6}$. Kept in the form $c_p=A_lc_l+A_rc_r+H^{-1}f_p$, the answer has an error of $6\cdot10^{-8}\,c$ in single, and in the *difference* it costs $K\,(6\cdot10^{-8}c)^2\approx0.2\,c^2$, far more than the move itself. With row sums the factorisation keeps its digits; the solve in this form loses them.

**The difference form.** With row sums $A_l+A_r+A_g=1$, $A_g=H^{-1}g_p$. Let every store take the level of the neighbour to which it is tied more stiffly, $S$ the diagonal matrix with 1 for left:
$$c_p=Sc_l+(1-S)c_r+B\,(c_l-c_r)-A_g\big(Sc_l+(1-S)c_r\big)+H^{-1}f_p,\qquad B=A_l(1-S)-A_rS.$$
*Check:* $A_lc_l+A_rc_r$ minus $(A_l+A_r+A_g)\,(Sc_l+(1-S)c_r)$ is $A_l(1-S)(c_l-c_r)-A_rS(c_l-c_r)-A_g(\dots)$. $\square$ The way down is the transpose of the same map, so with rounded $B,A_g$ and a positive rounded $H^{-1}$ the whole stays symmetric and positive. Now the error is relative to the *differences* and to what the level limits take, as long as the levels themselves are carried in double. Storage: three matrices per step as before, without triangular solves, so one product per matrix: good for a card.

**Measured, same state** (today's solver and the control in double: 88 iterations):

| numbers of the matrices | vectors | blocks | coarse chain |
|---|---|---|---|
| single, present form | double | 90 | – |
| single, present form | single | no answer | 89 |
| single, difference form | double | 88 | – |
| $B$, $A_g$ in 16 bits, $H^{-1}$ in single | double | 89 | 89 |

**So the chains need double in the vectors and in the factorisation** (the row "single, present form, single: 89" is the state that misled me). In 16 bits a chain takes 8 bytes per pair of labels and step instead of 12 (6 with only half of the symmetric $H^{-1}$), at 1 730 × 8 760 with $r=240$ and blocks of 16 together 8 GB (6) instead of 12, and the traffic falls likewise. The law is not touched: all this is preconditioner. One state so far; a hard one at 1 730 nodes first.
*What it opens:* 480 coarse vectors cost 12 to 16 GB instead of 24.

## 33.5 On the levels the elimination itself has to be right
Lemma 112 needs the step's factor to be exact. In the present solver it is only half of the preconditioner. The difference is large. Let the factor belong to $\hat H=H+\Delta$ instead of $H$ (round-off: $\Delta$ up to $\varepsilon$ times the diagonal), $S=E-G^\top H^{-1}G$, $X=H^{-1}G$, $\hat X=\hat H^{-1}G$.

**Lemma 113.** Let $|v^\top\Delta v|\le\delta\,v^\top Hv$ with $\delta<1$ and $\rho=\big(\tfrac{\delta}{1-\delta}\big)^2\max_d\frac{d^\top(E-S)d}{d^\top Sd}$. (a) *As a preconditioner* $\hat H$ in place of $H$ changes the condition number by at most a factor $s^4\frac{1+\delta}{1-\delta}$, $s=\tfrac{\sqrt\rho}2+\sqrt{1+\tfrac\rho4}$: nothing as long as $\rho\ll1$. (b) *On the levels* the product made with one solve, $\hat Sd=Ed-G^\top\hat Xd$, is
$$\hat S=S+X^\top\Delta\hat X,\qquad |d^\top(\hat S-S)d|\le\frac{\delta}{1-\delta}\,d^\top(E-S)d .$$
(c) *With one further solve* on what the first left, $x_1=-\hat Xd$, $x_2=x_1-\hat H^{-1}(Gd+Hx_1)$, the product $Ed+G^\top x_2$ is $S+X^\top\Delta\hat H^{-1}\Delta\hat X$, *an error of order* $\delta^2$ *in place of* $\delta$.

*Proof.* (a) With $\hat T$ the unit triangular matrix that has $\hat X$ beside the diagonal, the preconditioner is $\hat T^\top\mathrm{diag}(\hat H,Q)\hat T$ and the matrix itself $\hat T^\top\binom{H\quad C}{C^\top\ S+C^\top H^{-1}C}\hat T$ with $C=G-H\hat X=\Delta\hat X$. The middle one is $N^\top\mathrm{diag}(H,S)N$, $N$ unit triangular with $H^{-1}C$ beside the diagonal, whose size in the norms of $H$ and $S$ is at most $\sqrt\rho$ (bound as in (b)). The singular values of such an $N$ lie between $1/s$ and $s$. The rest is $(1-\delta)H\le\hat H\le(1+\delta)H$. (b) $H^{-1}-\hat H^{-1}=H^{-1}\Delta\hat H^{-1}$. The bound: $x^\top Hx=d^\top G^\top H^{-1}Gd=d^\top(E-S)d$ for $x=Xd$, and $\hat X=\hat H^{-1}HX$ with $\hat H^{-1}\le H^{-1}/(1-\delta)$, all in the norm of $H$. (c) $-Gd=\hat Hx_1$, so $x_2=x_1+\hat H^{-1}\Delta x_1$, while the right answer is $x=(1+H^{-1}\Delta)x_1$. Hence $x_2-x=(\hat H^{-1}-H^{-1})\Delta x_1=-H^{-1}\Delta\hat H^{-1}\Delta x_1$, and $x_1=-\hat Xd$. $\square$

*Reading.* The error counts against $E-S$, the energy of a change of the levels to which the step does *not* answer. For a common move of many stores, which the step passes on without effort, $d^\top Ed$ can be $10^{10}$ times $d^\top Sd$. *An example:* then $\delta=10^{-7}$ changes $S$ by a factor of 1 000 in that direction, but the preconditioner only by $\rho=10^{-4}$: the preconditioner feels $\delta^2$, the product on the levels $\delta$. The further solve of (c) brings the product to the same $\delta^2$. The iterations then solve another system, well, and the check at the stop finds it. The code's limit for pivots, $10^{-9}$ of the diagonal ("about seven digits are left, plenty for a preconditioner"), was chosen for (a).

## 33.6 The residual on the levels has to be carried in parts
A store's levels $y_t$ with own energies $g_ty_t^2$ and ties $K_t(y_t-y_{t+1})^2$: $S=\mathrm{diag}(g)+D^\top KD$, $(Dy)_t=y_t-y_{t+1}$. The residual is $b=a+D^\top h$, own part and flows: a tie adds $h_t$ to one level and takes it from the next. Let $\delta$ be what a carried residual has lost by round-off. The answer is then wrong by $\delta^\top S^{-1}\delta$ (squared, in the norm of $S$), and no later iteration sees it.

**Lemma 114.** (a) *For every* $\delta$: $\delta^\top S^{-1}\delta\ge\big(\sum_t\delta_t\big)^2/\sum_tg_t$. (b) *If* $\delta=\delta^a+D^\top\delta^h$: $\delta^\top S^{-1}\delta\le\sum_t(\delta^a_t)^2/g_t+\sum_t(\delta^h_t)^2/K_t$.

*Proof.* (a) Cauchy–Schwarz in the norms of $S$ and $S^{-1}$ with the vector of ones: $(1^\top\delta)^2\le1^\top S1\cdot\delta^\top S^{-1}\delta$, and $1^\top S1=\sum g_t$. (b) $\delta^\top S^{-1}\delta=\max_y\,2\delta^\top y-y^\top Sy=\max_y\sum_t(2\delta^a_ty_t-g_ty_t^2)+\sum_t(2\delta^h_t(Dy)_t-K_t(Dy)_t^2)$, and each bracket is at most what stands in the claim. $\square$

*What follows.* With squared error $\mathcal E$ still to go, forces at a stiff tie are as large as $\sqrt{K\mathcal E}$. **Carried as one number**, $b_t$ loses $\varepsilon\sqrt{K\mathcal E}$ there, independently on both sides of the tie, so the sum in (a) does not cancel, and the answer is wrong by about $\varepsilon^2\mathcal E\,K/\sum g$. **Carried in parts**, own part and flows lose $\varepsilon$ of *themselves*, and by (b) the answer is wrong by $\varepsilon^2$ times their energy, whatever $K$ is. *Checked* on chains of 48 levels with 60 digits (`scripts/check_residual_roundoff.py`), error in units of $\varepsilon^2\mathcal E$:

| $K/\sum g$ | $b$ carried | own part and flows |
|---|---|---|
| $2\cdot10^{8}$ | $3\cdot10^{8}$ | 9 |
| $2\cdot10^{12}$ | $9\cdot10^{13}$ | 20 |
| $2\cdot10^{17}$ | $5\cdot10^{18}$ | 19 |

The same holds for the two sums that make the step length. $z^\top b$ and $p^\top Sp$ over the levels add large numbers of both signs; $\sum_tz_ta_t+(Dz)_th_t$ and $\sum_tg_tp_t^2+(Dp)_th_t(p)$ do not, and in the second every step's part is an energy.

*Not the cause of the rounds that broke in E80:* that was the coarse chain in single (§33.4). With it in double the solve on the levels runs like today's with the residual carried as one number and one solve per product. Both losses of §33.5 and here are real and were measured, and count where the ties are stiffer or the tolerance finer.

*Today's solver has this by construction:* it carries the rooms of the limits and makes the residual of them in every iteration, and its $p^\top Mp$ is a sum of squares over the limits. *It is the third time the same rule appears:* row sums in the factors of the chains (31 §31.22), differences in their solves (§33.4), flows in the residual. **Rule: at a stiff tie never store a sum of its two sides.**

## 33.7 Small changes of the algorithm that suit a card
2026-12-28. The owner: *"Is the GPU implementation as fast as it can get, or is there scope for saving memory/time left? The theory session could consider whether minor variations of the algorithm could make it more GPU friendly?"* What counts is the full grid, where the two step solves of an iteration take 35 of some 47 ms, and the set-up is not measured.

**Predictions, 13:50, before any data** (`scripts/check_old_setup.jl`, jobs 4181847_0 and _4: 40 nodes hourly with `thin`, 256 × 3 h; every round solved in all ways from the same state; the steps' factors always new). Iterations over those with a fresh set-up:
1. *Block chains one round old* 1.10 to 1.25 (55 %), four rounds old 1.2 to 1.5 (55 %). Reason: the variables have a relative spread of $1/\sqrt k$ = 0.16, so weights $\rho^2$ of two rounds differ by a factor of about 1.6, and rooms near a wall by more.
2. *Coarse chain and blocks one round old, direction made conjugate by a product of its own:* 1.15 to 1.4 (50 %). Without that product worse than with it (75 %).
3. *Tolerance three times as large:* 0.88 to 0.94 (65 %), the log factor of the residual still below 0.1 in the median (75 %); ten times: 0.78 to 0.86 (60 %).
4. *Slow directions:* between 5 and 40 Ritz values below 0.03 (55 %), without a gap behind them (65 %), so keeping a few vectors from round to round does not pay.

**Second prediction, 14:08, before its data** (`scripts/check_kept_vectors.jl`; written after the first rounds of the test above had shown 4 Ritz values below 0.03 and 10 below 0.1). Slow directions taken out of the search, iterations over today's: the 10 lowest of the same round (not usable, the best there is) 0.55 to 0.75 (60 %); the 10 to 40 lowest of the round before more than 0.9 (70 %), because the weights they were slow for have changed.

**Third prediction, 14:12, before its data** (`check_old_setup.jl` with `only=sum`): blocks and coarse answer side by side from the same residual, so one product with $S$ per iteration in place of two. Iterations over today's 1.25 to 1.5 (60 %). At full size it would pay below about 1.55 as long as a step solve takes 17.6 ms, below about 1.3 once the solves run at the speed of the memory; so I expect that it does not pay in the end (65 %).

**Fourth prediction, 14:21, before its data** (`scripts/check_own_labels.jl`). What the slow directions are (`check_kept_vectors.jl` with `look`): long stretches of time in which a few large reservoirs stand higher and others lower; nearly all of their energy sits in the one to thirty steps where a stretch begins or ends. There the stores exchange energy cheaply together, but each alone would run into something stiff. At 256 nodes × 3 h one store has 0.9 of it. *Idea:* give the stores that take part a label of their own in the coarse space, as many as 16, found once in the warm-up by their share in the jumps; their weights are new in every round, so nothing ages. Iterations over today's with 16 more labels: 40 nodes hourly 0.65 to 0.85 (55 %), 256 × 3 h with the blocks of the record 0.75 to 0.95 (50 %), with newly chosen blocks (they needed twice the iterations, 106 to 151 against 67 to 72) 0.5 to 0.75 (55 %).
