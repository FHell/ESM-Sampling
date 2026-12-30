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

*Seen in the runs (2026-12-28, first submission of H89, by the implementing session):* at 256 nodes × 3 h without the capped limits (`tiny=off`) the solve on the levels starts again in every round. Likely this lemma: steps with pivots between $10^{-12}$ and $10^{-9}$ then have a factor in double with all weights in it and one solve per product. **So the solve on the levels needs `tiny`** (31, Lemma 55), at every size. Not tested step by step.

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

### Outcome, 2026-12-28, 14:35
All on the CPU, whole rounds of real states, every variant from the same state with the same random numbers; times on the card are estimates unless marked.

| | variant | iterations over today's | verdict |
|---|---|---|---|
| **a** | **labels of their own for 16 / 32 stores, learned once** | 40 hourly **0.63 / 0.26**; 256 × 3 h 0.79 / 0.69; with newly chosen blocks 0.60 / 0.62 | build first |
| b | a step's solve in 5 passes in place of 235 | same | build first (card) |
| c | cheap energies in the set-up, a second solve where the check fails | same | needed at full size |
| d | coarse chain's $B$, $G$ in 16 bits | 1.012, 1.005, 1.000 | yes, saves a third of its memory |
| e | tolerance 3 / 10 times as large | 0.87 to 0.91 / 0.73 to 0.74 | 3: small gain; 10: no |
| f | block chains one round old | not solved in 800 | no |
| g | coarse chain one round old | 1.24 and 1.10; with a further product 1.07 and 1.08 | no |
| h | 10 to 40 slow directions of the round before taken out | 0.87 to 1.4, often not solved | no |
| i | blocks and coarse answer side by side | 1.9 to 3.6, at 256 nodes mostly not solved | no |

*Predictions.* 1 wrong (1.10 to 1.25 expected). 2: the first range is right for the coarse chain alone; with old blocks nothing works. 3: right for three times (0.865 and 0.905; log factor 0.07 and 0.05), ten times a little better than expected. 4: right about the number (3 to 10 below 0.03) and the missing gap; right that keeping does not pay, but for another reason. Second: the ten slowest of the same round gave 0.48 to 0.84, about as expected; those of the round before more than 0.9 or not solved, right but for one case of 0.87. Third wrong in size, right in the verdict. Fourth: 40 nodes 0.63, just below the range; 256 nodes 0.79 and 0.60, right.

**Why an old set-up fails.** The first steps of a round (shifts, pairs) draw a point anywhere between the walls. A room may become $s$ times smaller or larger with a probability of about $1/s$, so its weight $1/u^2$ changes by more than $R$ with probability about $R^{-1/2}$. Among $n$ limits the largest change is about $n^2$, and of a million limits some thirty thousand change by more than a thousand. A preconditioner that is wrong by such factors in so many places needs hundreds of iterations. (An estimate, not a theorem; it fits what was seen, and the same reason ages the directions in h.) There is a second objection: $f$ would depend on earlier $\rho$, and Theorem 30 allows only $(\rho,s)$ and fixed data. *What is learned in the warm-up and then fixed is allowed.*

### a. Labels of their own
**What makes the solve slow.** The lowest Ritz values are 0.001 to 0.01 (largest 2.5). Their directions are stretches of hundreds to thousands of steps in which some stores stand higher and others lower. Nearly all of the energy sits in the 1 to 30 steps where the stretches begin or end: there the stores exchange energy cheaply *together*, while each block alone would have to push something stiff. Which steps these are changes from round to round. *Which stores take part does not:* few, and the same ones.

**Rule.** In the warm-up, for every Ritz vector $w$ with value below 0.1: share of store $q$ $=\sum_tF_{qq}(t)(w_{qt}-w_{q,t+1})^2$ over the same sum for all stores. Mean over the vectors of four rounds. The first $M$ stores get a label each in the coarse space; blocks stay. The weights are new in every round, so nothing ages; the choice is fixed, so the round stays exact; no unit type is named. It costs no new code in the solve, only another list of labels.

**Lemma 117.** *Let $V\subseteq V'$ be the coarse spaces of the solver (coarse answer exact, blocks unchanged). Then with $V'$ the smallest eigenvalue of the preconditioned matrix outside the coarse space is at least as large, and the largest at most as large, as with $V$. Own labels enlarge the space.*
*Proof.* Let $M^{-1}$ be the blocks' answer and $\Pi=1-QS$, the projection onto the complement of $V$ that is orthogonal in the norm of $S$. One iteration applies $\Pi M^{-1}$; on the complement, where the residual stays from the first coarse answer on, the operator is $\Pi M^{-1}S\Pi$, symmetric in the inner product of $S$, with Rayleigh quotient $x^\top SM^{-1}Sx/x^\top Sx$ over $x\perp_SV$. A larger $V$ leaves fewer $x$: the minimum can only rise, the maximum only fall. The old vector of a zone is $\sum_qZ_qe_q$; the new space has the sum without the store and $e_q$ itself, so it contains the old one. $\square$
(The comparison is known from the literature on deflation, Nabben and Vuik; quoted from memory.)

**Fewer zones and own labels in their place** are better still:

| system | zones | coarse vectors | iterations today | with own labels: vectors, iterations |
|---|---|---|---|---|
| 40 hourly | 16 | 61 | 79 | 74: 50; **83: 20** |
| 40 hourly | 4 | 21 | 241 | 36: 90; 51: 82 |
| 256 × 3 h | 64 | 218 | 73 | 233: 57; 246: 50 |
| 256 × 3 h | 16 | 95 | 130 | **127: 64**; 158: 55 |
| 256 × 3 h | 4 | 44 | 216 | 108: 70; **140: 54** |

Means of 6 to 12 rounds. With 140 vectors in place of 218 the coarse chain has 0.41 of the memory and work, and the solve 0.75 of the iterations. *It also repairs a bad choice of blocks:* the blocks chosen anew from one state needed 78 iterations here (106 to 151 with another seed), with 4 own labels 59, with 16 forty-seven, with 32 no fewer. **Not known:** 1 730 nodes at 3 h or 1 h. At daily steps the solve there has 14 to 20 iterations and no slow direction. The learning can be repeated with the new labels in place; not tried.

### b. A step's solve in few passes
Today the card's kernels need 234 and 235 passes with a barrier each at 1 730 nodes (57 and 55 at 256), and a lane reads 4 219 numbers one after the other where 66 600 numbers for 64 lanes would be 2 080 for both directions.

**Lemma 116.** *Cut the nodes of the elimination tree into layers by height above the leaves. Let $P_l$ be the product of the elimination steps of layer $l$, so $L^{-1}=P_s\cdots P_1$. If $k$ is the uppermost node of layer $l$ on the path from $j$ to the root and $h$ the number of nodes from $j$ to $k$ without $j$, then column $j$ of $P_l$ has at most $h+|L_{\cdot k}|$ numbers.*
*Proof.* Eliminating $j$ and then its ancestors up to $k$ touches the rows of $L_{\cdot j},\dots,L_{\cdot k}$. The rows of a column below the diagonal lie in the column of its parent or are the parent. So all of them are on the path up to $k$ or in $L_{\cdot k}$. $\square$

$P_l$ is one sparse product: every row by itself, no waits inside a layer. Fewest numbers for a given number of passes, by dynamic programming (`scripts/check_passes.jl`), over those of $L$:

| passes | 2 | 3 | 4 | 5 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|---|
| 40 nodes | 1.24 | 1.09 | 1.05 | 1.02 | 1.01 | 1.00 | |
| 256 nodes | 1.77 | 1.31 | 1.19 | 1.12 | 1.09 | 1.04 | 1.02 |
| 1 730 nodes | 2.74 | 1.83 | 1.49 | **1.34** | 1.25 | 1.14 | 1.08 |

At 1 730 nodes with 5 passes the layers have 3 452, 1 137, 443, 254 and 262 coordinates. Cut by depth from the root, as the blocks of today are, the same 5 passes need 3.00 times the numbers: *the height is the right measure*, because the leaves of all depths go together. *Right to the last digits?* (`check_passes_error.jl`, against 160 bits, error in the energy norm, largest over the steps): 40 nodes $5\cdot10^{-13}$ (substitution $6\cdot10^{-13}$), 256 nodes $6\cdot10^{-12}$ ($1\cdot10^{-12}$), 1 730 daily $3\cdot10^{-10}$ ($3\cdot10^{-11}$), with diagonals of $L$ up to $10^9$ apart. Good enough.

*Why this should bring the solves to the speed of the memory.* A card moves what is on the way at one time divided by the time a number takes. For 2.5 TB/s at about 0.5 µs (assumed) that is 1.2 MB, 9 KB per processor. Two steps per processor with 64 lanes, each waiting for one number, are 2 KB: a fifth, and a fifth of the memory's speed is what was measured. Layers allow 256 lanes per step with rows of equal length, and several numbers asked for at once. *Estimate:* 11.8 GB per solve, 5 to 9 ms in place of 17.6 (60 %). To be measured on one kernel before anything is rebuilt. The set-up of the layers is small: triangles of at most 262, and columns with a few ancestors.

**Lemma 115 (one sweep up and one down per iteration), kept in reserve.** With $X=L^{-1}A^\top WG$ and $Y_t=XZ$ kept for both sides of the step, the coarse right-hand side is $Z^\top Sy$ with $Sy=D^\top F D y$ and $F=G^\top WG-X^\top X$: it needs the forward sweep $q=XDy$ only, as $Z^\top D^\top(G^\top WG\,Dy)-Y^\top q$. After the coarse solve one backward sweep from $q+Y\Delta c$ gives the steps' answer to both, and the products from the rooms as today. *Proof:* insert. *Digits* (`check_one_sweep.jl`): with $Y$ in double the coarse right-hand side is wrong by at most $2\cdot10^{-7}$ of its scale at three systems; in single it fails in up to a fifth of the steps. *Price at 1 730 × 8 760 with 284 vectors:* $Y$ has 8.4 GB, and an iteration reads 25.6 GB in place of 17.6. It pays only while the sweeps wait for passes. With b it does not.

### c. The set-up at full size
On the card today all energies come from full answers. That is 0.37 s at 256 × 3 h, but the work grows faster than the grid:

| operations of the year | 256 × 3 h | 1 730 × 8 760 |
|---|---|---|
| full answers of all stores (today) | 70 GFlop | 8 100 GFlop, **115 times** |
| half solves of all stores | 6 GFlop | 590 GFlop |
| coarse energies from full products | 1 800 GFlop | 53 000 GFlop (284 vectors), 13 000 (140) |
| coarse energies by the forces, one solve | 48 GFlop | 1 250 GFlop (284), 620 (140) |

At today's speed the block energies alone would take some 20 s per round at full size, more than the whole solve. So the CPU's way has to come to the card: half solves and forces with the check. *How often the check fails:* blocks 4 of 403 000 (40 hourly), 21 of 823 000, 24 of 716 000 (1 730 daily). Coarse energies:

| steps that need full products | one solve | **a second solve for what the first has left** |
|---|---|---|
| 40 hourly, `thin` | 7 045 of 8 760 | 3 118 |
| 256 × 3 h | 567 of 2 920 | **18** |
| 1 730 daily | 46 of 365 | **2** |

(`check_forces_twice.jl`; iterations the same.) The reason: the error of an energy by the forces is of first order in the error of the answer, which one refinement makes negligible. So: one solve for all steps, the check, a second solve for the steps that fail, full products for the rest. Useful on the CPU as well. *Further, not tried:* the block energies need entries of the step's inverse only between coordinates of the same block. Computed from the root down on the pattern of $L$ (selected inversion) that is about 5 MFlop per step in place of 67, if the pattern is enlarged by the blocks' coordinates.

### Memory: what multiplies with weather years
Between two rounds a year needs its state and nothing else. At 1 730 × 8 760:

| | GB | |
|---|---|---|
| **kept per year** | | |
| $x$ | 0.65 | |
| $z$ of the slow refresh | 2.3, in single 1.15 | |
| rooms $u$ | 2.3 | can be made from $x$, but then small rooms are only right to the round-off of $Ax$, and a restart is not the same bit by bit |
| fixed start of the solver | 0.3 to 0.65 | |
| constants of the limits | 1 to 2 | or made where they are needed from availability and load, then 0.2 or less |
| **kept once** | | patterns, tables, costs, blocks, labels (a, fixed), widths of the capacities |
| **only within a round** | 30 to 40 | factors or layers, block and coarse chains, work |

So 2 to 5 GB per year, and it can live in the computer's memory: 5 GB each way are about 0.2 s at 50 GB/s, against rounds of several seconds.

| variant | peak within a round | kept between rounds |
|---|---|---|
| a, with fewer zones | **−5 GB** if 180 vectors do in place of 284 | nothing (one list of stores) |
| b | +1.5 GB per copy of the factor | nothing |
| c | smaller work space | nothing |
| d | −2.8 GB of 8.5 at 284 vectors | nothing |
| f, g | | **10 to 15 GB per year** |
| h | 0.5 GB per direction | the same **per year** |
| Lemma 115 | +8.4 GB | nothing |

The variants that would multiply with the years are just those that do not work. *Labels learned from one year* should be learned from several, if years are run together: a list that suits one year may miss a store of another.

**Do years meet only in the capacities?** Yes, if every year closes its own storage balance. Given the capacities the years are independent (30 §30.9). The present capacity step (27 §27.1) moves the capacities by the sum over all steps of the prices, so each year hands over *one number per capacity*, and gets back the new capacities. Widths and stiff directions are sums over the years as well (one matrix of capacities if one wants the metric in full, 28). Two things are not free: all years have to follow the capacities before the next step, so the slowest decides; and an exact test for the common step would add the log ratios of all years, so its steps would have to shrink with their number. The present step has no such test.

### Order
1. **a** on the CPU at once (a list of labels; then fewer zones), and on the card without a new kernel. At 40 hourly and 256 × 3 h that alone should save a quarter to two thirds of the solve.
2. **c** before the first run at 1 730 × 3 h: without it the set-up decides.
3. **b**: one kernel by itself first, 1 730 nodes, 8 760 steps, 5 or 6 layers, 256 lanes, against 17.6 ms.
4. **d**, then **e** with factor 3 (saves about a tenth of the iterations; by the size of the log factors refusals rise by some one to three in a hundred, and a refused round costs its set-up too).
5. *Not worth it now:* several right-hand sides (with $\rho$ fixed a second draw moves $x$ by only $1/\sqrt k$ of a room), a dense end of the cyclic reduction (0.1 to 0.2 ms of 5.8).

*Measured by the implementing session the same afternoon (G4, docs/gpu_sampler.md; one H100, whole rounds; 3 h and hourly made by repeating the daily state, so time and memory only, not iterations):*

| 1 730 nodes | seconds per round | GB |
|---|---|---|
| daily | 1.01 | 13 |
| 3 h, 64 zones | 6.9 | 29 |
| hourly | 20 | 64 with 32 zones, 78.5 with 64 |

Hourly the set-up takes 13.1 s (coarse energies 7.0, block energies 4.0, steps' factors 1.4) and the solve 7.6 s for 66 iterations. *My 20 s for the block energies alone was wrong:* it scaled full answers, and the card had half solves by then. That the set-up decides at full size is right. *An iteration takes 115 ms hourly (7.6 s over 66), where §33.2 and the budget below have 47:* some 70 ms are not explained by the two step solves of 17.6 ms, the chains and the blocks; asked for the split. Half solves for the coarse vectors were tried there too: 5.5 times faster, but wrong by up to $10^4$ times the allowed in steps that no cheap bound showed; so forces with the check. *Which steps the second solve helps:* only those that fail the comparison of the energies. The 3 118 steps left at 40 hourly are the same number after a third solve: so they are probably those that fail the bound on the round-off, which is known before any solve (not counted separately).

*Rough budget per round at full size, estimate before G4:* now about 47 ms per iteration and 20 s or more of set-up if scaled up; with a to d 25 to 30 ms and 1 to 3 s. The number of iterations there is not known.

## 33.8 The stores act on a step through one number per node
2026-12-28, 16:05. *Occasion:* the implementing session's first numbers with the few passes and its question for a cheaper way to the block energies. *Its numbers, hourly at 1 730 nodes (docs/gpu_sampler.md):* the step solves in layers take **7.9 ms in place of 17.6** (my estimate of 5 to 9 holds), best with 8 to 10 layers and not with 5, because rows of unequal length are padded. An iteration there: two products with $S$ 77 ms (each: step solve 20 to 24, products with the limits 14, capped limits 2 to 4), coarse chain 13, blocks 7, vectors 4. The set-up: half solves for the block energies 3.5 s, coarse energies 3.0 to 4.2 s.

**Lemma 118.** *Let the limits $a\in K$ of a step have rows $s_a\,o^\top$ over its coordinates $x$, all multiples of one vector $o$, and changes $g_a$ by the stores, with weights $W_a$. Put $\beta=\sum W_as_a^2$ and $\bar a=\sum W_as_ag_a/\beta$. Then for all $x$ and all changes $d$ of the stores*
$$\sum_{a\in K}W_a(s_ao^\top x+g_a^\top d)^2=\beta\,(o^\top x+\bar a^\top d)^2+d^\top R\,d,\qquad R=\sum_{a\in K}W_a(g_a-s_a\bar a)(g_a-s_a\bar a)^\top\ge0 .$$
*So with $O$ the matrix of the vectors $o$ of all groups, $B=\mathrm{diag}(\beta)$ and $\hat A$ the matrix of the $\bar a$, the energy of a step is*
$$F=\Lambda+R+\hat A\,N\hat A^\top,\qquad N=B-BO^\top M^{-1}OB,$$
*with $\Lambda$ from the limits of single stores. $N$ has one row per group.*

*Proof.* As a function of $\xi=o^\top x$ the left side is a parabola with curvature $\beta$ and minimum at $-\bar a^\top d$; its value there is $\sum W_a((g_a-s_a\bar a)^\top d)^2$. The coordinates see the stores only through the forces $-OB\hat A^\top d$. Eliminate them. $\square$

*What it means here.* All dump limits of a node (one for every way in which its stores can charge or release) have the same row: what the grid, the units and the shedding bring to the node. So a group is a node, found from the pattern and not from a name. A unit type that acts on two rows gets two groups.

*Counted and checked* (`scripts/check_node_form.jl`):

| | 40 nodes | 256 | 1 730 |
|---|---|---|---|
| limits that stores and coordinates share, their numbers | 260; 2 132 | 1 200; 8 784 | **7 120; 44 016** |
| groups, their numbers | 40; 324 | 256; 1 862 | **1 721; 10 605** |
| half solves of a year of 8 760 steps, GFlop: per store | | 18 | **586** |
| per group | | 7 | **276**, of these 250 in the uppermost 256 coordinates |
| coarse vectors by half solves of their own | | 13 (218) | 64 (157) |
| as sums of the groups' half solves | | 1.2 | **13** |

The product $Fd$ by groups has the same digits as today's (against 200 bits; largest error $2\cdot10^{-8}$, $2\cdot10^{-7}$, $8\cdot10^{-5}$ of its scale in both ways, the last in a step without caps at 1 730 daily). That needs $g_a-s_a\bar a$ formed as $\frac1\beta\sum_bW_bs_b(s_bg_a-s_ag_b)$, a mean of differences.

**What to do with it.**
1. *Block energies:* half solves $y_n=L^{-1}o_n$ for the groups, 1 721 in place of 3 664 right-hand sides; $F_{ij}=\Lambda+R_{ij}+\bar a_i\bar a_j(\beta_n[n=m]-\beta_n\beta_my_n^\top y_m)$.
2. *The top of the tree as a product:* nine tenths of the operations sit in the uppermost 256 coordinates. With the inverse of that triangle (the last layers of §33.7 b) they are one batched dense product per piece of steps, by the library.
3. *Coarse energies without solves of their own:* the half solves of the coarse vectors are sums of the groups', $L^{-1}OB\hat A^\top Z=\sum_n\beta_ny_n(\hat A^\top Z)_n$. What remains is the product $Y^\top Y$ and the check.
4. *The product with $S$:* $v=\hat A^\top d$, one solve, $u=v+o^\top x$, forces $\Lambda d+Rd+\hat A(\beta u)$. The rows it goes through fall from 44 016 to 10 605 numbers, twice per product, and the work vector over the limits from 7 120 to 1 721 numbers (57 to 14 KB), so that more steps fit side by side in the shared memory. *Kept per round:* $\beta,\bar a,R$, some 13 000 numbers per step in place of 7 120 weights.
5. The capped limits stay as they are: the lemma holds for the capped weights, and $X^\top X$ is added as before.

*Estimates, before anything is built:* block energies hourly 3.8 → 0.6 to 1.8 s (65 %); coarse energies 3.0 → 0.8 to 2 s (55 %); products with the limits 14 → 3 to 7 ms (60 %). With the layers in use the hourly round then comes to 8 to 11 s from 16.8 (60 %), at the same iterations. *Built so far (points 1 and 2, same evening, docs/gpu_sampler.md):* block energies 3.87 → **1.04 s**, right; hourly round with 32 zones 16.8 → **10.0 s**, right; with 16 zones and own labels 8.0 s (tiled data). *Point 4 as well, same night:* **5.96 s**, solve 1.67 s, coarse energies 1.44 s. Point 3 is not built: it would save at most 0.15 s. All factors now have twice the digits: with ordinary ones a third of the steps failed the check of the energies.

**Checking energies with random signs.** The implementing session tests a step's matrix of coarse energies on 16 vectors of $\pm1$. *If an entry is wrong by $\Delta_{ij}$, then for a random sign vector $s$ the $i$-th entry of $\Delta s$ is at least $|\Delta_{ij}|$ with probability at least 1/2* (turning $s_j$ alone moves it by $2\Delta_{ij}$, so one of the two values is as large as that). Sixteen vectors, compared entry by entry, miss it with probability at most $2^{-16}$. The diagonal alone, as in `same_energies`, does not hold the others: the error of an energy by the forces is $x_i^\top\varrho_j$, the answer to one vector times what is left of another. Errors of 3 to 18 times the allowed were found there. In the sum over the labels $f$ times the allowed is at most $f/2$ of the own energies, and $f/(2\sqrt r)$ if the signs are random, 0.1 to 0.7 for $r=157$. It touches only the preconditioner. The iterations show no loss, so it can stay.

## 33.9 What the first chains on the card show, and what they cannot
2026-12-28, 16:20. The implementing session ran two chains of 2 499 rounds on the card at 40 nodes hourly and compared them with each other and with those of H72 on the CPU (H88, `docs/gpu_sampler.md` G3, verdict in `campaigns/H88/verdict.txt`; rule set before the data). Nothing differs by more than 3 errors: none of 209 scores, none of 22 contrasts, in all three comparisons. Times 25.7 ± 2.2 rounds (90 % quantile), H72 28.4 ± 2.4; refused 10.0 and 9.0 % (H72 11.1 and 10.8); 0.42 s per round.

*Why this was to be expected.* The law is fixed by the acceptance test, not by the solver: whatever the card does in the chains of the preconditioner changes only the number of iterations (33.4 to 33.6). What H88 tests is that the test, the draws and the pattern are built right.

*What it could have seen.* With 1 100 states per chain and a time $\tau$ a difference of two chains has the error $\sigma\sqrt{\tau/1100}$ (states two rounds apart). So 3 errors are 0.37 of a score's own spread at the median time (16.7 rounds) and 0.48 at the 90 % quantile (28). Medians over the nodes, from `scores_ends.txt` of the pair GPU A, H72 A:

| score | 3 errors, in annual capital costs | in per cent of the mean score |
|---|---|---|
| gas | 0.05 | 2 |
| price of a node | 0.06 | 0.4 |
| battery, rating and energy | 0.10 | 7 to 9 |
| hydrogen, rating | 0.30 | 5 |
| hydrogen, energy | 0.17 | 70 |
| pumped hydro, rating and energy | 0.09 | 7 to 11 |
| hydro, rating | 0.22 | 7 |

So "the same law" means here: *no difference in a score above 0.05 to 0.3 annual capital costs, node by node.* Smaller errors of the card would pass, and the three comparisons share chains. It is one system at one size and says nothing about 1 730 nodes.

## 33.10 The solves of the search for the centre
2026-12-28, 16:57. *Occasion:* the first start at 1 730 nodes × 3 h (H87b) spends most of its time in the last 50 of 330 steps, 15 s per step at the beginning and 300 s at the end. The implementing session asks for a cheap improvement of these solves. They use blocks of about four neighbouring nodes and no coarse space (`Centring` in `barrier/src/volumetric.jl`).

*Why it should help.* The matrix is $A^\top hA$ with $h_a=p_a/s_a$. As the products $s_ap_a$ go to 1 it becomes $A^\top U^{-2}A$, the mean matrix of a round, whose slow directions the coarse space was built for. Early on, with products of 50 and more and hardly a limit felt, the blocks alone need one or two iterations. So the coarse space matters just where the search is slow. The preconditioner of the free capacities already works this way (`Joint`, `project`).

*First look, 40 nodes daily* (`scripts/check_centre_coarse.jl`): iterations to 1 % at the plain centre 28 with blocks of neighbours, 11 with four zones on top, 19 with blocks by coupling, **3 with both**; an iteration costs 1.3 to 1.4 times as much. The whole search with one pass: 620 → 223 iterations, the same steps (20 and 13), the same centre within 0.4 %. Part of this is the end of a solve: it waits for 5 quiet iterations, a good solver can do with 2.

*Predictions, before the larger runs* (jobs `cc`, 256 × 1 d, 40 × 1 h, 256 × 3 h, 1 730 × 1 d): at the plain centre of 256 × 3 h blocks by coupling and 16 zones need at most a quarter of the iterations of today's blocks (65 %); own labels take away another third (50 %); an iteration costs at most 1.8 times as much (65 %); the whole search with one pass takes at most half the time at 256 × 3 h (60 %) and at 1 730 daily (50 %); the steps stay within 10 % (75 %).

*First results, 17:17* (one solve, iterations to 1 %; 256 nodes daily complete, 1 730 daily still running):

| | 256 daily, search step 30 | its pass, step 20 | 1 730 daily, step 45 | step 60, near the plain centre | its pass, step 2 |
|---|---|---|---|---|---|
| blocks of neighbours, as built | 23 | 27 | 13 | **175** | 25 |
| the same and 16 zones | 6 | 9 | 7 | 100 | 13 |
| the same and 64 zones | | | 7 | 91 | 11 |
| blocks by coupling and zones (16; 64) | 4 | 5 | 2 | 12 | 5 |
| and 64 labels of their own | 1 | 1 | 1 | **3** | 2 |

An iteration costs 1.2 to 1.3 times as much. At the end of the search zones alone are not enough, so the blocks have to be chosen before the plain centre is reached, for instance when a solve first needs more than 30 iterations (a guess, not tested).

*The two systems with many steps, 17:53* (iterations to 1 %):

| | 40 × 1 h, step 45, near the plain centre | its pass, step 30 | 256 × 3 h, step 45 | its pass, step 30 |
|---|---|---|---|---|
| blocks of neighbours, as built | **1 618** | 85 | **665** | 166 |
| the same and zones (4; 16) | 399 | 22 | 125 | 31 |
| blocks by coupling and zones | 15 | 17 | 49 | 15 |
| and 64 labels of their own | **1** | 2 | **4** | 5 |

*Whole search with one pass, 32 cores* (blocks chosen at the plain centre only):

| | steps, centre + pass | iterations | seconds | distances against the old way, 1 % to 99 % |
|---|---|---|---|---|
| 256 × 1 d | 36 + 21 → 34 + 19 | 1 414 → 355 | 48 → 26 | 0.996 to 1.005 |
| 40 × 1 h | 46 + 32 → 46 + 21 | 16 998 → 1 020 | **1 700 → 230** | 0.987 to 1.017 |
| 256 × 3 h | 59 + 39 → 55 + 27 | 23 915 → 1 890 | **1 911 → 371** | 0.979 to 1.020 |
| 1 730 × 1 d | 62 + 49 → 64 + 38 | 5 798 → 914 | 396 → 259 | 0.995 to 1.007 |

*Predictions:* a quarter of the iterations at the plain centre of 256 × 3 h right (0.07); own labels another third right (49 → 4); an iteration at most 1.8 times as dear right (1.35); half the time at 256 × 3 h right (0.19), at 1 730 daily **wrong** (0.65: solves 297 → 63 s, but matrices 28 → 103 s and the choice 33 s); steps within 10 % right for the centre, the passes are 10 to 34 % shorter. The old solves ran into their limit of 1 000 iterations in the passes, which probably cost those steps.
*Other prices at the start of a pass* ($w/u$, $\sqrt w/u$, $\max(w,0.1)/u$) take 1.3 to 2.8 times the steps, the way over $\sqrt w$ about as many: the old prices stay.
*Built by the implementing session* (E83, `Picking`; the blocks when a solve first needs more than 30 iterations, and once more at the plain centre): 8 passes at 256 daily 80 → 54 s, at 1 730 daily 148 steps, 1 538 iterations, 502 s. The choice made at the plain centre serves to the end of all passes.

## 33.11 The start by cooling with the sampler
2026-12-28, 17:15. *Question of the project owner:* can the starting state be made by annealing with the sampler itself?

**What is done now is annealing without noise.** The search with a falling aim (X47) follows the centres of the cost $\beta c/\mu$ while $\mu$ falls from what the costs ask for (55 to 480) to 1. So $\mu$ is a temperature.

**Why not with exact rounds.** A round is refused as soon as one limit is crossed. The force of the cost moves the mean at a limit of distance $u$ by $fu^2/k$; with $fu>k$ it lies beyond the limit (22 §22.5), and from a far start that holds somewhere among $10^5$ to $10^8$ limits. A temperature $T\ge fu/k$ removes this cause, but the noise alone uses up the room already ($k$ is chosen so that 10 % are refused). So the step of the mean has to be shortened, which is a damped round: no accept test, only a start. The exact rounds after it are not affected.

**Test** (`scripts/check_annealing.jl`, 40 nodes daily, far start, $k=38$, then 250 exact rounds; two solves per damped round and per step of the search):

| | rounds or steps | solves | cost at the first exact round, in spreads too high | within 2 spreads after |
|---|---|---|---|---|
| search as built | 20 | 40 | 161 | 58 exact rounds |
| cooling from $T=55$, factor 0.7 per calm round | 90 | 180 | 155 | 51 |
| factor 0.5 | 91 | 182 | 152 | 50 |
| factor 0.3 | 91 | 182 | 158 | 51 |
| the same rounds at $T=1$ throughout | 200, not ended | 400 | 7 000 | never: every exact round refused |

- *Cooling is what makes it work:* at the final temperature the same rounds move by $10^{-4}$ of their step.
- *It does not save the way in.* The cost starts 155 spreads too high either way, as at the centre ($0.6\sqrt n$, X27), and takes some 50 rounds to come down. That time is the logarithm of the excess times the relaxation time, whatever came before.
- *The factor does not matter.* 45 of the 90 rounds pass at $T=55$, getting away from the limits of the far start.
- *256 nodes daily* (most 200 rounds allowed; the search takes 34 steps, 68 solves): factor 0.5 ended just at round 200, 400 solves; factor 0.3 had not ended there (its last rounds were not yet calm). Some 110 of these rounds pass at $T=100$ near the far start, 36 are refused. The cost at the first exact round is 336 spreads too high from the centre, 455 and 465 after cooling, and within 2 spreads after 93, 153 and 103 exact rounds. So cooling is the worse start here in every respect.
- One run each.

**For guaranteed overlap of one temperature with the next** the factor would have to be $1-O(1/\sqrt n)$, thousands of temperatures at $10^7$ coordinates. The damped rounds do without it, since the rounds pull the state in from outside.

**What seemed to speak for it all the same** was that it needs only what the card already has. But the search needs hardly more, see §33.12. So cooling is not pursued.

## 33.12 One engine for the search and the rounds
2026-12-28, 17:16. *Question of the project owner:* can both run on the same code on the card? **Yes.** Read off `barrier/gpu/src`; nothing built.

Both solve $A^\top hA\,y=A^\top g-\text{const}\cdot\beta c$, one positive weight $h_a$ and one number $g_a$ per limit:

| | round | step of the search |
|---|---|---|
| weights $h$ | $q(t/u)^2$, drawn | $p/s$ |
| numbers $g$ | from the noise | from $s,p$ and the aim; $A^\top p$ goes into $g$ too, so no other right side occurs |
| solves per matrix | 1 | 2 (8 more in a pass, for the leverages, with $g=\sqrt h\,z$ and no cost) |
| afterwards | the test, all or nothing | the longest step that stays inside, for $s$ and $p$ |
| random numbers, kinks, limits without a variable | yes | no: these weights are 0 or the rule is off |

`setup!(S, w)` already takes nothing but the weights, and the solve is separate from the round. So sizes, step factors, layers, block and coarse energies, chains, products and the iteration are shared.

*To be written:* the step itself (a smallest ratio over the limits, three updates), a solve from the start 0 with an accuracy relative to the solution, and the passes. (The solver already takes its numbers per limit from an array, `side(b::AbstractMatrix, …)` in `steps.jl`.)
*To be watched:* the weights of the search have other extremes than those of the rounds, so the caps and checks have to be tried there. The blocks and own labels are chosen on the processor, once at the plain centre.
*Memory:* about five more arrays over the limits (distances, prices, two directions, right side), 0.77 GB each hourly at 1 730 nodes: some 4 GB beside 46.
*With free capacities* the same steps with the aim going on below 1 are the optimiser. That needs one more piece on the card, the capacities, which touch all steps (`Joint`).

## 33.13 More solves per matrix
2026-12-28, 17:41. With the coarse space a solve of the search takes 2 to 5 iterations, 0.1 to 0.3 s at 1 730 daily on 32 cores; a matrix takes 1 s and the rest of a step more than that. So the trade of 28 §28.8 is turned round: there correctors halved the steps, but each cost up to 100 iterations. On the card the set-up of an hourly round takes some 4 s and an iteration 0.05 s, so there it holds even more.

*Test* (`scripts/check_centre_correctors.jl`): up to 2, 4, 8 further correctors per step, plain centre and first pass. *Predictions* (jobs started, no output seen): with 4 correctors the plain centre at 1 730 daily takes 35 to 45 steps in place of 62 (55 %), the first pass at most two thirds of its steps (50 %); fewer seconds by a quarter or more on 32 cores (50 %).

**Outcome** (18:10; steps, solves, iterations; seconds on 32 cores):

| | centre, two solves | up to 4 correctors, 0.3 longer | first pass, two solves | up to 4 correctors, 0.3 longer |
|---|---|---|---|---|
| 40 × 1 d | 20, 40, 121; 4 s | 18, 66, 205; 3 s | 13, 26, 78; 2 s | 7, 36, 108; 2 s |
| 256 × 1 d | 34, 68, 217; 10 s | 29, 117, 382; 12 s | 19, 38, 114; 7 s | 11, 50, 150; 7 s |
| 40 × 1 h | 46, 92, 432; 126 s | 36, 147, 866; 178 s | 21, 42, 126; 48 s | 11, 58, 174; 47 s |
| 256 × 3 h | 55, 110, 684; 147 s | 43, 174, 1 113; 190 s | 27, 54, 265; 111 s | 14, 68, 376; 96 s |
| 1 730 × 1 d | 64, 128, 604; 111 s | 49, 219, 1 036; 179 s | 39, 78, 251; 122 s | 19, 87, 315; 93 s |

*Predictions:* centre at 1 730 daily 35 to 45 steps **wrong** (49); the pass at most two thirds of its steps right (half, at every size); a quarter fewer seconds **wrong** for both together (233 → 272), right for the pass alone (−24 %).

*So:* **in the passes yes, on the way to the plain centre no.** A pass changes the weights by up to a factor of a thousand and its steps are cut short by a few limits, which a corrector brings back. On the way to the centre it saves a quarter of the steps for nearly twice the iterations. Up to 8 correctors, 0.5 longer, is no better.
*For the card, an estimate* at 1 730 nodes hourly with the counts of 1 730 daily (set-up 4.2 s, 0.05 s per iteration, 0.3 s around a solve, the last a guess): first pass 200 → 120 s; centre 335 → 320 s.

## 33.14 How exact must the energies of the coarse vectors be?
*28 December, 20:45.* *Question of the implementing session:* in the first real rounds at 1 730 nodes × 3 h two thirds of the steps need the coarse energies from full answers, 2.9 of 7.7 s. Is there a cheaper form where digits are lost, or a reason why so many steps lose them?

**The tests ask for too much.** They allow an entry an error of $\min(0.01,1/2r)$ of the label's *own* energy $\Lambda_j$ (its stores' level limits). A label of one large store far from its limits has next to none, but it is held by its step as well: $F_{jj}$ is up to $10^{11}$ times $\Lambda_j$. What the solve feels is the error against $F+\Lambda$, all labels together. (Against the diagonal of $F$ alone would be wrong: where labels exchange with each other, $F$ is small although its diagonal is not.)

**Lemma 119.** *Let step $t$ of the coarse chain have the energy $q_t(x,y)$ in $x=e_t-e_{t+1}$, $y=e_{t+1}$ (columns $Z_t$ and $D_t=Z_t-Z_{t+1}$), and let $\hat q_t$ be computed with $|\hat q_t-q_t|\le\varepsilon\,(q_t+x^\top\Lambda'_tx+y^\top\Lambda'_ty)$ for all $x,y$, where $0\le\Lambda'_t\le\min(\Lambda_t,\Lambda_{t+1})$. Then $(1-5\varepsilon)E\le\hat E\le(1+5\varepsilon)E$ for the whole chain.*

*Proof.* $E(e)=\sum_t\big(e_t^\top\Lambda_te_t+q_t\big)$. The errors add up to at most $\varepsilon\sum q_t+\varepsilon\sum(x^\top\Lambda'_tx+y^\top\Lambda'_ty)$, and $x^\top\Lambda'x\le2e_t^\top\Lambda'e_t+2e_{t+1}^\top\Lambda'e_{t+1}$. So each $e_t$ is counted at most $2+2+1$ times. $\square$

So $\varepsilon=0.02$ changes the coarse part of the preconditioner by a tenth at most. It touches the number of iterations only, never the law. (With the median of the year in place of $\min(\Lambda_t,\Lambda_{t+1})$, as in the present tests, it holds on the average of the steps, not for each.)

**The test for it.** $R^\top R=\hat F+\Lambda'$ (one Cholesky factorisation per step, 144 or 288 rows; a failure sends the step to full answers), probes $P=R^{-1}\Xi$ with entries of $\Xi$ normal, $\rho=R^{-\top}(\hat FP-\text{forces of the answers to }P)$. Then $\rho=\hat\Delta\,\Xi$ with $\hat\Delta=R^{-\top}(\hat F-F)R^{-1}$, the error in this metric. Accept if $\|\rho\|^2/16\le(\varepsilon/3)^2$. *An error $\|\hat\Delta\|\ge\varepsilon$ passes with probability at most $5\cdot10^{-6}$:* $\|\rho\|^2$ is at least $\varepsilon^2$ times a $\chi^2$ number with 16 degrees, which would have to be below $16/9$. The round-off known before any answer: $\tfrac12\mathrm{eps}\,\mathrm{tr}\big((\hat F+\Lambda')^{-1}H\big)\le\varepsilon$, $H$ the energies with the coordinates held.

**Checked** (`scripts/check_energy_metric.jl`: factor with twice the digits, then rounded, half energies in ordinary numbers, against 200 bits).

| real state | labels, of these single stores | steps | largest error, in parts of what is allowed today | largest error in the metric of $F+\Lambda$ | $F_{jj}/\Lambda_j$, largest |
|---|---|---|---|---|---|
| 40 daily | 19, 8 | 8 | $8\cdot10^{-6}$ | $3\cdot10^{-10}$ | $7\cdot10^{7}$ |
| 256 × 3 h | 143, 64 | 32 | **0.36** | $2\cdot10^{-7}$ | $1.4\cdot10^{11}$ |
| 1 730 daily | 117, 64 | 16 | 0.03 | $3\cdot10^{-7}$ | $1.5\cdot10^{5}$ |
| 1 730 daily | 180, 128 | 16 | 0.05 | $3\cdot10^{-7}$ | $1.5\cdot10^{5}$ |

At 256 nodes × 3 h one step stands at a third of the present limit and is right to seven digits where it counts. In these three states the present tests would send none of the steps looked at to full answers.

*Prediction for the start of H90, 1 730 nodes × 3 h with its 128 own labels, 32 steps, written at 20:45 before any of its numbers* (seen: 256 nodes × 3 h): the present tests send 40 to 90 % of the steps to full answers (70 %); the error in the metric is below $10^{-3}$ in every step (75 %), below $10^{-2}$ in every step (88 %).

*Outcome at the start of H90 (20:54):* error in the metric at most $2\cdot10^{-8}$ in 32 steps: right. **Only 1 of 32 steps fails the present limits (2.4 times), not 40 to 90 %: wrong.** So the strict limit alone does not explain what the card reports. Two reasons why this state is not the card's: it is the centre, where no distance is small yet (3 of 32 steps have capped limits; in the running chains at 256 nodes and at 1 730 daily most have), and my coarse space had 394 labels (266 of blocks and zones), the card's fewer.

*Next, submitted 20:56:* the state of chain A after some 160 rounds, with the record's own labels, and with the card's comparison itself, $\hat Fe$ against the forces of the answers to 16 sign vectors, both against 200 bits. It shows which of the two sides is wrong where the test objects. *Prediction, before the data:* error in the metric below $10^{-3}$ in all 32 steps (85 %); the comparison objects in more than 30 % of the steps (50 %).

**Outcome in the running chain** (21:10; chain A of H90 after some 160 rounds, 32 steps, 394 labels, all steps with capped limits). Both predictions right.

| 32 steps | |
|---|---|
| round-off known before, above what is allowed today | 11 steps |
| $\hat Fe$ against the forces, above what is allowed today | 28 steps, up to 1 500 times |
| the forces themselves against 200 bits, above it | 5 steps, up to 26 times |
| **error of the half energies in the metric of $F+\Lambda$** | **at most $5\cdot10^{-6}$**, median some $3\cdot10^{-7}$ |

- **So it is the measure.** The half energies do miss the present limits, by up to 580 times in single entries, and all of them would pass with $\varepsilon=0.02$, by a factor of 4 000. The card sends 44 % of the steps to full answers (1 285 of 2 920 after 90 rounds; fewer than my 28 of 32, because it makes the rows of the 8 worst labels from their own answers), and has 112 iterations with and without the half way: the solve does not feel the difference.
- *Why in the chain and not at the centre:* $F_{jj}/\Lambda_j$ is up to $10^{14}$ here, $10^{12}$ there, and the held energies up to $10^9$ times $F_{jj}$, $10^5$ there: some distances have become small.
- *What it can save, an estimate from the card's times:* the half way costs 2.91 s as it stands, full answers everywhere 2.90 s. Without steps sent back some 0.8 to 1.3 s are left, so 6 in place of 7.7 s per round.
- *Not looked at:* the round-off bound by the trace in these states; the differences $Z_t-Z_{t+1}$ (here $Z_t$ alone); the test with probes $R^{-1}\Xi$ itself, only the error that it estimates.

*Built the same evening (the implementing session, docs/gpu_sampler.md):* coarse energies 3.08 → **1.24 s**, inside the estimate; a round 7.87 → 6.04 s with the new test alone, **5.24 s** with fewer capped limits as well, which it allows; 2 to 9 of 2 920 steps go to full answers in place of 1 366; iterations and decisions as before. The estimate by 16 vectors is 0.63 to 1.79 times the true error over all steps of one state. The trace is estimated by the same vectors.

## 33.15 Before the first real state at hourly steps
*28 December, 22:15.* *Question of the implementing session:* is there a reason not to start hourly with the near-optimal capacities of 3-hour steps, before any new capacity run?

**None on the side of the capacities.** Shedding and dumping keep every dispatch problem solvable. How far the optimum moves, at 40 nodes (near-optimal centres of H68 and H69, same coldness), GW:

| | 3 h | 1 h | sum over the nodes of the differences |
|---|---|---|---|
| wind on land | 174.8 | 178.9 | 4.7 |
| solar | 457.3 | 442.5 | 23.9 |
| gas | 64.1 | 64.8 | 3.1 |
| batteries | 72.4 | 74.4 | 4.9 |

Up to 7 % of a carrier, solar the most. (From daily to 3-hour steps at 1 730 nodes batteries went from 16 to 76 GW: that step was the large one.) Whether it is as little at 1 730 nodes is not known. *The centre says so itself:* for every free capacity its rent from the prices against its annual cost, and the energy shed. No capacity run is needed to read them.

**Memory is what stands in the way.** The real state takes 29.4 GB at 3 hours where the synthetic one took 16.9. In proportion to the steps that is **79 to 88 GB hourly, on a card of 80.** The coarse chain grows with the square of the labels: 3.4 GB hourly at 144 labels make some 25 GB at 393. So first fewer labels, or that chain in single precision: it carries row sums, and rounded matrices then cost digits of the differences only.

*Predictions (before any hourly real state):* with today's labels and numbers it does not fit (75 %); plain centre after 95 to 130 steps (65 %); iterations of the rounds 1.0 to 1.6 times those at 3 hours (60 %); 14 to 22 s per round (60 %); shed energy below $10^{-5}$ of the load (70 %).

**The hourly centre is found** (implementing session, H91, 28 December, 23:57; one search, one seed): 80.7 million coordinates, 287 million limits, one card, 1 485 s, 56.1 GB; 124 steps to the plain centre; shed $9.7\cdot10^{-6}$ of the load. *Predictions:* 95 to 130 steps right; shed below $10^{-5}$ right, just; "does not fit with today's labels" by its estimates right for the search (93 GB), wrong for a round once one matrix shares its memory (70 GB). With 2 zones and 160 own labels the estimate is 53 GB.

*What the rents say* (rent from the centre's prices over annual cost, weighted with the capacity):

| | wind on land | solar | gas | battery | H$_2$ |
|---|---|---|---|---|---|
| 3 h | 1.11 | 1.02 | 1.54 | 1.03 | 0.68 |
| hourly, same capacities | 1.15 | 1.01 | 2.24 | 1.19 | 0.78 |

- *For a test of the sampler that is enough:* the law at fixed capacities is a valid target whatever they are, and hours that are short of gas make it rather harder (a guess, not shown).
- **1 is not the mark yet.** The prices are those of a centre at a third of $\beta$, that is, warmer than the capacity run, and warmer prices may pay more for what stands near its limit in few hours. So part of the 1.54 may be the measure and not a shortage; the cost of that run had settled to five digits. *Control that is missing:* the same table where a capacity run has converged (40 nodes hourly, 256 × 3 h). Until then compare the two rows: gas 1.45 times, batteries 1.16 times, H$_2$ 1.15 times, wind and solar within 5 %.
- *What it costs:* see below, after the test: about 0.1 % of the cost.
- **The control, run by the implementing session (29 December, 00:06): the mark for gas is about 1.6.** Where the capacity run had arrived, gas stands at 1.61 (40 nodes hourly) and 1.74 (256 × 3 h), H$_2$ at 0.72 in both, wind on land 1.05 and 1.08, solar 1.03, batteries 1.10 and 1.05. So the 1.54 at 1 730 × 3 h is the measure and no shortage. What is left hourly: gas 1.45 times its value at 3 h, batteries 1.16 times.

**A way to better hourly capacities without a capacity run** (*not tried*). Let $r_j$ be the rent over annual cost $c_j$ of unit $j$ and $m_j$ its mark. Multiply
$$K_j\leftarrow K_j\,(r_j/m_j)^\eta,$$
cut at the unit's bounds, search the centre again, read the rents again.

- *It goes downhill:* the cost with annual costs $m_jc_j$ is convex in $K$ with derivative $c_j(m_j-r_j)$. Along the step $\dot K_j=K_j\ln(r_j/m_j)$ it changes by $-\sum_jc_jK_j(r_j-m_j)\ln(r_j/m_j)\le0$, and is at rest only where every unit has $r_j=m_j$ or stands at a bound. So the marks are nothing but a change of the annual costs. (Up to the centre's distance from the optimum of the dispatch, which is what the marks are to take out.)
- **The best mark is the same unit's own value at 3-hour steps,** $m_j=r_j(3\,\mathrm h)$, not one per carrier from other grids. By the control the capacities there are as good as arrived, coldness goes with the coordinates in both, and the grid is the same. So what the warm prices and the walls of small units do to $r_j$ is in the mark already, unit by unit. No table by kind, no control for a new kind of unit.
- *Step:* it swings when $\eta$ times the reaction $|\partial\ln r/\partial\ln K|$ exceeds 2. From 3 hours to 1 hour gas grew by only 1 % at 40 nodes; if its rent there was off as much as here, the reaction is some 30 to 40. So $\eta=0.05$ is already near the edge for gas, 0.02 to 0.03 is safe; then per kind, or per unit, from the measured change.
- **Test first where the answer is known:** 40 nodes hourly from the 3-hour capacities, marks from 3 hours; H69 has the capacities of a full run (gas 64.1 → 64.8 GW, batteries 72.4 → 74.4, wind on land 174.8 → 178.9, solar 457.3 → 442.5). *Predictions* (29 December, 00:10, no such run seen): gas starts at 1.2 to 1.6 times its mark (60 %); after at most 6 searches gas, batteries and wind on land are within 1.5 % of H69 in sum (55 %) and solar within 2.5 % (50 %; its cost is flat); the cost within 0.2 % (75 %).

**Outcome of that test (H92, implementing session, 29 December, 02:43): not needed, and my step was too large.**

| search | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| gas, rent over mark | 1.36 | 1.24 | 0.21 | 1.58 | 1.46 | 1.37 | 1.27 |
| cost above that at H69's capacities, % | 0.046 | 0.004 | 0.051 | 0.116 | 0.059 | 0.025 | 0.006 |

- **The 3-hour capacities cost only 0.046 % more at hourly steps than those of the hourly run itself** (40 nodes). For a near-optimal ensemble they are near-optimal as they stand. I should have asked for that number first.
- *Why it swings:* the rent of gas falls off a cliff where the shedding ends. From 64.07 to 64.51 GW it fell by 9 %, from there to 65.42 GW by a factor of 6: reactions of 13 and 130, and the answer (64.84 GW) lies between. A reaction measured on one side of the cliff says nothing about the other, and any fixed $\eta$ above some 0.02 can swing there. (That is nonlinearity; it does not exclude coupling between kinds as well.)
- *Estimate for the full grid, from the rents alone:* to second order the loss is $\frac12\sum_jc_jK_jm_j(r_j/m_j-1)^2/E$, $E$ the reaction (9, from the first step). At 40 nodes that gives 0.09 % where 0.046 % were measured; at 1 730 nodes **0.11 %**, nine tenths of it gas. So no correction is worth its time there either. *Not measured there.*
- *Predictions:* gas starts at 1.2 to 1.6 times its mark, right (1.36); within 1.5 % of H69 in sum after 6 searches, wrong, narrowly (gas −1.0, batteries −1.4, wind on land −1.6 %); solar within 2.5 %, right (1.3); cost within 0.2 %, right, but it was before the first step already.

*Predictions for the 60 hourly rounds* (29 December, 00:01, before the job has started; k = 45, `thin=6 kw=72`, 2 zones, 160 own labels; 3 h with these labels: 111 to 114 iterations, 3.84 s, 20.5 GB), over rounds 21 to 60: 110 to 180 iterations on average (65 %); 10 to 15 s per round (70 %; the 14 to 22 s above were for the older code); peak 50 to 60 GB (75 %); 5 to 20 % refused (70 %); at most 3 solves unfinished in all 60 (60 %).

## 33.16 Labels learned from the chain itself, and when
*28 and 29 December.* *Question of the implementing session:* own labels are learned from a state of the chain. No label enters the law of a round; may the *choice* depend on the state, and when should one learn?

**The point.** For every fixed choice $L$ the round $P_L$ leaves $\pi$ invariant (22, Prop. 19), whatever the solver's error. But if $L$ is a function of the present state $X_0\sim\pi$, then *given* $L$ the state is no longer distributed as $\pi$. With exact solves all $P_L$ would be the same and nothing would happen; so what is at stake is the solver's error only. A gap removes even that:

**Lemma 120.** *Let $\pi P_L=\pi$ for all $L$, $X_0\sim\pi$, and let $L$ be drawn given $X_0$ by any rule (also with rounds that are thrown away). The chain goes on with the old $P_0$ for $K$ rounds and then with $P_L$. Then for every $t\ge K$*
$$\mathbb E_L\big\|\mathrm{Law}(X_t\,|\,L)-\pi\big\|_{TV}\le\beta(K):=\int\pi(dx)\,\|P_0^K(x,\cdot)-\pi\|_{TV}.$$

*Proof.* Given $X_0$, $L$ does not depend on the rounds that follow. So given $L$, $X_K$ has the law $\int\mathrm{Law}(dx|L)\,P_0^K(x,\cdot)$, whose distance from $\pi$ is on average over $L$ at most $\beta(K)$ by convexity. From then on $P_L$ keeps $\pi$ and increases no distance. $\square$

- $\beta(K)$ is what a burn-in of $K$ rounds leaves over anyway.
- **Learning in the burn-in, at a round fixed beforehand, needs no lemma:** from there on it is a chain with one fixed law of motion, and the state it starts from may be anything. The rounds between the learning and the end of the burn-in are the burn-in that counts.
- *Learning again later:* at rounds fixed beforehand, used from $K\approx10\,\tau$ rounds later on. The errors of several times add up (with a factor of at most 2: given the first choice the next one starts from a law that is off by $\beta$).
- *Not covered:* learning *because* the iterations have risen. The time then depends on the state, and the state at that time is not distributed as $\pi$.
- The same holds for everything else learned from states: blocks, the solver's starting point.

**Does it pay?** H90, chain A, first 1 528 rounds (iterations only):

| rounds | mean iterations | median |
|---|---|---|
| 1 to 100, on the way from the centre | 100 | 98 |
| the 13 hundreds up to 1 400 | 107 to 122 | 106 to 115 |
| 1 401 to 1 500 | 143 | 128 |
| 1 501 to 1 528 | 108 | 104 |

- **No trend but an episode:** rounds 1 430 to 1 450 have 161 to 258 iterations, after round 1 470 it is over. An earlier one, rounds 578 to 590, had up to 205. The labels of the centre still serve after 1 500 rounds.
- An iteration costs 0.024 s. The whole episode cost about a minute of three hours. New labels at intervals would save next to nothing; labels cannot foresee which stores will be slow in the next episode.
- *Point 3 of H90's rule* (the last 100 rounds at most 1.15 times the first 100) hangs on whether an episode falls into the last 100, and on a first 100 that are cheap because the chain has just left the centre: of the 14 full hundreds after the first, 4 are above 115. It is judged as written. *For later campaigns, said after seeing these numbers:* medians, rounds 301 to 800 against the last 500.

**New labels have to be added, not exchanged.** Tried by the implementing session at 1 730 × 3 h: the best 128 of a new learning in place of the old 128 had all 10 rounds refused and 12 solves unfinished; 32 more on top of them helped. *Why, as I read it:* the learning looks at the slow directions that are left over *with* the present labels in the solver. Stores that the old labels take care of are not slow any more, so they do not come up in the new list. A list from scratch would have to be learned without own labels, where the solves do not finish. So the number grows with each learning, and the memory of the coarse chain with its square; one more reason to learn once.

**Recommendation:** learn once, at a preset round in the middle of the burn-in (150 of 300), add to the labels of the search, then keep.

## 33.17 Why hourly steps cap a hundred limits each: the yardstick was the wrong one
*29 December, 01:43.* *The fault* (implementing session, H91): 20 of 60 hourly rounds at 1 730 nodes, then out of memory. Some 116 capped limits per step where the runs at 3 hours have 7, and the card keeps one number per store for each.

**The cause is the rule of 31 §31.20, mine.** A limit is capped where a pivot $p$ falls below $g\varepsilon\sqrt{d/\tau}$ of its diagonal $d$, with $\tau$ = 1 % of the softest store's own *level* energy, mean over the year. The hourly run skips level limits that others imply (`thin`, 26). A large reservoir then keeps one or two in the whole year, so the mean falls by a factor of some $T$. Estimate for the largest reservoir ($1.07\cdot10^6$ MWh, level in the middle, `digits=0.1`):

| | threshold over $\sqrt d$ | above $10^{-9}$ for rooms below |
|---|---|---|
| 3 h, every level limit has a variable (H90) | $4\cdot10^{-12}$ | 0.03 MW |
| hourly, every one | $1.3\cdot10^{-11}$ | 0.08 MW |
| hourly, `thin` (H91) | $9\cdot10^{-10}$ | 8 MW |

So a factor of 3 comes from the finer steps and 70 from `thin`. *Not* a single odd store, but the large reservoirs as such.

**The right yardstick.** An error of the step's answer costs nothing as long as no level changes over the step: the products are formed from $\Delta=e_t-e_{t+1}$, and the chains carry their row sums. So it has to be measured against the energy that a *change* costs, not a level.

**Lemma 121.** *Let the step have the energy $Q(y,\Delta)=\sum_aw_a(A_a\cdot y+G_a\cdot\Delta)^2$, $F$ its minimum over the dispatch $y$, and $f_q=\sum w_aG_{aq}^2$ over the limits that contain no dispatch and no store but $q$ (its largest charge and release). Then $F\succeq\mathrm{diag}(f)$. If the computed answer to a unit of change is off by $g\varepsilon d/p$ in the coordinate of a pivot, that adds the energy $g^2\varepsilon^2d^3/p^2$, and this is at most $\theta\,\Delta^\top F\Delta$ if*
$$\frac pd\ge g\,\varepsilon\sqrt{d/\tau},\qquad\tau=\theta\min_{q,t}f_q(t).$$

*Proof.* Leave out all other limits; every term is at least 0. At the minimum the energy is a parabola in the error of $y$, with $d$ as its curvature along that coordinate. $\square$ (Per pivot; for many bad pivots at once it is an estimate.)

$f_q$ is at least about $k$ over the square of the store's power, so it knows neither the size of a reservoir nor the length of the year, and `thin` never skips these limits. No rule names a kind of store.

**Test at 40 nodes hourly** (`scripts/check_threshold_thin.jl`, state of H88 A, `thin=6`; the same variables and noise for every way; two rounds):

| $\tau$ from | `digits` | threshold over $\sqrt d$ | capped limits | iterations | log factor |
|---|---|---|---|---|---|
| levels (as built) | 1 | 5 to $9\cdot10^{-9}$ | 10 771; 8 510 | 89; 79 | −0.018; 0.008 |
| levels | 0.1 | 5 to $9\cdot10^{-10}$ | 3 713; 3 001 | 89; 79 | −0.019; 0.007 |
| **own power limits** | 1 | $4\cdot10^{-12}$ | **436; 425** | 89; 79 | −0.020; 0.006 |
| own power limits | 0.1 | $4\cdot10^{-13}$ | 227; 225 | 89; 79 | −0.019; 0.016 |
| the floor $10^{-9}$ alone | – | 0 | 207; 209 | 89; 79 | −0.019; 0.018 |

7 to 25 times fewer, and the solver does not notice. *But here the floor alone does as well, so this state cannot show that the new rule still protects.*

**The control that decides:** the kept rounds at 1 730 nodes daily for which the rule by weight was made, and which the floor alone does not solve (31 §31.20: X38 round 79, X36 rounds 7, 8, 38). *Predictions, before the data (01:43):* the new yardstick with `digits=1` solves all four, log factor below 0.1 in size (75 %), with 0.1 as well (60 %); the floor alone fails on round 79 (85 %) and on at least one more (70 %).

**Outcome, 01:52** (job 4185994, 16 cores; the solver as it is today, `thin` off, the same variables and noise for every way). Iterations / capped limits; **bold:** not solved.

| kept round | levels, `digits=1` | levels, 0.1 | own power, 1 | own power, 0.1 | floor alone |
|---|---|---|---|---|---|
| X38, 79 | 24 / 4 723 | 28 / 2 160 | 28 / 2 699 | 28 / 2 078 | 46 / 2 114 |
| X36, 7 | 20 / 6 004 | 24 / 2 322 | 24 / 2 875 | 24 / 2 053 | 157 / 2 039 |
| X36, 8 | 21 / 5 629 | 25 / 2 387 | 21 / 2 920 | 25 / 2 121 | **broke off, −1 100** / 2 206 |
| X36, 38 | 22 / 5 229 | 27 / 2 338 | 26 / 2 806 | **400** / 2 190 | **400** / 2 121 |
| threshold over $\sqrt d$ | $2\cdot10^{-12}$ | $2\cdot10^{-13}$ | $5\cdot10^{-13}$ | $5\cdot10^{-14}$ | 0 |

- *Predictions:* all four solved with `digits=1` right; with 0.1 wrong, round 38 is not; the floor fails on round 79 wrong (46 iterations, today's solver has learned since), on at least one more right (8 and 38).
- **So the new yardstick protects, but the 1 % of the lemma has little to spare:** a threshold ten times lower loses a round. At 1 730 × 3 h a threshold of $4\cdot10^{-13}$ (`digits=0.01` there) had 8 solves started again in 10 rounds, $4\cdot10^{-12}$ (0.1) none (docs/gpu_sampler.md).
- **Recommendation: the new yardstick with ten times the threshold,** $\tau=10^{-4}\min f$, about $5\cdot10^{-12}$ at every size and step length here (levels counted in MW times steps, as the code does). At 3 hours that is what runs today; hourly with `thin` it is some 200 times less than what ran out of memory. A higher threshold is always the safe side; it costs memory only.
- *Expected hourly:* capped limits per step about as at 3 hours, 5 to 20 (70 %). *Not shown:* the hourly full grid itself, and many rounds.

**The hourly trial, rounds 21 to 60** (H91, `digits=0.001` with the old yardstick, 4185993). *Predictions of §33.15:* iterations 110 to 180 **wrong, 245**; 10 to 15 s per round **wrong, 17.9**; 50 to 60 GB right (50.2); 5 to 20 % refused wrong, 1 of 40 (but see §33.18: 1 of 40 is no evidence against 9 %); at most 3 unfinished right, none. I had taken the iterations of the 3-hour chain, whose labels were learned nearer to its states; here they stem from the centre and the iterations rise with the distance from it (150, 180, 248, 232, 256, 241 per ten rounds).

## 33.18 Which k: refusals turn the motion back
*29 December, 02:02.* *Question of the implementing session:* 1 of 40 refused at $k=45$ is few; is a smaller $k$ worth a look?

**What is refused, in the long runs** (rounds from 101 on; solver data only, no scores):

| | limits $m$ | $k$ | a limit below 0 | refused without one | $c$ in $c\,m\sqrt k\,e^{-k/2}$ |
|---|---|---|---|---|---|
| 40 hourly, `thin`, H88 A, B | 1.0e7 | 38 | 0.075, 0.068 | 0.025, 0.023 | 0.22, 0.20 |
| 1 730 daily, H70 | 1.2e7 | 39 | 0.060 | 0.021 | 0.24 |
| 256 × 3 h, H80 A, B | 1.7e7 | 39 | 0.072, 0.077 | 0.023, 0.029 | 0.21, 0.23 |
| 1 730 × 3 h, H90 A (2 053 rounds) | 9.6e7 | 43 | 0.059 | 0.029 | 0.21 |

So the formula of 22 §22.3 holds with **one constant, $c=0.22$, over a factor of ten in the limits**, and the solve costs 2 to 3 % of the rounds on top. At 1 730 hourly and $k=45$ that makes some 0.07 + 0.025; to see at most 1 of 40 has then a probability of about 0.1. No sign that anything is different there.

**A smaller $k$ makes it worse, a larger one better.** With $\alpha=0.85$ a direction keeps its motion for about $1/(1-\alpha)=7$ rounds, and a refusal turns it back. *Model* (`scripts/check_k_refusals.py`): one slow direction $x$ and what the limits say of it, $z$, as a Gaussian pair with $1-c_{xz}^2=\frac1{1+sJ}$, $J=0.93\,k$; refusals independent of the state. The means then obey a $2\times2$ matrix, and the correlation time follows exactly (checked against simulated chains: 56.4 and 56.8). Fixed at the present $k$ to 30 rounds, 2 % refused for other reasons:

| 1 730 × 3 h | $k=39$ | 41 | **43** | 45 | 47 | 49 | 52 |
|---|---|---|---|---|---|---|---|
| refused | 0.41 | 0.19 | 0.088 | 0.046 | 0.030 | 0.024 | 0.021 |
| correlation time | 94 | 45 | **30** | 25 | 24 | 24 | 25 |

| 1 730 hourly | 41 | 43 | **45** | 47 | 49 | 51 | 54 |
|---|---|---|---|---|---|---|---|
| refused | 0.45 | 0.21 | 0.097 | 0.050 | 0.031 | 0.024 | 0.021 |
| correlation time | 103 | 47 | **30** | 25 | 23 | 23 | 24 |

The ratios are the same for correlation times of 10 and 100. **So $k$ should be about 4 higher than today, for some 20 % fewer rounds at the same cost per round** (all weights grow alike, so the solve should not notice; not measured). The optimum is flat above and steep below. *Rule without a size in it:* $k$ such that $0.22\,m\sqrt k\,e^{-k/2}=0.01$: 42 for $10^7$ limits, 47 for $9.6\cdot10^7$, 49 for $2.9\cdot10^8$. The earlier choice of some 7 % did not count the turning back.

*Honest limits:* a model with one direction; the shifts of the levels are not in it, nor that refused draws lie where states are tight. Whether real scores gain the 20 % is X50.

**Labels or more zones for the hourly chains?** Labels of single stores. At 1 730 × 3 h (docs/gpu_sampler.md) 80 more labels by zones (2 → 8) took the iterations from 165 to 151, 32 more by single stores to 111 to 114. Nothing in the theory asks for more zones at finer steps: a slow direction is the seasonal motion of a store or a group of them, and their number does not grow with the steps (18 §18.8). *What would speak for zones:* slow directions spread evenly over many stores. The learning shows it: at the hourly centre 160 labels held 0.68 of the slow directions' energy. If at round 150, with 64 to 96 more, this share stays below 0.6, try 8 zones as well. *Prediction:* with 64 more, learned at round 150, 110 to 170 iterations over the next 50 rounds (65 %), 13 to 17 s per round (60 %).

*Outcome (29 December, 03:23): wrong.* 64 more labels, learned at round 60 instead of 150 (356 in all): 209 iterations and 18.3 s over rounds 61 to 90, one solve unfinished, 275 again in round 90. The case for labels rested on 3-hour steps without `thin`; see 33.20.

**Tested (H93, 29 December, 03:10): holds at 40 nodes hourly.** $k=42$ against 38, two starts, 2 500 rounds, 209 scores: correlation times 0.83 ± 0.05 of the old ones, 90 % quantile 21.4 against 25.7 rounds; refused 0.020 against 0.095, iterations 1.01, means equal. *The model had been too hopeful:* with the refusals as they came out it says 0.74.

## 33.19 And alpha
*29 December, 03:17.* $\alpha=0.85$ was chosen among 0, 0.7 and 0.85 at 40 nodes daily; more has never been tried on a real system, since refusals turn the motion back and there were 5 to 10 % of them. Now there are 2 %.

*The same model* (`scripts/check_alpha_refusals.py`, 2 % refused; correlation time / rounds until the mean has relaxed by 1/e):

| speed: correlation time at 0.85 | 0.80 | **0.85** | 0.90 | 0.93 | 0.96 |
|---|---|---|---|---|---|
| 8 | 10.6 / 4 | **8 / 5** | 5.5 / 8 | 4.1 / 11 | 2.7 / 16 |
| 21 | 28 / 12 | **21 / 5** | 14.5 / 8 | 10.7 / 11 | 7.0 / 16 |
| 40 | 53 / 24 | **40 / 17** | 27.5 / 8 | 20 / 11 | 13 / 16 |
| 100 | 133 / 64 | **100 / 47** | 69 / 30 | 51 / 18 | 34 / 16 |

- *Two things are bought and one is paid.* Means become exact faster at every speed, and slow directions relax faster. Fast ones forget later: nothing relaxes faster than $\alpha$ per round. So $\alpha$ pays until $1/(1-\alpha)$ is about the relaxation of the slowest directions of interest; 0.93 serves up to a correlation time of some 40.
- *What the model leaves out:* the shifts, limits that bend the way, and any refusals that come *because* of longer steps. In H93 it promised 0.74 and 0.83 came. So half of the promised gain would be a success.
- *The law does not change,* and with the solve's error absolute neither do its refusals (31 §31.14: they fall slightly with $\alpha$).

## 33.20 Why the iterations rise at hourly steps
*29 December, 03:23. Written before the test; a hypothesis, nothing measured by me.*

**What is known** (implementing session, 1 730 nodes hourly, $k=45$, `thin=6 kw=72`, 2 zones, 160 labels of single stores): 148 iterations in rounds 1 to 16, 204 in 17 to 40, 254 in 41 to 60. Other thresholds for capping give 215 to 230 at round 60, so the capped limits are not the cause. 64 more single labels do not help. For comparison: 1 730 × 3 h (16 zones, 128 single, no `thin`) 75 at the start, 107 to 122 later, flat over 2 500 rounds; 40 nodes hourly (16 zones, with `thin`) 78, flat.

**Long stretches in time by themselves are not missed.** Every label is a chain over the whole year, solved exactly, and so is every block. A slow direction needs *several blocks* that move against each other, in a pattern no label has (Prop. 61).

**What `thin` may do.** The quantity in Prop. 61 (c) is $g\,s_k$: stiffness of the price times softness of a block. For a slow pattern a store's softness is limited by its own level energies $\Lambda$. `thin` removes most of them: a variable remains at 0.15 of the battery's level limits, 0.23 of the pumped storage's, 0.003 of hydrogen's and of the reservoirs'. A store without $\Lambda$ is soft for every slow pattern of its power, and many such stores in different blocks can swap energy at no cost but the price's. This is then a motion of *many* stores, each with a small share. Labels of single stores cannot catch it; labels by block kind and zone can, if a zone has one price. At 40 nodes 16 zones have 2 or 3 nodes each; at 1 730 nodes 2 zones have 865.

*So the advice of 33.18 (single labels, not zones) may be wrong with `thin`*, and 18 §18.8 (zones so small that a zone has one price) right.

**Why it rises.** At the centre all weights are even. As the chain forgets it, stores drift from their limits and the smallest $\Lambda$ fall. This should end after some correlation times (25 to 50 rounds), as at 3 h, where the factor was 1.5. Hourly it is 1.7 so far, and not shown to be flat.

**The test** (the other session's: one state at round 60, slowest directions, `thin` on and off, *the same state and the same number of iterations*). For every slow direction $w$: its value; its share by kind of store; the *participation number* $1/\sum_q p_q^2$ of the stores' shares $p_q$; its share by zone; the length in time over which it keeps its sign. Reading:

| found | means | remedy |
|---|---|---|
| few stores (participation below some 10) | single stores | labels, learned later in the burn-in |
| many stores, one kind, spread over the grid | cooperative swaps | 8 or 16 zones, same single labels |
| many, and gone without `thin` | `thin` took away what held them | `thin` only for stores with a large energy-to-power ratio |

The third remedy names no unit: a store is thinned if its size is more than $x$ steps at full power. Which limits get a variable may depend on fixed data, not on the state (26), so the law stays.

*Predictions:* the smallest values belong to directions with participation above 20 (60 %); without `thin` at least 25 % fewer iterations at the same state (60 %); 16 zones instead of 2 with the same single labels: at least 30 % fewer (55 %); batteries carry the largest share (50 %), pumped storage and hydrogen less.

*Cheap quantity to follow in every run:* the smallest Ritz value and the number below 0.1, from the coefficients conjugate gradients compute anyway (the Lanczos matrix); no extra solve.

## 33.21 What the slow directions are: swaps between stores that the blocks cut apart
*29 December, 04:08. Data: H96 of the implementing session (the state of round 60 and the centre; two draws each). Scripts on its files: `scripts/check_cut_nodes.jl`, `scripts/check_block_labels.jl`.*

**Outcome of the test of 33.20.** Iterations at the state of round 60: as it is 225 and 244, without `thin` 160 and 165, 16 zones 190 and 229, both 148 and 153. At the centre 118 and 133; without `thin` 113 and 121. *Predictions:* without `thin` at least 25 % fewer: right. 16 zones at least 30 % fewer: **wrong** (11 %). Batteries the largest share: right (0.81). Participation above 20: mixed (23 and 16 in the ten smallest). *My picture of long waves was wrong too:* the swaps change sign every 2 to 3 steps, as 18 §18.8 had found: one store empties, another fills, for 1 to 4 steps.

`thin` explains some 60 of the 110 more iterations. The rest:

**1. The blocks cut nodes apart.** 238 nodes have two or more stores in blocks of several stores (pumped storage, reservoir, battery). **At 205 of them these stores sit in different blocks.** Stores at one node see the same price at every step, whatever the lines do; so a swap between them costs nothing but their own terms, and the block solver, which sees each half alone, thinks it dear. This is Prop. 61 (c) in its purest form.

| | swaps inside nodes, share of the slow directions (weight 1/value) | by chance |
|---|---|---|
| centre | 0.03 | 0.01 |
| round 60, with `thin` | 0.24, 0.18 | 0.01 |
| round 60, without | 0.20, 0.26 | 0.01 |

At round 60 without `thin` the *smallest* direction of all is such a swap to 0.73 and 0.90: pumped storage against reservoir at node 907, in blocks 46 and 47. Block 46 was full with 16 when its partner came. At the centre these swaps do not show; they come as the state leaves it, when two stores of a node are in the middle of their ranges at a time. So they belong to the rise.

**2. Groups of batteries at neighbouring nodes** in different blocks (345, 1421, 79: 5 to 10 stores each). Neighbours have one price while no line between them is full. The cap of 16 cuts such areas.

**3. Labels of single stores do not follow the state.** Share of the slow directions held by the best 32 stores to be added, on top of 0.32 held by the 160 there are: 0.39 if chosen at the same state, **0.04 if chosen at the centre**, 60 rounds before. Which store of an area is in the middle of its range changes; the areas do not (32 whole blocks chosen at the centre: 0.55). This is why 64 more labels gave no gain, and why the iterations rise again after learning. *Corrected before sending:* I first took this for a case for labels of whole blocks; these exist already (one per zone and block of 16). They do not catch the swaps, since 1 to 10 of a block's 16 stores take part.

**Proposal: blocks that respect nodes, and larger ones.**
- *Start the merging from nodes, not from stores* (`merge_blocks` in `barrier/src/cg.jl`): the stores of a node that would be merged with anything at all are one piece from the beginning. No memory, no new code on the card, no unit named: "same node" is the rule. Blocks and labels do not touch the law.
- *Up to 32 stores per block:* about 3.7 GB more for the blocks, but half as many labels of blocks (some 60 instead of 120), and the coarse chain goes with the square: 9 → about 6 GB. So about even in memory. The rejection of 32 (E71) was for seconds on the CPU at 40 nodes.
- *Choose them at a state that has left the centre,* not at the centre.

*Test, same state and random numbers, without `thin`* (now 160 and 165): (a) merging from nodes, at most 16; (b) the same, at most 32; (c) as today, but chosen at the state of round 60. *Predictions:* (a) at most 140 (60 %); (b) at most 115 (50 %); at the centre (a) changes less than 7 % (75 %); (a) removes the swaps inside nodes (share below 0.03, 90 %).

*Honest limits:* one state and the centre, two draws; shares are not iterations.

**Outcome (H96, tables of the implementing session's test, 29 December, 06:40): blocks that respect nodes do not help. Predictions (a) and (b) wrong, by far.**

| state of round 60, without `thin` | iterations | seconds of the solve |
|---|---|---|
| as today | 160, 165 | 8.0, 8.2 |
| merged from nodes, at most 16; at most 32 | 400 (unfinished) each | 21, 23 |
| the same, at most 32, single labels learned anew | 153, 157 | 9.2, 9.6 |
| today's blocks, single labels learned anew | **153, 154** | **7.6, 7.8** |
| today's blocks, 64 single labels more, learned here | 130, 133 | 7.0, 7.3 (10 GB more) |

At the centre merging from nodes gives 174 and 178 instead of 113 and 121 (less than 7 % predicted: wrong), at 40 nodes 123 and 134 instead of 77 and 84. The swaps inside nodes are gone, as predicted, and others are there instead. *My mistake:* I counted what the blocks cut and not what they would have to give up. A block holds 16 stores; filling it with all stores of its nodes (hydrogen among them, which never swaps) pushes out the neighbours it was made for. The smallest direction being such a swap says where the last iterations go, not that another partition does better.

*What is left of 33.21:* `thin` costs iterations and is dropped; labels of single stores age within some tens of rounds; today's blocks are as good as those tried. In the trial (H98) the iterations stand at about 255 from round 150 on. **So no further work on blocks before the long chains:** at 17 to 19 s a round 2 500 rounds take 12 to 13 hours on one card.

**A long chain without `thin`: agreed.** At hourly steps on the card it saves 30 % of the solve, needs no rule about stores, and the scores relax 1.16 times faster per round (H71 against H72). The price are the hydrogen levels, 5 to 6 times slower: the second goal, to be reported.

## 33.22 The first rounds on the full grid: every other one refused
*29 December, 05:00. Script: `scripts/check_first_rounds.jl` on the records.* The hourly trial (H98) has from round 9 to at least 24 every other round refused, each time with one limit below 0. H90 A at 3 h did the same (first 30 rounds, digits: limits below 0): `1A2A2A1A1A1A2A1A1A2A1A1AA2AAA`.

**It is not what a chain from the centre does.** In eight other chains (40 nodes hourly, 256 × 3 h; $\alpha$ 0.85 and 0.93; from the centre and from the pushed centre) 0 to 2 of the first 30 rounds are refused, never in turn. Later on it does not come back in H90 A either (refused after a refusal 0.15, after an acceptance 0.08).

**Two explanations that do not hold alone.**
- *A distance in the start that is far too large for its force* (my first guess, worked out and dropped). Take one limit alone: force $s$, distance $u$, variable $t$. The draw's mean is $\bar u/u=\frac1t-\frac{su}{kt^2}$, and the reflected point is below 0 when $\bar u<u/2$, that is for $t$ outside $1\pm\sqrt{1-2su/k}$. For $su>k/2$ *every* round is refused; for $su$ a little below $k/2$ one accepted round brings the distance down to almost nothing. Neither gives refusals in turn.
- *The kept direction alone.* With $\alpha\to1$ a chain blocked at both ends goes to and fro between two states: refused, back, refused, back. This is the pattern. But at $\alpha=0.85$ the direction keeps 0.2 of itself after 10 rounds, and the pattern lasted 25.

**What it is** (first 24 rounds repeated bit for bit by the implementing session, 29 December, 08:22; `barrier/gpu/scripts/refused.jl`). Always the same one: the upper level limit of one battery (55.8 MW, 6 h) at step 544, below 0 in rounds 3, 5, 8, 10, 12, …, 24. In the refused rounds its variable is high, $t$ 1.5 to 1.7 (score +3.6 to +4.7), in the accepted ones low, 0.3 to 0.5 (score −3.4 to −4.6), and the distance hardly changes, 2.8 to 1.1 over the 24 rounds.

*How a score of 4 comes about and stays.* Round 7 had an ordinary $t=1.05$, and the distance fell from 5.3 to 1.8 at once, as a distance does that is far above what its force allows. The score belonging to the new place is that of $t\,y/u=0.36$, that is −4.5. The next round turns it to +4.5: $t=1.6$, blocked. The one after turns it back: $t=0.3$, the limit has hardly any weight, the distance is left as it is or grows a little, and the score stays extreme. So the first guess (a distance too large) and the kept direction are both part of it, but neither alone.

*Checked with one limit alone* (`scripts/check_two_cycle.py`, the round's own law; its scores for $t=1.604$, 1.835, 0.4236 are the card's 4.34, 5.95, −3.81; it keeps the law): up to $su=20$ nothing is refused, from $su\approx k/2$ on every round is, never in turn. The turns need the neighbours of the limit, whose pull changes with their own scores (on the card the pull is strong in the blocked rounds and weak in the others). **With $\alpha=0$ in the first 15 rounds the distance comes down within one to three rounds even at $su=30$.** So I take back that $\alpha=0$ would not help.

*Worth a remedy?* Not for the running pair: 15 rounds of a burn-in of 300, 3 minutes, and A and B should be treated alike. For later chains from a centre: $\alpha=0$ in the first 15 rounds, a schedule fixed beforehand, keeps the law and costs nothing. *Tested on the card by the implementing session (29 December, 09:48):* from the trial's start 2 of the first 20 rounds refused and no limit below 0, instead of 11 of 20. At most 2 predicted (75 %): right. An option for later chains (`quiet=`).

**Fewer checks in the solve (`AGAIN`), tested the same day:** 30 rounds from round 300. With 3 or 1 further starts allowed the same (each round needs exactly one), 18.27 s, chance of a refusal 1.9 %; with none 17.55 s and 20.3 %. So the check earns its 4 %, and my proposal falls by its own rule.

## 33.23 The full grid mixes at 3-hour steps (H90)
*29 December 2026, 10:49. Judged by the implementing session (docs/gpu_sampler.md, "H90"); I read the scores with `ends` in its file.* The second estimate, `lag`: 25.6 ± 1.3 rounds, 0.2 % beyond 3 errors, the same verdict. 1 730 nodes × 2 920 steps, 26.9 million coordinates, fixed weather, fixed near-optimal capacities, $k=43$, $\alpha=0.85$, two far starts of 2 500 rounds.

| 90 % quantile of the capacity scores, rounds | 40 nodes | 256 nodes | 1 730 nodes |
|---|---|---|---|
| daily | 19.1 ± 1.6 | 23.6 ± 0.9 | 26.4 ± 0.5 |
| 3 h | | 23.4 ± 0.5 | **24.8 ± 0.4** |

($k$ from 32 to 43, chosen at every size so that about a tenth of the rounds is refused. The new rule for $k$ and $\alpha=0.93$ are in none of these numbers; at 256 × 3 h they give 14.3 in place of 23.4.)

- **No growth with the steps on the full grid either**, and from 256 to 1 730 nodes at 3 h a factor of 1.06 ± 0.03 for 6 times the coordinates. 0.1 % of 7 106 scores lie beyond 3 errors, no contrast of 26.
- *Cost:* 8.0 and 8.3 s per round on one card, 112 to 118 iterations, no rise after round 300 (medians 0.98 and 0.99). An independent draw of the slowest tenth takes 25 rounds, about 200 s; one start took 5.6 hours of rounds. With daily steps a round is 1.0 to 1.15 s: 8 times the steps cost 7 to 8 times as much.
- *Slowest:* hydrogen, 30 and 33 rounds; the largest single score 125. The seasonal levels of hydrogen (second goal) 230 rounds in the median, as at 256 nodes (226).
- **One point of the rule is missed:** 31 unfinished solves of start B, 5 allowed (A: 5). It is recorded as missed. It does not touch the law (Prop. 19); rounds refused with no limit below 0 are 2.6 and 3.2 %. The point was a wrong measure; X52 has the better one, changed before H90 was judged, but H90 keeps its own.
- *My predictions* (28 December, before the data): 20 to 35 rounds (70 %) right; at most 2 % beyond 3 errors (80 %) and point 1 whole (65 %) right; refused 8 to 14 % (70 %) right, 9.2 and 9.9; point 3 (65 %) right; 2.4 to 4 s per round (65 %) **wrong**, twice as long.

*Not shown:* hourly steps (X52, running), moving capacities on this grid (X53), other weather years. One seed per start.

## 33.24 The full grid mixes at hourly steps (H98, H100)
*30 December 2026, 04:59. Rule X52, points 1 to 3 as stated before the data, point 4 replaced on the way (below); scores and rule by the implementing session's scripts, read here (`runs/H100/judge.log`, `h100_scores/scores_ends.txt`).* 1 730 nodes × 8 760 steps, 80.7 million coordinates, 287 million limits, fixed weather, electricity only, capacities fixed at those near-optimal for the 3-hour system, $k=49$, $\alpha=0.93$, no `thin`. Two starts 20 spreads apart, 2 500 rounds each, 300 burn-in.

**Every point of the rule holds, with point 4 in its second form.** Point 4 first asked for at most 1 % unfinished solves. The trial had shown 38 in 100 rounds when it was replaced by the refusals (29 December, 06:40, before any score was seen): an unfinished answer is used and tested like any other, so it cannot bias the law (Prop. 19), and its error shows in the refusals. In the first form it would have failed: 5 % end unfinished. Start B is the third one searched; the first two lay too near (12 and 15 spreads) and no round was run from them.
| point | limit | start A | start B |
|---|---|---|---|
| 1. scores more than 3 errors apart | 2 % | 0.2 % of 7 106, none beyond 5 | (one number for both) |
| contrasts beyond 3 | none | 0 of 26, largest 1.4 | |
| 2. 90 % quantile of the times | 23.3 rounds (1.5 times 40 nodes hourly) | **17.5 ± 0.3, 1.13 times** | (both together) |
| 3. iterations, last 500 rounds over 301 to 800 | 1.15 | 1.00 | 0.99 |
| 4. refused with no limit below 0 | 4 % | 2.5 % | 2.6 % |

The second estimate of the times (`lagtau.jl`, pooled lags) gives 17.8 ± 0.6 rounds, the same verdict (10:56).

**So 43 times the nodes and 31 times the coordinates (2.57 million at 40 nodes hourly) cost 1.13 times the rounds:** compatible with at most logarithmic growth, not a proof of it. Median of all scores 10.9 rounds. The 24.8 rounds at 3-hour steps (§33.23) had another $k$ and $\alpha$ and are no comparison.
- *Cost:* 17.5 s a round, 229 and 225 iterations, 53 GB on one card. An independent draw of the slowest tenth takes about 310 s; one start 12 hours. Unfinished solves: 115 and 111 of 2 200.
- *Slowest scores:* hydrogen, energy 34.7 ± 2.3 rounds at the 90 % quantile, the largest 139.
- *Levels of the stores (second goal, `levels.txt`):* hydrogen some 280 rounds in the median, 500 for the slowest tenth: at 3 hours on this grid 230, at 40 nodes hourly without `thin` 272. No growth with the grid, but slow; the 352 states judged span 1 760 rounds, 3 to 6 of these times, so the numbers are rough. `thin` made hydrogen levels 6.4 times faster at 40 nodes hourly (272 to 42, H72); it is off here.

*My predictions* (28 and 29 December): point 1 whole (70 %), its first part (85 %), 12 to 24 rounds (70 %), refused 2 to 5 % (75 %; 3.5), point 3 (70 %) right. Median iterations 130 to 210 (228) and 8 to 13 s a round (17.5) wrong.
*What it says:* the dispatch of the whole unaggregated European grid can be sampled for a full year at hourly steps, at one weather year and given capacities, in half a day on one card. *What it does not say:* free capacities at this size (X53 is that at daily steps), near-optimal hourly capacities, more than one seed per start, other weather years, heat or other sectors.
