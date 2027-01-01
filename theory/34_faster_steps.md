# 34 Faster capacity steps: where the time goes, and which ideas are followed
2026-12-29, 14:50. For the full grid (1 730 nodes) at hourly steps. No capacity step of that size has been run; the seconds are put together from measured rounds and set-ups. Two fresh reviewers looked at it the same day: [21](reviews/21_implementation_ideas.md) (implementation) and [22](reviews/22_less_provable_variants.md) (variants with less proof). Their ideas are sorted here.

## 34.1 One capacity step
| part | today | with §27.13 (X57) | and §27.12 (X58) |
|---|---|---|---|
| way to the new centre: set-ups × 3.5 s, iterations × 0.044 s | 40 × 5.3 = 210 s | 10 to 20 × 5 = 50 to 110 s | 50 to 110 s |
| rounds × 17.3 s | 18: 310 s | 310 s | a tenth of 25: 45 s |
| **sum** | **520 s** | 360 to 420 s | **95 to 155 s** |
| steps in a week on one card | 1 150 | 1 450 to 1 650 | 4 000 to 6 000 |

**Corrected 17:17 for the way.** On the card the way now takes 1.45 s on the full grid daily (6 set-ups, X57). At finer steps the count depends on the system, and one estimate for all was too narrow:

| if the hourly full grid behaves like | set-ups, iterations | way, s | step with rounds in every tenth, s | steps in a week |
|---|---|---|---|---|
| itself at daily steps, the seconds of the card × 24 | 6 | 35 | 80 | 7 500 |
| 40 nodes hourly | 10, 880 | 75 | 120 | 5 000 |
| 256 nodes at 3-hour steps, the mean of three later ways | 10, 1 240 | 90 | 135 | 4 500 |
| the same, the hardest way so far, solves by Corollary 124 | 25, 2 860 | 215 | 260 | 2 300 |

So 80 to 260 s a step and 2 300 to 7 500 steps a week; still 2 to 6 times today's.

**19:48, with the early end and the stopping rule of 27 §27.14:** 40 nodes hourly 9 set-ups and 305 iterations, way 45 s, step 90 s, 6 700 steps a week; 256 nodes at 3-hour steps, four ways with the hard one, 12 and 1 070, 90 s, 135 s, 4 500 steps. *The set-ups are now half of the way or more, the rounds a third to a half of the step.* Rounds in every tenth step (X58) are not decided yet; with rounds in every step it is 350 to 400 s.

*Measured:* the two savings at 40 and 256 nodes daily, on the processor. *Not measured:* either at hourly steps, at 1 730 nodes, or in a running chain. H86 needed 28 steps per independent value (90 % quantile) and 200 of burn-in at 256 nodes; if that holds, a week gives 140 to 200 independent systems per card in place of 35.

## 34.2 The ideas, sorted
| idea | decision |
|---|---|
| **22-1** rounds off the critical path, a learned correction to the centre's price | **followed, in a form that keeps the mean force exact** (X58). Calibration on other cards: not needed at a share of a tenth |
| 22-1c stop the way when the price sums stop moving | small now: the way ends quadratically, one step at most |
| **21-P2** other numbers of labels for the way than for the rounds | **next, after X57**: set-ups are then two thirds of a step, and the way no longer has to share the rounds' choice. Needs no new code to try |
| **21-P7** cheaper set-ups (coarse energies 1.4 s, blocks 0.8 s of 3.5 s) | rises from last to second, for the same reason |
| 21-P3 unused arrays and code paths out | yes, when the implementing session is at those files |
| **21-P4** one chain over four cards, the year cut in four | the only idea that shortens the *burn-in* beyond this; four chains on four cards give the same number of systems otherwise. Decide after X53 (how many steps) and X57, X58 (how long a step) |
| 21-P5 chains and vector kernels nearer the memory's speed (1.2) | later |
| 21-P1 helper matrices kept along the way | tried: works with today's way, not with full steps. Overtaken (27 §27.13) |
| 21-P6 a second, shifted partition into blocks | later; an experiment of two days on the processor first |
| **22-2** many short chains from draws of the model law | good for the final run: independent starts near the law instead of far ones. To be tried at 256 nodes once X57, X58 are in; about 1 card-hour then |
| **22-3** a floor under the distances (auxiliary variables capped) | **checked: exact, and simpler than proposed** (22 §22.13, Prop. 122: two changed lines and a wall that moves). Kept ready for the day lost digits or one limit stop a run; it does not promise fewer iterations |
| 22-4 extrapolating the arrival of the prices | no use once rounds are rare: more rounds are thrown away instead |
| 22-5 implicit capacity steps | insurance, if X53 finds many stiff directions |
| 22-6 centre alone as the definition; fitted law; first-order solver | no, as the reviewer says |

*The reviewer's question on tolerances* (an error of the prices of 0.25 spreads of a kind's sum is only 0.14 to 0.37 % of its capital cost at this size, less than anyone knows that cost): right, and worth remembering if a point of a rule fails by it. With X58 the error of arrival can be made smaller at no cost, so nothing has to be decided now.

## 34.3 Hold the correction, do not kick with it
*30 December 2026, 11:56. §§34.3 to 34.7 answer the owner's question for further principled savings. Tests on recorded runs and small simulations; nothing of it is in the sampler yet.*

**The point.** The force needs to be right in the mean only; what a step computes may be cheap and wrong as long as the error is measured now and then and given back. X58 gives it back at once, times $1/p$. All capacities get this kick together, so along a sum it heats by $\frac{\epsilon}{2\gamma}\frac{1-p}p\delta^2$ (27 §27.16), which forbids small $p$.
**Instead:** measure at every $M$-th step and *hold* the measured correction (what the learned part misses) until the next measurement. The impulse is the same up to the change of the correction in between, but smooth: a constant error of a kind gives no heat at all; the noise of the rounds does, and so does the part of the correction that changes with the capacities during a hold (§34.14; corrected 31 December after [review 23](reviews/23_held_forces_pieces.md)).

*Simulation* (`check_held_correction.py`: 400 capacities in 4 kinds, half at a wall, common errors 0.4, 0.25, 0.1, 0.4 of a sum's spread, $\epsilon=0.15$):
| | variance of the four sums over the right one | shift, spreads (error 0.012) |
|---|---|---|
| kick, 1 in 5 (today) | 1.08, 1.04, 0.99, 1.04 | 0.00 to 0.03 |
| kick, 1 in 20 | 1.28, 1.23, 1.05, 1.30 | 0.11 to 0.14 |
| **held, every 5th** | 0.99, 1.00, 1.00, 0.99 | 0.00 to 0.03 |
| **held, every 20th** | 1.02, 0.98, 1.02, 0.99 | 0.01 to 0.06 |
| held, every 50th | 1.05, 1.00, 1.02, 1.02 | 0.05 to 0.08 |

- *Price:* the correction lags; its mean is right for the place where it was measured. The shift grows with $M$. No proof of its size yet; it is second order if the learned slope takes the dependence on $z$.
- *Taking the noise of the kick out of the thermostat's* (known from molecular dynamics) fails here: a kick common to all capacities is far larger along its own direction than the noise of a step.
- *Noise of the rounds* is held as well and heats like the coin's: 0.05 per capacity at $M=20$ gives single capacities a squared velocity 0.003 too high, 0.025 gives 0.001. So where rounds are rare, use more of them at a time.
- *The test:* X63 in NEXT_EXPERIMENTS.md, rule and predictions before any run.
- *Known elsewhere:* forces held between evaluations are used in molecular dynamics with friction. New is the use with a centre as the cheap force.

## 34.4 Start the way where the capacities are heading: helps at 40 nodes, not at 256
The capacities keep the share $e^{-\gamma\epsilon}$ (0.93 to 0.95) of their velocity from step to step, so most of the next move is known. Start `curve` at $x_1+a(x_1-x_2)$, $s=s_1(s_1/s_2)^a$, $p=1/s$ from the last two centres. (The centre follows the capacities as the electrons follow the nuclei in molecular dynamics, where such predictors are standard.)

*Eight ways, 40 nodes daily, $\epsilon=0.1$* (`check_predicted_start.jl`); error of the price sums, root mean square over the capacities in units of the widths, after so many Newton steps:
| | after 1 | after 2 | after 3 | end rule met after |
|---|---|---|---|---|
| from the last centre | 0.09 to 3.7 | 0.008 to 1.3 | 0.000 to 0.32 | 4.5 steps |
| **predicted** | 0.02 to 0.59 | **0.002 to 0.032** | 0.000 to 0.002 | 4.4 steps |

**What 40 nodes alone would say:** the gain is not in today's end rule but in ending earlier; two steps are enough for the force, and with §34.3 even their error is measured and given back, if "measured" means against the same two-step force. What stays to be shown: that errors do not build up when each unfinished centre is the start of the next (in molecular dynamics they did, until the predictor was made reversible).

*Predictions for the larger systems, before the jobs (11:56; `check_predicted_start.sbatch`):* predicted start, two steps: error at most 0.05 in the median way at 256 nodes daily (75 %), at 40 nodes hourly (70 %), at 1 730 nodes daily (60 %); from the last centre more than 5 times that (75 %).

*Outcome at 256 nodes daily (job 4211995, first five of eight ways, 12:00):* **no gain; my prediction is wrong.** After two steps the error is 0.26, 0.07, 0.02, 0.02, 0.06 from the predicted start and 0.04, 0.09, 0.01, 0.01, 0.05 from the last centre; the end rule is met one step *later* (9.0 against 8.0 steps). Why is not looked into: the first way is held up by 0.26 for three steps, which one single capacity can cause. The other half stays: from the last centre three to four steps give the sums to 0.03 where the end rule takes eight, but the early end of the card (0.02, 27 §27.14) has most of that already. 40 nodes hourly and 1 730 nodes daily still run.

*Final numbers (12:32, job 4211995): the predicted start is given up; every prediction for it was wrong.*
| | steps to the end rule: last centre, predicted | iterations | median error after two steps: last centre, predicted |
|---|---|---|---|
| 256 nodes daily, 8 ways | 8.4, 8.9 | 202, 226 | (first five ways) 0.04, 0.06 |
| 40 nodes hourly, 5 ways | 22.4, 20.4 | 1 950, 1 870 | 0.25, 0.32 |
| 1 730 nodes daily, 5 ways | 25.4, 28.4 | 1 344, 1 695 | 0.82, 1.64 |

The hard hours of §34.9 are the reason: what jumps there cannot be carried on from the last two centres. It also says that a way cannot simply be ended after three steps at these sizes: the sums are then still off by 0.02 to 0.8 widths, 0.4 in the median of the ten larger ways.

## 34.5 Take out of the results what is known to be zero
At every step the gradient $F$ of the log density of the capacities is known. For any function $\varphi$ that vanishes at the upper limit $E[\varphi F+\varphi']=0$. With $\chi=1-e^{-(z_{hi}-z)}$ take $h_i=\chi F_i+\chi'$ and $g_i=\chi(z_i-\bar z_i)F_i+(\chi(z_i-\bar z_i))'$ (units of the widths) and subtract the best multiples of both from $\kappa_i$. (Known in statistics as zero-variance control variates; I found no use of it for capacities, where $F$ is what a unit fails to earn.)

*256 nodes, two seeds, multiples learned from the other seed only* (`check_known_means.py`):
- **Means of single capacities: the squared difference of two independent seeds falls 8.5 times** (0.0353 to 0.0041; median capacity 12.6 times), as the batches say (0.0046). The same two seeds with the thicker wall give 8.5 again, which is no independent evidence: it is one pair of seeds. By kind 4 (gas) to 30 times (offshore wind). So 1 260 steps are worth some 10 000. Nothing has to be run again.
- Sums: hydrogen, batteries, offshore wind 5 to 10 times by batches; gas, solar, onshore wind nothing (0.8 to 1.6). Summing the single corrections is worse than nothing for gas and solar.
- *A check without a second chain:* away from the upper limits the mean forces are zero within their errors (0.93 to 0.96 where 1 is right, six runs), and $1+E[z_iF_i]$ is 0.000 to 0.006 on average. A law that is wrong shows there. It does not replace far starts: a chain that has not arrived can look right in it.
- *A trap I fell into:* runs of the same seed with other settings are nearly the same run. With 1 344 multiples learned on those the variance seemed to fall 50 times, and the difference of the seeds did not move.

## 34.6 What does not work: no centre at all in most steps
Prices in between predicted from past ones. From the run's own history: no better than each capacity's own law. From the curvature at the first centre (1 730 nodes, H107's forces), with 36 factors learned in the first half: at one centre in 8 the heat along the sums falls from 579 to 19 % (hydrogen), 1 468 to 31 % (batteries), 376 to 58 % (onshore wind), but stays at thousands of % for solar and gas. The curvature along gas changes two- to threefold on the way. So a centre in every step.

## 34.7 What it could give at hourly steps on the full grid
Estimates, from X62's own estimate (no such step has been run):
| | today, s | with §34.3, s |
|---|---|---|
| way to the centre | 45 to 110 (9 set-ups) | the same (§34.4 did not hold at 256 nodes) |
| rounds | 105 to 135 (every 5th step) | 26 to 34 (every 20th) |
| **step** | **150 to 230** | **70 to 145** |

One and a half to two times faster, and for means of single capacities some eight times fewer steps on top. After that the way is most of a step.
**Order:** 34.5 now, on the runs that exist. 34.3 next (small change: the kick becomes a held term), tested at 256 nodes against H104. 34.4 not before it helps at a large system.

## 34.8 What holds the way up: rooms that shrink
*30 December 2026, 12:07, written before the test.* In the chains the way is longer than the trials of X57 said: on the full grid at daily steps 20 Newton steps on average (H107, every tenth step after 200, 219 ways; 10 % above 27 to 31), against 6 in the trial; at 256 nodes 11, at 40 nodes hourly 8.

**Lemma 125 (a room that shrinks by a factor $F$ needs at least $\log_2F-1$ steps).** *Two limits $s_a+s_b=R$ of one variable, now with the room $R/F$. As long as the point asked for lies inside the new room, no price more than doubles in a step of `curve`.* For then $\delta_a=u_a(\hat x)/s_a-1>-1$ and $p^+_a=p_a(1+|\delta_a|)<2p_a$. At the start the larger distance is at least $R/2$, so its price at most $2/R$; at the end every distance is below $R/F$, so this price is above $F/R$. A room that *grows* is there in one step, as $s$ then follows the change in full. $\square$

A capacity near zero moves by a factor in each step ($\kappa=w\log(1+e^{z/w})$), and among 8 688 there is always one that falls by a lot. So the count grows with the number of capacities, not with the size of anything else.

**The start that avoids it.** The distances at the start are free (in exact arithmetic $x$ drops out, Theorem 123). For every pair of limits with $A_b=-A_a/\rho$ whose room $R=s_a+\rho s_b$ a capacity has changed to $R'$: keep the net price $\pi=p_a-p_b/\rho$ of the last centre and solve the pair alone, with $f=\pi R'$
$$s_a=\frac{2R'}{2+f+\sqrt{f^2+4}},\qquad \rho s_b=\frac{2R'}{2-f+\sqrt{f^2+4}} .$$
Exact for a unit that takes the prices as they are; one kernel over the limits, no solve, no unit type.

*Predictions:* on the full grid at daily steps the mean number of steps falls to at most 0.65 of that from the old distances (60 %); at 256 nodes to at most 0.85 (50 %); at 40 nodes hourly at most 0.9 (45 %); nowhere does it take more steps on average (80 %).

*First look, 40 nodes daily, 8 ways of H67* (`check_local_start.jl`, 12:08; seen before the jobs of the larger systems, after the predictions): no capacity fell by more than $2^{3.4}$, and both starts take the same 3 to 8 steps to the full end. But after the *first* step the price sums are 1.3 to 14 times nearer (0.05 to 0.26 against 0.006 to 0.19 widths), and they stand after 2.5 steps in place of 3.4.

**Where a hard way hangs** (`check_hard_way.jl`, 256 nodes, way 702, 12:17): not at the small capacities. After two steps 90 % of $V$ sits in 5 to 15 of the 365 time steps, those with scarcity, and at the end in one limit: the shedding of one node on day 44. Its price is far too high after the third step and then falls *by half in every step*: 60, 31, 16, 8.8, 5.3, 3.6 and 2.8 thousand EUR/MWh. A limit that the first steps pass by a hundred times its distance gets a hundred times its price, and comes back by a factor of 2 a step.

**Why by half, and the way out.** After a solve every limit has two proposals: the distance $s(1+\delta)$ and the price $p(1-\delta)$. `curve` takes the one that grows. For a limit whose price is given by the rest of the system ($\hat p=p^*$) and far too high, $\delta=1-p^*/p$ is just below 1: the distance doubles, while the other proposal, $p(1-\delta)=p^*$, is the answer. The same with the roles exchanged for a room that shrinks (Lemma 125).

**Proposition 126 (the other branch).** *Let $\alpha=1$ and let a limit with $|\delta_a|<1$ take the proposal that shrinks: $p_a^+=p_a(1-\delta_a)$ for $\delta_a>0$, $s_a^+=s_a(1+\delta_a)$ for $\delta_a<0$, the other $g_a$ over it. Then the identity of Theorem 123 holds with $m_a$ replaced by $1/m_a$: $z_a^+$ for $\delta_a>0$, $1/z_a^+$ for $\delta_a<0$.*
*Proof.* $\delta>0$: $z^+=z/(1-\delta)$, so $z^++\frac1{z^+}-z-\frac1z=\frac{z\delta}{1-\delta}-\frac\delta z=\delta\big(z-\frac1z\big)+\delta^2z^+$. Insert (*) of §27.14. $\delta<0$: exchange $z$ and $1/z$. $\square$

So the two branches are exact opposites: *the cautious one pays for stopping short and nothing for going too far, the bold one pays for going too far and nothing for stopping short.* (*Struck out 31 December, [review 23](reviews/23_held_forces_pieces.md):* "who knew on which side the goal lies would be there in one step". With one variable, $5x-\log x-\log(1-x)$, all four choices of branches leave a rest. The bold branch also pays for limits that move away.) One bit of memory tells most of it: a limit that has moved by more than half its distance in the last step and wants to do so again was not stopped by its room, or was thrown too far before. **Rule:** if $|\delta|>\frac12$ in the last step and $\frac12<|\delta|<1$ now, take the bold branch. No solve, one number per limit, no unit type. I know of no method that chooses the branch per limit in this way.

*Predictions (12:18, before any run with it):* way 1102 at 256 nodes from 14 to at most 9 steps (65 %); on the full grid at daily steps the mean count falls to at most 0.6 of today's (60 %); no way in ten takes more than 2 steps more (70 %).

**Outcome: neither helps; both predictions wrong** (12:25).
| Newton steps to the full end, iterations | today | local start | bold beyond 0.5 | bold beyond 0.8 |
|---|---|---|---|---|
| 40 nodes daily, 6 ways | 5.2, 46 | same count, sums stand a step earlier | 6.2, 62 | 5.7, 51 |
| 256 nodes daily, 6 ways | 10.8, 244 | 7 to 14 where it takes 7 to 14 | 12.2, 253 | 11.7, 240 |
| 40 nodes hourly, 5 ways | 8 to 16 | 8 to 16 | – | – |
| 1 730 nodes daily, 3 ways | 16, 30, 26 | 17, 29, 26 | – | – |

So the small capacities are not what holds the way up (Lemma 125 is right but beside the point), and a limit thrown too far is a sign, not the cause: where it is brought back at once, others are thrown.

## 34.9 The few hours that hold the way up get steps of their own
**Seen** (`check_hard_way.jl`, 256 nodes daily, way 1102, 14 steps): from the 4th to the 9th step **one of the 365 time steps holds 90 % of $V$**, eight hold 99 %. On day 44 scarcity ends in one region: shedding at the start, none at the end, a price of 2 700 there and 18 here, and which stores and lines are at their limits changes with it. All other days are done after four steps and wait. The price sums wait as well: they are off by 6 widths for three gas units of that region until day 44 is right.

**It is so in every hard way looked at, and at finer steps more so** (12:27, six ways; the time steps that hold 90 and 99 % of $V$, from the 5th step to where $V$ falls below 1):
| | Newton steps | 90 % of $V$ in | 99 % of $V$ in | which |
|---|---|---|---|---|
| 256 nodes daily (1102; 702 has fewer hard steps) | 14 | 1 to 22 of 365 | 8 to 93 | day 44, 45 |
| 40 nodes **hourly** (1496, 1420) | 23, 24 | 22 to 43 of **8 760** | **46 to 103** | hours 535 to 594 |
| 1 730 nodes daily (500, 810) | 16, 23 | 1 to 8 (54 at the end) of 365 | 3 to 104 (195 at the end) | days 23, 24, 25 |

At hourly steps the whole year waits for *one spell of some 60 hours* in January (scarce, as shedding and high prices are among its worst limits; the weather itself I have not looked at); on the full grid for the same days. There the prices jump between a few and some thousand EUR/MWh with a small change of the capacities, and with them which lines and stores are at their limits.

A full step costs the same for every time step, needed or not. **So give the hard ones steps of their own:** after a full step take $W_t$, the part of $\hat V$ (§27.14) in time step $t$, which the step has computed anyway. If at most 3 % of the time steps hold 60 % of it, bring these and one neighbour on either side to their own centre, all other coordinates held: the same method, the same theorem (Theorem 123 holds for any part of the coordinates, with the rest as constants), a system of a few time steps in place of 8 760. Then the next full step. The answer is the same centre; only the way to it changes. No unit type, no place named. (Solving the hardest part of a nonlinear system first is known for flow problems as nonlinear elimination; for centres of linear programmes I have not seen it.)

*First look, 40 nodes daily, two ways* (`check_days.jl`, seen before the predictions below): 8 and 6 full steps fall to 5 and 5, with steps of their own worth 0.02 to 0.07 of a full one.

*Predictions (12:25, before the larger systems):* way 1102 from 14 to at most 8 full steps (65 %); six ways at 256 nodes to at most 0.7 of today's count (60 %); 1 730 nodes daily, three ways, to at most 0.65 (55 %), with own steps worth at most one full step a way (60 %); 40 nodes hourly to at most 0.8 (50 %).

**Outcome: not in this form** (12:31; stopped after the first ways, `check_days.jl`). An easy way at 256 nodes (701) goes from 7 to 25 full steps with one neighbour on either side, to 13 with three. With everything else held too early, a scarce day has to make do with the energy its stores happen to have; its prices go wrong and the full step has to undo them. My predictions were for the hard ways, which were not reached; I do not follow it up, as §34.10 uses the same fact without this danger.

## 34.10 Renew the helper matrices only where the matrix has changed
**The idea.** Keep every step of `curve` as it is: all coordinates, the equations of now, the same end. What makes a step dear on the full grid at hourly steps is not the solve but its *preparation*: the helper matrices of the solver (factors per time step, block and coarse energies), 3.5 s against 0.044 s an iteration. They only have to be *near* the matrix; the conjugate gradients take care of the rest. If all but some 60 hours hardly change from step to step, theirs can stay, and be carried over from the last way as well.

**Rule.** Let $D_j=\sum_ah_aA_{aj}^2$ be the diagonal of the matrix with the weights $h_a=p_a/s_a$ of now, $D_j^{old}$ that of the weights the helpers were made with. A time step is renewed when $|\log(D_j/D_j^{old})|>\log R$ at one of its coordinates. The helpers are then exact for a matrix of mixed weights, symmetric and positive like any other, so the solves stay what they are. One number $R$, no unit type, no size.
*Why the diagonal:* a limit whose weight changes a lot but that weighs little beside the others of its coordinates does not matter, and is not seen. *Weak point:* a slow direction (the level of a store shifted as a whole) hangs on small weights that the diagonal hides.
*Why it was given up before:* with whole sets of old helpers the weights change too much in a step (27 §27.13, review 21 P1). They do, in a few hours.

*First look, 40 nodes daily, two ways* (`check_partial.jl`, seen before the predictions; the first ways' helpers are those of the last centre):
| | steps | iterations | set-ups, in full ones |
|---|---|---|---|
| all renewed in every step | 7.0 | 68 | 7.0 |
| $R=1.5$ | 7.0 | 68 | 1.03 |
| $R=3$ | 7.0 | 74 | **0.02** |
| $R=10$ | 7.0 | 84 | 0.01 |

*Predictions for $R=3$ (12:31, before the larger systems):* the number of steps stays within 1 of today's in at least four ways of five (75 %). 256 nodes daily, six ways: set-ups worth at most 1.5 full ones a way in place of 11 (70 %), iterations at most 1.3 times (65 %). 40 nodes hourly: at most 1 in place of about 20 (70 %), iterations at most 1.4 times (60 %). 1 730 nodes daily: at most 3 in place of 24 (65 %), iterations at most 1.4 times (60 %).

**Outcome, helpers without a coarse space** (jobs 4212425; per way: steps, iterations, full set-ups):
| | all renewed | $R=1.5$ | $R=3$ | $R=10$ |
|---|---|---|---|---|
| 256 daily, mean of six | 10.8; 244; 10.8 | | 11.0; 298; 0.11 | |
| 1 730 daily, way 500 | 16; 535; 16 | 15; 517; 2.24 | 16; 572; 1.19 | 17; 979; 0.08 |
| 1 730 daily, way 813 | 26; 1 398; 26 | 29; 1 469; 5.27 | 26; 1 477; 2.34 | 32; 2 847; 0.36 |
| 1 730 daily, way 650 | 30; 2 210; 30 | 26; 2 096; 3.54 | 28; 2 832; 1.69 | 31; 3 771; 0.22 |
| **40 hourly**, way 1302 | 15; 933; 15 | 21; 1 729; 0.32 | 19; 1 592; 0.05 | 23; 1 928; 0.00 |
| **40 hourly**, way 1420 | 24; 1 804; 24 | 29; 3 233; 0.85 | 51; 6 129; 0.20 | not there in 60 |
| **40 hourly**, way 1350 | 22; 2 080; 22 | 21; 2 645; 0.79 | 25; 4 067; 0.08 | 36; 6 732; 0.03 |

*Predictions:* steps within 1 in four ways of five: wrong (8 of 12). 256 daily: both right. 1 730 daily: both right (iterations 1.07, 1.06, 1.28 times). 40 hourly: set-ups right, iterations wrong (1.7, 3.4, 2.0 times). **At daily steps it holds at every size, at hourly steps it does not**, for the reason named above as the weak point.

**Outcome in the form the card needs, with a coarse space** (13:21; step factors new in every step, energies of blocks and coarse vectors old; 16 zones, coarse space on both sides of the blocks, which stays symmetric with old energies; steps; iterations; full set-ups):
| | all renewed | $R=3$ |
|---|---|---|
| 256 daily, two pairs of ways | 11.5; 97 and 10.5; 144 | 12.0; 184; 0.31 and 10.5; 216; 0.15 |
| 1 730 daily, way 500 | 15; 333; 15 | 15; 375; 1.44 |
| 1 730 daily, way 813 | 29; 929; 29 | 28; 924; 2.70 |
| **40 hourly**, way 1302 | 10; 242; 10 | **not there in 60 steps**, 5 160 |
| the same, limits of the stores' levels always new | | not there in 60 steps, 3 215 |
| 40 hourly, form of the processor, $R=1.5$: ways 1302, 1420 | 10; 245 and 15; 408 | 17; 922 and 24; 1 359 |

**Decision: not built.** On the full grid at daily steps the set-ups would nearly vanish at no cost in iterations, but there a way takes 7 s anyway. At hourly steps, where it is needed, it fails. The limits of the levels are not the reason (they can be renewed for nothing, and it does not help). What is left as the reason: energy that stores pass among each other within a few hours costs almost nothing, a difference of large terms of many hours; there a factor of 3 somewhere in the weights is not a factor of 3 but of a hundred. A bound that would hold needs *every* weight within $R$, and in a step on the full grid every hour has some weight outside.
*What helps instead* (implementing session, 13:14): fewer coarse vectors for the way than for the rounds. 40 nodes hourly, five ways: 67 vectors 4.7 s, 57 4.3 s, 36 3.8 s, the same Newton steps, prices within 0.005 widths. Full size to come.
*Looked at again with the card's times* (30 December, 17:09; no new run): a set-up of 4.75 s is worth 74 iterations of 0.064 s on the full grid at hourly steps (H109). Way 1302 in the form of the processor, counted with these: 10 set-ups and 245 iterations are 63 s, 0.3 set-ups and 922 iterations about 60 s. Still no gain, and ways that do not arrive.
*Only the energies of the coarse vectors old, blocks and step factors new* (31 December, 00:49; on paper): saves 1.6 of the 4.75 s. But the solver's short form of an iteration is symmetric only with the coarse matrix of now; with an old one it needs a second product per iteration, half as dear again. With 9 iterations a step and half as many more for the old energies some 0.6 s of 5.3 are left as gain, at best 12 %. Not tried. *With correctors* (several solves per set-up) this way takes no fewer steps (27 §27.13). So for the way to the centre, 5 to 8 set-ups a step, I have no cheap improvement left.

## 34.11 What the held correction must know near zero
*30 December 2026, 12:54. After X63: every 20th step missed by 0.01 of a spread, in batteries and hydrogen.*

**Cause 1: the wrong ruler.** $y=u\,(s-s_c)$, the force the rounds add to that of the centre, is learned as a straight line in the sampler's coordinate $z$. For a capacity near zero $z\approx w\log(\kappa/w)$ runs to $-\infty$, while $y$ levels off: the rounds and the centre both see the volume $\kappa^T$ of its own hours, so $s-s_c\sim c/\kappa$, and $u\sim\kappa$. Measured, mean of $y$ (widths) by $\kappa/w$, X63's arm B:
| | <0.03 | 0.1 | 0.3 | 1 | 3 | 10 |
|---|---|---|---|---|---|---|
| batteries | −0.58 | −0.54 | −0.48 | −0.34 | −0.17 | −0.07 |
| hydrogen | −0.54 | −0.54 | −0.51 | −0.37 | −0.16 | −0.03 |

$\varphi=\log(1+\kappa/w)$ has both ends right: linear in $\kappa$ near zero, logarithmic far away.
**Cause 2: a damped slope.** The fixed 0.1 in the denominator makes every slope about a tenth too flat, for ever. The missing tenth is an error that goes with $\kappa$, the kind that shifts a sum.

**Test on records** (`check_learned_form.jl`): arm B measured every 5th step; keep every 4th (10th) measurement only, predict the prices in between, compare with those measured. Shift of the sums in spreads:
| | onshore | solar | offshore | gas | batteries | hydrogen | error of one force |
|---|---|---|---|---|---|---|---|
| $M=20$, as X63 | +0.04 | +0.07 | +0.01 | +0.05 | **−0.10** | **−0.08** | 0.084 |
| *measured in X63* | −0.02 | +0.04 | −0.01 | +0.05 | −0.111 | −0.105 | |
| weaker damping only | +0.03 | +0.05 | +0.01 | +0.05 | −0.04 | −0.01 | 0.083 |
| $\varphi$ only | +0.02 | +0.02 | +0.01 | +0.06 | −0.04 | −0.06 | 0.075 |
| **both** | +0.02 | +0.01 | 0.00 | +0.06 | **+0.02** | **0.00** | 0.074 |
| only the last measurement, no slope | +0.09 | +0.14 | +0.05 | +0.10 | −0.50 | −0.54 | 0.127 |
| $M=50$, as X63 | 0.00 | +0.03 | −0.01 | −0.01 | −0.17 | −0.20 | 0.089 |
| *measured in X63* | −0.05 | +0.02 | −0.02 | +0.03 | −0.09 | −0.16 | |
| $M=50$, **both** | −0.02 | −0.03 | −0.01 | −0.01 | +0.03 | −0.04 | 0.078 |

- The test finds what the runs showed, within 0.06 at $M=20$ and 0.09 at $M=50$, so it can rank forms. It sees the error as a function of the capacity itself only.
- *Leaving out the held rest* ($\hat d$ alone) has the smaller error of one force (0.058) but shifts solar by −0.16: the rest carries what the other capacities do. It stays.
- A second column ($1-e^{-\kappa/w}$ beside $\varphi$) gives no more. One is enough.
- The live test with fresh seeds: X64.

**At hourly steps** (13:00; the same test on H108, 40 nodes, both runs; rounds at the coin's steps, measurements at least $M$ steps apart kept):
| | onshore | solar | offshore | gas | batteries | hydrogen | error of one force |
|---|---|---|---|---|---|---|---|
| $M=20$, as X63 | 0.00 | +0.01 | 0.00 | +0.01 | −0.03 | −0.03 | 0.061 |
| $M=20$, both changes | 0.00 | 0.00 | 0.00 | +0.02 | −0.01 | −0.01 | 0.044 |
| $M=50$, both changes | −0.01 | −0.01 | −0.02 | +0.03 | 0.00 | −0.02 | 0.047 |

Better than at daily steps: a capacity step is shorter here ($\epsilon=0.1$ against 0.15), and the force of 8 760 hours is smoother. On the full grid a shift common to a kind counts 6.6 times as much as at 40 nodes: at most 0.13 for $M=20$ by this. Leaving out the rest $h$ shifts gas by +0.19: it is needed.

**Few measurements at the start** (13:14; `cold=true first=31 last=230`: $M=20$ from the first measurement on, none before; the 200 steps after it). A step with rounds costs 700 s on the full grid at hourly steps, 30 of them in a row 6 hours.
| | error of one force | batteries | hydrogen | gas | solar |
|---|---|---|---|---|---|
| 256 daily, 20 steps with rounds first | 0.080 | +0.02 | −0.02 | +0.04 | −0.04 |
| 256 daily, one | 0.082 | +0.02 | −0.03 | +0.04 | −0.04 |
| 256 daily, one, slope damped by $1/n$ more | 0.083 | −0.14 | −0.18 | +0.06 | −0.01 |
| 40 hourly, one | 0.049 | +0.04 | −0.03 | −0.10 | 0.00 |
| 40 hourly, one, damped by $1/n$ more | 0.055 | 0.00 | −0.03 | −0.11 | +0.01 |

So one step with rounds at the start is enough, and caution with the slope is harmful. (Ten measurements only; the shifts are good to about 0.05, gas less.)

## 34.12 A step without rounds need not reach the centre
*30 December 2026, 13:13. First step on the full grid at hourly steps (H109): the way takes 62 to 64 s, 11 Newton steps, of which 52 s are set-ups; the rounds of a step 677 to 722 s, at $M=20$ some 35 s a step. So the way is what is left.*

**The point.** The way ends when every limit has $s_ap_a=1$ and $s=u$ to 1 %. That is needed where rounds start from $x$. A step *without* rounds takes one thing from it: the price sums, at most a few thousand numbers. The tests of §34.10 show that these stand long before: after 6 of 10 and 8 of 15 steps at 40 nodes hourly, 12 of 15 and 20 of 29 on the full grid daily. The rest is spent on a few hard hours (§34.9), whose prices weigh nothing in the sums.
**The rule.** In a step without rounds end the way as soon as a Newton step changes the force by less than 0.02 widths (root mean square), 0.2 (largest) and 0.1 along the sum of every kind; go on from there in the next step, with the distances $s$ as they are (they may differ from $u(x)$; the method starts from outside anyway). A step with rounds goes all the way.
**Why no harm to the law:** whatever the ended way leaves out is part of what the rounds measure and the held correction gives back (§34.3), if it changes slowly. Its scatter is asked to be small. (*Corrected 31 December, [review 23](reviews/23_held_forces_pieces.md):* that is not all. The error of an ended way depends on the last move, so the force has no potential, and the part of the error $e$ that goes with the velocity heats by $E[e\cdot v]/\gamma$ in first order, at most 0.05 per capacity at the errors allowed. That H114 passed is evidence, not a proof.)
*Not possible: a single Newton step from the last centre* (linear response, no set-up at all): its force is off by 0.2 to 2.9 widths along the sum of a kind even for one step ahead (40 nodes daily).

*Seen before the predictions* (40 nodes daily, four ways in a row, `check_early_end.jl`): whole 5.5 steps, ended early 4.5; errors at most 0.021, 0.22, 0.08.
*Predictions* (13:13, job 4212903, no output seen): 40 nodes hourly: at least 35 % fewer Newton steps (60 %). 1 730 daily: 15 to 30 % fewer (55 %). 256 daily: 15 to 35 % (60 %). Error of the force at most 0.03 root mean square in at least nine ways of ten (75 %). What is left over does not pile up: the ways ended early do not get longer along the row (65 %).

*Outcome* (13:41; Newton steps, all ways finished so far; one run at 40 nodes hourly still goes on):

| | ways | whole | ended early | fewer | iterations |
|---|---|---|---|---|---|
| 40 nodes hourly | 7 | 98 | 56 | 43 % | 3 320 → 2 124 |
| 1 730 nodes daily | 5 | 128 | 104 | 19 % | 3 749 → 3 242 |
| 256 nodes daily | 12 | 123 | 101 | 18 % | 1 522 → 1 191 |

Error of the force at most 0.025 root mean square in 23 of 24 ways. All five predictions hold. **The exception:** way 1102 (256 nodes) ends with one capacity 7.5 widths off; it creeps, by less than 0.2 a step. *Safeguard, not checked:* a capacity also counts as unsettled while a limit that carries more than 1 % of its price sum has $s_ap_a$ more than 10 % from 1. My first advice (13:24, do not build) rested on that one way and is withdrawn: at hourly steps this is worth building. On the full grid hourly it is not measured.

*In a chain* (H114, built and judged by the implementing session with a stricter end: two small changes in a row and the safeguard; four seeds at 256 nodes daily, X64's rule; entered 14:36): **passes in all points**, sums within 0.045 spreads (solar), times 1.00 of the reference, no way given up, 0.46 s a step in place of 0.53. X65 may use it. *The solar shift* (−0.045 ± 0.011) *is no second sighting of H111's* (−0.069 ± 0.016): both arms are compared with the same four reference runs on the same seeds. It does not grow with the age of the held correction (−0.046 at $M=50$), so staleness is not the likely cause; unexplained, and small against the rule's 0.10.

## 34.13 Longer capacity steps at full size?
*30 December 2026, 13:20.* The time to an independent sample is a fixed length of way, so steps of 0.15 in place of 0.1 save a third of all steps, whatever a step costs. At 40 nodes hourly 0.12 stands and 0.15 runs away in the model law (stiffest frequency 35). At full size only 0.1 was looked at, though the law of the 224 products is far milder there: 13 for the direction that is treated (gas in common, $\rho=0.218$, so 2.8 left), the next at 5.9; a linear step stands up to $2/5.9=0.34$.
*Test:* the model law of H109 with 0.15, 0.2 and more, and with 6 and 24 treated directions (`check_large_eps.sbatch`, job 4213005). *Predictions* (13:20, no output seen): with one direction 0.15 stands (squared velocity at most 1.15 for 99 % of the capacities; 65 %) with a 90 % quantile of 19 to 24 steps in place of 31 (60 %); 0.2 does not (60 %); more directions change little (65 %).
**Outcome (13:24): 0.15 stands, 0.2 too, with the one direction treated today.**
| $\epsilon$ | directions | squared velocity: mean; 99 %; largest | times in steps: median; 90 % | slowest sum |
|---|---|---|---|---|
| 0.1 (H109) | 1 | 0.997; 1.06; 1.10 | 10; 31 | onshore wind 52 |
| **0.15** | 1 | 0.992; 1.06; 1.18 | 6; **21** | onshore wind 36 |
| 0.2 | 1 | 0.990; 1.08; 1.90 | 5; 16 | onshore wind 31 |
| 0.2 | 24 | 0.990; 1.08; 2.02 | 5; 16 | onshore wind 25 |
| 0.25 | 6 | 0.991; 1.31; 4.05 | 4; 12 | onshore wind 16 |
| 0.3 | 24 | 1.004; 1.78; 9.65 | 3; 10 | onshore wind 17 |

*Predictions:* 0.15 stands: right; 19 to 24 steps: right (21); 0.2 does not: wrong; more directions change little: right. The hot ones at 0.2 are three solar capacities, wide ones; the model law has the thin wall, the run the thick one (27 §27.17), which was made against just this.
*Why 40 nodes stand less than 1 730 (a reading, not tested):* there one direction (gas in common) has the frequency 35, here 13. The more places, the less a single common direction weighs beside each capacity's own law.
*Limits of this:* a model of the curvature at one centre. A longer step also makes the way to the next centre longer: at 256 nodes daily 13 Newton steps in place of 10 for twice the distance. Net gain of 0.15 over 0.1 perhaps 1.3 times.

## 34.14 What a held force does: its heat is its work
*30 December 2026, 21:11. Proposition with proof; checked in a model and on the four runs of X64. Used in the rule of H115 (X71).*

**Setting.** Coordinates $z$ and velocities $v$ in units of the widths, $n$ of them, target $\propto e^{-U(z)}$ times the normal law of $v$. The chain uses $-\nabla U(z)-G(z)+h$: a part $G=\nabla\varphi$ of the force is taken out and replaced by a value $h$ that stays the same for a time $H=M\epsilon$ and is then set anew, to $G$ of that moment, with or without noise. All parts used here are gradients: the price sums of a year (hourly, mixed, difference of the two) are slopes of its cost, a learned line belongs to one capacity each.

**Proposition 133.** Let the chain be stationary from one setting of $h$ to the next, $\Delta$ the change from one setting to the next. In continuous time:
1. $\sum\Delta h=h_\text{last}-h_\text{first}$: the mean change says nothing about the error.
2. $\displaystyle\gamma H\,\bigl(\overline{E|v|^2}-n\bigr)=E\bigl[h\cdot\Delta z\bigr]$, exactly, for any size of $G$ and with the noise in $h$; $\Delta z$ is the move while this $h$ was held. A constant in $h$ drops out.
3. If $G$ is small and $h=G(z)$ without noise, the right side is $-\tfrac12E[\Delta h\cdot\Delta z]$ to first order.

*Proof.* 1 is a telescoping sum. 2: $\tfrac{d}{dt}E\tfrac12|v|^2=-\tfrac{d}{dt}E(U+\varphi)(z)+E[h\cdot v]-\gamma(E|v|^2-n)$. Over one hold the left side and the first term give 0, as the law returns; $\int h\cdot v\,dt=h\cdot\Delta z$. $E\Delta z=0$, so a constant does nothing. 3: with $h_0=G(z_0)$, $E[h_0\cdot\Delta z]=E[z_H\cdot G(z_0)]-E[z_0\cdot G(z_0)]$; to first order the law is that of the unchanged chain, which run backwards is the same for positions, so $E[z_H\cdot G(z_0)]=E[z_0\cdot G(z_H)]$, and the four terms of $-\tfrac12E[\Delta h\cdot\Delta z]$ add up to the same. ∎

**What it means.**
- Only the part of $G$ that *follows* the capacities on the scale of a hold heats. One sum of stiffness $c$, a held restoring force of $\delta$ per width: $\overline{v^2}-1=\delta\,(1-\varrho_H)/(c\,\gamma H)$, $\varrho_H$ its correlation over a hold. For $H=2$, $\gamma=\tfrac12$: 0.65 to 1.4 $\delta$ for $c$ from 2.7 to 0.5; the variance rises by 1.0 to 2.0 $\delta$.
- **The heat is not the error of the law** (added 31 December, [review 23](reviews/23_held_forces_pieces.md)). For long holds the heat falls like $1/H$, but the held part no longer follows, and the variance of the sum stays wrong by $\delta/c$. So a longer hold always looks better in $v^2$ than it is: the variance is off by 1.4 times the heat at $M=20$, $\epsilon=0.1$, by 2 to 5 times at $M=50$. *What to report:* with $w=E[h\cdot\Delta z]$ the heat is $w/\gamma H$ and the **spread** $w\,(1+\frac1{\gamma H})$, from the balance of $E[z\cdot v]$; in linear models 0.9 to 1.6 times the true excess of $c\operatorname{Var}z-1$.
- **Noise that is new at every measurement heats too:** with standard deviation $\sigma$, $\overline{v^2}-1=\sigma^2(1-\varrho_H)/(c\,\gamma H)$, like a part that follows with $\delta=\sigma^2$. (*Withdrawn:* "a held part that varies by itself does next to nothing, at most +0.02". That number was the difference to a chain that the same outside force had already heated by 0.16.)
- The *total* is exact. For one direction $u$, $E[(u\cdot h)(u\cdot\Delta z)]$ is the heat put into it; coupled directions pass it on (model with two capacities: total 0.057 for 0.057, 0.114 for 0.108, single ones not).
- For the mean over all capacities it is measured far more sharply than $v^2$ itself, since $h$ and $\Delta z$ are known at every setting; for a single sum it is not.

| check (`check_held_heat.py`, one sum, $M=20$, $\epsilon=0.1$) | measured | by 3 |
|---|---|---|
| $c=0.5$, $\delta=0.03$; 0.1; −0.1 | +0.038; +0.145; −0.104 | +0.040; +0.152; −0.107 |
| $c=0.8$, the same | +0.035; +0.134; −0.094 | +0.036; +0.137; −0.097 |
| $c=2.7$, the same | +0.019; +0.071; −0.051 | +0.019; +0.073; −0.050 |

**On the runs of X64** (256 nodes daily, $M=20$, four seeds; `check_held_work.jl`, which builds $h$ up again with the sampler's own code, equal to the saved one to $10^{-13}$): the correction held there gives **−0.0012 ± 0.0001** per capacity, a slight cooling. The verdict's direct measurement was −0.0024 less the reference, single runs being known to 0.003. Into the sums of the kinds at most 0.010, all within 1.7 errors. Single solar capacities are cooled most, −0.0046 ± 0.0003; whether this is a part of solar's shift found there (−0.069 ± 0.016) is open: the sign fits (less spread in $z$ lowers the mean of $\kappa$, which is convex in $z$), the size was not worked out.

**On the runs of H115** (40 nodes hourly, four pairs each against rounds in every step): N, corrections held for 20 steps, −0.0018 ± 0.0004 from the held values, −0.0022 measured; X, with the mixed year held as well, +0.0014 and +0.0022.

**The runs judged again by the spread** (31 December, 09:03; `check_held_work.jl`, which until then took the work along the sum of the *coordinates* and $v^2$ along the sum of the *capacities*; both are now along the latter). What the held value adds to the variance of a kind's sum / of single capacities, relative, largest of the six kinds:

| | sums | single |
|---|---|---|
| 40 nodes hourly, $M=20$ (H115 N, four runs) | batteries −0.038 ± 0.013 | solar −0.012 |
| 40 nodes hourly, $M=50$ (H116 E, four runs) | gas −0.018 ± 0.010 | solar −0.022 |
| 256 nodes daily, $M=20$ (H111 D, four) | solar −0.054 ± 0.011 | solar −0.012 |
| 256 nodes daily, $M=50$ (H111 E, two) | solar −0.089 ± 0.042 | solar −0.015 |
| 1 730 nodes hourly, $M=20$ (H112, first count) | offshore wind −0.10 ± 0.04, solar +0.02 ± 0.08, both starts together; gas −0.5 ± 0.5, open | hydrogen −0.018 |

So the conclusions of X64, X71 and X75 stand: standard deviations of the sums are off by at most about 5 % up to 256 nodes. Most signs are negative: the law is rather a little too narrow than too wide (an exception: solar at 40 nodes, $M=20$, +0.025 ± 0.006).

*Limits:* continuous time (the scheme adds terms of order $\epsilon^2$ to small numbers); the cheap force must have a potential that does not change in time, which the learned line and ended ways meet only nearly; says how much the velocities are heated, the shift of the means follows only through a model of the law.

## 34.15 What an error of the price means in the law, and limits in those terms
*31 December, 10:15; the user's question: the accuracy limits look arbitrary; "Getting the scarce, price and capacity setting weeks right is important, getting the precise law is not." They were: they came from what the runs can resolve. Not refereed.*

$U(\kappa)=\beta_kK\kappa-r\log Z(\kappa)$; its force is $-\beta_k(K_i-\varrho_i(\kappa))$, $\varrho_i$ the price sum (rent) of capacity $i$.

**Prop. 137.** *(a) If the price sum used is $\varrho_i+e_i$ with constant $e$, the chain samples exactly the law of the same model with the capital costs $K-e$. (b) If $e$ depends on $\kappa$ and $\beta_ke$ is a gradient $\nabla\varphi$, it samples $\rho\,e^{\varphi}$. (c) What fluctuates apart from $\kappa$ adds to $v^2$ along a direction its power at the chain's frequency over $2\gamma$; a factor $1+a$ there is the law at the temperature $(1+a)/\beta_k$ in that direction.*
*Proof.* (a), (b): the force is that of the potential with $K-e$, or of $U-\varphi$. (c) is §34.3 for a small slow force. $\square$

So the natural unit of an error is **per cent of the capital cost**. One spread of the present limits, full grid (H112's first count, both starts):

| | sum, its spread | one spread of force = capital cost | old limit 0.25 spreads |
|---|---|---|---|
| gas | 74.5 GW, 0.3 to 0.4 | 2.8 to 3.9 % | 0.7 to 1.0 % |
| batteries | 86 GW, 0.7 to 0.9 | 1.2 to 1.4 % | 0.3 % |
| hydrogen | 4.5 GW, 0.1 | 1.7 to 2.1 % | 0.4 to 0.5 % |
| solar, onshore wind | 468, 174 GW; 2.6, 1.1 | 0.5 to 0.6 % | 0.1 to 0.2 % |

Costs are not known that well. **Limits from now on** (agreed with the user, 31 December; H112 keeps those it began with, these are reported beside them):
1. *Prices:* the mean error of every kind at most **2 % of its capital cost**.
2. *Temperature:* the variance of every kind's sum within **30 %**.
3. *Weeks:* the **income by week** of every kind as with exact rounds: the same weeks set the prices, with like shares. The first two are means over states and would hide an error that sits in the scarce week, where all odd gas values of H112 come from.

**What the lower demand buys.** The rounds are needed: the centre alone gives gas 17 % of its capital cost too much, batteries 29 %, hydrogen 94 %. But what they add is a smooth function of the capacities. Learned from measurements that stand apart, and then renewed rarely, it is good enough (`scripts/check_frozen_line.jl`; error of the learned line against later measurements it had not seen, per cent of the capital cost, root mean square and largest of the runs):

| 8 measurements 50 steps apart, then one in 200 steps | gas | batteries | hydrogen | solar | wind |
|---|---|---|---|---|---|
| 40 nodes hourly (H116, 4 runs) | 1.7, **2.5** | 0.6, 0.7 | 0.3, 0.4 | 0.1, 0.2 | 0.1, 0.2 |
| 256 nodes daily (H111, 2 runs) | 0.3, 0.4 | 0.5, 0.5 | 0.2, 0.3 | 0.1, 0.1 | 0.1, 0.1 |

Learned from the first 20 steps in a row, which see almost one state, it is worse: up to 3.5 % for gas and 4.5 % for hydrogen. On the full grid 1 500 steps would take about 22 hours in place of 49 (38 s a step, 27 minutes a measurement). The test is X80.

## 34.16 Where the centre is wrong: one unit per limit and hour, whatever the price
*31 December 2026, 11:55, from the first income by week on the full grid (step 813, side check from the centre). Not refereed.*

**One hour alone.** Output $x\in[0,\kappa]$, density $e^{-cx}$, $y=c\kappa$ ($y\ll0$: scarce, $y\gg0$: idle). Income of the limit $x\le\kappa$, that is $\kappa$ times its price: exact $g(y)=\frac{y}{e^y-1}$, at the plain centre $m(y)=\frac{\kappa}{\kappa-x_c}$ with $-y+\frac{\kappa}{x_c}-\frac{\kappa}{\kappa-x_c}=0$.

**Lemma 138.** *$D=m-g$ is even in $y$, is 1 at $y=0$ and tends to 1 for $|y|\to\infty$.*
*Proof.* Turning $x$ into $\kappa-x$ changes $y$ to $-y$ and the limit into the bound at 0. At the centre the two prices differ by $y$, so $m(-y)=m(y)+y$; and $g(-y)=g(y)+y$. At 0: $2-1$. For $y\to\infty$: $x_c\to0$, $m\to1$, $g\to0$. $\square$
*Between* (computed, $|y|\le100$): $1\le D\le1.162$, the most at $|y|=4.3$.

So the centre pays every limit about one unit per hour too much, in scarce hours as in idle ones. In a scarce hour the true income is hundreds of units, and the centre is right to a per cent; in an ordinary one it is below one unit, and the centre is wrong by a multiple.

**Seen on the full grid** (one state, 1 721 units of each kind but wind; per unit and hour):

| | surplus of the centre: mean, least to most over the weeks | true income: least to most over the weeks | centre/rounds in week 4 | elsewhere | part of the surplus outside week 4 |
|---|---|---|---|---|---|
| gas | 1.25, 0.83 to 9.8 | 0.014 to 567 | 1.02 | 2.08 | 0.85 |
| battery | 3.2, 2.3 to 4.2 | 2.4 to 61 | 1.07 | 1.34 | 0.97 |
| hydrogen | 3.5, 2.3 to 4.7 | 0.3 to 18 | 1.13 | 4.19 | 0.99 |
| solar | 3.0, 1.0 to 7.7 | 16 to 126 | 1.02 | 1.07 | 0.99 |

Between ordinary weeks the true income of gas differs by orders of magnitude, the surplus hardly. Batteries and hydrogen have about three times as much as gas; if that is their number of limits (charging, discharging, level) it fits, not checked. *What the lemma does not give:* gas in week 4 has 9.8, not 1. There the hours and units hang together.

**What follows.**
1. *The cheap centre already knows the scarce week,* its price to 2 % for gas here. (**Corrected 12:50:** in this one state. At 40 nodes the centre pays gas in the dearest week 16 % too much in the mean, see below. It names the right week everywhere.) What the rounds add belongs almost wholly to the ordinary weeks.
2. *Why a line learned from a few measurements can do:* a surplus of a constant number of units is a constant force on $\log\kappa$. The line has to learn only what is left, the change of the surplus from state to state.
3. *If gas still misses in X80,* the missing part should sit in the scarce weeks. Then exact rounds are needed there only: a window of the few dearest weeks, named by the centre, its ends held (as in [38](38_pieces.md) §38.4b), the rest by the line. Three weeks are a seventeenth of the year. Not to be built before X80 says so.
4. Weights that are the leverages instead of 1 ([29](29_price_function.md)) take the surplus away in the one hour (at most 0.03 left, computed). That was no saving against three exact rounds; against 100 rounds it could be one. In reserve: it costs some ten more solves in *every* step, the line nothing.

**Seen at 40 nodes hourly, 12:50** (H118's arm R, four runs, 112 measured states, `scripts/check_surplus_states.jl`; predictions in X80):

| gas, per unit and hour | |
|---|---|
| surplus outside the three dearest weeks of a state | 1.01 in the middle, 0.94 to 1.18 for nine weeks in ten |
| centre/rounds in the dearest week | 1.16 in the mean, 1.47 at most; the same week in all states |
| part of the surplus outside the dearest week | 0.62 (least 0.20) |
| part of the variance between states that sits in the three dearest weeks | **all of it** |

So Lemma 138 describes the ordinary weeks of gas well, and all that its correction has to learn sits in three weeks. The other kinds have 94 to 98 % of their surplus outside the dearest week.

*Why the scarce week is better on the full grid (a guess, to be tested).* Let $n$ units share one demand $d$ with the reserve $S=\sum\kappa_i-d$, at equal running costs. The distances to the limits fill a simplex, so the exact price of a limit is $(n-1)/S$, the centre's $n/S$. The surplus is $\kappa_i/S$ per unit, large when the reserve is small, but only the part $1/(n-1)$ of the income. More units that share a scarcity, less error. *Prediction for H112's counted measurements:* gas, centre/rounds in the dearest week at most 1.06 in the mean (65 %).

**First counted measurements of H112, 17:35** (five of each start; full grid, 1 721 gas units). Ordinary weeks as the lemma says: 1.04 units per unit and hour, 0.95 to 1.09. *But in the dearest week the centre pays gas 10 % too much from E68 and 11 % from big* (at most 14 %), not at most 6 % as predicted above; the one state of the first side check (2 %) was a lucky one. So many units that share a scarcity help little against the 40 nodes (16 %), and the guess of the simplex does not explain it. The part of the surplus outside the dearest week is 0.66 and 0.59, as at 40 nodes. Both starts name the same week in all states. The prediction is to be judged at the end of the count; it will hardly come true.

**One number per kind.** If the surplus is a constant income, the correction needs hardly any learning. Tried on records (`scripts/check_constant_income.jl`), learned from few measurements, judged after step 480; error of the mean price in % of the capital cost, root mean square over the runs; *single*: error of single capacities in widths. The forms were chosen on the 40 nodes, the 256 nodes were looked at afterwards; only "sums held" was made after both.

| | gas | batteries | hydrogen | solar | onshore | offshore | single |
|---|---|---|---|---|---|---|---|
| **40 nodes hourly,** 10 measurements 50 steps apart: line with slopes (today's) | 2.0 | 0.6 | 0.3 | 0.1 | 0.1 | 0.1 | 0.026 |
| the same, sums held | 1.9 | 0.2 | 0.2 | 0.1 | 0.1 | 0.2 | 0.025 |
| constant income per capacity, from *one* measurement | 1.5 | 0.2 | 0.5 | 0.2 | 0.1 | 0.5 | 0.168 |
| first 20 steps in a row: line | 3.0 | 2.2 | 3.5 | 0.3 | 0.2 | 0.3 | 0.081 |
| the same, **sums held** | 2.5 | 0.5 | 0.5 | 0.2 | 0.1 | 1.1 | 0.072 |
| **256 nodes daily,** 10 measurements 50 steps apart: line | 0.5 | 0.4 | 0.3 | 0.2 | 0.1 | 0.1 | 0.017 |
| the same, sums held | 0.5 | 0.0 | 0.1 | 0.1 | 0.0 | 0.2 | 0.016 |
| constant income per capacity, from *one* measurement | 1.2 | 0.1 | 0.1 | 0.2 | 0.0 | 0.1 | 0.668 |
| first 20 steps in a row: line | 1.7 | 0.6 | 4.2 | 0.7 | 0.2 | 0.4 | 0.088 |
| the same, **sums held** | 0.8 | 0.1 | 0.1 | 0.4 | 0.0 | 1.1 | 0.080 |

*Sums held:* the line shares the correction out among the capacities; then all prices of a kind are shifted alike, so that the income of the kind differs from the centre's by a constant, its mean over the measurements. The kinds are the carriers as the model names them, no rule knows one of them.
- *The sum of a kind is known after one measurement,* but for gas, whose scarce weeks vary.
- *Single capacities need the line.* A constant income per capacity is wrong for wind and solar once a capacity has moved by a factor. Offshore wind is the one kind whose sum gets worse from the first 20 steps (0.3 and 0.4 to 1.1).
- *What it buys:* the measurements at a distance are no longer needed for the sums. For one year at full size that is little (some 3 of 22 hours, estimated). For ten years it is more: every year needs corrections of its own, and one or two measurements each might do.
- *Exactness:* a constant income $-c_a$ of a kind is the force of $-c_a\log\sum_a\kappa_i$, a gradient (Prop. 137 (b)). The line's sharing out is not one exactly, today as with this.
- *Looking back only:* these are errors of prices on ways that other corrections have driven. A run of its own has to show it, not before X80 is judged.

## 34.17 Taking a known error of the price out again
*1 January 2027, 10:12. Not refereed.*

By Prop. 137 (a) a chain with the constant error $e$ in its price samples the law with the capital costs $K-e$. So nothing is lost: **with weights $\propto\exp(-\beta_k\,e\cdot\kappa)$ on its states the means are those of the right costs,** exactly for a constant $e$, to first order for the mean of a changing one. The number of states that count falls by the factor $e^{-\delta^2}$, $\delta$ the shift in spreads. *On the full grid* (H112, 541 and 501 counted steps; `scripts/check_reweight_bias.jl`): the batteries' price is used 0.21 and 0.22 % of their capital cost too high on average over a hold (the last column of `check_residual_sign.jl`). Taken out, their sum moves by −0.16 and −0.20 spreads, that is −0.15 and −0.22 % of their capacity, every other kind by at most 0.06 spreads; 98 and 96 % of the steps count.
