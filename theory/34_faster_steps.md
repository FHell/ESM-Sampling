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
