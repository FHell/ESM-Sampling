# 25. Two chains with the same random numbers

2026-12-24. Status: measurements on toys (`scripts/check_coupling.py`, `check_coupled_kink.py`, `check_memory_bound.py`, up to 10 min), one formula, and one short proposition (25, read by nobody else). No theorem on the speed.

## In short
- Two chains of the Gaussian rounds (22) that start far apart and use **the same random numbers** approach each other in **every** coordinate: flows, units, levels. On the toy networks their distance falls by $e$ in 30 to 50 rounds at $\alpha=0.8$, for 24, 96 and 384 steps alike.
- That is a stronger statement than relaxation times of chosen observables, needs no statistics, and costs two short runs. **Recommended as a standard test of the real system.**
- What disturbs it are refusals: if only one of the two draws is accepted the chains separate again. So $k$ should be a little larger for this test, and the solves refined (22 §22.10): most refusals in the first runs were round-off.
- **The same pairs give the memory of every quantity** (§25.6, Prop. 25): the correlation over $t$ rounds is the mean of $\Delta_0\Delta_t$ over that of $\Delta_0^2$, $\Delta$ the difference of the chains, whether they meet or not. One pair of 200 rounds gives the mean relaxation time of all coordinates within 3 to 12 %.
- **Not every exact move suits the test** (§25.5, added later): on the real system the random pairs in time between the rounds kept the chains apart; on toys the kink of the form without burning does. There the distance stops falling although nothing is slow.

## 25.1 The test
System and rounds as in 22 §22.4, one shift of each store's level per round. Starts: centres of two opposite tilts of the cost. In each round both chains use the same $t$ (normal scores), the same noise, the same number for the test and for the shifts. Distance: difference over the spread of the coordinate, root mean square over all coordinates; 1.4 would be two independent states.

| nodes, steps, $E$ | $k$, $\alpha$ | coordinates | round 10 | 30 | 100 | 200 | falls by $e$ in |
|---|---|---|---|---|---|---|---|
| 16, 24, 6 | 32, 0.8 | 1 224 | 0.83 | 0.28 | 0.08 | 0.03 | 40, separated once |
| 16, 96, 20 | 32, 0.8 | 4 896 | 1.0 | 0.28 | 0.019 | 0.0008 | 44 |
| the same, scarce gas | 32, 0.8 | 4 896 | 0.37 | 0.12 | 0.004 | 0.0002 | 29 |
| 16, 384, 60 | 36, 0.8 | 19 584 | 0.80 | 0.29 | 0.032 | 0.006 | 51 |
| 49, 48, 12, scarce gas | 34, 0.8 | 7 584 | 0.13 | 0.05 | 0.05 | 0.0006 | 44 |
| 100, 48, 12, solves refined | 36, 0.8 | 15 552 | 0.71 | 0.36 | 0.29 | 0.009 | 30, separated once |
| 16, 384, 60, solves refined | 36, 0.8 | 19 584 | 0.76 | 0.27 | 0.032 | 0.11 | 30, separated once |
| 16, 48, 12, scarce, 100 times colder, refined | 32, 0.8 | 2 448 | 6.0 | 0.38 | 0.018 | 0.091 | 45, separated once |
| 16, 96, 20 | 32, 0.9 | 4 896 | 0.85 | 0.38 | 0.13 | 0.49 | 57, separated |
| 16, 96, 20 | 32, **0** | 4 896 | 3.7 | 1.9 | 0.61 | 0.25 | 113 |

- **No growth with the number of steps** that one run each could show (40, 44, 51 while $k$ rises from 32 to 36).
- The largest single difference is about 10 times the mean one and falls as fast. No coordinate is left behind.
- The reflections make it 2.5 times faster.
- The *late* rate says how long a state is remembered; the early fall, within 10 rounds from 3 to 1, is the arrival.
- *At 100 nodes and at colder temperatures* the first runs separated again and again, with 85 to 88 % accepted. The cause was round-off in the solves. Refined, 99 to 100 % are accepted, and the chains meet at temperatures up to 100 times colder. At 1 000 times colder (0.95 accepted) they still separate too often.
- *Skipping walls* ([26](26_skipping_walls.md)) speeds up the sampler but not this test: chains that choose different walls move apart a little, and the distance stays at 0.01 to 0.06. Use all walls for the test.

## 25.2 What it proves and what not
If two chains, one of them started in equilibrium, meet with probability $1-\delta$ within $R$ rounds, the other is within $\delta$ of equilibrium in total variation. "Meet" must be exact; to get from a small distance to zero, draw the last Gaussian step from a maximal coupling, possible once the difference is of the order of one standard deviation *in total*, $|x-x'|_M\lesssim1$. For $n$ coordinates that needs $\frac12\ln n$ more times the rounds in the last column: 4 times at 5 000 coordinates, 10 times at $6\cdot10^8$. So by this route an independent state costs $O(\log n)$ rounds, if the rate stays.
*Limits:* one pair of runs per row, two starts, not "all starts".

## 25.3 Uses
1. **The real system** (E61): two runs of 300 rounds with the same random numbers from both starts, distances of all coordinates every 10 rounds. Which coordinates are the last to meet names the slow direction, without guessing observables. The random numbers must be drawn also when they are not needed.
2. **Many short runs in parallel.** With exact meeting, pairs of coupled chains give estimates *without* any error from the start (Jacob, O'Leary, Atchadé 2020). Then a run of 10 000 rounds may be replaced by many short ones on many GPUs. That is worth more here than elsewhere, because a single round is a long sequence of solves.
3. A capacity or weather change can be tested the same way: how long until a chain started from the followed state meets one that has been there all along?

## 25.4 The derivative of a round
For $\alpha=0$, fixed $t,\xi$, and as long as both draws are accepted: if $x$ moves by $\delta$, the new state moves by
$$\delta y=M^{-1}\sum_ak\rho_a^2\,\theta_a\,(a_a\cdot\delta)\,a_a,\qquad\theta_a=\frac{2s_a-1-\xi_a/\sqrt k}{t_a},\quad s_a=\rho_au_a(y).$$
*Proof.* $y$ solves $\sum_a\rho_a\big[k(1-\rho_au_a(y))+\sqrt k\,\xi_a\big]a_a=c$. Differentiate with $\delta\rho_a=-\rho_a\frac{a_a\cdot\delta}{u_a(x)}=-\rho_a^2\frac{a_a\cdot\delta}{t_a}$. $\square$

So $\delta y$ is an average of $\delta$ in the metric $M$ with one factor $\theta_a$ per limit, all within $O(k^{-1/2})$ of 1. **A round contracts by averaging many factors near 1.** A proof of contraction needs the mean of $\log|\delta y|$ to be below that of $\log|\delta|$ by some $\frac{\text{const}}k$, uniformly in the polytope. For general polytopes that must fail at $b=0$ (08, Theorem 9 for line draws; not shown for these rounds). For the dispatch it is the measured fact above. *Open.*

## 25.5 Why the chains of the real system did not meet
E62 (real 40 nodes × 365, form without burning): the distance falls to 0.3 and stays there; hydrogen, pumped storage and batteries remain, large reservoirs meet first. Two possible causes on toys, neither of them slow mixing; **the main cause was a third one, see the outcome below.**

**1. The kink.** Without burning the density has a factor $e^{a|d|}$, $a>0$, per store and step, $d$ the change of the level. It is drawn as a wall on the side of the *present* sign of $d$ (22 §22.8). If one chain charges and the other releases, equal numbers put the two walls on opposite sides. The factor is not log-concave, so nothing makes such a pair approach. One store, level limits, prices random from step to step, $k=34$, no refusals (`scripts/check_coupled_kink.py`):

| steps | $a$ | distance after 30 | 100 | 300 | 600 rounds | median at the end | opposite signs |
|---|---|---|---|---|---|---|---|
| 12 | 0 | 0.23 | 0.008 | $2\cdot10^{-7}$ | $10^{-14}$ | 0 | 0 |
| 48 | 0 | 0.24 | 0.013 | $2\cdot10^{-7}$ | $10^{-14}$ | 0 | 0 |
| 48 | 1 | 1.0 | 0.69 | 0.66 | 0.65 | 0.08 | 11 % |
| 48 | 3 | 1.8 | 1.5 | 1.1 | 1.0 | 0.12 | 20 % |
| 48 | 6 | 1.3 | 1.4 | 1.4 | 1.3 | 0.24 | 37 % |

Large reservoirs have no pump and no kink. In the real pairs the signs are opposite in 12 % of the steps, 31 to 33 % among the largest differences, 7 to 8 % in the smaller half (measuring session). In the toy the contrast is much sharper (74 % and more against 0 to 3 %), so the kink is not shown to be the only cause there. *The test that decides:* the same pairs in the form that can burn, which has no kink.

**2. One-sided refusals.** Each throws the distance back to 0.6 to 1.0. If one comes every $g$ rounds and the distance falls by $e$ in $\tau$, it cannot get below about $0.8\,e^{-g/\tau}$: 0.4 to 0.7 at $g=14$, $\tau=20$ to 70. To reach 0.1 they must be rarer than one in $2\tau$ to $3\tau$ rounds. At $k=40$ they came from round-off, not from limits.

**Outcome (H44, 2026-12-24, 15:10): neither is the main cause.** With exact solves refusals are rare, and the distance still stops, at 0.20 in the form that can burn (no kink) and 0.245 without burning. My prediction (below 0.1 within 300 rounds in the burning form, 70 %) has failed. The measuring session found the cause: **the $T$ random pairs in time per store** between the rounds. Without them after round 150 the distance falls from 0.20 to 0.04 by round 330, the median to $4\cdot10^{-4}$. An exact draw on an interval copies the difference at its tightest limit to all coordinates of its direction, so it can enlarge the largest difference, while the Gaussian draw averages differences. I could not reproduce the effect: $T/4$ stretches of levels per store on the networks of §25.1, and up to $4T$ on the single store above, do not stop the chains; the real pairs also touch release, gas and dump at both ends. Pairs are not needed for the theorem and hardly for the rounds (22 §22.4), so leave them out. **Formal test (H46, 2026-12-24): without the pairs the chains of the real 40 nodes × 365 meet** in the form that can burn: both pairs, root mean square 0.004 and 0.012, every single coordinate within 0.16 and 0.41 of its spread, below 0.1 after 210 and 230 rounds. The rule of X15 is met. Without burning a small rest stays (0.04, largest 1.6 and 1.7), without any refusal: the kink of point 1, as in the toy but much smaller.

*Also seen:* on a single interval chains with equal numbers meet fastest at $\alpha=0.7$ (after 100 rounds a median distance of $10^{-6}$, at 0.85 $10^{-4}$, at 0.95 0.08). For this test $\alpha=0.7$ is the better choice.

## 25.6 The memory of every quantity from pairs of chains
(Added 2026-12-24.) The pairs say more than whether chains meet.

**Proposition 25.** *Let a chain be $Z_{t+1}=\Phi(Z_t,\omega_{t+1})$, $\omega_t$ independent and identically distributed, with equilibrium $\pi$. Start $X_0,Y_0$ in equilibrium, independent of each other and of the random numbers $\omega$, and give both the same $\omega$. For any $f$ with finite variance let $\Delta_t=f(X_t)-f(Y_t)$. Then*
$$\mathbb E\,\Delta_0\Delta_t=2\,\mathrm{Cov}\big(f(X_0),f(X_t)\big),\qquad |\mathrm{corr}_f(t)|\le\Big(\frac{\mathbb E\Delta_t^2}{\mathbb E\Delta_0^2}\Big)^{1/2}.$$

*Proof.* $Y_t$ is a function of $Y_0$ and $\omega$, hence independent of $X_0$: $\mathbb Ef(X_0)f(Y_t)=(\mathbb E_\pi f)^2$, and the same with $X,Y$ exchanged. Multiply out. The second part is Cauchy–Schwarz. $\square$

- **The equality needs no meeting.** It holds whatever keeps the chains apart: refusals, the kink, random pairs in time, walls left out. It only gets noisier. The bound does need that they approach.
- **One curve bounds all.** The distance of §25.1, divided by its starting value 1.4, bounds the correlations of the coordinates in the mean square. So the plateau of 0.04 in H46 without burning is a good result: a typical coordinate has a correlation of at most 0.03 after 500 rounds. The plateau of 0.25 with pairs already said "at most 0.18". (A reading, not a strict bound: those chains started from tilted states, not from equilibrium.)
- *Conditions:* independent starting states from equilibrium, for example states of two long runs, far enough apart in time. $f$ a function of the state; not a quantity computed with the random numbers of the round, such as a price sum (it shares $\omega_1$ with the other chain). The common $t$ at the start is allowed, since $t$ is independent of the state. The random numbers must not depend on the states: no couplings that choose them to make the chains meet.
- *Known?* Bounds on the distance to equilibrium from chains with a time shift: Biswas, Jacob, Vanetti 2019 ([1905.09971](https://arxiv.org/abs/1905.09971)), Biswas and Mackey ([2112.03152](https://arxiv.org/abs/2112.03152)); variances of averages from chains that *meet*: Douc, Jacob, Lee, Vats ([2206.05691](https://arxiv.org/abs/2206.05691)) (abstracts read). The equality above is elementary; one search did not find it.

**Test** (`scripts/check_memory_bound.py`, 16 nodes × 24, 24 pairs of 200 rounds, against a chain of 8 000 rounds):

| round | 1 | 2 | 5 | 10 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|---|---|---|
| mean correlation of all 1 224 coordinates, measured | 0.866 | 0.716 | 0.338 | 0.135 | 0.054 | 0.023 | 0.002 | 0.001 |
| from the pairs, equality | 0.874 | 0.725 | 0.331 | 0.124 | 0.053 | 0.020 | 0.003 | 0.000 |
| from the pairs, bound (rms) | 0.93 | 0.84 | 0.59 | 0.41 | 0.25 | 0.15 | 0.07 | 0.01 |

- The noise of the equality **dies out with the distance**, because $\Delta_t\to0$. A long chain has a floor (0.02 to 0.03 per coordinate here), which is why its $\tau$ needs a window and has errors of 25 to 50 %. The same agreement at 96 steps, with scarce gas, and at 49 nodes. With walls left out the distance stops at 0.2, and the equality still falls to 0.000.
- The bound is loose: 2 to 4 times $\tau$.
- **One pair is enough for the mean over many coordinates**, and the larger the system the better. Mean $\tau$ of all coordinates, and the scatter from one pair of 200 to 250 rounds to the next:

| nodes × steps (stores of 6 steps, all walls) | 16 × 24 | 49 × 24 | 100 × 24 | 16 × 96 | 16 × 384 |
|---|---|---|---|---|---|
| mean $\tau$ | 11.0 | 14.5 | 14.2 | 15.3 | 18.5 |
| scatter of one pair | 1.3 | 1.7 | 1.1 | 0.4 | 0.5 |
| with walls left out | 10.9 | | | 13.2 | 14.7 |

- With stores that grow with the horizon (20 and 60 steps at 96 and 384): 12.4, 12.7. Without reflections ($\alpha=0$, 16 × 96) 95 instead of 15.
- *Not better than a long run:* for a single quantity one pair gives one noisy number; the contrast of the half years needs some 20 pairs. The slowest hundredth of the coordinates also needs many pairs (31, 69, 135 at 24, 96, 384 steps with 24, 12, 6 pairs; it grows, how much of that is noise I cannot say).
- **Use:** growth with the size of the system, for each kind of coordinate, from a few hundred rounds instead of 7 000, with errors of a few per cent instead of a quarter: X20 in [NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md).
