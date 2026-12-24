# 25. Two chains with the same random numbers

2026-12-24. Status: measurements on toys (`scripts/check_coupling.py`, up to 100 s) and one formula. No theorem.

## In short
- Two chains of the Gaussian rounds (22) that start far apart and use **the same random numbers** approach each other in **every** coordinate: flows, units, levels. On the toy networks their distance falls by $e$ in 30 to 50 rounds at $\alpha=0.8$, for 24, 96 and 384 steps alike.
- That is a stronger statement than relaxation times of chosen observables, needs no statistics, and costs two short runs. **Recommended as a standard test of the real system.**
- What disturbs it are refusals: if only one of the two draws is accepted the chains separate again. So $k$ should be a little larger for this test, and the solves refined (22 §22.10): most refusals in the first runs were round-off.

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
