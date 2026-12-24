# 19. What the solvers teach the sampler

2026-12-24. The project owner: *"Is there more we can do from the theory side in the meantime? Does the ESM solver work you cite above inspire additional approaches to our sampler?"* (the solvers of [16](16_optimiser.md) §16.4: PIPS-IPM++, BELTISTOS, PDLP).

## In short
- **Yes. An interior-point solver never moves one variable at a time: one linear solve moves the whole system.** Since [18](18_reach.md) such a solve is cheap for us. The sampler's counterpart is one *Hamiltonian trajectory for all coordinates per round*, instead of a pass of single draws. It is exact, and simpler than in general polytopes, because the round's matrix depends on the Gamma variables only.
- **It removes the problem of far followers** (18, E53, E56): no direction is ever drawn along, so nothing costs $N$ per store. The price is a number of solves per round that grows like $n^{1/4}$: 11 to 33 for $10^4$ to $10^6$ limits at $k=8$.
- **On a toy grid of one step it works:** 90 to 96 % accepted, 10 to 40 rounds to an independent sample from 16 to 1 024 nodes, the same means as plain line draws. No stores, no time, no voltage law in this test.
- At 256 nodes it will probably not beat the line draws with followers anywhere on a CPU; the gain is expected above, and on GPUs. Test proposed: X11.
- Other ideas, in §19.4: starting states from one solve (useful now), capacities as linking variables, cuts as a cheap model of the capacity score.

## 19.1 The move
Round of 08 §8.3: draw $r_a\sim\mathrm{Gamma}(k,\text{rate }u_a(x))$, then $x$ from $\pi_r\propto e^{-U_r}$, $U_r=c\cdot x+\sum_a(r_au_a-k\log u_a)$ ($b=0$). $M=\sum_a\frac{r_a^2}k\,a_aa_a^\top$ is the curvature of $U_r$ where $u_a=k/r_a$. Second step now:
1. draw a velocity $q\sim N(0,\hat M^{-1})$, with $\hat M=M$ or any other positive matrix computed from $r$;
2. $L$ leapfrog steps $q\leftarrow q-\frac h2\hat M^{-1}\nabla U_r,\ x\leftarrow x+hq,\ q\leftarrow q-\frac h2\hat M^{-1}\nabla U_r$; $h\approx\frac\pi{2L}$, randomised by ±20 %;
3. accept with probability $\min(1,e^{-\Delta(U_r+\frac12q^\top\hat Mq)})$; a path that leaves a limit is refused.

**Proposition 18.** *(1) $\pi$ is exactly invariant, for every $k$, $L$, $h$ and every $\hat M(r)>0$. (2) If $M/p\le\hat M\le KM$, then wherever $|u_a-k/r_a|\le\theta k/r_a$ for all $a$, the squared frequencies of the motion lie in $\big[\frac1{K(1+\theta)^2},\frac p{(1-\theta)^2}\big]$.*

*Proof.* (1) $r$ is drawn from its conditional law. Given $r$, $\hat M$ is constant along the path, so leapfrog is reversible and keeps volume, and the test makes $\pi_r$ invariant. (2) The Hessian is $\sum_ak\,a_aa_a^\top/u_a^2$, between $(1+\theta)^{-2}M$ and $(1-\theta)^{-2}M$; divide by $\hat M$. $\square$

- **Why simpler than Riemannian HMC** (Kook et al. 2022): there the metric depends on $x$, which needs implicit steps and determinants. Here the Gamma variables hold it fixed.
- **With $\hat M=M$** every frequency is near 1, whatever the grid, the prices and the temperature. That is the affine invariance of the interior-point method.
- **With the matrix of 18 §18.1** ($\hat M$: exact steps, one chain per store node; $K,p$ from single steps) a solve costs one iteration instead of up to 45. The price is at most $\sqrt{Kp}$ times more steps: 7, 19, 9 at 40, 76, 256 nodes by the largest $K_t$, $p_t$. No factorisation of the year is left.
- The extra moves that $b=0$ needs, shift of each store's level and random pairs of steps, stay as line draws. They cost $O(T\log T)$ per store.

## 19.2 How many steps
*Known:* for $n$ independent coordinates the step must shrink like $n^{-1/4}$, best at an acceptance of 0.65 (Beskos et al. [1001.4460](https://arxiv.org/abs/1001.4460)). For strongly log-concave laws with smooth enough potential, $\tilde O(n^{1/4})$ gradients from a warm start (Chen, Gatmiry [2304.04724](https://arxiv.org/abs/2304.04724); abstracts read). *Ours,* $n$ independent limits, by quadrature:

| steps per trajectory at acceptance 0.65 | $n=10^3$ | $10^4$ | $10^5$ | $10^6$ | $10^7$ | $10^8$ |
|---|---|---|---|---|---|---|
| $k=4$ | 22 | 42 | 69 | 129 | 242 | – |
| $k=8$ | 7 | 11 | 20 | 33 | 61 | 101 |
| $k=16$ and 32 | 5 | 9 | 15 | 29 | 47 | 89 |

- **$k=8$, not 4.** At $k=4$ the error does not decide but the walls: a rare limit is so close that the path crosses it. (For single draws $k=4$ is best, 17 §17.4.)
- 40 nodes × 365 steps are of the order of $10^5$ limits, 256 × 365 $10^6$, 1 000 × 8 760 $10^8$.
- *A variant that does not pay:* the Gaussian part of $\pi_r$ can be rotated exactly and only the rest kicked. At $k=8$ no gain (29 instead of 33 at $10^6$), at $k=32$ half the steps; but large $k$ costs rounds.

## 19.3 Toy grid
One step, random square grid, flows, gas, dump and shed, hard limits, flat density, $\hat M=M$, $k=8$ (`scripts/check_hmc.py grid`). $\tau$ in rounds from batch means, each good to about a third.

| nodes, coordinates | grids | steps | accepted | cost | gas | dump | left–right balance |
|---|---|---|---|---|---|---|---|
| 16, 56 | 1 | 8 | 0.95 | 14 | 15 | 15 | 14 |
| 64, 240 | 1 | 8 | 0.90 | 12 | 16 | 16 | 25 |
| 256, 992 | 2 | 12 | 0.92, 0.91 | 18, 19 | 17, 12 | 17, 12 | 20, 42 |
| 1 024, 4 032 | 2 | 16 | 0.90, 0.91 | 13, 32 | 15, 26 | 15, 27 | 36, 31 |

(16 nodes: mean over eight chains; otherwise one chain per grid, 30 000, 14 000 and 2 800 rounds.)
- The balance slows down by about 2 over a factor 64 in size, or not at all; this test cannot tell. Same picture as for line draws (E52), so it belongs to the rounds, not to the move.
- **The law is right:** at 16 nodes 6 chains of plain line draws for the flat density, without rounds, give a mean cost of 8 727.79 ± 0.12 and gas of 0.9377 ± 0.0010; 8 chains of trajectories 8 727.82 ± 0.06 and 0.9384 ± 0.0004.
- At $k=4$ only 54 to 63 % are accepted with 12 to 16 steps, in as many rounds.
- *Limits of the test:* my own random grids, not those of E52; no time, no stores, no voltage law; starts at the interior-point centre, so nothing about arrival.

**Cost, estimated and not measured.** Line draws with followers anywhere: $N_sNT\log T$ per pass, 0.45 s at 40 nodes × 365 and 2 to 8 s at 256 (E53, H35). A trajectory at 256 × 365: some 30 steps times up to 9, each one solve of $2\cdot10^7$ to $2\cdot10^8$ operations: seconds to tens of seconds on one core. So equal at best at 256 nodes. From there the draws grow like $N^2$, the trajectory like $N^{1.25}$, times $T^{1.25}$ in time against $T\log T$. **In $T$ that is outside the scaling rule** (linear up to logarithms), by a factor 2.2 from 365 to 8 760 steps. Two ways to repair it: accept window by window in time, all other steps held, so that the count follows the window and not the year (the joint moves then need shifted windows); or drop the test and bound the local error (Chen, Cheng, Niles-Weed, Weare [2408.13115](https://arxiv.org/abs/2408.13115)). Neither is worked out.
On a GPU the steps of time are solved in one batch and all limits evaluated at once; line draws are sequential along the stores.

**Smaller variant.** Short-reach draws (E53, E56) are slow only in a few far exchanges: gas, dump, pumped storage. A trajectory in a subspace $x+By$, $B(r)$ the few common responses per region of 18 §18.2, mass $B^\top MB$, supplies just those. The number of steps follows the dimension of $y$, not $n$. This would be the alternative to the far moments of 18 §18.3 if E56 fails, and is easier to build.

## 19.4 The other ideas, ranked

| | from the solvers | for the sampler | use | chance (guess) |
|---|---|---|---|---|
| 1 | Newton step for everything at once | the trajectory above | far followers without $N^2$; GPU | 45 % faster at 256 nodes, 65 % at 1 000 |
| 2 | central path, warm start | **starting states**: one interior-point solve for the year at the sampler's temperature, or independent draws plus one solve (reviews/03); now 45 iterations per Newton step | arrival. With the new rounds this is less urgent: both far starts arrive within about 100 rounds up to 256 nodes. It matters at 1 000 nodes and hourly steps | 70 % |
| 3 | linking variables on the border (PIPS-IPM++) | **capacities as further coordinates of the trajectory**, the whole dispatch following; one solve per capacity or iterated. One temperature only (12 §12.4) | no capacity step with a noisy score, no lag; competes with the Langevin step | 40 % |
| 4 | Benders cuts | every solve gives a tangent to the convex free energy over the capacities; many tangents are a cheap model of it. The capacity step uses the model's slope and samples only the difference | less noise in the score; useful when capacities are revisited | 35 % |
| 5 | presolve | leave out limits that provably never bind | constant factor | sure, small |
| 6 | first-order splitting (PDLP) | split Gibbs samplers: only products with the matrix | rate depends on the condition number, which is what everything here avoids | 10 % |

What the solvers do *not* offer: blocks in time with a small border as in PIPS-IPM++ save nothing over our chains per store node; the chains are the same elimination, already linear in $T$.

## 19.5 What theory can do now
1. **One store, prices given, $b=0$: prove problem A there** (HANDOVER §4.A), with the shift and the random pairs and at most a logarithm of $T$. E55 has since given the target: the worst of 67 linear functions has $C\le5.5$ up to 4 096 steps, flattening. *My recommendation:* the one step that turns "measured" into "proved" for the density the project keeps, and it needs no new data.
2. **Prop. 18 as a theorem of mixing:** replace step 2 of Theorem 8 by the trajectory. With $k\ge C\log m$ the curvature stays within a constant of $M$, and the known $n^{1/4}$ results should apply after rescaling by $M$. Expected: $\tilde O(n^{1/4})$ solves per independent sample for $b>0$, instead of $\tilde O(n)$ draws. Probably the easiest complete theorem on this list, but for the density with the factor only.
3. **$K_t$ with followers anywhere, bounded in $N$** (HANDOVER §4.C): decides the bound of the solver and of $\hat M$.
4. **Theorem 8 with an average instead of a maximum over the limits** (§4.B): explains why $k=4$ to 8 is enough.

**Outcome of items 1 and 2** (2026-12-24, the list is unchanged). *Item 2 is proved* ([20](20_trajectory_theorem.md), Theorem 14), and its inner step also covers $b=0$. *Item 1 as stated is false* ([21](21_one_store.md) §21.4: no constant serves all prices, uniform pairs fail if few steps are free). With Gamma variables on fewer limits it is proved for a constant price and free ends (Theorem 15), computed for other prices, open for the cyclic year. Both refereed ([reviews/05](reviews/05_proof_check.md)).
