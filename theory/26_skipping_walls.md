# 26. Walls that are implied need no variable

2026-12-24. Status: Props. 22 and 23 proved here, refereed and correct after small repairs, all made below ([reviews/08](reviews/08_skipping_long_steps.md)). No human has read them. Exactness and gain tested on toys (`scripts/check_walls.py`, `check_gauss_network.py … thin=`).

## In short
- The rounds of [22](22_gaussian_rounds.md) had one weak spot: the walls of a store's level, empty and full, are drawn **anew for every step**, although neighbouring steps say nearly the same. All those variables together hold the level in place, more so the longer the year. Shifts and segments had to repair that, store by store.
- **Cure:** draw the variables one after another and leave out every wall that those drawn so far already imply. The round stays exact for *every* such rule (Prop. 22), and never becomes slower in the sense given there. The matrix keeps its pattern, no new move is needed.
- **Effect:** 1 to 5 % of the walls keep a variable. The difference between the half years, the slowest quantity left, falls from 905 to 16 rounds (one store of 20 steps, 256 steps, flat price), from 105 to 13 with strong regular price cycles, and from 30 to 56 down to 12 to 18 on the networks. **There it was the only quantity that seemed to grow with the length of the year; now it does not.**
- For a store whose pattern is fixed up to a common shift the number of rounds is bounded **without $T$** (Prop. 23); with all walls it is at least of the order of $T$ when the store hardly moves.
- *Limits:* only for $b=0$. Useful for stores of more than about three steps of full power, so at daily steps for reservoirs and hydrogen, not for batteries; at hourly steps for nearly all. Not tried on the real system.

## 26.1 The rule
A *rule* names, from the pairs $(a_1,\rho_{a_1}),\dots,(a_i,\rho_{a_i})$ drawn so far, the next limit $a_{i+1}$ or says stop. It names each limit at most once, and $V$ is the set it named. The round:
1. draw $\rho_a=t_a/u_a(x)$, $t_a\sim g$, for $a\in V$ only, following the rule;
2. the Gaussian of 22 §22.2 with the limits in $V$ only (if they do not hold every direction, that is if $M$ is singular, the round is refused; the rule of §26.2 keeps at least one wall per store, so this does not happen there);
3. accept with $w_V=1_P\prod_{a\in V}(1-e^{-2k\rho_au_a})$: **all** limits are checked, those outside $V$ as plain conditions.

**Proposition 22.** *Let $b=0$.*
1. *For every rule the round leaves $\pi$ invariant, also with reflections: the $t_a$ of limits outside $V$ are simply kept.*
2. *With exact draws of $x$ given $(\rho_a)_{a\in V}$ and $\alpha=0$: the integrated autocorrelation time $\tau_f$ of **every** function $f$ is no longer than with variables for all limits, and the rate of the slowest function no worse.*

*Proof.* (1) The probability of drawing $V$ and $\rho_V$ from $x$ is $\prod_{a\in V}u_ag(\rho_au_a)$ on the set of $\rho_V$ on which the rule names $V$, and that set does not depend on $x$. At $b=0$, $u_ag(\rho_au_a)=\frac1{c_g}\rho_a^{-1}e^{-k(1-\rho_au_a)^2/2}(1-e^{-2k\rho_au_a})$. So $x$ given $(V,\rho_V)$ has the density Gaussian times $w_V$, and step 3 is the Metropolis test. The $t_a$ outside $V$ are independent of $(x,\rho_V)$, and $(x,\rho_V)\mapsto(x,t_V)$ is one to one. (2) Draw $\rho$ for all limits and let the rule read from it. Then $(V,\rho_V)$ is a function of $\rho$, so $\mathbb E\,\mathrm{Var}(f|V,\rho_V)\ge\mathbb E\,\mathrm{Var}(f|\rho)$ for every $f$. These are the Dirichlet forms of the two rounds, both reversible and positive operators; a larger form means a larger gap and a smaller $\tau_f$ (Peskun, Tierney). $\square$

- *Not claimed:* that the correlation of a given $f$ at every distance is smaller. That holds for one round and for the sum over all distances, not for each (for positive operators $A\le B$ does not give $A^2\le B^2$).

- What decides must be $\rho$, never $x$. Looking at the state would make the way back differ from the way there.
- For $b>0$ the skipped limits leave a factor $u_a^b$ behind. That must then go into the test.
- *Known?* Two searches found nothing. Related in spirit: Firefly Monte Carlo (Maclaurin and Adams, 1403.5693), a variable per datum that says whether the datum is looked at.

## 26.2 Which walls are implied?
From the two power limits of a step one knows the change of the level: for $|d|\le1$ and $\hat d$ the mean of $1-\frac1{\rho_+}$ and $\frac1{\rho_-}-1$ weighted with $\rho_\pm^2$, the error is $v^{1/2}\approx\big(k(\rho_+^2+\rho_-^2)\big)^{-1/2}$, at most $\frac1{\sqrt{2k}}$ of full power. A wall variable gives the level itself within $\hat u/\sqrt{k_w}$. So:

*Go through the steps of the year from coarse to fine (a random start, then halves, quarters, …). A wall at step $t$ is skipped if some wall at step $s$ that has a variable gives*
$$\hat u_s+\sum_{r=s}^{t-1}\hat d_r>z\Big(\frac{\hat u_s^2}{k_w}+\sum_{r=s}^{t-1}v_r\Big)^{1/2}.$$

- The full wall serves as witness for the empty one and the other way round.
- **How far does one wall reach?** $n$ steps with $\frac n{2k}\approx u^2\big(\frac1{z^2}-\frac1{k_w}\big)$, so $n\sim u^2$: as many steps as the level needs to wander its distance from the wall. That is the memory of the store at a flat price ($0.3E^2$, [24](24_memory.md)). So a stretch as long as the memory carries a bounded number of variables, and what they reveal of the level no longer adds up. (An argument, not a proof.)
- $z$ only decides how often a draw is refused: 5 to 5.5 here, 6 to 7 at $10^9$ limits. $k_w$ must be clearly larger than $z^2$, e.g. 50; that costs nothing, since so few are left.
- **Two corrections are needed for long stores:** $\hat d$ is biased towards 0 by up to 2.6 % of full power ($k=34$), which adds up over hundreds of steps, and $1/t$ has the mean 1.05 to 1.07. Both are functions of one variable, tabulated beforehand (`moments`). Without them 0.45 were accepted with stores of 768 steps, with them 0.98.
- *With loss, inflow and spill* the same with the step's own change: known inflow added, loss as a factor, spill estimated from its limit.
- **Cost and GPU:** $\log_2T$ passes over the levels of the tree, in each the nearest walls with a variable to the left and right as witnesses, all stores at once. No change in the pattern of $M$: skipped walls get $\rho=0$. (The test scripts compare with all witnesses in a plain loop.)

## 26.3 A bound without $T$
**Proposition 23.** *One store whose levels are $e_t=s+h_t$, $h$ known, $s$ uniform. With the rule above ($v=0$, $z<\sqrt{k_w}$) the standard deviation of every function contracts per exact round by $\frac{CJ}{1+CJ}$, $C$ depending on $z$ and $k_w$ only: neither on $T$, nor on $E$, nor on $h$. ($k_w$ is the parameter $k$ of the law from which the walls' $t$ are drawn, and $J=J(k_w)$.)*

*Proof.* Lower walls: $u_t=s+h_t$, $\min h=0$. If $t$ gets a variable after $r$, then $\frac{u_r}{t_r}+h_t-h_r\le\frac z{\sqrt{k_w}}\frac{u_r}{t_r}$, so $u_t\le q_ru_r$ with $q_r=1-\big(1-\frac z{\sqrt{k_w}}\big)\frac1{t_r}<1$. The $t_r$ are independent of all that came before. So the distances with a variable fall at least like a product of independent factors $q<1$, and the expected number of them in $[y,2y)$ is at most a constant $C'$. Summed over $y=s,2s,4s,\dots$: $\mathbb E\sum_{V}u_t^{-2}\le\frac43C's^{-2}$. The same above, with $s'=w-s$, $w$ the length of the range of $s$. So the variables reveal at most $\frac43C'J\,(s^{-2}+s'^{-2})$ about $s$ (Fisher information, as in Theorem 16 (2)). And $\mathrm{Var}f\le4\,\mathbb E\min(s,s')^2f'^2\le8\,\mathbb E\frac{f'^2}{s^{-2}+s'^{-2}}$, from Hardy's inequality on each half. Insert as in Theorem 16 (2): $C=\frac{32}3C'$. $\square$

*Computed by the referee:* $s^2\,\mathbb E\sum_Vu^{-2}$ lies between 0.8 and 3.7 for $T=64$ to 16 384, flat, ramp and random-walk $h$, without growth in $T$.

With a variable for every wall at least of the order of $T$ rounds are needed, *if a fixed share of the steps has distances to the walls comparable to $w$* (a stiff store that hardly moves; $h\equiv0$ is the extreme). Then the law of $s$ given $\rho$ is log-concave times a Gaussian, so $\mathrm{Var}(s|\rho)\le1/(k\sum_a\rho_a^2)$ (Brascamp–Lieb), and the gap is at most $\mathbb E\mathrm{Var}(s|\rho)/\mathrm{Var}s=O(1/(kT))$. If only one step comes near each wall and $w\ll E$, more steps add little. This matches the bound $c_*\ge1.4\,T$ of 11 §11.2, which was the reason why the present density needed the shift.

## 26.4 Tests
**One store** (`check_walls.py`, 8 chains, $k=30$, $k_w=50$, $z=5$, $\alpha=0.9$; $\tau$ in rounds):

| $E$, $T$, price | | walls with a variable | mean level | one level | half years |
|---|---|---|---|---|---|
| 10, 64, flat | all walls | 1 | 342 | 213 | 75 |
| | skipping | 0.052 | 72 | 46 | 18 |
| 20, 256, flat | all | 1 | 1 077 | 618 | 331 |
| | skipping | 0.015 | 108 | 73 | 27 |
| 20, 256, flat, with one shift per round | all | 1 | 2 | 71 | **905** |
| | skipping | 0.015 | 1 | 6 | **16** |
| 60, 256, flat, with shift | all | 1 | 1 | 1 | 68 |
| | skipping | 0.006 | 1 | 1 | **8** |
| 12, 256, 6 up and 6 down at force 5, with shift | all | 1 | 6 | 9 | 105 |
| | skipping | 0.020 | 2 | 3 | **13** |

- The shift is still worth having: without it the mean level takes 70 to 110 rounds, as one coordinate with two walls does. The segments and pairs are no longer needed.
- *Exactness:* mean and mean square agree with quadrature at $E=3$, $T=8$ and $E=10$, $T=64$ (largest deviation 2 standard errors, relative error 0.2 % at $T=8$), also with a loose rule ($z=2$).

**Networks** (`check_gauss_network.py`, as in 22 §22.4, one shift per store and round, $\alpha=0.8$, 1 200 to 4 000 rounds, one run each). $\tau$ of the half years / the same times left–right:

| nodes, steps, $E$ | all walls | skipping | walls with a variable |
|---|---|---|---|
| 16, 24, 6 | 14 / 19 | 19 / 16 | 0.094 |
| 16, 96, 20 | 31 / 26 | **12 / 9** | 0.023 |
| 16, 384, 60 | 56 / 48 | **13 / 11** | 0.005 |
| 49, 48, 12 | 29 / 28 | 26 / 18 | 0.046 |
| 100, 48, 12 | 34 / 31 | **17 / 15** | 0.043 |
| 16, 96, 20, scarce gas | 49 / 48 | **16 / 16** | 0.020 |
| 49, 48, 12, scarce gas | 30 / 29 | **13 / 14** | 0.039 |
| 9, 768, 128, scarce gas | 36 / 36 | 18 / 18 | 0.002 |

- Cost, gas and left–right as before (4 to 30 rounds). Accepted 0.98 to 0.99 in both.
- *Exactness on a network* (16 nodes, 24 steps; 7 seeds of 60 000 rounds for each of three arms: all walls, $z=5$, $z=2.5$): six observables, largest deviation 0.9 combined standard errors; half years 378 ± 10, 386 ± 11, 389 ± 7.
- In the test with the same random numbers ([25](25_same_numbers.md)) skipping is a disadvantage: once two chains choose different walls, they move apart a little. Their distance stays at 0.01 to 0.06. For that test use all walls.

## 26.5 Where else?
The rule is not tied to stores. A limit is worth skipping when many limits say the same about a slow direction.
1. *Capacities as coordinates* (23 §23.5): the limit "capacity ≥ output" in idle hours is implied by one busy hour.
2. *Lines in series:* along a line of nodes the flow is to space what the level is to time. A line far from its limit between two others is implied.
3. *In general:* limits whose slack is large against its own uncertainty in the Gaussian made from the others. That needs variances from a factor. Not tried.

## 26.6 Circulations: slow for the same reason, another cure
On the real 40 nodes the flows over DC links relax slowly (median 38 to 72 rounds, E63), although they stay far from their limits. A circulation through a link and back through $n$ parallel lines changes no cost and is held by $2(n+1)$ limits of similar room, each with a variable of its own in every round. **What counts is their number, not how near they are.** One circulation, $k=34$, $\alpha=0.85$, lines with twice the room of the link:

| parallel lines | 0 | 1 | 3 | 6 | 12 |
|---|---|---|---|---|---|
| $\tau$, rounds | 10 | 15 | 24 | 38 | 64 |

Here no limit implies another, so leaving out variables does not help: a fixed list of limits that a pilot run never came near (exact, Prop. 22) gains 10 to 25 %. **One exact draw does it:** after the round, for every link and step, a draw along link $+1$, lines by the voltage law, injections held. No solve, all steps side by side, one table links × lines. (`scripts/check_links.py`, one step, $k=26$ to 28, $\alpha=0.85$.)

| | links, median $\tau$ | line flows | gas | accepted |
|---|---|---|---|---|
| 16 nodes, 24 lines, 3 links: rounds alone | 26 | 25 | 5.0 | 0.999 |
| with the draw | **1.1** | **1.2** | 5.0 | 1.000 |
| 36 nodes, 60 lines, 6 links, wide lines | 28 | 31 | 4.6 | 0.999 |
| with the draw | **1.9** | **2.2** | 4.6 | 0.999 |
| the same, lines half as wide | 21 | 15 | 4.6 | 1.000 |
| with the draw | 8.2 | 8.1 | 4.6 | 0.999 |

- Costs of the dispatch do not feel these flows, so they matter only once lines or links have free capacities.
- *Keep $t$, not $\rho$:* after an exact move between rounds the variables are $\rho=t/u$ with the *same* $t$, which is independent of the state. Keeping $\rho$ gives a wrong chain and refuses nine of ten rounds.
- $O(TN_\text{links}N_\text{lines})$ operations per round: with 10 000 steps, 2 000 links and 15 000 lines $3\cdot10^{11}$, below a second on a GPU; less if the table is cut off where the flows are negligible.

## 26.7 Open
*2026-12-25:* a bound on the rounds with this rule for the whole system, counting every limit by how often the rule names it: [31](31_crowding.md) §31.11 (exact second step; refereed). *How often a round is refused:* bounded in 31 §31.12, Prop. 49, in the order $\ln m$ only and if the corrected estimates have Gaussian tails. *At 3-hour steps $z=5$ is too small* (H68: a limit left out is missed in 7 % of the rounds, nearly always a battery's): take $z=6$, $k_w=72$ there, and add $2\ln$ of the factor to $z^2$ for more limits (31 §31.12).

How often a round is refused when walls are skipped has no bound (Theorem 16 (3) covers rounds with all variables only); on toys 1 to 2 %. A bound for a store whose path is not fixed: the heuristic of §26.2 says $c_*$ is bounded independently of $E$ and $T$. Together with Theorem 21 (24) only a window would have to be treated.
