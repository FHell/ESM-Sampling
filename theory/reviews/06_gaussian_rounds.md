# Review 6: check of Theorem 16 and note 22

2026-12-24, by a referee without part in the work. Note 22 as of commit 08c8efe. The note grew while I worked (commit 3c6f0a7: network over time, §22.8); those additions are not refereed.

## Verdicts

| result | verdict | decisive point |
|---|---|---|
| Theorem 16, part 1 (exact for every $k,b,j$) | **correct** | re-derived; identity on a triangle to $10^{-14}$; quadrature at $k=2$ |
| part 2, $b>0$ | **correct** | the norm falls by $\frac J{J+b}$, the variance even by its square |
| part 2, $b=0$ | **correct with $c_*$, false with the $C$ of the conjecture** | HANDOVER §4.A has two constants (problem 2) |
| part 3 (shells) | **correct**, three small additions | no hidden dependence on $n$; on $m$ and $B$ only through the logarithm (problem 6) |
| Number of solves for $b>0$ | **correct** from a warm start, with exact solves | $k\ge c_0\log(mBR/\delta)$ is needed (problem 6) |
| Estimate of refusals, "$k\approx20$ at $10^5$ limits, 40 at $10^9$" | **false** | too small by a factor of order $k^{1+b}$; at these $k$ nothing is accepted (problem 1) |
| Chebyshev with $\hat M$ | accuracy **correct**; "exact" is lost; 50 solves is too few | problem 3, with an exact repair |
| Reflections, also with refusals and with other moves between | **correct**, keeping $t$ is valid | $x$ and $t$ are independent at stationarity |
| Rate for Gaussian pairs | **correct** as an asymptotic rate | rightly called an analogy for our law |
| Tables of §22.4 | grid: reproduced; **store: two of the statements do not hold** | problem 4 |
| Comparison of the methods | **not like for like** | problem 5 |
| §22.5 | partly does not follow | problem 7 |
| Script | **does what the note says**, for $b=0$ only | table for $g$ and its cut-offs harmless |
| New? | I did not find the construction | relatives below |

## Problems, most serious first

**1. The estimate of the refusals is false, and so are the values of $k$.** The note counts $m\,e^{-k/2}/\sqrt{2\pi k}$ refusals, the tail of a Gaussian at 0. But $g$ has the factor $t^{-1-b}$, which is of order $k^{1+b}$ where it matters, at $t\sim\frac1k$. Its own table contradicts the formula: 1 984 limits at $k=24$ give $10^{-3}$ by the formula, 4 % in the run.
*By quadrature,* one pressed limit, seen over formula: 70, 117, 220 at $k=16,24,40$ for $b=0$; 1 067, 2 954, 9 569 for $b=1$. That is 4 to 6 times $k^{1+b}$.
*On the grids* ($b=0$, script unchanged) $1-e^{-q}$ with $q=0.66\,m\sqrt k\,e^{-k/2}$ fits:

| limits, $k$ | 112, 16 | 112, 20 | 112, 24 | 1 984, 24 | 8 064, 20 | 8 064, 24 | 8 064, 28 |
|---|---|---|---|---|---|---|---|
| refused | 0.098 | 0.015 | 0.0023 | 0.041 | 0.63 | 0.18 | 0.022 |
| fit | 0.094 | 0.015 | 0.0022 | 0.039 | 0.66 | 0.15 | 0.023 |
| the note's formula | 0.004 | 0.0005 | 0.00006 | 0.001 | 0.03 | 0.004 | 0.0005 |

So $k=20$ at $10^5$ limits means $q=13$, and $k=40$ at $10^9$ means $q=9$: practically no move is accepted.
*Repair:* $q\approx c\,m\,k^{b+1/2}e^{-k/2}$, $c=0.66$ on these grids for $b=0$ (not measured on grids for $b>0$). For $b=0$ and $q=0.1$ to 0.3: $k=28$ to 30 at $10^5$ limits, **47 to 49 at $10^9$**. $J$ grows by a fifth, at $10^5$ by a half. The theorem is not affected (powers of $k$ are absorbed).
*Consequence for X13:* choose $k$ by this formula. With $b$ near 1 also take $j=2$, not 1: at $b=0.95$, $j=1$, $k=16$ a fifth of all $t$ lies below 0.1.

**2. For $b=0$ the constant is $c_*$, not $C$.** HANDOVER §4.A uses $c_*$ for the plain inequality $\mathrm{Var}f\le c_*\mathbb E\nabla f^\top G^{-1}\nabla f$, and $C$ for the conjecture *with* shifts and pairs. The proof needs the first. It is known not to be bounded: $1.40\,T$ for the shift of a stiff store (11 §11.2). With the $C$ of the conjecture the statement is false for the rounds alone, and the same holds for "$\sqrt{CJ}$, not $CJ$" in §22.3.
*Repair:* write $c_*$, and say in "In short" that for the present density with stores the theorem gives **no** bounded number of rounds. For rounds *together with* shifts, pairs or segments the note has no statement. The simplest argument loses a factor of the number of extra moves; I have no better one.

**3. The cheap matrix.**
- *No longer exact.* A truncated iteration draws from a Gaussian with another mean and covariance. The test with $w$ alone does not see that, so every round has an error $\delta$, and errors add up over the rounds. "Exact for every choice of parameters" holds for exact solves only.
- *Repair, exact at any accuracy* (Gilavert, Moussaoui, Idier 2015, [1409.0606](https://arxiv.org/abs/1409.0606), extended here to $\alpha>0$ and to $w$). With $M=k\sum\rho_a^2a_aa_a^\top$, $h=M\hat x$ and $\kappa=\frac{1+\alpha}{1-\alpha}$: draw $u\sim N(Mx,\kappa M)$; let $f(\rho,u)$ be *any* approximate solution of $(1+\frac1\kappa)Mf=2(h+\frac u\kappa)$, $r$ its residual (left minus right side); $y=f-x$; accept with
$$\min\Big(1,\ e^{\frac12(x-y)\cdot r}\,\frac{w(y)}{w(x)}\Big).$$
  Given $(\rho,u)$ the move $x\to f-x$ is its own inverse, so this is exact. For $r=0$ it is the round of §22.3 with this $\alpha$ (formula, mean and covariance checked on random matrices). Conjugate gradients are then allowed too, as long as the start of the iteration does not use $x$. The accuracy decides only the acceptance; two products with $M$ are added (for $u$ and $r$).
- *The count.* 45 is what conjugate gradients needed. Chebyshev iteration needs what the bound says: 68 at 256 nodes and 137 at 76 nodes (18 §18.1, for $10^{-6}$), and it must know the interval $[1/K,p]$. With the test above one may keep conjugate gradients and the 45.

**4. The table for one store.**
- *The last column measures the segments, not the Gaussian rounds.* The same segments **without any round** do as well ($k=24$, $\alpha=0.8$; $\tau$ of mean level, middle level, half years; good to a third):

| $E$, $T$ | segments and rounds (20 000 rounds) | segments alone (40 000) |
|---|---|---|
| 10, 64 | 23, 16, 17 | 17, 10, 11 |
| 10, 256 | 3, 6, 6 | 3, 5, 4 |
| 20, 256 | 22, 16, 16 | 32, 20, 13 |

  So the table shows that the two can be combined, not that rounds help the levels. On a network a segment changes the balance at both of its ends and needs followers there; "no directions" does not hold for these moves, and their cost is in no table.
- *Without segments the values are too small, because the chains were too short.* The estimator needs batches much longer than $\tau$. $E=20$, $T=256$, $\alpha=0.97$: 84, 51, 74 from 2 000 rounds, **1 275, 1 096, 616 from 30 000**, against "216 to 343" in the note. At $\alpha=0.9$: 930, 712, 436. $E=10$: 235, 126, 127 at $T=64$ and 254, 233, 300 at $T=256$ ($\alpha=0.9$); 336, 238, 395 and 858, 290, 585 ($\alpha=0.97$).
- Hence "30 to 360" should read "20 to about 1 300", and "not with $T$" is not shown. "Help by 3 to 4" is about right: 2.5 to 7 in my runs.
- *Repair:* give the number of rounds with each value, and drop values with fewer than about 20 $\tau$ per batch.

**5. The comparison is not like for like.** The direction is right, the size is not.
- *Per round instead of per independent sample.* §22.1 says the second counts, its table gives the first. Rounds grow like $J$: 8 for the trajectory at $k=8$, about 48 at the $k$ of problem 1. With the note's own numbers, per unit of $c_*$: trajectories $0.6$ to $5\cdot10^{14}$ operations, plain Gaussian rounds $1.4$ to $3\cdot10^{14}$. **No clear gain without the reflections**; with a measured factor of 3 to 7 from these, $0.2$ to $1\cdot10^{14}$.
- *Factorisations are not counted* in §22.4. Per independent cost value at 16 nodes: 14 with trajectories, 32 plain, 3 reflected. By §22.1 one costs as much as 25 solves.
- *Reflections were given to one side only.* The reflection of the auxiliary variable is exact for Gamma variables too, and longer trajectories reflect $x$ by themselves. Untested, so "3 against 110" mixes two improvements.
- *A solve is not a solve.* 110 against 3 holds for the exact matrix. With $\hat M$ a trajectory uses it directly (more steps, up to $\sqrt{Kp}$), a Gaussian draw iterates to $\delta/\sqrt n$: another factor of about $\frac12\ln\frac{2\sqrt n}\delta\approx8$ to 10 against the Gaussian draw.
- *The four observables are linear.* Reflection makes successive values swing around the mean, which lowers $\tau$ without making states independent. At 16 nodes, $\alpha=0.9$: correlation of the cost 0.82, 0.50, 0.22, $-0.08$, $-0.16$, $-0.02$ at lags 1, 2, 3, 5, 8, 12. So 3 rounds per value *for the mean*, but about 10 to 12 rounds to an independent state (at 256 nodes and $\alpha=0.8$ about 20). In general no round can forget faster than $\alpha$ per round for a Gaussian pair. Squares of the observables are not slower than the observables themselves; nothing is hidden there.
- *"In short" leaves out the slowest observable,* the left–right balance: 4 rounds at 16 nodes, 15 at 256, against 14 and 31. Coarse spatial contrasts are what CLAUDE.md names as the criterion.

**6. Theorem 16: what to add.** Nothing here changes the result.
- For the last sentence the errors of $R$ rounds add up: $k\ge c_0\log(mBR/\delta)$, as in Theorem 14. Also $B\ge2$, $\delta<\frac12$, so that $k$ cannot tend to 0.
- $c_0$ depends on $b$ *and* $j$, and grows without bound as $j-b\to0$ ($g\sim t^{j-1-b}$ at 0). Choose for instance $j=\lfloor b\rfloor+2$.
- "$w\ge\frac12$ where $\mathcal N\le4$" is not enough for $1-Z\le C\sqrt q$. On $\{\mathcal N\le1\}$ one has $1-w\le jm\,e^{-7k/4}\le C\sqrt q$: one more line.
- The constant is useless, as in Theorem 8: $\mathcal N$ cuts at $\frac18$, so $q\sim e^{-k/128}$ and $c_0$ is of the order of 256. At $k=24$ to 50 no theorem covers the rate. The note should say so where it gives $k$ in practice.
- Part 3 is for fresh draws. It extends to $\alpha>0$: at stationarity a refusal then has probability at most $\frac{1-Z}Z$ given $\rho$.
- "The variance contracts by $\frac J{J+b}$": that is the factor of the norm; the variance contracts by its square. Not wrong, but weaker than what is proved.

**7. §22.5 claims more than it has.**
- The sampler's "few to some tens" of solves are for *one step* of a grid, the optimiser's 138 for a *year* on one node. The section compares two systems.
- *A first state is not "the same solver at the sampler's temperature".* The centre is one point, not a warm start. Theory needs about $\sqrt n$ stages (08 §8.4), as many as an interior-point method. In practice it is harmless: at 1 024 nodes, $k=28$, the cost first rises to 12 standard deviations and is back after 10 to 20 rounds with $\alpha=0.8$; without reflection it is still 5 away after 80. This belongs in the note, it is good news.
- *"The matrix is no worse than on the central path"* is not shown, and false for the extremes: at $b=0$ a limit is closer than $\epsilon$ times its usual room with probability about $\epsilon$, so among $10^9$ limits the smallest room is about $10^{-9}$ of the usual one. What this does to $K,p$ is open; the largest $K_t$ of 18 is 9 at 40 nodes and 31 at 76 (13 at 256, from every sixth step only).

**8. Wording and small things.**
- "The best $\alpha$ contracts by $\alpha$": this is the spectral radius. At the optimum the matrix is defective, so the norm after $R$ rounds is of order $R\,\alpha^R$.
- "Segments contain the shift": the script draws lengths up to $T-1$, never all $T$ levels.
- `check_gauss_rounds.py node … seg` runs but would be wrong (the segments ignore shed limit, prices and cyclic year). The note does not use it. Forbid it.
- §22.6 allows single precision for the factors, 20 §20.4 demands double. Neither is tested.
- A refusal turns the motion back, as in Hamiltonian schemes with kept velocity. So refusals should stay well below $1-\alpha$; one test for the whole system makes that a condition on $k$.

## What I checked and found right

- **Part 1.** The density of $\rho_a$ is $u_ag(\rho_au_a)$; its factor $u_a^{-b}$ cancels, $c_g$ does not depend on $x$. $M$ is invertible, as the polytope has no lines and all $\rho_a>0$. $w(x)>0$ almost surely; a refusal keeps $x$ and $\rho$. *Computed:* the identity on a triangle for $(k,b,j)=(2,0,1),(2,\frac12,1),(2,\frac32,2),(8,0.9,1)$, constant in $x$ to $4\cdot10^{-14}$; the whole round on the half line by four-dimensional quadrature at $k=2$, $\alpha=0$ and 0.7, six test functions of $x$ and $t$: defects of about $10^{-4}$ or less, falling fourfold per doubling of the nodes.
- **Other moves between the rounds.** At stationarity $x\sim\pi$ and $t\sim g$ are independent, so a move of $x$ that keeps $\pi$ may keep $t$. Quadrature: defect at most $5\cdot10^{-5}$; keeping $\rho$ instead gives defects up to 3.
- **Part 2.** $t\,g\to0$ at both ends as $j>b$, so the score has mean 0; $J$ is finite, since the score is bounded near 0; Bessel, projection, Brascamp–Lieb as in Theorem 7. *Computed* on half line and interval, $k=2,8$, $b=\frac12$ to 2, 13 cases: norms from 69 to 99 % of the bound, no violation. $J=6.7,14.8,30.9$ confirmed for $b=0$ (3.1, 11.0, 27.7 for $b=1$, $j=2$).
- **Part 3.** Minorisation by $w(y)$ from every $x$; law of $\rho$ under a warm start (density at most $B$, so exceptional sets grow by at most $B$); $\varepsilon=4\sqrt q$; both inequalities for the midpoint; the shells for $i=1$, $i=2$ and $i\ge3$ separately; the sum. $G_\rho$ need only be log-concave, so $b=0$ is included.
- **Reflections.** Both kernels are reversible for their Gaussian, so the test with $w$ is right for $\alpha>0$; the normal score is exact because score and draw use one table. Optimal $\alpha$ and $\frac1{2\sqrt\gamma}$ from the eigenvalue equation of over-relaxation.
- **Script.** Right-hand side, noise, test, burn-in, $J$. One solve would do where it makes two. Table: lower cut $10^{-9}$, upper cut 9 standard deviations, clip $10^{-15}$, all negligible at $k\ge8$. $\tau$ from 16 batches: relative error $\sqrt{2/15}=0.37$, "good to a third" is fair if the batches are long. The grid rows are reproduced within that; mean cost at 16 nodes 8 727.74 ± 0.08.
- **Budget (§22.1):** the arithmetic, apart from problems 1, 3 and 5.

## Prior work

A handful of searches; absence there proves little. The construction itself (one variable per limit whose law makes $x$ exactly Gaussian up to a factor $\le1$, for hard limits) I did not find. Close relatives, which the note should name:
- **Gu, Shi, Tian, Yang** ([2610.23775](https://arxiv.org/abs/2610.23775)), Part II (introduction read, proofs not): one Gamma variable per limit with $k\sim\log m$, a matrix $A^\top\mathrm{diag}(\gamma)^2A$ from these variables alone, then a Metropolis *random walk* for the second step. $\tilde O(m)$ rounds for the *uniform* law, from a cold start. The other law of note 22 puts one draw in place of the walk.
- **Souris, Bhattacharya, Pati** ([1807.09155](https://arxiv.org/abs/1807.09155)): one Pólya–Gamma variable per limit and one Gaussian draw for all coordinates, but for softened limits, so approximate. Polson and Scott 2011 do the same for hinge terms.
- **Gilavert, Moussaoui, Idier**: problem 3. **Adler 1981, Neal 1995** ([bayes-an/9506004](https://arxiv.org/abs/bayes-an/9506004)): over-relaxation, also through the distribution function for laws that are not Gaussian.

## What I did not check

- Everything added after 08c8efe: the network over time, §22.8 with Proposition 18, the changes to X13. The acceptances given there (0.87 to 1.00 at $k=24$ to 30) agree with the formula of problem 1.
- The trajectories' numbers of 19, the operation counts of 16 and 18, $K_t$ at sampled states, any GPU statement.
- The rate with reflections for our law, and the remark on underdamped Langevin motion (§22.7): plausible to me, not derived.
- Whether trajectories with reflected Gamma variables catch up (problem 5). I am sure the comparison is unequal, not how it would end.
- My $\tau$ values are single runs. The factor 0.66 in problem 1 comes from three grids of one family; I am sure of the power of $k$, not of the factor on the real system.

Scripts (scratch files, deleted 2026-12-25): `referee6/` (`inv.py`, `norm.py`, `refuse.py`, `calib.py`, `near0.py`, `rjpo.py`, `acf.py`, `segonly.py`, `start.py`), one core, a minute at most each.
