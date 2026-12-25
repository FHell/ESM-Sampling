# Review 5: check of Theorems 14 and 15

2026-12-24, by a referee without part in the work. My list of weak points was made before opening HANDOVER §3. Notes 20 and 21 as of commit 6bb57ef; 20 §20.5 was added while I worked and is not refereed.

## Verdicts

| result | verdict | decisive point |
|---|---|---|
| Exact invariance (20 §20.1) | **correct** | $M$ depends on $r$ only; the smoothed force only makes the proposal |
| Theorem 14, part 1 | **correct** | all hypotheses of Chen and Gatmiry are met; (c) and (d) hold, with two small omissions (problem 7) |
| Theorem 14, part 2 | rounds and proof **correct**; the line "Together" is **false for large $b$** | $k\ge40b$, so never fewer than 41 rounds times a logarithm (problem 3) |
| "Independent sample" (20) | **correct** | bound $4\delta$; it is strong mixing, for pairs of events |
| Matrix $\hat M$, factor $O(Kp)$ (20) | **correct** | $\gamma$ is unchanged, $L/\psi^2=O(Kp)$; $\sqrt{Kp}$ is not proved |
| Theorem 15 | **correct**, for a free first and last level | the model's year is cyclic: not covered (problem 4) |
| Formula (1) (21) | **wrong as an equality**, true as $\ge$ | point masses at $e=1$ and $E-1$ are missing; the proof needs only $\ge$ (problem 5) |
| Formula (2), Lemmas 1 to 4, last paragraph, constant | **correct** | re-derived; Lemma 1 needs a word where $U\equiv0$ |
| Corollary (21) | **correct** | $1+2kC_\epsilon$ |
| Counterexample (21 §21.4) | **correct**, $C\ge\ell/9$ | refutes a constant *uniform in the prices*; at fixed prices the growth stops (problem 6) |
| Path draw exact (21 §21.5) | **correct under two conditions** the note does not state | problem 2 |
| Path draw as remedy for §21.4 | **false at a fixed width $\Delta$** | the offset modulo $\Delta$ stays slow, $C\ge\frac{3}{8\pi^2}\Delta^2\ell$ (problem 1) |
| Inference from E51 (21 §21.5) | **correct for that arm** | for $b=0$ without Gamma variables it is an extrapolation |

## Problems, most serious first

**1. A lattice of fixed width does not cure the counterexample.** §21.4 names the path draw as a remedy, §21.5 says "Fix a width $\Delta$" and "it finds the two free steps by itself". It finds the steps, but moves the offset $y$ only by multiples of $\Delta$. Take $f=\sin(2\pi y/\Delta)$, $1/\Delta$ an integer: the path draw contributes exactly 0, the rounds at most $\mathbb E\frac{2y^2}\ell f'^2\approx\frac{4\pi^2}{3\ell\Delta^2}$, and $\mathrm{Var}f=\frac12$. So $C\ge\frac{3}{8\pi^2}\Delta^2\ell$: still proportional to the season, with a smaller factor.
*Computed* in the limit of strong prices (best constant, 960 cells):

| $\ell$ | 256 | 1 024 | 4 096 | 16 384 | 65 536 |
|---|---|---|---|---|---|
| rounds alone | 353 | 1 413 | 5 654 | 22 615 | 90 460 |
| with path draw, $\Delta=\frac14$ | 1.7 | 3.8 | 12 | 45 | 175 |
| with path draw, $\Delta$ drawn anew from $[\frac18,\frac14]$ | 1.2 | 1.3 | 1.4 | 1.5 | 1.5 |

*Repair:* draw $\Delta$ at random before every path draw, independently of the state. It stays exact and costs nothing.
*Consequence for X12:* arm 3 has $\Delta=D/4$ fixed. At the planned sizes ($\ell\le1\,024$) the effect is a factor of about 3, enough to spoil "stays flat".

**2. When the path draw is exact, and from which law.** The draw is a Gibbs step on a coset of a lattice, hence exact, if the directions of the followers are the same before and after. Two things are missing.
- *Directions "as in the present chains" are computed from $r$.* Then the draw leaves only $\pi_r$ invariant, not $\pi$, and the weights must contain the factors $u^{b+k}e^{-ru}$ of all limits it moves, level limits included. But with Gamma variables on all level limits $\pi_r$ holds $y$ to a relative width of about $\sqrt{2/(k\ell)}$, 2 % at $k=4$, $\ell=1\,024$: a step of $\frac14$ is practically never taken. And no such draw can help, because the counterexample already assumes an exact step 2.
  *Repair:* say which of two versions is meant. (i) Drawn from $\pi$, outside the round, with directions that do not depend on the present $r$. (ii) Drawn from $\pi_r$ inside the round, without Gamma variables on the level limits after the first. "Full weights plus path draw" (§21.5, end; X12 arm 3) works only as (i).
- *Cyclic year.* One pass forwards and one backwards draws a chain with free or given ends. If $e_T=e_0$, either hold $j_0$ (exact, the shift must then move it) or sum over $j_0$, which costs a factor $E/\Delta$.

**3. Theorem 14, "Together", is false for $b\gg1$.** With $k\ge40b$ one has $1+k/b\ge41$. $\tilde O(n^{1/4}/b)$ solves and $\tilde O(1/b)$ factorisations would fall below one for large $b$, but every round needs a factorisation.
*Repair:* $\tilde O(n^{1/4}\max(1,\frac1b))$ and $\tilde O(\max(1,\frac1b))$. Nothing changes for $b\le1$, nor for $b=2$ up to a constant.
Also, part 2 uses part 1 with $\delta/R$, so it needs $k\ge C\log(mBR/\delta)$, not the $k\ge C\log(mB/\delta)$ of the first line. As $R$ contains $k/b$, this includes $\log\frac1b$. It can always be satisfied; the statement should say it.

**4. Theorem 15 does not cover a cyclic year or a given last level.** The proof uses $h_T=1$: Lemma 4 compares neighbouring values of $h_s$, and with a given last level $h_{T-1}$ is zero outside a window, so the ratio is infinite. The project's year is cyclic (`docs/system/model.md` §2.1, §3). The statement is true as it stands (all levels free); the summary "for a constant price" promises more. A *given first level* is harmless ($V_0=0$, drop the first term).
*Repair:* state it. I have no proof for the cyclic case; only the last few steps before the given level are affected, so I expect it to hold.
"Constant price" with a free last level means $p_s=0$, not $p_s=p$: the note says so in the theorem, not in the summary.

**5. Formula (1) omits point masses.** $\lambda_s$ jumps where the lower end of $I(e)$ changes from wall to power end. Example $s=T-1$: $h=1+e$ on $[0,1]$, then 2; $\lambda$ falls from $\frac12$ to 0 at $e=1$, while the right side of (1) has no mass there. In general $\ell_s$ has the additional masses $q_{\rm wall}$ at $e=1$ and at $e=E-1$ (checked on a grid, constant and random prices: 0.1981 against 0.1956 at $s=0$, 0.5006 against 0.5 at the last step, cells of $\frac1{200}$).
*Not harmful:* Lemma 2 needs only $\ell_s\ge$ the right side; Lemma 1 holds with the masses, since $\psi$, $U$ and $a_s$ are continuous in $y$.
*Repair:* write $\ge$, or add the two masses.

**6. What §21.4 refutes, and what its numbers show.**
- The conjecture asks for one $C$ for all dispatch problems. That is refuted: for every $\ell$ there are prices with $C\ge\ell/9$. The passage to strong prices is legitimate at fixed $\ell$ (dominated convergence, $(G^{-1})_{d_sd_s}\le u_s^2$).
- At *fixed* prices the growth stops: the level can swerve at every pinned step a little. Lower bounds from test functions (mean of the night levels; 200 exactly drawn paths each, so good to 10 or 20 %; without the pairs' term):

| price | $\ell=17$ | 65 | 257 | 1 025 |
|---|---|---|---|---|
| 10 | 3.5 | 8 | 18 | 21 |
| 30 | 6 | 9 | 27 | 89 |
| 100 | 7 | 15 | 32 | 109 |
| $\ell/9$ | 1.9 | 7 | 29 | 114 |

- "Computed: $K=16,25,38$" is an *upper* bound for $C$ and cannot show growth of $C$; it is for one free step, not two, and the price is not given (at 7 I get 16, 28, 46, at 10: 19, 35, 67). The table above supports the claim directly.
- The same holds for the table "with the level limits of every step": 7.7 to 54 are upper bounds. The conclusion is right all the same: $f=$ level in the middle gives $C\ge3.1,\ 5.3,\ 9.8$ at $E=4,10,20$, in proportion to $E$.

**7. Smaller gaps, all closed here.**
- *Theorem 15, which $f$?* The integrations by parts need $f$ Lipschitz up to the boundary. For locally Lipschitz $f$ with finite right side: cut off at $\pm n$, then take $f_\theta(x)=f(c+\theta(x-c))$, $c$ the path that rests at $E/2$. Rooms are concave, so $u(x)\le u(c+\theta(x-c))/\theta$, and as the density is constant the right side for $f_\theta$ is at most $\theta^{-(T+1)}$ times that for $f$. Let $\theta\to1$.
- *Lemma 1 where $U=0$.* $Uq$ rises and then falls, so if $U$ vanishes at an inner point it vanishes on all of $I(e)$; then $\lambda_{s+1}$ is constant and $\ell_{s+1}=0$ there. This happens near the end of the horizon. Read $\ell_{s+1}/(1-a_s)$ as 0.
- *Theorem 14 (d)* leaves out the complement of the good set. Its probability is at most $\frac{2B}\delta$ times that at stationarity, which $\ell=C\log(nmB/\delta)$ makes as small as wanted, summed over $J$ trajectories.
- *Theorem 14 (b):* the exceptional set of $r$ has probability $\sqrt q$ at stationarity, hence $B\sqrt q$ under the present law. Absorbed by $C$.
- *The floor.* "There the argument loses a logarithm of $1/\epsilon$": the proof compares for each $e_s$ separately, and there the loss is of order $1/\epsilon$, not a logarithm. Largest ratio of $\mathbb E[U^2/(u+\epsilon)^2|e_s]$ to $\sigma_s$ over $e_s$: 9, 28, 66 at $\epsilon=0.1,0.03,0.01$. Only its mean over $e_s$ grows like a logarithm (1.9, 3.0, 4.0), and to use that one must know that $V_s^2$ does not concentrate near $e_s=1$. The theorem is not affected.

**8. Wording that misleads.**
- "$\tilde O(n^{1/4}/b)$ solves … against $\tilde O(n/b)$ line draws": different units, and not a gain of $n^{3/4}$. $n$ draws along the columns of $L^{-\top}$ are one pass. In $T$ a pass costs $T\log T$ and a solve $T$, so there Theorem 14 is *worse* than Theorem 8, by $T^{1/4}$ up to logarithms. What it gains is in $N$ (no far directions, the cheap $\hat M$) and in few steps in sequence.
- *Scaling of the solves,* from the theorem alone: per round $\tilde O(n^{1/4})$ solves with $M$, $\tilde O(Kp\,n^{1/4})$ with $\hat M$. At fixed $N$ a solve is linear in $T$, so a round costs $T^{5/4}$, outside the rule by $T^{1/4}$. §20.5 writes $\sqrt{Kp}$ in its last line; only $Kp$ is proved, and $K,p$ bounded in $N$ and $T$ is not.
- *First sample:* $\tilde O(\sqrt n)$ stages, so $\tilde O(n^{3/4})$ solves, and for $b>0$ only. The note should give the number.
- `docs/barrier_test.md` §5 explains the slow arm by Gamma variables that "hold the level at random steps". With an exact step 2 that arm would have an autocorrelation time of at most $2\kappa+1=9$ rounds for every function, whatever its Gamma variables do. 21 is right, the sentence there should be changed.

## What I checked and found right

- **Chen and Gatmiry** (TeX source; the PDF has the same Theorem 1 and Corollary 1). Smoothness 5; the norm is $\sup_{|h|=1}\|\nabla^3f[h]\|_F$, exactly what (a) bounds, with $\gamma L^{3/2}=c_3/\sqrt\kappa$; three derivatives; Cheeger constant $\log2\,\sqrt{1/3}$, which gives the tail condition; warmness is a bounded density; lazy as in the note; the mixing time is in total variation, which does not increase. The metric is the identity in $z=M^{1/2}x$. The step sizes of the note are not literally those of Corollary 1, but satisfy the three conditions of Theorem 1, since $n+2\ell\le3n\ell$. Their good set is a set of pairs (place, velocity), as (d) needs.
- **Theorem 14:** $WW^\top=1$, the Frobenius bound, existence of $g$; in (b) $s_a\in[0.47,1.59]$ on $4S$; (c) with $r$ from the present law; (d); the telescoping in (e); $\hat M$: $\|WDW^\top\|_F\le p^{3/2}c_3/\sqrt\kappa$. No constant depends on $m$ except through $k\ge C\log m$.
- **Theorem 15:** transport, $0\le U\le1$, (1) up to problem 5, (2), all four lemmas with boundary terms at both kinds of ends, $a_s\ge\frac1{64}$, $\sigma_s\ge\frac1{256}$, the constant ($16.7+4\max(1\,067,256/\epsilon^2)$). Short horizons $T=1,2$ are included. $E\ge4$ is used three times (never two walls; $h$ increasing on $[0,2]$; Lemma 4).
- **Corollary:** scores with variance $k/(u_a+\epsilon)^2$, two limits per change, the norm of a round $\frac{2kC}{1+2kC}$.
- **Counterexample:** $\frac1{12}\big/\big(\frac2{3\ell}+\frac1{12\ell\ln T}\big)\ge\frac\ell9$ for $T\ge3$.
- **E51:** the arm has $b_a=2/T$ on level limits only, $\kappa=4$, so $k_a=0.125$ at $T=64$ (`barrier/src/build.jl`, `stage_b.jl`); one round is one pass. The corollary with weights applies.
- **Computed** (one core, 7 s at most each; `referee5/`, scratch files deleted 2026-12-25): Lemmas 1, 3, 4 and (1) on a grid of 200 cells per unit; largest ratios 0.96 (bound 1), 1.9 (8.3), 2.8 (8), smallest $a_s$ 0.69 ($\frac1{64}$); the tables of problems 1 and 6; the floor. Spot check of `check_store_bound.py`: 2.2 at $E=4$, $T=8$ as in the note.

## Against the author's list (HANDOVER §3)

- *On it, and sound:* (c) and (d) of Theorem 14; Lemmas 1 and 2 and the last paragraph of Theorem 15.
- *Not on it:* problems 1 to 6. As in review 1, the weak spots are not inside the main proofs but in what is said around them: the remedy, the summary formulas, the scope.

## What I did not check

- The appendix of Chen and Gatmiry (moment bounds with third derivatives, the examples) and Lovász–Simonovits; their main text I read, without re-deriving every line. Theorem 14 is as good as their Theorem 1.
- The tables of 21 §21.3 beyond the spot checks, and `check_store_exact.py`. That prices other than constant have a small constant is computed by the author, not proved, as the note says.
- The first sample through powers of $\pi$ (08 §8.4), 20 §20.4 (GPU) and §20.5 (counts), "the first result of that kind", E55.
- Whether problem 1 is visible in a real year: there many steps share a price, and line draws move the remainder too. I am sure of the lower bound, not of its weight in practice.
