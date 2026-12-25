# Review 12: leaving out rare events (31 §31.6)

2026-12-25. Re-derivation, scripts of a few seconds (scratchpad, not kept), three web searches with generic terms. The measurements on the real runs were not repeated.

| statement | verdict | severity |
|---|---|---|
| Theorem 38 | **holds** for $m\ge2$, with $\ln(n+1)$ for $\ln n$; no gap in the split | trivial |
| $\Gamma_\delta$ finite, no hidden $m$, $n$ | **right**: $\Gamma_\delta\le m$ always; $m$, $n$ enter only through the logarithms and $\Gamma_\delta$ itself | none |
| "$\Gamma_\delta$ is about 1 on the real runs", "limits do not bind together" | **not shown**: events at one $\delta$ do not bound $\Gamma_\delta$ | serious (1) |
| Theorem 39 | **holds**, slightly better than stated | none |
| "In short": the norm at the actual law, idle limits by closeness only | **mixes two theorems**, false as written | moderate (2) |
| "In time" | **holds** for the open year; the cyclic year needs more | moderate (4) |
| Conjecture | no counterexample found; its soft case is known; without logarithms **false** | (3) |
| Sentence on Kannan, Lovász, Simonovits | **out of date and wrong in one point** | serious (3) |
| "At the tilts that occur the norm falls" | right in the median, one store only | minor (5) |

## 1. Events at one $\delta$ say nothing about $\Gamma_\delta$
**Counterexample:** $u_a=x+v_a$, $a=1..N$, $v_a\sim$ Exp(1) independent, $x\sim$ Exp with mean $s$, $N=30/s$. Log-concave. Exact formulas:

| $s$ | $\lambda$ | events, $\delta=0.3$ | 0.1 | 0.01 | event $u_a<s$ | $\|K_0\|$ |
|---|---|---|---|---|---|---|
| $10^{-2}$ | 1.3 | 1.9 | 4.2 | 11.5 | 11.5 | 18 |
| $10^{-3}$ | 1.0 | 1.1 | 1.3 | 4.3 | 11.5 | 19 |
| $10^{-4}$ | 1.0 | 1.0 | 1.0 | 1.3 | 11.5 | 19 |

With $M/s$ in place of $30/s$ the last two columns grow like $M$, the others stay at 1. The limits bind together only below $s$, where all depend on $x$.
- So both *measured* numbers can be 1 while $\|K_0\|$ is as large as you like. $\Gamma_\delta$ is a supremum over functions, seen from below only: "two measurable numbers" is too strong.
- *Repair:* measure the events at a ladder $\delta,\frac\delta2,\frac\delta4,\dots$ down to where they are too rare to matter, and cut there with Theorem 39.
- 352 states show a common direction only above 3 (40 nodes) or 6 (256 nodes), as you say. So: "no binding above 3 to 6 seen, at $\delta=0.1$". "About 1" in the summary also omits the reservoirs (307, 317).
- Measured per step or per store; $\Gamma_\delta$ of Theorem 38 is for all limits of the year.

## 2. Theorems 38 and 39
**38, checked:**
- *Soft:* Klartag's inequality after a linear change of variables, the bound on $F_a'$ and the step to $\lambda_{\max}$ are right. At $n=1$ the factor $\ln n$ is 0 and the bound is false ($N$ copies of a limit that is never near).
- *Hard, far:* right for $m\ge2$. *Near:* cutting an uncentred function by an indicator only lowers its second moment, so $C|h_a|^2$ stands. $P(u\le t\bar u)\le2t$: if the mode is above $\bar u/2$ the density rises on $[0,\bar u/2]$; otherwise it is at most $2/\bar u$.
- *My earlier examples* are consistent: $p^2$ copies give $\Gamma_\delta=p^2$, the alternating tilt $\Gamma_\delta$ and $\lambda$ of order $T$.

**39, checked:** $\frac{\mathrm{Cov}^2}{\mathbb E}=$ rate $\times$ jump², jump $\le1$, and the tower property gives $q_1$ exactly. Stopping only drops terms of the right sign. After $s_0$ the bound $\frac1s$ holds for the full $K$, so mixing cut and uncut operators does no harm. In fact $(1-\frac1e)q_1+\frac14q_2$ suffices.

**Wording:**
- *Idle limits count fully in $\|K_0\|$* (they are in $\Gamma_\delta$). By closeness they count only in $\|K_0^{\rm cut}\|$, with $\lambda_{\max}[Z_aZ_b\mathrm{Cov}(u_a,u_b)]$, which is larger than $\lambda$. The summary says otherwise.
- "$\lambda$ was the right number after all": shown is only an upper bound at $s=0$.
- The conclusion under the conjecture ("the rounds are at most…") holds for bounded $f$, that is from starts of density at most $B$ with $B^2(q_1+q_2)\ll1$, not for all $f$; and $+1$ is missing.

## 3. The conjecture
**Status of the neighbour problem.** The conjecture of Kannan, Lovász and Simonovits is reported *proved* since October 2026: Song and Zhang (2610.01447), Bizeul, Klartag and Lehec (2610.05474, revised in December with a simpler proof), Balasubramanian and Kasiviswanathan (2610.07728). I read one abstract and a survey page, not the proofs; refereeing unknown. If it stands, **$\ln n$ drops out of Theorem 38**.

**Without logarithms the conjecture is false**, for a simple reason: a maximum over many blocks. Take $n$ independent two-sided exponential variables, limits $L\pm x_i\ge0$ far away. The observation is Gaussian with precision $t$ per coordinate. At $t\approx1/\ln n$ some coordinate gets a tilt $\ge1$, which cancels its slope, and its variance becomes of order $1/t=\ln n$ instead of 2 (simulated, largest variance: 4, 8, 12 at $n=10^2,10^4,10^6$). So one logarithm is necessary, and "in full strength the conjecture contains that open problem" should go.

**The soft case with logarithms is known**, for Gaussian observation: Klartag and Lehec, 2203.15551, Lemma 5.2 (read): from an isotropic start $P(\|A_t\|\ge2)\le e^{-1/(Ct)}$ for $t\le1/(C\kappa_n^2\ln n)$, $\kappa_n$ polylogarithmic. Missing: from many small Gamma jumps to a Gaussian.

**Attempts to break the hard case, all failed.** A single jump of probability $p$ could raise the norm by up to about $1/p$ for a general law, and $1/p$ independent blocks would make that typical. For log-concave laws I found only gains of order $\ln\frac1p$ or its square:
- *pinning prices* (norm $L$): needs about $L$ pinned steps, probability $e^{-cL}$;
- *squeezing $d$ independent rooms at once:* probability $\theta^d$, gain $d$;
- *moving one common room from its mean to near 0:* its spread must then be at least $1/\ln\frac1p$, so the crowding was there before, up to $\ln^2\frac1p$.

So it is plausible as stated. Quantify "small probability": it has to beat $B^{-2}$.

## 4. In time
- Count and Schur's test are right: same step 1, neighbours $\le1$ each (they share a level), distance $j\ge2$ gives $\rho_{j-1}$.
- State: $\rho_j$ is the maximum over all starting moments; costs and limits separate by step (no ramps, no annual limit).
- **Cyclic year:** two steps are independent only given levels on both sides. Take for $\rho_j$ the largest correlation between functions of the *pairs* $(e_t,e_{t+1})$ and $(e_{t+j},e_{t+j+1})$; then $\|K\|\le(3+2\sum_{2\le j\le T/2}\rho_j)\max\|K_t\|$.
- "A year *is* as crowded as…" → "at most". $\rho_j$ is set by the slowest store; with a reservoir the sum is of the order of the season. It is not measured, and Theorem 35 needs it under the tilts too.

## 5. The table of typical tilts
- I added three prices ($T=20$, $E=4$, $s\le0.1$): worth $3$ per unit stored 3.7 → 3.0, alternating $\pm3$ 6.7 → 4.5, random of size 10 2.1 → 1.8. Medians fall every time.
- Single draws can rise: 3.0 → 3.1 in your table, 2.08 → 2.23 in mine.
- 6 to 10 draws exclude only probabilities above some 20 to 30 %, at single $s$, for one store. "For one store they fall" (summary): the *norm* was computed, not $\lambda$ and $\Gamma_\delta$.
