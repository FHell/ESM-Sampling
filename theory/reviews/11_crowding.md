# Review 11: crowding (31, §§31.1 to 31.3)

2026-12-25. Independent check by re-derivation, plus one-thread scripts of a few seconds (scratchpad `referee11/`, not kept). `check_crowding_toys.py balance` reproduced; the function of its `store` part was used below. §31.4 was not reviewed.

## Verdicts

| statement | verdict | severity |
|---|---|---|
| Theorem 35 (rounds $\le ek\Lambda$, $\|K_0\|\le c_*\le e\Lambda$) | **holds**, constants right | details to add (6) |
| "The other way round, a large $\Lambda$ forces many rounds" (In short) | **false**; true for $\|K_0\|$ | serious (1) |
| Lower bound $c_*\ge\lambda/2$, rounds $\ge k\lambda/2$ | **holds** | none |
| Conjecture $\Lambda\le C\lambda$ (31.1; 31.5, 3 (v)) | **false**, already for $K_0$ and one coordinate | serious (2) |
| One flat limit, kernel and norm | **holds** | none |
| Rare tilts | **holds** | use is limited (5) |
| With a separate exact draw | **holds** once $\Pi$ is defined under $\pi_{s,r}$ | hypothesis fails for long stores (4) |
| Lemma 31.2, $h=8/\ln^22$ | **holds** | none |
| Theorem 36 (1) | **holds** | none |
| Theorem 36 (2), $\Lambda\le2h$, $c_*\le91$ | **holds**; follows from the *proof* of (1), not its statement | minor (6) |
| Theorem 37, trees | **holds**, row sums right | meaning of $\ell$ (3) |
| One store is a tree, $h\max(5,\theta(1+6\ell))$ | **holds**, any prices | serious in what is concluded (3) |
| "Idle [lines] do not count" (meshes) | **false** for $\Lambda$, $\|K_0\|$, $c_*$; true for $\lambda$ | serious (2) |

The theorems survive. What fails are sentences around them, for two reasons: $\Lambda$ is a supremum over *all* tilts, and $\|K\|$ is a supremum over *all* functions, including those living on events that never happen.

## 1. A large $\Lambda$ does not force many rounds
Only $\|K_0\|$ does: by (d) at least $kc_*\ge k\|K_0\|$ rounds.

**Counterexample, the note's own store:** flat price, $E=4$, all limits at full strength. A tilt $r$ is an arbitrary price on every power. Take $\pm30$ alternating: only the shift stays free, and it moves all levels. Computed:

| $T$ | 10 | 20 | 40 |
|---|---|---|---|
| $\|K_0\|$, flat price | 3.7 | 4.2 | 4.4 |
| $\|K\|$ at that tilt | 8.7 | 16.6 | 32.3 |

By continuity this holds for an open set of $r$ and small $s$, so $\Lambda\ge0.8\,T$ (computed to $T=40$). But $c_*\le2\cdot7.7$: the computed bound of 21 §21.3 (repeated: 7.0, 7.5, 7.7, 7.7 at $T=20$ to 160; the 2 for two limits per quantity).

**Provable version:** $n$ independent Exp(1) variables, limits $x_i\ge0$ and $n$ copies of $\sum x_i\ge0$. Then $c_*\le C$ for all $n$ (split $x$ into sum and direction, independent of each other). A tilt that pins all but $x_1$ makes the $n$ copies move together: $\Lambda\ge cn$.

*Repair:* write $\|K_0\|$ in the summary, and say that Theorem 35 can lose a factor $T$.

## 2. $\Lambda\le C\lambda$ is false, and idle limits do count
For any limit with positive density at $u=0$, however small, the kernel at large $z$ tends to $\sqrt{zz'}/(z+z')$, of norm $\pi$. For $N$ limits that move together it is $\pi N$.

**Counterexample:** density $\propto e^{px}$ on $[0,1]$, one limit $x\le1$, $N=p^2$ limits $x\ge0$ (or $x+\eta_i\ge0$ with tiny $\eta_i$). This is a nearly full store with pinned powers and its $N$ lower level limits.

| $p$ | $N$ | $\lambda$ | $\|K_0\|$ (grid) |
|---|---|---|---|
| 3 | 9 | 1.7 | 27 |
| 10 | 100 | 2.2 | 298 |
| 30 | 900 | 2.1 | 2 674 |

Also $c_*\ge4N$ (Hardy). So these rounds *are* slow, but only for functions supported near $x=0$, a set of probability about $e^{-p}$.

- So "congested lines and marginal units count, idle ones do not" is false for every quantity in the theorems. $\rho(R)$ contains no weight by closeness either. A programme for meshes that wants to ignore idle lines cannot aim at $\Lambda$ or $c_*$.
- *Repair:* aim at bounded $f$ with an error term, as in "rare tilts", but cut off rare *states* too. Until then $\lambda$ is a lower bound and a diagnostic, not an estimate of $\Lambda$.

## 3. What $\ell$ is in Theorem 37
The theorem needs the largest $\ell$ over almost all $r$, that is over all prices. The text then reads it as "the number of steps that a MWh stays, in the mean". These differ. Levels moved by one MWh put in at mid-year, $E=4$:

| $T$ | 40 | 80 | 160 |
|---|---|---|---|
| flat price itself | 4.3 | 4.3 | 4.3 |
| alternating tilt | 20.5 | 40.4 | 80.2 |

So $\ell\ge T/2$ for every store with $E$ above about 2, whatever its real prices; likewise in a tree, along the longest path that some tilt leaves uncongested.
- **True:** with $\theta=1/(1+6T)$, $\Lambda\le5h$ for every $T$, $E$, price.
- **Not proved:** "rounds in proportion to the time a MWh stays", and $\theta=1/(1+6\ell)$ with the real residence time. With $\ell$ at $\pi$ itself the count bounds $\|K_0\|$ only, which is what the table of small stores tests.
- **Simpler and stronger:** put $\theta=0$. Levels then drop out of the rows, units and power both give $1+1+2=4$, so $\Lambda\le4h$ without any $\ell$ (computed $\|K_0\|$, $T=10$ to 40: 1.3 to 1.6). ($G$ is then degenerate; (b) still works with the pseudo-inverse, as $\nabla F$ lies in its range. The bound on rounds stands; $c_*$ makes sense only for $\nabla f$ in that range.) The first level may stay at full strength, counted as a unit: this contains the corollary of Theorem 15, for all prices and without $\epsilon$. (The version with $\theta>0$ does not literally contain it.)
- **Say what it costs.** The theorem counts rounds with an *exact* second step. Theorem 16 (3) and Theorem 8 need $k_a\ge C\log m$ at *every* limit. Level limits of shape $\theta k\ll1$ are practically hard walls for a Gaussian draw. With $\theta k\ge C\log m$ the rounds grow like $1/\theta$ and nothing is gained. 31 should say so, as 21 §21.5 does.

## 4. With a separate exact draw
- $\Pi$ must be the conditional mean under $\pi_{s,r}$ given everything but the draw, so it depends on $(s,r)$. With the mean under $\pi$, $\|\Pi f\|_{s,r}\le\|f\|_{s,r}$ and the last step fail.
- $K\le2\Pi K\Pi+2(1-\Pi)K(1-\Pi)$ holds for every $K\ge0$. The rest is right, including $(e-1)B/\Lambda'$. Add $k\ge1/\Lambda'$.
- **The hypothesis cannot hold with $\Lambda'=O(1)$ for a long store.** Tilt $e_0$ to 0 and all powers but two to alternating full power: this is the counterexample of 21 §21.4, produced by $r$. The shift is pinned, so averaging over it removes nothing, and the offset between the two free steps moves all levels between them. Computed ($E=4$, first and last step free): $\|K\|=4.3,\ 7.5,\ 14.1$ at $T=12,\ 22,\ 42$. So the statement does not yet explain the reservoirs.
- *Repair:* combine it with the rare tilts. The same stopping argument gives, for $|f|\le1$,
$$\mathrm{Var}f\le ek\Lambda'\,\mathbb E\mathrm{Var}(f|r(k))+(e-1)\tfrac B{\Lambda'}\,\mathbb E\mathrm{Var}(f|\text{all but the draw})+eq.$$

## 5. Rare tilts
Correct (stopped supermartingale). It is a weak Poincaré inequality: from a start with density at most $B$ the variance falls to about $e\,q\,B^2$ and no further. So "starts that are not too special" means $q\ll B^{-2}$.

*A sharper form at no cost:* let $\Lambda(s)$ bound $\|K_{s,r(s)}\|$ and replace $ek\Lambda$ by $\exp\int_0^k\min(\Lambda(s),\frac1s)ds$. With $N$ copies of a limit the norm is at least $N\,B(\frac{1+Ns}2,\frac{1+Ns}2)$ for *every* $r$, so one constant $\Lambda$ fails with probability 1. But that part is large only for $s\lesssim\frac{\log N}N$ and adds $O(1)$ to the integral.

## 6. Details to add to the proofs
- **Theorem 35 (a), small $s$.** Infinitely many small jumps are harmless. Formula checked on $u\sim$ Exp(1), $f=e^{-u}$, $s=0.3,1,2$: equal to 5 digits. One line is missing: $\mathbb E\mathrm{Var}(f|r(s))\to\mathrm{Var}f$ as $s\to0$, because $\prod u_a^se^{-r_au_a}\to1$ almost surely.
- **(b), hard walls.** For $s>0$ the barrier is infinite at every wall; $V$ convex but not smooth follows by smoothing. $G>0$ because $P$ has no lines.
- **Almost all $r$** is enough: only means over $r(s)$ enter.
- **Theorem 36 (1).** Transport distance $W_1$ suffices, so changing supports do no harm; finite variance replaces "bounded".
- **Theorem 36 (2).** With $R_{ij}$ the supremum over $y$, taken for each $i$ separately, row sums can exceed 1. The proof uses $\sum_i\tau_i(y)\le1$ at each $y$, which is right. State (1) in that form.
- **Efron with bounded supports** holds: given $X+Y=s$ both laws increase in $s$ in likelihood ratio (zeros included), so the quantile coupling moves both up. By induction all rates are $\ge0$ and sum to 1, for every coupled pair, not only in the mean.
- **Theorem 37.** Use the kernel with density $a(y,f)q(f|y)$, of total mass 1 over all neighbours: a Markov chain on (line, flow), $\ell$ its largest mean number of lines. The range $s\le1/\Lambda$ in the definition of $\ell$ is circular; say "all $s\le1$".
- **Class of the tilted laws:** stays for 36 and 37, since every limit contains one unit or one flow. It is lost with ramp limits, reserves or costs coupling units.
- $\mathbb Eu^2\le2(\mathbb Eu)^2$ is right for every room: log-concave on the half line.

## 7. Literature (from memory unless marked)
- *Spectral independence* (Anari, Liu, Oveis Gharan 2020), *localisation schemes* (Chen, Eldan 2022): Theorem 35 is their conservation of variance; nearest relative: their negative-fields localisation. Montanari (2023) discusses other observation processes than the Gaussian. The Gamma version with hard walls is new to me.
- *From couplings to spectral independence* (Liu 2021; Blanca et al. 2022) is the argument of Theorem 36 (1); with $W_1$ it goes back to Dobrushin and Föllmer. General state spaces: "Spectral Telescope", 2208.11299 (found by search, not read).
- *Sum constraint:* independent log-concave variables given their sum are negatively associated (Joag-Dev, Proschan 1983, through Efron). Related variance bounds: Carlen, Carvalho, Loss (2003), Caputo (2003, 2004), as I recall for equal or similar factors. One search found no source for $\Gamma\le2$ with arbitrary different factors; for negatively dependent 0/1 variables with fixed sum it is standard.
