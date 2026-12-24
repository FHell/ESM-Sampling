# 3. A certificate for move sets: computing the mixing before building the move

Theorem 1 ([01_subspace_gibbs.md](01_subspace_gibbs.md)) is exact for a quadratic energy. So: replace the walls by quadratics, and the sweeps that a move set needs are eigenvalues. This note says how well that
predicts the real sampler, what it says about the scaling of the move families, and what it found.

## 3.1 The proxy

One step, one chain, everything else held. Features $z=(\text{gas}/w,\ \text{line flow}/w,\ \text{link flow}/w)$, where $1/w^2$ is the Hessian of the log barrier of each box at the mean state: a gas unit near a
wall or a line near its limit has a small $w$ and is stiff. The energy is $|z|^2/2$; a move is a direction, its exact draw a projection. There is **no fitted parameter**, and the form was fixed before any comparison.
`scripts/certificate.py` builds it from the transfer templates, limits and mean states of the exchange arms of move_ladder.md §13 (`scripts/extract_grid.jl`).

## 3.2 Against the measured arms

Export contrast over the AC lines (`exph`), $\tau_{100}$ as in move_ladder.md §13, 76 nodes, 45 steps per chain:

| arm | predicted | measured | | arm | predicted | measured |
|---|---|---|---|---|---|---|
| G76 | 83 | 65 ± 8 | | C+G4 | 110 | 95 ± 4 |
| C+N76+G4 | 91 | 71 ± 10 | | G16 | 106 | 97 ± 3 |
| N76+G4 | 95 | 79 ± 16 | | C | 119 | 104 ± 7 |
| N76+G16 | 89 | 82 ± 11 | | G4 | 131 | 134 ± 4 |
| C+G16 | 101 | 94 ± 8 | | G1 | 167 | 174 ± 2 |
| N76 | 99 | 94 ± 7 | | | | |

Rank correlation 0.95 over 11 arms; standard deviation of the contrast 2.76 TWh against 2.66–2.87 (but see §3.4: the measured value is too low). The floors of the widths (1–10 MW) change the predictions by less than 1 %; the number of steps sampled by 10–15 %.
At 40 nodes the test is weak: four arms, three of them equal within their errors, rank correlation 0.40, predicted 57–82 against 76–96, standard deviation 2.2 against 2.5–2.6 TWh.
Not covered: the arms with local operators or redrawn trees, the hydro contrast (it needs the coupling in time).

## 3.3 Scaling of the families on synthetic grids

`scripts/proxy_scaling.py`, sweeps for the slowest mode, square grids from $N=16$ to $1024$, all lines free or half of them at their limit:

| moves per step | free lines | half of the lines binding | work per step |
|---|---|---|---|
| 4 pairs over the grid | 3.8 → 256 | 10 → 1 980 | 4 dense |
| 16 pairs | 0.9 → 64 | 2.6 → 495 | 16 dense |
| $N$ pairs | 0.9 → 1.0 | 2.6 → 7.7 | $N$ dense: $O(N^2)$ |
| $N$ near pairs | 14 → 1 022 | | |
| uniform cells + near pairs + 4 | 1.0 | 2.1 → 15 | |
| **response-shaped cells + near pairs** | **0.9 – 1.6** | **0.9 – 1.6** | see below |

- A fixed number of pairs over the grid loses a factor $N$, as the bound 01 §1.6 says. $N$ of them are nearly flat but cost $O(N^2)$.
  *Outcome on the real system (H32, 2026-12-24): wrong there.* With $N$ pairs per step τ of the hydro contrast grows at least 4.3-fold from 40 to 256 nodes and that of the net export at least 8.6-fold (docs/move_ladder.md §16). The proxy has one step, no stores and no hard limits that change their state; its flatness says nothing about those.
- A cell whose units all shift alike is stopped by the tight lines. A cell that moves *along the response of the system* (the direction of least energy that carries 1 MW from one half to the other) is not. This is the
  Grabenstein–Pinn rule: the energy of the coarse shape decides.
- **Localised** response cells (`scripts/proxy_local.py`, $N\le576$): with a halo of one line hop the sweeps grow with $N$ (1.2 → 30 for free lines); with a halo of half the cell's side they stay at 0.9 → 2.6, for 9 → 30 domain
  nodes per step and node, about $\log N$. *The halo has to grow with the cell.* The present local cells (halo of one hop) grow in the proxy: 1.2 → 26 (free), 2.7 → 5.5 (half binding).
- In time (`time`; one store, $T=64$ to $1024$, $T$ draws): uniform pairs of steps are flat for a loose energy box and grow 2.1 → 13 for a binding one; pairs at dyadic distances stay at 1.3–3.4 for both.

## 3.4 What the certificate found: loop flows

In the proxy at 76 nodes 55 % of the variance of the export contrast sat in modes slower than 50 sweeps, and their weight was on links (0.67) and lines (0.31), not on gas (0.02). These are **loop flows**: power sent over a DC link and
back over another link and the AC lines. No unit changes its output, no node its balance. In the terms of Theorem 1: a direction the moves reach only as a sum of many large opposing gas exchanges, each limited by the free width of two gas units.

Two consequences, both predicted by the proxy before the runs were made, then measured (`scripts/loop_check.jl`):

1. **`exph` counts the AC lines only** (`observe_upair`), so a loop through a link across the cut changes it without exporting anything. The *net* export (lines and links) should be fast in the same arms.
2. **One exact draw per loop and step** should remove the slow part.

$\tau$ in sweeps, `upair` and the arm only, all else held. Predicted: $\tau_{100}$; measured: $\tau$ over lags up to 20 with the variance of the run (for the slow rows: $\tau_{100}$ of move_ladder.md §13).

| | 40 nodes: predicted | measured | 76 nodes: predicted | measured |
|---|---|---|---|---|
| AC-line export, N pairs | 57 | 80 | 80 | ≥ 65 (too low, see below) |
| AC-line export, N pairs + loops | 3.0 | **2.7** | 3.0 | **4.5** |
| net export, N pairs | 3.5 | **3.6** | 7.5 | **9.2** |
| net export, N pairs + loops | 3.2 | 3.5 | 3.9 | 6.4 |

(40 nodes: 500 sweeps each; 76 nodes: 200 with loops, 300 without; 4 chains, the first 50 left out; the errors at 76 nodes are large, 30 % or more.) At 40 nodes the net export, the gas and hydro contrasts and the cost keep their mean and their $\tau$, as they should. At 76
nodes the first three do; the cost does not:

- **The cost at 76 nodes was not in equilibrium.** With loop draws it falls steadily, from 56 to 47 million EUR above a common reference in 200 sweeps, and has not levelled off; without them it stays at 57–60 in every arm looked at, also over 3 700 sweeps (about 10 million EUR of 75 billion, 0.015 %, but
  four to five standard deviations within a run). The target is the same and the draws are exact, so the start state and the arms of move_ladder.md §13 were stuck above the equilibrium in the loop directions. The $\tau$ measured at 76 nodes with loops are therefore those of a chain that is still relaxing.
- **Validity of the draw.** Residuals and cost recomputed after every sweep agree with the bookkeeping (10⁻⁹ MW, 10⁻³ EUR); 1 600 draws compared with the integral of $e^{-\beta F}$ with kinks and $F$ computed independently: largest
  difference of the quantile 4·10⁻¹².
- **The older export numbers were biased.** At 76 nodes the line export has mean 11.4 and standard deviation 3.7 TWh with loop draws; the arms of §13 give 7.4–9.5 and about 2.5. They had not forgotten their start: in the longest runs the mean over the chains drifts from about 8
  to 11 (G16: 8.0 → 11.0 and 8.7 → 11.2; L+G4: 8.3 → 11.0, first to last fifth). So the variance pooled there is too small and those $\tau_{100}$ are too low. **This also takes back part of §3.2:** the agreement of the standard deviation (2.76 against 2.66–2.87) was agreement with a value that is itself too
  low; the proxy underestimates the spread of the loops by about a quarter. The ranking of the arms is not affected as far as can be seen.
- **The full sweep has the same gap.** In campaign H31 at 40 nodes × 24 h, arm FG (all plain families and N pairs), the line export has $\tau_{100}\approx63$ against 11 for the hydro contrast: the likely reason is that single links and angles, with the residuals
  taking the difference, hardly move loops. Whether a loop draw closes the gap there is not tested.
- **Cost.** One draw per link and step, $O(L)$ each. The number of DC links does not grow with the grids used (8, 27, 4 at 40, 76, 256 nodes): $O(TN)$ per sweep, inside the scaling rule. Measured 0.007 of 0.59 s per sweep at 40 nodes, 0.28 of 2.2 s at 76 (37 loops, dense).
- **Not all loops** (found later the same day). Loops were built as differences of transfer templates. The 37 span only 9 of the 22 independent loops at 76 nodes, 1 of 7 at 40: links inside one AC island are in no template. Everything in this section, computed and measured, holds those links fixed. With all of them, drawing loops one by one is no longer enough at 76 nodes in the proxy (05 §5.7, [07_dump_exchange.md](07_dump_exchange.md)).
- Does it matter for the capacity scores? Not examined. Loop flows move no energy between regions, but they occupy line capacity.

## 3.5 Limits

One step at a time (the time coupling is in `proxy_spacetime.py`, on synthetic grids only); mean states stand for the distribution; walls are quadratics; the hydro contrast and the cost are not modelled. At 76 nodes the cost has a slow component
($\rho(100)\approx0.45$) in every arm without loops; loop draws unlock part of it (§3.4), whether all of it is open. For predictions with response-shaped moves on the real grids see `NEW=1`: they gain little on the line export (74–77 against 80–88 sweeps,
because loops dominate it) and much on the net export (2.2 against 7.5–13).
