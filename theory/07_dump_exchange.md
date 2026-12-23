# 7. Prediction: why the cost at 76 nodes settles slowly, and the move against it

Written 2026-12-23, **before** the diagnosis on the real states (`results/diag76/steps.h5`, by the other session) was seen. Observation to explain: in campaign H31, 76 nodes, arm FG, gas and dump fall together over the last 1 000 sweeps, by 0.43 and 0.44 TWh.

## 7.1 Two corrections to the proxy

- **Dump is a unit.** In every step of the 76-node state 62 to 74 nodes dump something while gas runs elsewhere. The proxy of [03](03_certificate.md) had gas units only. Now every node also has its dump as a coordinate (bounded below by 0), and the plain families are included: each voltage angle and each link once per sweep, the dump at the ends taking the difference; gas against dump at each node.
- **All loops.** The transfer templates of `gpair` contain only 9 of the 22 independent loops at 76 nodes and 1 of 7 at 40: 11 (6) DC links lie inside one AC island and are used by no template, two more links between islands neither. All results of 03 on loops, computed and measured, hold those links fixed. `all_loops` in `scripts/certificate.py` now gives the complete set.

## 7.2 Prediction

`scripts/dump_check.py`, all 365 steps, 4 chains. Total dump of a step (= total gas up to a constant, storage held): autocorrelation after so many sweeps, and the slowest mode.

| moves per sweep | 76 nodes: 10 / 100 / 500 / 1500 | slowest mode (median) | 40 nodes: 10 / 100 / 500 / 1500 |
|---|---|---|---|
| full sweep with $N$ pairs (as H31 FG) | 0.25 / 0.23 / 0.22 / 0.20 | > 10⁶ | 0.02 / 0.01 / 0.01 / 0.01 |
| the same + every loop | 0.24 / 0.19 / 0.13 / 0.08 | 10⁴ | 0.02 / 0.01 / 0.00 / 0.00 |
| **joint exchanges** (§7.3) alone | 0.00 / 0 / 0 / 0 | 3.6 | 0.00 / 0 / 0 / 0 |
| the same, basis from one earlier state | 0.00 / 0 / 0 / 0 | 4.9 (at most 85) | 0.00 / 0 / 0 / 0 |

1. **There is a slow part within the steps at 76 nodes**, invisible at 40. About a fifth of the dump's variance is not forgotten in 1 000 sweeps.
2. **It is narrow lines, not cost differences** (in the terms of 05 Prop. 1). The slow part consists of line flows (0.51), dump (0.23), links (0.16) and gas (0.11). DC links of 15 to 30 GW sit behind AC lines with a few MW of room: a single link or loop can move only as far as the tightest line it crosses, while a combination that leaves the tight lines alone could move by gigawatts.
   Inferred from the composition; Prop. 1 itself was not evaluated, the unit costs are not in the file.
3. **Few steps carry it**: 17 % of the steps keep more than 5 %, and half of the slow variance sits in 3 of 365 steps. The twenty largest are steps 56, 105, 111, 113, 114, 116, 128, 129, 133, 135, 136, 143, 144, 175, 176, 179, 192, 193, 258, 259 (from 1; mostly mid-April to mid-July). All: `results/theory/dump76_steps.csv`.
4. **Drawing every loop does not remove it**, joint exchanges do.

*Would refute it:* an excess over the one-step optimum that is not concentrated in those steps or does not fall between the two states; loop draws that level the cost by themselves.

*What it cannot say.* The proxy holds the storage, so it does not exclude a second slow part across steps; at 40 nodes that is what was found (move_ladder.md §11). It gives the share of a *fluctuation*, not the size of the present excess: that depends on the start. A few steps dominate, so the shares are uncertain (45 sampled steps gave 0.09 instead of 0.22 after 500 sweeps).
The mean states come from sweep 562, which is not in equilibrium.

## 7.3 The move

**Table**, per chain and step, built once from a pilot state and then frozen (or renewed rarely, [06](06_near_degenerate.md) §6.3):

1. Coordinates and widths, in MW. Gas $y_n$: $w=\big((y+5)^{-2}+(\kappa-y+5)^{-2}\big)^{-1/2}$. Dump $d_n=(-r_n)_+$: $w=d+5$. Line flow: $w=\big(\max(s-f,1)^{-2}+\max(s+f,1)^{-2}\big)^{-1/2}$; link flow the same with its capacity.
2. The space of balanced changes: $+1$ MW from gas at $n$, $+1$ MW from less dump at $n$, any combination with sum zero, and all loops. Dimension $D=N_{\rm gas}+N-1+K$ with $K$ independent loops: 173 at 76 nodes. Orthonormal basis $u$ of it in units of the widths.
3. The basis $J$: $D$ rows of $u$ of locally largest volume. Pivoted QR of $u^\top$, then swap while an entry of $u\,u_J^{-1}$ exceeds 1.01 (05, Theorem 6).
4. The directions: the columns of $u\,u_J^{-1}$, back in MW: $(\delta y,\delta u,\delta\theta)$ with $\delta\theta$ from the net injections of each AC island. The dump needs no entry; it is the residual.

**Draw.** Every direction once per step and sweep, in an order that does not look at the state. $t$ from the exact law along $(y,u,\theta)+t(\delta y,\delta u,\delta\theta)$ with all kinks: gas boxes and vintages, the sign of the residual at the nodes whose dump moves, line limits, link limits. Held: storage and every other tight coordinate. A direction is a straight line and is fixed beforehand, so the draw is a heat bath and the target is unchanged.

**What it looks like.** Mostly pairs: a unit (gas or dump) against one of the few widest units of the step (90 % shift two), *with the DC links re-routed so that the tight lines keep their flow*. In a step 16 lines and 8 links are held on average. Neither half is enough: pairs over re-routed templates with random partners leave 0.04 after 100 sweeps where the joint exchanges leave nothing, releasing only tight lines and links leaves 0.03 (sample of 45 steps, plain pairs 0.10).

**Shapes and work.** Fixed: $D$ directions with $N$ gas, $U$ link and $N$ angle entries. $D(L+U)\approx27\,000$ line terms per step, 2.3 times those of $N$ pairs. **Status: deviation** from the scaling rule: $D$ and $L$ both grow with $N$, and a unit's move changes the flow on 72 of 130 lines by more than 1 %. Whether the directions can be cut to a neighbourhood is open. For the question at 76 nodes this does not matter; for full Europe it does.

## 7.4 Compared with the diagnosis

The other session measured the excess step by step in both states (move_ladder.md §14, mean of four chains).

- *Held:* a slow part within the steps exists, it sits in a few steps, and the first two of the list (193, 175) are the first two measured. The twenty named steps carry 40 % of the fall of the excess; 8 of them are among the measured top twenty, 1.1 expected by chance.
- *Did not hold:* the concentration. The other 60 % is spread over the year; the rank correlation of the predicted slow variance with the fall is 0.37 (0.74 with the excess itself).
- *Not covered, as said in §7.2:* 63 % of the slow cost is across steps, in the timing of the stores. That is [09_stores.md](09_stores.md).
