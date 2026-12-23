# 9. Stores: why pairs in time stall at 76 nodes, and the joint move with the stores

2026-12-23. Answers the three requests that follow from [move_ladder.md](../docs/move_ladder.md) §14: a prediction (§9.1–9.3), a definition (§9.4), the numbers on condition (M) (§9.5).
**Written before the result of the other session on the part across steps.** Known to me beforehand, from §14: that part is −107 MEUR between sweep 562 and 2000, a bound without network falls by about the same, more charging in days 31–60 and 181–240, more release in days 271–330. Used: the states at sweep 562 (76 nodes) and 3 000 (40 nodes) and their one-step optima. From the state at sweep 2000 only the counts of §9.5.
Scripts: `check_pairs.py`, `check_fall.py`, `check_margin.py` (1–3 s each).

## 9.1 What the pair can and cannot do

`:upair` shifts energy of a store between two steps; the gas unit of its node takes the change of power, and it stays in its box (outside, `gen_c` charges the wall). So:

- **Between two steps in which the own gas unit runs the shift is free**, and as large as that unit's output.
- **A pair never touches a surplus by itself.** Holding water back at a surplus step raises the own gas there; a later draw of the fast families cancels it against the surplus *of the same node*. If the surplus is at another node, nobody cancels it.
- Where the price $\pi_n$ of the node is below the cost of gas $c=120.5$, the own gas unit is at its lower limit, with mean output $1/(\beta(c-\pi_n))$: 200 MWh per step at $\pi_n=0$. **That is then the size of a draw**, against a turbine that moves 24 GWh per GW and day.

In short: *the pair works between steps in which the own gas unit sets the price, and stalls elsewhere.* The follower has to be whoever sets the price at that step, wherever it is.

Measured on the states:

| | 40 nodes | 76 nodes |
|---|---|---|
| steps with at least one line that carries a price | 3 % | **96 %** |
| own gas at steps with positive price, large hydro nodes | 550–1 100 MW | **8–70 MW** (nodes 70, 3, 64, 71, 72, 45, 30) |
| sweeps per redraw of a store's power at one step¹, median by power | 23 | 27 |
| the same, 90 % quantile by power | 99 | **349** |
| the slowest stores | 99 (node 0, pumped) | **5 800 and 1 850 (nodes 70, 3)**, 350, 240 (71, 64), 150, 94 (0, 69, pumped) |
| the same with a follower that is the price region instead of the own unit, 90 % | 32 | 35 |
| full or empty in between is tighter than the turbine | 4 % of draws | 6 % of draws |

¹ Variance of a uniform law over the rating, divided by the mean square of a draw (05, Prop. 1). A lower bound for the time, since it presumes that the own gas unit is refreshed between the draws.

- *Not the cause:* the reservoir limits (last row), and the distance in time as such. With uniform pairs a coarse mode relaxes as fast as a single step; draws over 120–183 days are only half as long as those over a few days.
- *The typical store is not slower at 76 nodes.* A few are, by a factor of 10 to 200.
- Nodes 70 and 3 are one export zone behind two lines (1.7 and 3.4 GW). Its price is −5 in 57 % of the steps, 0 to 12 in 40 %, that of gas in 3 %. At 40 nodes no such zone exists: a low price is low everywhere.
- *Why free followers of any kind (FGKF) do not help:* the right partner at the surplus step is one of 1 to 3 nodes out of 76 and of the right kind, the partner at the other step needs a free path. An estimated 0.3 to 1 % of the draws qualify, about two per store and sweep, and only over lines with room.

## 9.2 How much can still be gained, and by whom

$V(x)$, the sum of the one-step optima at storage powers $x$, is convex with the node prices $p$ as slope. So
$$V(x)-V(x')\ \le\ p\cdot(x-x'),$$
and the fall is at most the best shift of every store on its own at fixed prices, one small linear program each. MEUR per chain:

| | 40 nodes, sweep 3 000 | 76 nodes, sweep 562 |
|---|---|---|
| hydro | 29 (1.4 per GW) | 187 (2.1 per GW) |
| pumped, in `:upair` | 68 | 353 |
| pumped, **not** in `:upair` (short, or no gas at the node) | 98 (6.4 per GW with the row above) | 226 (11.7 per GW with the row above) |
| all | 195 | 766 |

An upper bound; part of it is thermal and stays, as the 40-node column shows, where nothing slow is left. The excess per GW at 76 nodes over 40 nodes is about 260 MEUR for the pumped stores and 60 for hydro. The zone {70, 3} can contribute at most 43 MEUR: its water moves between prices of −5 and 11, not to the price of gas.

*Correction (2026-12-23, found by the other session, checked against `model76.h5` and the code).* `:upair` takes every store with at least `storage_long_hours` = 24 hours, not 100 as first assumed: 15 of the 43 pumped stores at 76 nodes instead of 8, and the hydrogen stores. The two rows of pumped stores above are corrected (before: 29 and 137 at 40 nodes, 205 and 375 at 76); their sum and all other rows were not affected. The prediction below is unchanged as written.

## 9.3 Prediction

1. **Mechanism.** The part across steps is slow because the stores' partner in the pair is the own gas unit, while the price is set elsewhere. Congestion is what is new at 76 nodes, not size, and not time distance.
2. **Who.** By first-order attribution (node price at sweep 562 times change of the store's power between the states): the **pumped stores carry the larger part of the 107 MEUR**, at least 60 %; the zone {70, 3} at most 15 %; the other hydro the rest. Largest single stores: nodes 69, 4, 0, 26 (pumped).
3. **Distances.** Zone {70, 3}: seasonal, water released from day 120 to 270 at a price of −5 belongs into days 300 to 60, 60 to 180 days away. Pumped stores: as far as their energy lasts, days to weeks; only the long ones (69: 19 days at full power, 26: 51, 25: 31, 0: 13) can show up in the seasonal contrast.
4. **Remaining at sweep 2000:** the release of the zone at negative prices (1.43 TWh at sweep 562) falls, but not to the 0.0x TWh of the other nodes; with 5 800 sweeps for node 70, at least half of its share is still there.
5. **With the joint follower** (§9.4) the slow stores need 1.6 to 80 sweeps instead of up to 5 800, and the part across steps settles within about 100 sweeps.

*Confidence:* 1 high, 3 and 4 fair, 2 moderate (the bound does not say how the fall is divided), 5 moderate (it uses a price region without lines as follower).
*Would refute it:* a fall carried mostly by hydro with running own gas; or an arm with own-gas pairs that settles once the pumped stores are included.

**Outcome** ([../docs/move_ladder.md](../docs/move_ladder.md) §14, "The part across steps", measured by the other session after this was committed). Point 2 holds: pumped stores 71 to 77 %, the zone 10 of 104, nodes 69, 4 and 26 the largest three; node 0 is only seventh. Point 3 holds for the pumped stores: periods of 7 to 30 days carry most.
**Point 1, the mechanism, is not confirmed and not refuted:** typical draws look alike at 40 and 76 nodes, and the few very slow stores were not examined singly. Points 4 and 5 were not tested. The confidence "high" for point 1 was too high.

## 9.4 The joint move with the stores

**Table.** For every step $s$ the tight coordinates $J_s$ and the matrix $W_s=u\,u_J^{-1}$ of [07](07_dump_exchange.md) §7.3. New: for every node $n$ with a store the response to one more MW of demand at $n$,
$$\rho^s_n=v_n-W_s\,(v_n)_{J_s},\qquad v_n=\text{+1 MW from the gas unit at }n\text{ (or from less dump there).}$$
It balances the extra MW, leaves every tight coordinate where it is, and does not depend on which $v_n$ was taken. One product with the factor that exists already.

**Draw.** A store $q$ at node $n$, steps $a\ne b$, the energy $t$ by which its level rises at the instants $a+1\dots b$.

1. $a$ uniform; the separation with probability ½ uniform on $1\dots T-1$, with ½ dyadic: $j$ uniform, then uniform in $[2^j,2^{j+1})$.
2. The store's load changes by $x_a(t)$ and $x_b(t)$ (with losses, kink at the change between charging and releasing). The dispatch follows: $(y,u,\theta)_s\mathrel{+}=x_s(t)\,\rho^s_n$ for $s=a,b$.
3. $t$ from the exact law on the first-exit region of the level, with the kinks of both steps: gas boxes, line and link limits, the sign of the residual at the nodes whose dump moves, rating.

*Invariance.* $(e,z)\mapsto(e,\,z_s-\rho^s_n\,x_s(e))$ is a shear with determinant 1, as for `:upair`. The table comes from a pilot state and is frozen, so the draw is a heat bath.

**All pumped and hydro stores take part** (91 at 76 nodes instead of 63, see the correction in §9.2): no gas unit at the node is needed.
**How many:** $T$ per store and sweep, as now. **Work:** $2(N+L+U)\approx470$ terms per draw, $1.6\cdot10^7$ per sweep, about 1.5 times the joint exchanges of 07. The range of the level needs a segment tree, $O(\log T)$.
**Status: deviation** from the scaling rule: $O(T\,N_s(N+L))$ per sweep, $N_s$ the number of stores.
**Tables age.** A shift of gigawatts changes which lines are tight. Use the directions of two or three pilot states side by side (06, Theorem 5: near a change of basis both are needed).

It contains the joint exchange within a step as the case of a store that does not move, and `:upair` as the case without tight lines.

**Superseded in part.** The project owner has accepted a density that vanishes at the limits (08 §8.2). There the same directions come out of one factorisation, for all stores and steps at once and with a proved rate ([10_beyond_lines.md](10_beyond_lines.md)). This move is then worth building only as a test of prediction 5.

## 9.5 Condition (M) and the size $r+2$

(M) of [05](05_joint_exchanges.md) §5.4 asks for a unique optimum and for basic coordinates far from their walls. From the one-step optima (1 460 per state):

| | 40 nodes | 76 nodes, sweep 562 | 76 nodes, sweep 2000 |
|---|---|---|---|
| a unit at a limit with reduced cost 0: optimum not unique | 85 % of steps | 92 % | 93 % |
| a price setter, free line or free link closer than 100 MW to a wall | 47 % | 64 % | 67 % |
| closer than 400 MW | 96 % | 99 % | 99 % |
| lines at a limit, median (largest) | 3 (10) | 15 (24) | 15 (24) |
| **lines that carry a price**, median, 90 %, largest | 0, 0, 10 | **2, 7, 19** | 2, 7, 18 |
| size $r+2$ with those lines | 2, 2, 12 | **4, 9, 21** | 4, 9, 20 |

- **(M) holds in practically no step.** All gas units cost the same, so in nine steps of ten the optimum is a face, not a corner. $M_b$ is hundreds of MW, and at that distance 99 % of the steps have a wall. Theorem 3 does not describe this model at this temperature. It explains why the directions are right, not how fast they are.
- Of 15 lines at a limit only 2 carry a price. The solver returns one corner of a flat face; the other 13 are accidental. Counting lines at a limit overstates $r$.
- An exchange over the priced lines needs 4 partners in the median step, 9 in one step of ten.
