# The move ladder: test cases from the ground up, and the tilt moves (E48)

> Development note of experiment E48 ([experiments.md](experiments.md)). The user, 2026-12-22: "We should really make sure we have
> fixed weather year mixing before we do the sampling over weather years", and "Build a hierarchy of test cases that can exercise the
> moves from the ground up. Implement all moves that theory and our work so far suggest are required. Test them." Code: `ladder/`
> (standalone Julia, not the sampler). A move that passes is ported to `device/src`, which stays the ground truth of the sampler.

## 1. The question
Fixed weather, fixed capacities: is there a set of moves with sweep cost O(TN log TN) whose number of sweeps to an independent
sample, and whose number of cooling sweeps to the LP optimum, grow at most logarithmically in T and N?

## 2. The tilt move
**Why coarse line moves failed (E36).** An additive move over m slots stops at the nearest of m walls. The slack chart (:X) reaches all walls
together, but it consumes slack in *both* halves (output down to 0 in one, headroom down to 0 in the other), so its Jacobian
(1 − E/M)^(2(m−1)) falls to first order in E and holds the draw at one slot's slack. That is a property of these charts, not of coarse
moves: st_hierarchy.md §3 ("no single line move can do better") is too strong.

**The chart.** Slot x_j in [l_j, h_j], u = (x − l)/(h − l), z = logit u. A set A is raised by E by one common shift a of its z_j ("a price
change"), Σ_A x_j(z_j + a) = S_A + E. With w_j = (h_j − l_j) u_j (1 − u_j) = dx_j/dz_j and W = Σ_A w_j, in the coordinates (S_A, differences of z):
∏dx = (∏w_j / W) dS_A d(shape), so the map x → x(E) has log-Jacobian  J_A(E) − J_A(0),  J_A = Σ_A log w_j − log W.
Shifts compose (E then E' = E + E'), so a draw of E with density ∝ π(x(E)) exp(J_A(E) + J_B(−E)) for the exchange (A up by E, B
down by E) leaves π invariant (generalised Gibbs along a one-parameter group with its invariant measure; Liu and Sabatti 2000, from memory).

**Why it scales.** dJ_A/dE = Σ_A (1 − 2u_j)/W is O(1) in m, and enters with opposite signs from A and B; the difference is a price difference, which
at equilibrium balances the cost difference. The draw of E then has width of order √m slots' slack, the equilibrium width of the
contrast between the halves. Dyadic windows with these draws are a Lévy (midpoint) construction by Gibbs steps.
Slots pinned near a bound have w_j ≈ 0: the exchange goes to the marginal slots by itself (what the archived toy's slack-node pairs did by
construction), and the chart is multiplicative near a wall, so it follows the 1/β shrinkage of cooling.

**Prototype** (`ladder/prototype/tilt_flat.jl`; slots in [0, 1] with fixed sum, dyadic windows with a random offset; integrated
autocorrelation time of the contrast between the two halves, sweeps):

| | T = 16 | 64 | 256 | 1 024 | top-level step / √T |
|---|---|---|---|---|---|
| flat, additive | 4.8 | 21 | 30 | 89 | 0.053 → 0.007 |
| flat, slack chart | 7.5 | 29 | 84 | not closed | 0.037 → 0.004 |
| **flat, tilt** | **1.7** | **2.0** | **2.2** | **2.5** | 0.131, 0.125, 0.126, 0.123 |
| seasonal cost, β = 3, tilt | 2.1 | 2.1 | 2.7 | 2.3 | 0.109 → 0.110 |
| β = 30 (most slots pinned), tilt | 11 | 4.5 | 5.6 | — | 0.027 → 0.032 |

The additive and slack times at T ≥ 256 are underestimates (chains of 4 000 and 1 500 sweeps). The level-1 pairs are additive in every arm.

## 3. Moves
| name | move | cost per sweep | role |
|---|---|---|---|
| `pair` | exact exchange of two slots of a conserved sum (same node and step; adjacent steps of a storage unit) | O(TN) | smoother |
| `rpair` | the same, random partners | O(TN) | control (n log n on the flat simplex) |
| `addwin` | additive dyadic window (E36) | O(TN log T) | control, expected to fail |
| `traj` | exact lattice draw of a storage trajectory (`device/src/ehmm.jl`), K fixed | O(TN K²) | smoother in time; SoC box |
| `level` | uniform shift of a unit's stored energy within its room | O(TN) | the level |
| `twin` | tilt exchange between the halves of a dyadic window of one storage unit, the node's units following | O(TN log T) | seasonal modes |
| `scell` | tilt exchange between sibling cells of the node tree at one step, flows following | O(TN log N) plus the flow solve | regional modes, exports |
| `stwin` | storage of a cell between the halves of a window, the dispatch of a larger cell following at every step, flows following | O(TN log T log N), or one level pair in turn | combined modes |
| `loop` | flow around a cycle (local potential moves) | O(TN) | smoother of the grid |

**Followers.** Storage release p_j changes by δ_j at step j; the follower set F_j (the node's or the cell's units at that step) takes −δ_j by its own
tilt, with its factor J_F. The map is triangular (release first, followers given their total), so the Jacobians multiply. The release's
box is its power box cut by what the followers can take, [n_j − Σh_F, n_j − Σl_F] with n_j = p_j + Σ_F x: n_j is constant along the move, so the
chart is too. A slot on or outside its box (soft walls) is frozen: it does not move, and stays frozen along the line.
**SoC.** Release is monotone in E at every slot, so the stored energy at every instant is monotone and the feasible E form an interval.
**Flows.** On a tree the flows follow from the injections. A binding line inside a cell blocks a flat tilt (the nearest wall again); the
remedy is nesting: the export of a subtree behind a line is itself a slot with the box [−F, F], and its units follow by their own tilt.
On a meshed grid the potentials follow by a (local) Laplacian solve. This is the least certain part.
**Drawing E.** Shrinkage slice from the full bounded interval: exact, no tuning, O(log) evaluations.

## 4. Rungs
Every rung has scalable T and/or N, an LP optimum (closed form or HiGHS), and two far-apart starts.
| rung | system | exercises | truth |
|---|---|---|---|
| R0 | flat slots with fixed sum, with and without upper bounds | tilt identity, `twin` | Dirichlet moments |
| R1 | merit order: one node, one step, many units with a cost spread | cooling, pinned slots | small cases by enumeration; LP by sorting |
| R2 | one storage unit and gas at one node, T steps, seasonal, daily and random load; energy box slack | `twin`, `level` | LP |
| R3 | R2 with a binding energy box: hydro with inflow (2 000 h) and battery (6 h) | `traj` with `twin` | LP; small T by quadrature |
| R4 | chain or tree of N nodes, one step, line limits slack / binding | `scell`, nesting | LP |
| R5 | meshed grid (DC flow), one step | `scell` with solves, `loop` | LP |
| R6 | chain/tree × time, storage at some nodes only | `stwin`: storage exported to gas elsewhere | LP |
| R7 | grid × time, several storage classes, renewables, shedding, soft walls as in the sampler | everything | LP |
| R8 | the real 40-node dispatch (weather 2013), then 256 | port to `device/src` | H15, H23 controls |

## 5. Measurements
- **Exactness** (gate): conserved sums; the map's inverse and composition; the log-Jacobian against finite differences; small cases against
  exact distributions.
- **Mixing**: integrated autocorrelation time of the coarse contrasts in time and space, the e-folding of the gap between far-apart starts, split
  R-hat over the starts; every time with whether the window closed.
- **Cost**: seconds and slot evaluations per sweep.
- **Cooling**: β doubled every s sweeps from β₀ to β₁; the smallest s whose final excess over the LP optimum is within 1.5 times the
  equilibrium excess at β₁; hence total cooling sweeps against T and N.
- **Ablation**: each rung with the tilt moves off, and with `addwin` in their place.

## 6. Predictions (2026-12-22, before the rungs are run)
1. R0–R2: time of the coarsest contrast at most c (1 + log₂T) with the tilt moves, growing as a power of T without.
2. R3: `twin` alone is slowed where the energy box binds; with `traj` at fixed K the time stays logarithmic.
3. R4: logarithmic with slack lines; with binding lines a flat tilt fails and nesting restores it.
4. R5: a tilt with solves works where few lines bind; congested meshes are the likeliest failure.
5. R6: needs `stwin`; `twin` and `scell` alone leave the exported seasonal mode slow.
6. Cooling: s bounded, so total sweeps O(log(β₁/β₀)) times the mixing time.
**Failure rule**: a rung fails if a coarse contrast's time grows by more than a factor 2 per factor 4 in T or N over the last two sizes, or
its window does not close. A failed rung is understood before the next one is built.

## 7. Results, R0–R4 (2026-12-22, login01)
Code `ladder/` (`campaign.sh`, `summary.jl`; julia 1.12.2). 262 exactness checks pass (map inverse and composition, log-Jacobian against finite
differences with followers and nesting, small cases against importance sampling). No run broke a limit (max 4·10⁻¹⁰).
τ of the coarsest contrast in sweeps at sizes 16 / 64 / 256 / 1 024 / 4 096; × = window not closed (no value); 4 chains, 2 from each start; every arm contains the
smoother (`pair`, and `level` with storage).

| rung | smoother | `addwin` | best other | tilt moves |
|---|---|---|---|---|
| R0 flat, box | 14 / 220 / × / × / × | 3.9 / 16 / 73 / 296 / × | | **1.7 / 1.9 / 1.9 / 2.0 / 2.1** |
| R1 merit order, β = 10 | 17 / 278 / × / × / × | 3.6 / 17 / 67 / 207 / 505 | `rpair` 2.3 / 2.5 / 2.5 / 2.5 / 2.5 | **1.8 / 2.0 / 2.1 / 2.2 / 2.2** |
| R1, β = 300 | 208 / × / × / × / × | 39 / 385 / × / × / × | `rpair` 6.4 / 22 / 36 / 29 / 29 | **3.2 / 7.3 / 19 / 24 / 25** |
| R2 storage, box slack, β = 10 | 63 / × / × / × / × | 9.6 / 31 / 97 / × / × | | **4.2 / 5.8 / 7.1 / 7.1 / 7.4** |
| R2, β = 100 (to 1 024) | 58 / × / × / × | 8.4 / 30 / 98 / × | | **13 / 31 / 39 / 44** |
| R3 hydro and battery, β = 10 | 49 / × / × / × / × | 9.3 / 43 / 144 / × / × | `traj16` 5.4 / 52 / × / × / × | **`twin` 4.0 / 4.6 / 4.0 / 5.2 / 4.3** |
| R3, β = 100 (to 1 024) | 104 / 66 / × / × | 43 / 20 / 30 / 69 | `traj16` 24 / 14 / 16 / × | `twin` 28 / 13 / 16 / ×; **with `traj16` 16 / 5.7 / 8.2 / 13** |
| R4 chain, slack lines | 391 / × / × / × / × | 68 / 359 / × / × / × | | **flat 5.8 / 5.8 / 5.8 / 5.5 / 4.6**, nested 5.5 / 5.2 / 6.0 / 6.8 / 5.8 |
| R4 comb, a binding line at every other node | 48 / × / × / × / × | 26 / 223 / × / × / × | flat tilt 16 / 82 / × / × / × | **nested 4.0 / 5.5 / 5.3 / 6.6 / 6.0** |

- **Cost.** Time per tilt sweep grows with an exponent 1.17–1.33 in the size over 64–4 096 (between n log n and n log²n): the slice starts from the whole feasible
  interval, whose width against the draw's grows with the window. `traj`, `pair`: linear.
- **Cooling** (β doubled every s sweeps to 128–1 024; smallest s whose excess over the LP optimum is within 1.5 times the equilibrium's; sizes 16 to 1 024): tilt
  moves 1–4 at every size on every rung (R1 2/4/4/4, R2 1/1/1/1, R3 2/2/2/2, R4 comb nested 4/2/2/4). Without them: more than 1 024 from size 256 on (additive 2/4/16/64 on R2).
  One seed, four chains.
- **Predictions.** 1 holds. 2: at β = 100 `twin` alone fails at 1 024, with `traj` at fixed K it closes, still rising slowly (at β = 10 the box is hardly
  reached: no test). 3 holds on the comb (a chain with every line binding is local and tests nothing). 6 holds up to 1 024.
- **Safeguard for any port**: Newton for the common shift inside a bracket can stall when most slots are pinned; bisect unless the step at least halves.

**What this does not show yet.**
1. *Random pairs do as well on R0 and R1*, at about a hundredth of the cost (the n log n theorem on the simplex): these two rungs do not show that the tilt is needed. On
   R2 and R3 the corresponding move (two random steps of a storage unit, the sampler's `:slong`) was not run. In the real system `:slong` does not mix the seasonal
   contrast (H15, H18). If it does here, R2 and R3 miss what makes the real case hard.
2. The storage systems are synthetic: smooth load, three gas tranches, hard walls. A rung with the real nodes is needed before the grid × time rungs mean anything for T.
3. Meshed flows (R5), exports of stored energy (R6) and all together (R7): not built.
