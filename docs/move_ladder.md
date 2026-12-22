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
