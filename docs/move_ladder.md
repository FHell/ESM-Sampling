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

## 8. Results: random pairs in time, real nodes (R3r), meshed grid (R5) (2026-12-23, login01)
τ of the coarsest contrast in sweeps; × = window not closed. All checks pass (18 test sets). `ladder/scripts/campaign2.sh` (collected from the
runs, not itself run end to end).

**R3r: real storage nodes.** One node at a time of the 40-node model (weather 2013, state of campaign H23's control run, costs and β_v of the sampler), everything
outside the node held. Half-year contrast of the stored energy, T = 365, five hydro units (104, 102, 110, 114, 105 of valley.md):

| move (with the smoother) | τ, sweeps | s per sweep (unit 104) |
|---|---|---|
| random pairs, all units of the node follow in proportion (the rule of the sampler's `:slong`), T draws per sweep | × at all five, up to 27 000 sweeps | 1.2·10⁻³ |
| **random pairs, only the gas unit follows, T draws** | **4.5 / 4.1 / 4.3 / 3.4 / 3.3** | 4·10⁻⁴ |
| the same, 32 draws | 47 / 44 / 44 / 43 / 32 | 2·10⁻⁴ |
| random pairs, units follow by tilt, T draws | 61 / 12 / 19 / 8.4 / 8.9 | 2.6·10⁻³ |
| `traj`, K = 64 (followers by tilt, not the device's gas-only rule) | × / 46 / × / 60 / 61 | 1.5·10⁻² |
| `twin` (tilt windows) | × / × / × / 24 / 20 | 1.8·10⁻² |

Gas-only pairs at finer steps: 3.9 (unit 104) and 3.3 (102) at T = 1 460, 4.2 at 8 760; cost ∝ T^1.1.

- **What blocks the sampler's move is its follower rule, at least within a node.** In proportion, every unit has to move, and the first one at its bound (nuclear at capacity)
  stops the draw: median 96–117 MWh per draw, as in the real system (112–163, st_hierarchy.md §10.1). Gas against gas is cost-flat and blocked only by the gas
  unit and the reservoir: 560–610 MWh median, mean 1.6–7 GWh.
- **The theorem of st_hierarchy.md §10.3 then applies**: random partners at all separations on a flat landscape, O(T) draws per sweep, a number of sweeps independent of T. §10.2 there
  concluded from single draws that the unit rule in time has no drift toward the other start; sweeps were not run. With T draws per sweep it mixes; with a fixed number
  of draws τ grows as T/draws.
- **The tilt windows are not the right move for this case.** They move every follower, the pinned cheap ones included. Not tested: tilt windows with gas alone following.

**R2, R3 with random pairs in time** (followers by tilt, T draws; T = 16 to 4 096): R2 4.6 / 5.6 / 5.6 / 4.9 / 5.7 at β = 10 and 11 / 19 / 20 / 20 / 26 at β = 100, as good as `twin` at an eighth of
the cost; R3 at β = 10 4.1 / 5.0 / 5.7 / 4.4 / 7.0. R3 at β = 100, with the energy box binding, 30 / 15 / 33 / 55 / ×: growing, where `traj16` with `twin` gives 16 / 5.7 / 8.2 / 13.
So R0–R3 do not need the tilt except where the energy box binds.

**R5: meshed grid, one step** (N = 16 / 64 / 256 / 1 024 / 4 096; net export of one half):

| lines binding at the optimum | smoother | additive | tilt cells | tilt cells, lines at their limit held |
|---|---|---|---|---|
| none | × at all | 17 / 174 / × / × / × | **3.9 / 6.2 / 4.9 / 6.9 / ×** | |
| 5 % | × at all | 17 / 81 / 152 / × / × | **3.9 / 4.5 / 5.7 / 6.9 / ×** | 3.9 / 5.0 / 5.8 / 9.4 / × |
| 20 % | × / 314 / × / × / × | 18 / 16 / 34 / 37 / × | 4.4 / 4.6 / 8.6 / 14.2 / × | 4.5 / 5.8 / 11 / × / × |

- The potentials follow by a fixed operator (a solve on the cell and a halo, the leak taken by the units of the ring); cost exponent 1.34 over 64–4 096, about 1.2 at the top.
- N = 4 096 is unresolved everywhere (52–256 sweeps). At 20 % the growth is 1.9 and 1.65 per factor 4: inside the failure rule, but doubtful.
- With binding lines the draws no longer grow with the cell (20 %: they shrink, 0.21 to 0.10): the nearest line wall stops them, and the blocking lines are spread out, so
  cells cannot be cut along a few of them. Open remedy: random long-range exchanges with a flat cost, or draws that go on past a line by holding it from there on.
- Cooling to the optimum: 4–8 sweeps per doubling of β at N = 16 to 256.

**Revised reading of the two ingredients.** (1) Exchanges between *marginal* units (cost-flat, nothing pinned has to move), (2) partners at *all* distances, O(1) draws per slot and
sweep. Where both hold, plain pairs mix in O(log) sweeps and are cheapest. Tilt cells are for couplings that pairs cannot cross: binding energy boxes, lines, networks.

**Next.** The gas-only pair move with O(T) draws per unit on the real 40-node dispatch, against the known equilibrium of H23 (hydro half-year contrast −10.15 TWh, PHS −0.95). Only
this tells whether the network adds a barrier of its own.

## 9. Results: gas-only pairs on the real 40-node dispatch (2026-12-23, login01)
Fixed weather 2013 and capacities of campaign H23, 40 × 24 h, 4 chains. New kernel `:upair` (`device/src/upair.jl`, array form, not scheduled; `device/test/test_upair.jl`):
random pairs in time with only the node's gas unit following. Runs: `device/scripts/upair_check.jl` (per sweep: the fast families, then T draws per long-storage unit),
`upair_transplant.jl`; output in `results/upair/`. Hydro half-year contrast in TWh (all 16 units; benchmark of H23 −10.15, reached there by `traj`):

| start | present moves (`:slong`) | with `:upair`, T draws |
|---|---|---|
| H23 control, −8.2 to −8.7 | unchanged after 105 sweeps | −9.2 to −9.4 in 5–10 sweeps, then **flat** to 122 sweeps |
| H23 `traj`, −10.0 to −10.3 | — | stays (sd about 0.10) |
| two far-apart starts, gap 7.5 | +0.8 / −5.3 after 105 sweeps | −3.3 / −6.4 after 125: gap 3.9 within about 5 sweeps, then slow |

- **Fast, but not sufficient.** The move does in 5–10 sweeps what the control did not do in 20 000, then stops at a value that is not the equilibrium. 32 draws reach the same plateau
  about ten times slower; `:upair` alone for 600 sweeps (all else held) and five passes of the fast families per sweep give the same plateau.
- **The plateau is set by the rest of the state.** Hydro trajectories of the `traj` state put into the control state return to about −9.3 in 1–3 sweeps; the reverse goes to about
  −10.0 in 3–5. So the stored energy is in equilibrium *given* the rest, and a slow variable sits outside the storage nodes' gas–storage pairs.
- Most of the missing 0.8 TWh is one unit, 104 (−4.65 against −5.37). In far start A the gas unit at its node is at zero in 97–99 % of the steps: the only follower is pinned.
- `:upair` covers the long units only (`storage_long_hours`): 3 of 21 PHS units (2.03 of 2.14 TWh), all 16 hydro and 40 H2 units. Every node has a gas unit.
- Cost: `:upair` 0.07–0.10 s per sweep against 8–10 s for the fast families. The range scan is O(T) per draw, so O(T²) per unit and sweep: outside the scaling rule at fine steps
  until a segment tree replaces it.

**Reading (a hypothesis; tested in §10: right about the flows, not about their half-year means).** `:upair` leaves every node's injection in every step unchanged. The seasonal pattern of exports between nodes, i.e. where the gas is burnt in
which half-year, then moves only by the local families. Gas costs the same at every node, so these directions are cost-flat too, up to the lines.

**Next.** (a) Which group of variables holds the plateau: transplant gas, flows and the other units group by group. (b) Add gas-for-gas exchanges between nodes at all distances, and
the two-step form of them (a node exports more in step a and less in step b).

## 10. Results: gas exchanges between nodes remove the plateau (2026-12-23, login01)
Same system as §9. New kernels (`device/src/gpair.jl`, array form, not scheduled; `device/test/test_gpair.jl`): `:gpair`, gas against gas between any two nodes in one step with the flows re-routed;
`:rupair`, the `:upair` line with the gas unit of any node as follower. Runs: `device/scripts/group_transplant.jl`, `gpair_check.jl`; output `results/gpair/`.

**What held the plateau** (one group taken from the `traj` state into the control state, gas covers the difference, then `:upair` alone; mean after 20 of 100 sweeps, TWh; equilibrium −10.15, unit 104 −5.35):

| group taken over | hydro contrast | unit 104 |
|---|---|---|
| none | −9.34 | −4.64 |
| all flows | −9.48 | **−5.31** |
| half-year means of the flows | −9.03 | −4.54 |
| non-gas generators / other storage / residuals (dump) | −9.08 / −9.15 / −8.71 | −4.59 / −4.62 / −4.59 |
| flows + residuals | −9.84 | −5.32 |
| flows + residuals + non-gas generators | −9.97 | −5.34 |
| flows + residuals + non-gas + other storage | −10.14 | −5.35 |

Flows are necessary (every combination with them fixes unit 104, none without does) but not sufficient; the total needs the split between gas and dump as well. It is the flows step by step, not their seasonal
means. Some of each swap falls into the residual (up to 29 TWh for the flows, 16 for the residuals), so single rows are indicative.

**With `:gpair`** (T·40 draws per sweep) and `:upair`; FG: with the fast families, UG: these two alone, all else held. Second half of each run:

| start, arm | sweeps | hydro contrast (sd) | hydro level (sd) | PHS contrast | op, 10¹⁰ EUR | dump, TWh |
|---|---|---|---|---|---|---|
| control, UG | 400 | −10.13 (0.14) | 12.9 (0.53) | −0.958 | 5.960 | 35.4 |
| control, FG | 99 | −10.12 (0.11) | 12.75 (0.75) | −0.954 | 5.960 | 35.4 |
| `traj`, FG | 97 | −10.13 (0.11) | 12.72 (0.73) | −0.955 | 5.960 | 35.4 |
| **far-apart starts, FG** | 206 | −10.12 (0.11) | 12.75 (0.76) | **−1.055** | **5.976** | **37.9** |
| the same with `:rupair` | 189 | −10.14 (0.13) | 12.73 (0.76) | −1.025 | 5.970 | 37.4 |
| benchmark H23 | | −10.15 (0.11–0.14) | 12.7 (0.75–0.79) | −0.95 | | |

- **The seasonal hydro pattern mixes.** The control reaches the equilibrium in about 15 sweeps (not in 20 000 before), the equilibrated state stays, and the far-apart starts (+3.8 / −3.8) meet: −9.6 / −9.8 after 20–30 sweeps,
  −10.0 / −9.9 after 40–50. Its autocorrelation time in equilibrium is about 3–5 sweeps (rough).
- **The far starts are not equilibrated as a whole.** Dump is 8 TWh too high after 40 sweeps, 4 after 100, 2.4 after 180; the operating cost and the PHS contrast follow. It still falls, more slowly than exponentially.
  Both starts share this excess, so their agreement does not show it: it has to be judged against the equilibrium.
- `:rupair` is not needed; it speeds up the first sweeps and perhaps the tail a little (four chains do not settle that).
- `:upair` and `:gpair` alone leave the far starts where the held variables put them (op ten times too high): the fast families are needed there.
- `:gpair` moves 4.4 GWh (median) per draw; its draws end at the gas box (95 %) and at line limits (5 %).
- **Cost.** 0.35 s per sweep against 8 s for the fast families, but O(N log N) per draw and T·N draws: O(TN² log N) per sweep, outside the scaling rule. At a fixed number of dense draws per step it would be inside, with fewer
  exchanges per node as N grows. Nothing here says how the number of sweeps grows with T or N.

**Next.** (1) What the slow tail of the far starts is. (2) How τ depends on the number of `:gpair` draws per step. (3) A form inside the scaling rule: gas-only tilt cells on the tree (R5's cells with the gas units alone
moving), since pairs at a distance d need about as many draws as nodes to move a cell's total. (4) Then sizes: 40, 76, 256 nodes and 24 h to 3 h steps.

## 11. Results: the slow tail of the far starts, and how many exchanges a step needs (2026-12-23, login01)
Same system. Logs in `results/gpair/` (`tail_*.log`, `kinds_*.log`, `ndraw_tau.log`, `far_FGK*.log`, `far_FGKF*.log`).

**What is left after 200 sweeps from the far starts** (arm FG, against 16 equilibrium chains): dump +2.05 TWh (of 35.46, sd 0.16), gas +1.07, run-of-river +0.60, nuclear +0.13, PHS charging −1.07 (of 19.89, sd 0.11). The excess
operating cost, 1.4·10⁸ EUR (0.2 %), is the gas. Two long PHS units (at nodes 1 and 4) charge too little in April to August; hydro, H₂ and batteries are at equilibrium. A dump-to-gas exchange within a step has almost
nothing to move (excess 0.05 TWh), so the guess that this is the missing move is refuted; what is short is charging from dump in one step against gas in another.

**End kinds** (`kinds = true`): each end of `:gpair`, and each of the two steps of `:upair`/`:rupair`, is the gas unit or the node's residual, drawn without looking at the state. FGK: own-node kinds and `:gpair` with kinds; FGKF: also
`:rupair` with an independent node and kind per step. Far starts, four-chain means:

| sweep | dump, TWh: FG / FGK / FGKF | op excess, 10⁸ EUR | PHS contrast |
|---|---|---|---|
| 20 | 50.4 / 44.2 / 41.8 | 14.3 / 22.3 / 18.6 | −1.05 / −1.12 / −1.11 |
| 100 | 39.7 / 37.0 / 36.5 | 3.1 / 3.0 / 1.8 | −1.08 / −1.05 / −1.04 |
| about 200 | 37.55 / 36.31 / 36.12 | 1.4 / 1.1 / 0.8 | −1.03 / −1.03 / −1.01 |
| equilibrium (sd) | 35.46 (0.16) | 0 (0.06) | −0.955 (0.027) |

- With all kinds the excess is about half, PHS throughput is restored, and seasonal hydro arrives after about 10 to 20 sweeps instead of 40 to 50. The equilibrated state stays (100 sweeps). **The tail is not removed**; what holds
  the last 0.6 TWh of gas was not identified (half of the dump excess is in July, node 29 exports too little then).
- The far starts are extreme (operating cost ten times the equilibrium's). How fast the state recovers from a change of the capacities, which the sampler needs, is a different and still open measurement.

**Number of `:gpair` draws per step** (control state, `:upair` and `:gpair` only, all else held):

| draws per step | first sweep with mean ≤ −10.0 | τ hydro contrast, sweeps (chains) | s per sweep (both moves) | τ × s |
|---|---|---|---|---|
| 1 | 124 | 79 (52–93) | 0.06 | 4.7 |
| 4 | 35 | 49 (24–92) | 0.07 | 3.4 |
| 16 | 18 | 24 (13–37) | 0.18 | 4.2 |
| 40 | 15 | 17 (14–21) | 0.38 | 6.4 |

- One dense draw per step equilibrates, at about the same work per independent sample. T dense draws per sweep are within the scaling rule; how τ then grows with N is open (each node takes part less often).
- With the fast families running, τ of the hydro contrast at 40 draws is 3 to 5 sweeps (§10, short runs).
- τ of the export contrast is not resolved (50 to 340 sweeps, not monotone, chains differ by factors 2 to 4). The 400-sweep run had given 4.6: **short runs underestimate it**, and the export pattern is slower than the hydro pattern
  when all else is held.

**Next.** The scaling itself: the time for the far starts to meet, and τ, at 40, 76 and 256 nodes and at 24 h, 6 h and 3 h steps, fixed weather and capacities (campaign H31). Then the gas-only tilt cells as the form that keeps the
number of sweeps bounded inside the scaling rule.

## 12. Results: gas-only tilt cells on the real grids (2026-12-23, login01)
`:gcell` (`device/src/gcell.jl`, array form, not scheduled; `device/test/test_gcell.jl`): one step, one cell of a fixed binary tree over the nodes; the gas units of one half gain E MW, those of the other lose it, each half by one common logit
shift; the flows follow by a fixed operator. Global operator here (O(TN²), a test of the quality); a local form exists and passes the tests, not measured. Runs `device/scripts/gcell_check.jl`, output `results/gcell/`.

**Far starts** (as H31, whose FG and FG1 are compared; first sweep at which the hydro gap is at or below the fraction):

| N | arm | 0.2 | 0.1 | 0.05 |
|---|---|---|---|---|
| 40 | fast families + `:upair` + cells (N−1 draws per step) | 11 | 14 | 15 |
| 40 | with `:gpair` instead (N draws) / one draw per step | 14 / 84 | 15 / 100 | 16 / 105 |
| 76 | cells | 19 | 57 | not in 64 |
| 76 | `:gpair` (N draws) / one draw per step | 17 / 162 | 38 / 371 | 63 / not in 547 |

**In equilibrium, exchange moves and `:upair` only, all else held** (τ in sweeps; Sokal's estimate from short runs of different length, too low and not comparable between columns: use §13):

| | 40 cells | 40 `:gpair` | 76 cells | 76 `:gpair` |
|---|---|---|---|---|
| hydro contrast | 10 | 17 | 37 | 19 |
| export contrast | 84 (n.r.) | 96 (n.r.) | 59 (n.r.) | 28 |
| operating cost | 14 | – | 97 (n.r.) | 31 (n.r.) |

- **The cells do not replace the pairs at 76 nodes.** Better than pairs at 40, about half as good at 76. (**Corrected in §13**: an earlier version said that the pairs' τ does not grow from 40 to 76 nodes. That came from runs too short for the estimator; it grows about fourfold for the hydro contrast.)
- **Likely reason: lines at their limit** (inferred). At 76 nodes a line stops 87 % of the draws of the root cell and about half of those of the next two levels (40 nodes: 5 %, 46 %, 23 %); the mean exchange of the levels 1 to 3 is 4 to 6 GWh, against 28 to 66 at 40.
  A cell's transfer uses many lines at once and the first at its limit stops all of it; a pair is stopped by a line in about 5 % of its draws. R5 showed the same with 20 % of the lines binding (§8).
- Not the reason: pinned units. 98 to 100 % of the cells have movable units on both sides, at both sizes.
- 40 and 76 nodes also differ in region and AC structure (2 against 6 components): one step in N, not a law.

**Next.** Combinations within the scaling rule, first at the 76-node equilibrium with all else held: cells for what they do well, pairs with a partner law that favours near nodes (short re-routing, local cost), a few pairs over the whole
grid per step, and trees redrawn between sweeps. And from H31: τ of the full sweeps with one exchange per step, which counts more for the sampler than the time from the far starts.

## 13. Results: exchanges inside the scaling rule (2026-12-23, login01)
76-node equilibrium (H31's FG chain at sweep 562), `:upair` and the exchange arm only, all else held. `device/scripts/gcomb_check.jl`, `device/src/gnear.jl` (test `device/test/test_gnear.jl`), output `results/gcomb/`.

**The τ estimate depended on the run length.** Sokal's window on one run centres the run on its own mean and misses slow parts: `:gpair` with one draw per step gives 27, 19 and 137 sweeps from 400, 780 and 4 400 sweeps, although n/τ passes 30.
The τ of §8 to §12 from short runs are therefore too low, and campaign H31's τ (accepted from n/τ ≥ 20) has the same defect. Used here: all arms hold the same coordinates, so the variance of each chain is pooled over all runs, ρ(k)
follows from lag differences, and **τ₁₀₀ = 1 + 2 Σ ρ(k) up to lag 100**. It does not depend on the run length, but is a lower bound where ρ(100) is not small (export contrast: 0.25 to 0.76).

**Near pairs.** The node n uniform, a cell of n's tree with probability ∝ 1/size, the partner uniform in that cell. Local operator: the flows are re-routed on the cell and one line hop around it, what leaks out is taken by the gas units of the ring.

| exchange per step (76 nodes) | hydro τ₁₀₀ | export τ₁₀₀ | op τ₁₀₀ | work per step and node | inside the rule |
|---|---|---|---|---|---|
| 1 / 4 / 16 pairs over the whole grid | 114 / 101 / 72 | 174 / 134 / 97 | 89 / 77 / 76 | 2.7 / 11 / 43 | yes |
| **76 pairs over the whole grid (N)** | **38 ± 8** | **65 ± 8** | 72 | 206 | no |
| cells | 71 ± 8 | 104 ± 7 | 68 | 177 | no |
| 76 near pairs, global operator | 77 ± 5 | 94 ± 7 | 72 | 206 | no |
| cells + near pairs + 4, global operators | 65 ± 8 | 70 ± 11 | 59 | 394 | no |
| local cells + 4 | 74 ± 2 | 99 ± 4 | 66 | 75 | yes |
| local near pairs + 4 | 68 ± 8 | 106 ± 7 | 66 | 83 | yes |
| **local cells + local near pairs + 4** | **54 ± 4** | **93 ± 3** | 67 | 147 | yes |
| the same + 16 | 57 ± 2 | 88 ± 9 | 62 | 180 | yes |

(+ 4: four pairs over the whole grid per step.)

- **A combination inside the rule comes within a factor 1.4 of N pairs** (hydro 1.43, export 1.44; errors 10–20 %), the other contrasts equal. From the far starts with the fast families it needs about 1.3 times the sweeps of H31's FG (hydro gap 0.1 after 50 against 38).
- **Cost**, exchange only, seconds per sweep (4 chains, 4 threads) at 40 / 76 / 256 nodes: 0.42 / 1.04 / 4.1, N pairs 0.35 / 1.07 / 13.3. Work per step and node 122 / 147 / 164 (like log N), N pairs 119 / 206 / 736.
- (See the correction at the end of this section: loop flows.) The export contrast is the slowest in every arm. Its τ falls steadily with the number of pairs over the whole grid when they act alone, hardly in the combination (99, 93, 88 with 0, 4, 16).
- Trees redrawn between sweeps show no clear gain.
- **40 nodes** (control state), hydro / export: 40 pairs 9 ± 5 / 80, cells + 4 9 / 77, the combination 15 ± 5 / 70. **So with N pairs the hydro τ grows from about 9 to about 38 sweeps from 40 to 76 nodes, all else held.** The two grids differ in more than size
  (76: six AC components, more lines at their limit), but this is no evidence of a flat τ in N.
- At equilibrium at 256 nodes nothing is measured yet.

**Correction (2026-12-23, later): the export column above is not a measure of the exchange.** Found by the theory notes (experiment E50, `theory/03_certificate.md`), recomputed from their histories for this note.
- The export contrast (`exph`) counts the AC lines only. Power sent over a DC link and back over another link and the AC lines (a *loop flow*) changes it, but no unit's output and no node's balance. That is its slow part.
- The **net export** (lines and links) is fast already with N pairs: τ (lags up to 20) 3.6 ± 0.4 sweeps at 40 nodes, 9.2 ± 1.9 at 76 (300 sweeps).
- With one exact draw per loop and step added to the N pairs, `exph` itself falls to 2.7 ± 0.5 (40) and 4.5 ± 1.9 (76); net export, gas and hydro contrasts keep their means and τ within the errors. The cost does so at 40 nodes only (next item but one).
- At 76 nodes the export numbers of the table are also biased by the common start: without loop draws the four chains' means of `exph` differ by several TWh and still drift (mean 7.4, with loops 11.4), so the pooled variance and τ₁₀₀ are too low.
- **The 76-node state was not in equilibrium in cost.** With loop draws the cost falls by 6 MEUR over 200 sweeps (mean of 50-sweep blocks: 52.7, 49.4, 47.6, 46.8 above 74 900 MEUR, not level yet); without them it stays at 57 to 60. In H31 itself (interim, arm FG, all
  families moving) it falls much further from that state on: from about +57 at sweep 562 to −98 at sweep 1 800, still about 12 MEUR per 220 sweeps, with a spread of 2 to 9 MEUR within such a stretch. All four chains do this together, so *the starts have met but have not arrived*. The amount is
  0.2 % of the cost. The hydro contrast moved from −46.3 to −47.2 TWh and is level within its spread over the last 700 sweeps. The equilibrium values for 76 nodes given above are to be replaced by H31's late ones.
- So "export 1.44" does not support the combination. Its hydro factor (1.43) stands. The net export of the combination is not measured; nor is a loop draw in the full sweep. The 76-node runs with loops are short (200 sweeps recorded).
- **Consequences**: a loop draw joins the required moves; the net export replaces `exph` as the spatial observable (H32). The hydro τ (9 → 38 sweeps) and the slow part of the cost at 76 nodes are not explained by loops.

## 14. The slow part of the cost at 76 nodes: plan and predictions (2026-12-23, before the measurement)
**Observation** (H31, arm FG, 76 × 24 h, last 1 000 sweeps, interim): gas −0.43 TWh, dump −0.44 TWh, cost −52 MEUR, about 120 EUR per MWh of gas. Dump replaces gas one for one. Open: within a step (space, lines at their limit) or across steps (storage).

**Measurement** (`device/scripts/step_lp.jl`, in preparation; output `results/diag76/steps.h5`). For the states at sweep 562 and 2 000, every step and chain: the linear program of that step alone with storage, weather and capacities held. If the excess of the sampled cost
over these programs falls between the two states, the slow part is within steps; if the optimum itself falls, it is across steps.

**Prediction of the theory session** (`theory/07_dump_exchange.md`, quadratic proxy, made while `results/diag76/` did not exist):
- There is a slow part within steps at 76 nodes, nearly absent at 40: the autocorrelation of a step's dump after 500 sweeps is 0.22 with the moves of FG (40 nodes: 0.01).
- Its kind is narrow lines, not price differences: DC links of many GW behind AC lines with a few MW of room. A single link or loop moves only as far as the tightest line it crosses.
- 17 % of the chain-steps keep more than 5 % of the dump's variance after 500 sweeps; half of the slow variance sits in about 3 of 365 steps (mostly mid-April to mid-July).
- Drawing every loop does not remove it (0.13 after 500 sweeps); joint exchanges that hold the tight lines do (slowest mode 3.6 sweeps; 4.9 with a basis from an earlier state).
- Refuted by: an excess that is not concentrated in those steps or does not fall between the states; loop draws that level the cost by themselves (H32, FG against FG+O).
- Not covered: a second slow part through the stores, which are held in the proxy (at 40 nodes §11 points there).

**Decision rule.** The joint move is built only if the measurement also points within the steps. As defined it is outside the scaling rule (about 2.3 times the work of N pairs per step, growing like N²): it would answer the question at 76 nodes; a local version is open.

**Loops.** The templates of `:gpair` contain 9 of the 22 independent loops at 76 nodes and 1 of 7 at 40, so the loop results of §13 are for that subset. H32 draws all of them.

**Division of work** (agreed between the two sessions at the user's request). Theory session: `theory/`, `literature/`, definitions of moves and predictions before the measurement. This session: kernels, tests, measurements on the real model, campaigns, `docs/system/` and this
document. Each commits its own files and reports errors in the other's by message. The port of the exchange moves to the GPU waits until the set of moves is settled.

### Result (2026-12-23, evening)
`device/scripts/step_lp.jl`, `results/diag76/steps.h5` (states of H31 FG, 76 nodes, sweeps 562 and 2 000, 4 chains; 40 nodes at sweep 3 000). Checks: no step's sampled cost lies below its program's optimum; the solution put back into `cost_parts` gives the program's value (0.07 EUR over the year).
Shares and ranking recomputed from the file with separate code.

| fall from sweep 562 to 2 000, MEUR | mean of 4 chains | share |
|---|---|---|
| sampled cost | 168 | |
| **across steps**: optimum with the storage held | 107 (100 to 116) | 63 % |
| **within steps**: excess over that optimum | 62 ± 4 | 37 % |

- **Within steps, the prediction holds where it named the steps.** The 20 steps named beforehand (5.5 % of the year) carry 40 % of the fall of the excess (24.5 of 61.6 MEUR; none of 100 000 random sets of 20 steps reaches that); 8 of them are among the 20 with the largest fall (1.1 expected by chance), among them the first two (193, 175).
  Their excess falls from 7.8 to 6.6 MEUR per step, that of the others from 3.87 to 3.76. The other 60 % are spread over the year and were not predicted.
- **The larger part is across steps**, which the proxy could not see (it holds the storage). A bound without any network (one bus per step) falls by the same amount (111 MEUR, 77 to 136 per chain), so on average it is the *timing of the total storage exchange*, not where the storage sits. In 30-day sums, storage takes in more in
  days 31–60 and 181–240 and gives more in days 271–330; the cost falls mostly there. The hydro contrast moved from −46.3 to −47.2 TWh at the same time, although its fluctuations have a τ of tens of sweeps: **a short τ of the contrast does not show that its mean has arrived.**
- About 5.3 TWh of gas and dump sit at the same node and step in both states and at 40 nodes in the same amount per node and step: thermal, not slow.
- **Decision.** The joint move within a step is not built alone: it would address the smaller part. Wanted is a joint move that includes the stores. Next: which stores and distances in time hold the across part, how far the state is from the optimum of the whole year, and the theory session's definition with storage.

### The part across steps (2026-12-23, evening)
`device/scripts/year_lp.jl`, logs and the energies of the optimum in `results/diag76/`. MEUR, means of 4 chains.
- **Pumped storage carries most of it.** Putting only the pumped stores' schedule of sweep 2 000 into the state of sweep 562 lowers the optimum by 76 of the 107 (the other way round 82), reservoir hydro 23 (26), batteries and hydrogen 2 to 4 together. The multi-TWh shifts of the large hydro units are nearly free of cost.
- **Over weeks**: of the change of the storage exchange, the periods from 7 to 30 days count most (36 alone), then those above 90 days (21), below 7 (12) and 30 to 90 (12); the bands do not add up exactly.
- **Distance to the optimum of the whole year** (stores free, with the network): 745–756 at sweep 562, 638–650 at sweep 2 000; 274–301 at 40 nodes. In units of the thermal value of the storage coordinates 0.34, 0.29 and 0.26–0.28. If 0.27 were the equilibrium at 76 nodes too, some tens of MEUR would remain; that compares two different systems.
- **`:upair` moves little**: 90 % of its draws shift less than 1 GWh, at 76 as at 40 nodes (93 %). For pumped stores the energy box stops the line most often (51 %), for hydro a gas unit at zero (36 %) or no exchange at all (57 %). These statistics do not differ enough between 40 and 76 nodes to explain why 76 is slower.

**Against the prediction** (`theory/09_stores.md` §9.3, committed before this result): pumped stores at least 60 %: holds (71 to 77 %). The export zone (nodes 71 and 4, counted from 1) at most 15 %: holds (10 of 104, from node prices times change of exchange, computed separately). Largest stores at nodes 70, 5, 1, 27: 70, 5 and 27 are
the three largest (22, 21, 16), node 1 is seventh. Days to weeks for the pumped stores: holds. Its mechanism (the unit that sets the price is elsewhere because of congestion) is neither confirmed nor refuted: typical draws look alike at both sizes, and the few very slow stores it names were not examined one by one.
Correction to its count: `:upair` moves 15 of the 43 pumped stores, not 8 (its limit is lower than the 100 h assumed there).

**Consequence.** A better pair in time would have to follow the price-setting units through the network and include the short pumped stores. It is not built for now: the test of the modified density ([barrier_test.md](barrier_test.md)) comes first, whose directions contain that move.

## 15. Results: growth of the full sweeps with T and N (H31, 2026-12-23)
Campaign H31, 20 runs, 4 chains each (two far-apart start groups), fixed weather 2013 and capacities; rule and predictions in `campaigns/H31/campaign.toml`, stated before the data. Table: `device/scripts/h31_table.jl` on the run directories.
$R$ = sweeps until the start groups meet in the hydro half-year contrast (tolerance 0.05 of the initial gap), over that at 40 nodes × 24 h. $R\le2$ compatible with logarithmic growth, $R\ge3.1$ fails.

| arm | 40 × 24 h | T: 40 × 3 h (R) | verdict in T | N: 256 × 24 h (R) | verdict in N |
|---|---|---|---|---|---|
| FG (N gas pairs per step) | 18 | 18 (1.0; τ 0.7) | compatible | 65 (3.6) | **fails** |
| FGKF (all, residual ends) | 12 | 12 (1.0; τ 0.5) | compatible | 20 (1.7), but the cost arrives 5.3 times later | undecided |
| FG1 (one gas pair per step) | 105 | 207 (1.97) | compatible, at the threshold (2.7 at 6 h) | not met in 800 (> 7.1) | **fails** |
| S (present moves, control) | not met | not met | – | not met | – |

- **T:** FG and FGKF do not slow down from 365 to 2 920 steps, in any of the observables.
- **N:** our prediction for FG and FGKF (ratio at most 1.5 at every size) is wrong. 76 nodes is already slow (R 3.6 for FG, 6.8 for FGKF), 256 not slower than 76 in this contrast (the cost is: R of its arrival 3.5 and 7.0 for FG): no clean growth law from three grids.
- **The fail of FG depends on the tolerance.** With the wider tolerance (0.1) R is 2.2, chain by chain 2.1 to 2.2, both in the undecided range. One realisation of 4 chains per cell.
- **Met is not arrived.** Over the last quarter of the runs the cost still falls by 7 to 8 sd at 76 nodes and 10 to 13 sd at 256 (FG, FGKF); at 256 nodes the hydro contrast of FG drifts too (−7.4 to −7.2 TWh from sweep 600 to 800, all chains together). The references for the arrival times at these sizes are therefore not equilibrium values, although they pass the rule's own drift check (tolerances of 1 % of the cost).
- τ at 256 nodes is not resolved for any arm.
- **Seconds per sweep** (4 threads, 4 chains), families / gas pairs: 6.3 / 0.24 at 40, 11.4 / 0.78 at 76, 36.8 / 10.1 at 256 nodes; 40.7 / 2.0 at 40 × 3 h. The families grow about as TN, the N gas pairs as about N² (outside the scaling rule).
  Since the user's relaxation of the rule (O(N²T log NT) if the coefficients are good) the N pairs count by their coefficient: extrapolated, families / pairs take 3 400 / 3 700 s per sweep at 1 000 nodes × 8 760 steps and 39 000 / 420 000 s at 10 000 × 10 000, on 4 CPU threads for 4 chains. Level with the families to about 1 000 nodes; at 10 000 the coefficient would have to fall by about ten.

**Consequence.** Time resolution is not the problem; the network and the cost are. The moves inside the scaling rule and the loop draws are measured in H32; the cost across steps is the subject of §14 and E51.

## 16. H32, interim: 40 and 76 nodes (2026-12-23, night)
Rules and predictions in `campaigns/H32/campaign.toml`; table `device/scripts/h32_table.jl`. The 256-node exchange arms are running, so the growth verdict is open.

**(b) The loop draw helps the cooling: yes, at both sizes and at equal wall time.** Drop of the cost with loop draws minus without, same start and seed, 4 chains paired:

| from | arms | 40 nodes, MEUR | 76 nodes, MEUR |
|---|---|---|---|
| H31's last state, 500 sweeps | FG+O − FG | −13.3 ± 0.6 | **−94 ± 2** |
| far starts, 400 sweeps | FC+O − FC | −50 ± 2 | **−332 ± 6** |

- Seconds per sweep are the same within 4 %. At 76 nodes 91 of the 107 MEUR come in the first 100 sweeps (gas −0.8 TWh). H31's states at 76 nodes, all without loop draws, were therefore at least 94 MEUR too expensive.
- **They do not remove the slow part.** From the first to the last fifth of the last 250 sweeps the cost falls by 3.4 ± 1.4 MEUR with loops and 3.4 ± 2.0 without. By the letter of the test (three errors) both are level, so it cannot decide; the prediction of the theory (reduce, not remove) is not refuted, and the equal rates fit it. What remains is slower than 500 sweeps and probably the part across steps (§14).

**(a) Exchanges, 40 → 76 nodes.** τ of the hydro contrast within 100 sweeps: N pairs (GN+O) 14 → 47, the combination with fixed halo (LMG+O) 16 → over 65, with growing halo (LMGH+O) 14 → over 60; with the long window at 76 nodes 46, 114, 95 (errors 15, 12, 17). So the combination is about two to two and a half times slower than the N pairs at 76 nodes, not the factor 1.4 of §13 (shorter runs, no loops), and the growing halo gains little. Net export at 76: 18, 65, 50 (errors 9, 11, 8).

**Consequence.** Loop draws belong to the standard move set. Whether N pairs, and with them the combination, slow down further at 256 nodes is what the running arms show.

**Full sweeps from the far starts at the largest sizes** (2026-12-23, 22:30; not paired by design, H31's arms beside it; operating cost, mean of the 20 sweeps up to s and of 4 chains, MEUR):

| system | arm | s = 100 | 200 | 300 | 400 | 600 | 800 | s per sweep |
|---|---|---|---|---|---|---|---|---|
| 256 × 24 h | FC+O (combination inside the rule, loops) | 40 026 | 38 368 | 37 953 | 37 720 | | | 39 |
| | FG (N pairs, no loops) | 38 027 | 37 361 | 37 073 | 36 911 | 36 741 | 36 662 | 47 |
| | FGKF (N pairs, residual ends, no loops) | 39 025 | 37 171 | 36 833 | 36 703 | 36 605 | | 65 |
| 40 × 3 h | FC+O | 87 070 | 87 052 | 87 051 | | | | 46 |
| | FG | 87 205 | 87 158 | 87 142 | 87 135 | 87 118 | 87 113 | 45 |
| | FGKF | 87 188 | 87 146 | 87 129 | 87 124 | 87 106 | 87 099 | 51 |

- At 256 nodes the combination cools more slowly than the N pairs, by far more than the time per sweep makes up (400 sweeps of it, 810 MEUR above FG's 400). The grid has only 4 links and 3 loops, so loops cannot help much there. None of the arms is near equilibrium: the cost still falls and the hydro contrast still drifts.
- At 40 nodes × 3 h it is below FG's and FGKF's cost of 800 sweeps after 100, and level: the loops are what was missing there.

**H32 complete: the exchanges fail the growth rule in all three arms (2026-12-24, 15:02).** The 256-node arms are done (6 000 sweeps); all output in `campaigns/H32/table_final.txt`. τ in sweeps; L: lower bound, since the correlation has not decayed within the window.

| observable | arm | 40 nodes | 76 | 256 | τ(256)/τ(40), window of 100 sweeps |
|---|---|---|---|---|---|
| hydro contrast | GN+O | 14 ± 3 | 46 ± 15 | 102 ± 10 L | at least 4.3 ± 0.8 |
| | LMG+O | 16 ± 3 | 114 ± 12 | 97 ± 17 | at least 4.2 ± 0.8 |
| | LMGH+O | 14 ± 2 | 95 ± 17 | 97 ± 11 L | at least 4.5 ± 0.7 |
| net export | GN+O | 9 ± 2 | 18 ± 9 | 113 ± 17 L | at least 8.6 ± 1.8 |
| | LMG+O | 2 ± 1 | 65 ± 11 L | 179 ± 10 L | at least 48 ± 28 |
| | LMGH+O | about 1 | 50 ± 8 | 205 ± 11 L | not measurable, larger still |

- **Rule: a ratio of 3.1 or more fails, and a lower bound above it fails too.** So N pairs over the whole grid fail as well as the two combinations. With LMG+O and LMGH+O both failing, *the combination is not good enough*. On the hydro contrast the lower bounds lie 1.4 to 2 errors above the limit, on the net export of GN+O 3.
- *Our predictions:* GN+O at most 2 (wrong); LMG+O grows faster than LMGH+O (wrong: they are alike); net export short for GN+O at every size (wrong at 256). At 256 nodes the combination is as fast as the N pairs on the hydro contrast (0.96 ± 0.19) and slower on the net export.
- Pumped storage, which was fast at 40 and 76 nodes (12 to 20), has τ of at least 200 at 256 nodes in every arm. The cost is slow at every size (at least 80 to 170).
- *The jump from 40 to 76 nodes:* 256 against 76 for GN+O 1.9 ± 0.3 (lower bound), so not a property of the 76-node grid alone.
- **Consequence:** hand-made exchanges, local or over the grid, do not reach the scaling asked for. This confirms the change to the joint rounds of [barrier_test.md](barrier_test.md) (H35, H36, Gaussian rounds), whose passes grow little over the same sizes. The present sampler's exchanges are not developed further.
