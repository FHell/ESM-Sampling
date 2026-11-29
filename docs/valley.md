# Moving along the cost-flat valley of the dispatch (E40)

> Development note of experiment E40 ([experiments.md](experiments.md)). The second goal of the mixing half
> (CLAUDE.md, design rules, "What has to mix", 2026-11-28): moves along the cost-flat valleys of the
> dispatch, here the seasonal storage pattern at 40 × 24 h. It measures what the valley is, weighs the
> candidate moves, and builds and tests on arrays the one recommended: an exact trajectory move for a storage
> unit (`device/src/ehmm.jl`, `device/test/test_ehmm.jl`; predictors `device/scripts/valley_predict.jl`,
> direct check `device/scripts/valley_check.jl`). The move is not scheduled in any driver and not described in
> `system/moves/` yet. [st_hierarchy.md](st_hierarchy.md) stays the record of E36, whose results this starts from.

## 0. Answer

- **The valley.** At β_v the starts sit in a valley whose cost-free directions are each reservoir's
  whole-year trajectory with its node's gas following. Given everything else, the trajectory of one
  reservoir has a range of 0.5–3.4 TWh in its mean stored energy and 0.6–3 TWh in its half-year contrast
  (LP, the node's gas unit as the only follower; §1.2), against the 0.13–0.5 GWh that today's line moves shift
  per draw. Of the slow coordinates, the **mean stored energy** (level) is fast through `:slevel` (a uniform
  draw over the box room, about 1 TWh system-wide per sweep), but its centre is set by the trajectories'
  shape; the **half-year contrast** is the slow one: at β_v both starts drift together, by about 0.02 GWh
  per sweep (H18 arm A, 40 000 sweeps), and it has not settled.
- **What a move has to take along**: at 40 × 24 h one reservoir's states of charge over the whole cycle and the
  dispatchable unit of its node (the UNIT rule). Wider followers (the country's or the system's gas) widen
  the conditional range by 1–2.3 times only. A line through this set is still stopped by the nearest slot's
  wall (E36 §3); a draw of the whole conditional trajectory is not.
- **The move.** An exact embedded-HMM update of a unit's trajectory (§3): lattice pools around the current
  states of charge, forward filtering and backward sampling of the device's own step potentials, the gas
  unit of the node following, cost T K² per unit and application. In the direct check on arrays (§4: the
  H18 state at sweep 40 000, about 420 s of CPU per arm) the large reservoirs' half-year contrast moved by
  **50–270 GWh in 41 sweeps** with the move, against **≤ 7 GWh** with `:slong` at the same CPU time; the
  system's contrast moved by 300–480 GWh per chain in the direction the β_v run drifts (that run: about 850 GWh
  in 40 000 sweeps), a factor of about 400 per sweep.
- **On the GPU** (campaign H23, 40 × 24 h, 20 000 operation sweeps per arm, §4.1): with the move the two starts meet in the
  seasonal hydro, gas and PHS classes, and the half-year hydro contrast settles on a common plateau at −10.15 TWh (four chains
  within 0.09 TWh, within-chain sd 0.11–0.14 TWh) from about sweep 6 000; the control is 1.6–2.0 TWh short after 20 000 sweeps
  and still drifting. Cost +12 % per sweep. Open: 6 h steps (the memory-lean form, campaign H24) and the replica sampler (H24).

## 1. What the valley is

### 1.1 The equilibrium width (records of H18 arm A and H19, 40 × 24 h)

From the tier-B records (`opmix/seg_*.h5`, the system-wide class `stored_hydro`, net) and the final snapshots
(per unit, GWh):

| | β_v (H18 A, 40 000 sweeps) | 10× (H19) | 100× | 1 000× |
|---|---|---|---|---|
| system mean stored energy per chain (snapshot), TWh | 13.6, 14.5, 11.1, 13.1 | 14.0, 12.2, 13.5, 12.6 | 15.2, 11.6, 14.0, 12.6 | 14.8, 10.7, 14.6, 12.5 |
| its block means over the run (A / B, record units 10⁶) | A 61–64, B 55–57, flat over all 10 blocks | B 57 → 61 over the run | all 59.5–61 | all 59–61 |
| within-chain sd of the level (last tenth, record units) | 3.9·10⁶ | 4.5·10⁶ | 7.4·10⁶ | 8.7·10⁶ |
| system half-year contrast per chain (snapshot), TWh | −8.79, −8.86, −9.04, −8.86 | −8.75, −8.66, −9.00, −8.91 | −4.2 to −4.6 | −3.1 to −3.6 |
| its block means (record units 10⁶) | −19.2 → −20.7 (A), −17.7 → −21.5 (B): a common drift | −16 → −21 | about −10 | about −7 |

- The level fluctuates within a chain by about 0.8 TWh (system) at every temperature, through `:slevel`, which
  draws a unit's uniform shift over its box room (the room is 2–1 300 GWh per unit at β_v). Its
  slow part, the centre of each unit's room, is a property of the trajectory's shape (mean against mid-range),
  and stays A ≠ B for 40 000 sweeps at β_v, about 1.3 TWh (one to two within-chain sd).
- The half-year contrast has the same value in both starts (A − B ≤ 2 %) but is still relaxing at β_v: both
  starts drift the same way through all 40 000 sweeps. Hot, its equilibrium value is different (−4 and −3 TWh
  at 100× and 1 000×: the softened limits change the economics), so the hot runs do not give the β_v
  equilibrium width; at 10× the drift is complete in about 3 000 sweeps.

### 1.2 The conditional of one reservoir (LP, `valley_predict.jl` `unit_ranges`)

Given everything else at the H18 state (chain 1), the range of one hydro unit's trajectory: e_t ∈ [0, 1], the
release within [0, rating], the output change absorbed by the closing units within their output and
headroom at every step (GWh; level width / half-year contrast width):

| unit (energy, GWh) | own limits only | gas unit of the node | gas of the country | all gas |
|---|---|---|---|---|
| 104 (8 752) | 8 752 / 13 260 | 3 396 / 3 028 | 3 396 / 3 028 | 7 713 / 9 704 |
| 102 (3 200) | 3 200 / 4 689 | 2 038 / 2 102 | 2 038 / 2 102 | 3 043 / 3 708 |
| 110 (2 861) | 2 861 / 3 623 | 2 128 / 1 571 | 2 664 / 2 561 | 2 824 / 2 881 |
| 114 (2 362) | 2 362 / 2 428 | 2 054 / 1 281 | 2 283 / 1 762 | 2 361 / 1 998 |
| 105 (1 500) | 1 500 / 1 273 | 1 376 / 740 | 1 376 / 740 | 1 500 / 1 145 |
| 112 (633) | 633 / 1 000 | 467 / 588 | 611 / 830 | 633 / 935 |
| small units (81–333) | full / 4–236 | about full | full | full |

The node's gas alone leaves most of the range. The cost inside is flat to first order (gas at 120.50 ± 0.001
€/MWh at every node, hydro running cost 0.01 €/MWh), so the conditional is close to uniform on this set with
soft walls. Its spread is not the range: under a near-uniform measure a linear functional of the trajectory
concentrates, and what a draw of the whole trajectory achieves is measured in §3.1.

## 2. The candidates

| candidate | invariance | cost per sweep | predictor | verdict |
|---|---|---|---|---|
| **Exact trajectory draw** (embedded HMM: lattice pools, forward filtering, backward sampling; Neal, Beal and Roweis 2003) | exact: a symmetric auxiliary pool and a draw ∝ π on the pool product | O(T K²) per unit (O(T K log K) inside the box, where the step potential depends on the index difference only: a convolution); units in parallel by node | contrast moves of 7–100 GWh per application with the rest fixed (§3.1); direct check §4: 50–270 GWh in 41 sweeps | **recommended** |
| Tempered transitions on a block (Neal 1996) | exact (the product of the ladder's ratios) | rungs × block sweeps | from H19: β·sd of the penalty part 51 nats for the whole 40 × 24 h system; for one reservoir's year with its node about 8 nats (scaled by √ of the block's share, not measured), so 15–40 rungs to 10–100×; but at 10× the present moves still need about 5·10³ sweeps (H19), so each hot pass moves little | dead for this problem: costs more than the exact draw and inherits the line moves' limit at every rung |
| Followers integrated out per node-step (collapsed) | exact if the 1-D conditional is sampled exactly (log-concave, not piecewise exponential: an envelope and an accept step) | as the trajectory draw, with a free energy per step | the node's gas alone already leaves 0.5–3.4 TWh (§1.2): not needed at 40 × 24 h | an extension of the trajectory draw's step potential where the node's gas saturates; the zero-temperature form changes the ensemble (followers at the merit order) and the capacity scores' follower part, so it is not taken |
| Non-reversible lifting, event-chain, bouncy particle, zig-zag | exact (events of a piecewise-linear potential) | per event | not measured. The argument that a one-body wall reverses the flux at each slot holds for a direction that moves slots independently; moves that keep the balance exactly (followers, as here) do not see the 8-MWh balance walls, so the remaining walls are the reservoir's own and its follower's, which the trajectory draw handles jointly. Persistence on top of an exact block draw is possible but second order | not pursued |
| Polytope samplers (hit-and-run with rounding, CHRR for flux polytopes; billiard walk; Dikin, Vaidya, John walks; Riemannian HMC with a log barrier) | exact or Metropolis-corrected | per step a factorisation of an n × n barrier Hessian (Laplacian-like here: multigrid could give O(TN) per solve) | the literature's mixing bounds are polynomial in the dimension n: hit-and-run O*(n³) from a warm start (Lovász and Vempala 2006), Dikin walk O(m n) steps for m constraints (Kannan and Narayanan 2012), Vaidya O(m^{1/2} n^{3/2}) and John walks (Chen, Dwivedi, Wainwright and Yu 2018), RHMC with a barrier O(m n^{2/3}) (Lee and Vempala 2018); none is polylog. Citations from memory, not checked | bounds what generic polytope sampling can reach: n = T·N·units ≈ 10⁵–10⁷ rules them out as the main move; the structure (a chain in time per unit) is what makes an exact block draw cost O(T) |

## 3. The trajectory move

**Site**: a long storage unit q, the dispatchable g of its node n (gas here; the UNIT rule), a cut instant τ
(held), a lattice step hE (MWh). **Pools**: instant t ≠ τ gets e_t + h (k − J_t), k = 1…K, with h = hE/(k_s h_s)
and J_t uniform; the cut keeps e_τ. **Target**: the follower keeps its invariant c_t = y_t − j_t(e)/κ_g (j_t the
storage load of step t), so the node's injection is unchanged while the follower stays in its box; the
conditional of e given c and everything else is ∏_t exp(−β φ_t(e_t, e_{t+1})), φ_t = the device's `soc_c` of the
step + `gen_c` of the follower + `bal_val` of the node (the residual moves only where the follower's output
saturates); the map (e, y) → (e, c) has unit Jacobian. **Draw**: forward filtering in log space from the cut
around the cycle, backward sampling with uniforms (inverse CDF).

**Why it keeps π invariant.** Every member x' of the product of pools generates the same pools with the same
probability K^{−(T−1)} (J'_t = the index of x'_t), so the pools are an auxiliary variable whose conditional
given x is the same for every x in the product; drawing x from the product with probability ∝ π(x) is then a
Gibbs step of the joint (x, pools), and π is the marginal (Neal, Beal and Roweis 2003, with a uniform pool
density on the lattice). The cut, the lattice step and the site are state-independent choices.

**Cost.** T K² step potentials per unit and chain (K = 64: 1.5·10⁶ per unit at T = 365); on arrays 0.2 s per
unit for 4 chains. Sites at distinct nodes are independent (their followers differ), so a round holds one
unit per node, and a sweep of every long storage unit takes O(1) rounds: O(T N K²) per sweep. On the device the
forward pass is a sequential scan over T of batched (C·B) × K × K log-sum-exp steps (or a parallel prefix of
log-semiring matrix products, depth log T). Inside the box the step potential depends on the index
difference only (the lattice offsets are fixed per pair of instants), so the forward step is a convolution:
O(T K log K) per unit with an FFT, exact where no pool entry leaves the box.

**Scaling.** At finer steps the per-step slack in energy falls with Δt, so a fixed hE and K cover less of the
year's shape per application; with hE ∝ Δt the window K·hE shrinks as Δt. Keeping the window means K ∝ 1/Δt
(T^1.5 per unit with the K² form, T log T with the convolution form) or a hierarchy: the same move on block
instants (every 2^ℓ steps, the instants between interpolated, the tents of E36 as the move's basis), each level
exact, O(T K²) per level and O(T K² log T) for all levels. Not measured.

**Scaling plan** (to be costed before the hourly rungs; decided after campaign H23). The lattice step that still moves is
bounded by the per-step slack of the reservoir and its follower, about min(k_s, κ_g) Δt, so the window K·h_E of one draw
shrinks with Δt at fixed K. Per unit and chain, with 30–50 floating-point operations per step potential and the 16 hydro units
and 4 chains of the 40-node model:

| step | T | plain move, window kept (K ∝ 1/Δt) | potentials per unit and chain | per sweep (16 units × 4 chains) | block-instant hierarchy, K = 64 | per sweep |
|---|---|---|---|---|---|---|
| 24 h | 365 | K = 64 | 365 × 4 096 = 1.5·10⁶ | 1·10⁸ (about 4 GFLOP) | one level | as plain |
| 6 h | 1 460 | K = 256 | 1 460 × 65 536 = 9.6·10⁷ (64×) | 6·10⁹ (about 250 GFLOP) | 3 levels (Δt, 2Δt, 4Δt) × T K² = 1.8·10⁷ | 1.1·10⁹ |
| 1 h | 8 760 | K = 1 536 | 8 760 × 2.4·10⁶ = 2.1·10¹⁰ (14 000×) | 1.3·10¹² (about 50 TFLOP: minutes per sweep) | 6 levels × T K² = 2.2·10⁸ | 1.4·10¹⁰ |

The plain move with its window kept costs O(T³ N) per sweep: outside the scaling rule from 6 h on, impractical at 1 h. Its
alternatives: (a) K fixed at 64 and the window shrinking as Δt, so the displacement per application falls as Δt and, as a random
walk, the applications needed grow as 1/Δt² (24² = 576 times more at 1 h than daily); (b) the convolution form of the forward step
inside the box, O(T K log K) per unit (1 h, K = 1 536: 1.5·10⁸), exact only where no pool entry leaves the box (a hybrid with the K²
form on the instants near the box); (c) the **hierarchy of block instants**: the same move on the instants every 2^ℓ steps (ℓ = 0, 1,
…, log₂ of the steps per day), the instants between two knots following the linear interpolation of the knots' shifts (the tents of
E36 as the move's basis), so that a knot's pool step can be 2^ℓ times the per-step slack and the window of level ℓ is that of the daily
move. The pair potential of two consecutive knots is the sum of the 2^ℓ step potentials between them, so each level costs T K² and
all levels O(T K² log T) per unit: within the rule, 100 times cheaper than the plain move at 1 h. Each level is the same exact draw (a
Gibbs step on the affine set of the tents' amplitudes, the follower at its invariant per step). Line 3 of H23 was to measure the plain
move at 6 h with K = 256 (the first rung, the window kept); it failed at compile for GPU memory (`RESOURCE_EXHAUSTED`, 114 GiB: XLA
had hoisted the loop-independent step potentials of all instants out of the forward loop, arrays f64[1459, 4, 40, 256, 256]). The
memory-lean form computes each instant's pools and potentials inside the loop (memory C·B·T·K for the forward messages and C·B·K² per
instant, per round; [system/moves/storage.md](system/moves/storage.md) "traj"); campaign H24 lines 4 and 5 measure the plain move at
6 h with it, in the replica sampler and in H23's instrument.

**What it would supersede.** For the long storage units with a dispatchable at their node: `:slong`/`:slongL`
and, likely, the one-unit blocks `:sblk…` (their energy per draw is one slot's slack). `:slevel` stays (the
trajectory move holds its cut instant, so the uniform shift of the level is cheaper with `:slevel`), the
storage pairs and the aggregates stay (other units and cells). To be decided after a GPU campaign.

### 3.1 Predictor (`valley_predict.jl`, single-chain prototype without the balance term)

One reservoir's trajectory alone, everything else fixed, 15–20 applications from the H18 state (chain 1),
K = 128: the sd of the half-year contrast over the applications 7–10 GWh at hE = 2 GWh, 15–23 GWh at 8 GWh,
26–100 GWh at 32 GWh (unit 104: 100 GWh); the level (cut instant held) 5–24 GWh; at a lattice step above the
per-step slack nothing moves (unit 105 at hE = 32 GWh). 0.02 s (K = 32) to 0.7 s (K = 256) per application on
one core. A draw of the whole trajectory therefore moves 10²–10³ times what a line draw moves (0.13–0.5 GWh),
and the step has to be mixed over a ladder of hE (the check of §4 draws hE from {2, 8, 32} GWh).

## 4. Tests and the direct check

`device/test/test_ehmm.jl` (40 nodes × 6 h, `setup40`, no losses and commitment, 3 chains; two units each of
hydro, PHS, H₂ with gas at their node; 81 checks, all pass): the exact draw on a short cycle (every path of the
pool product of 4 free instants × 3 entries: the kernel's probability = π(path)/Σπ by enumeration, to 10⁻¹⁰,
and log Z); on the full cycle, log P_kernel(path) + β Φ(path) = −log Z for drawn, current and arbitrary paths;
the pools regenerated from the new state with J' = the drawn indices equal the move's pools (symmetry); the
change of `cost_parts` (op) equals the step potentials' change per chain (incremental = global), the residual
kept by the move equals the global residual, the cut instant unchanged; the node's injection unchanged where
the follower stays inside its box.

**Direct check** (`valley_check.jl`; login01, arrays, 4 threads; the H18 arm A snapshot at sweep 40 000, chains
1–2 start A, 3–4 start B; the 16 hydro units; about 420 s per arm):

| arm (per sweep) | sweeps | s/sweep | half-year contrast change of the large units (102, 104), GWh, chains 1–4 | system contrast per chain, TWh | median per unit and chain \|ΔK\| |
|---|---|---|---|---|---|
| S: fast families + `:slevel` + `:slong` | 43 | 9.8 | 102: 3.9, −0.3, 2.7, −0.9; 104: 0.7, −0.1, −1.7, 2.6 | −8.79 → −8.78, −8.86 → −8.85, −9.04 → −9.04, −8.86 → −8.86 | 1.6 GWh (max 10) |
| F: fast families + `:slevel` + the trajectory move on every hydro unit (K = 64, hE ∈ {2, 8, 32} GWh) | 41 | 10.3 (6.8 + 3.6) | 102: −184, −49, −26, −128; 104: −272, −264, −163, −144 | −8.79 → −9.27, −8.86 → −9.15, −9.04 → −9.22, −8.86 → −9.05 | 4.7 GWh (max 272) |

The level moves about 100 GWh per unit and sweep in both arms (`:slevel`). The A − B gaps (Σ over units:
level 2.86 → 2.52 TWh in F, → 2.94 in S; contrast 0.43 → 0.50 in F, 0.41 in S) are not resolved in 40 sweeps:
the contrast moves the same way in both starts, the drift the β_v run shows over 40 000 sweeps (H18 block
means), so this is the common relaxation, a factor of about 400 per sweep faster than in H18, not yet the
starts meeting.

## 4.1 The GPU campaign H23 (40 × 24 h, 20 000 sweeps per arm)

With `:traj` (K = 64) against the control at the same commit: the pooled seasonal gap of stored hydro, system-wide, 0.55
within-start sd against 12 (e-folding 7.9·10³ against 5.7·10⁴ sweeps), gas generation 0.84 against 4.9, PHS 0.19 against
1.4; battery, H₂, shed unchanged; the scores equal between the arms to 0.025 of the capex force; 0.354 against 0.316 s per
sweep ([campaigns.md](campaigns.md) row H23). **The equilibrium of the valley at β_v** (tier-B records, net classes, the last
half of the run):

| quantity (TWh) | `:traj`, per chain (A, A, B, B) | spread across / within chains | control, per chain | control's distance |
|---|---|---|---|---|
| hydro half-year contrast | −10.11, −10.15, −10.17, −10.20 | 0.036 / 0.11–0.14 | −8.35, −8.08, −8.53, −8.27, still drifting | 1.6–2.0 TWh short (12–16 within-chain sd) |
| hydro level (mean stored) | 12.69, 12.74, 12.68, 12.68 | 0.026 / 0.75–0.79 | 12.85, 13.21, 11.74, 11.66 | A − B 1.33 TWh |
| PHS half-year contrast | −0.949, −0.950, −0.957, −0.951 | 0.004 / 0.024 | −0.885, −0.934, −0.923, −0.944 | A drifting |
| PHS level | 1.083, 1.089, 1.078, 1.085 | 0.005 / 0.023 | 1.156, 1.114, 1.030, 1.030 | A − B 0.10 TWh |

The contrast's plateau is reached from about sweep 6 000 on (the third tenth); the two starts agree within 0.4 within-chain sd.
So the valley is narrow at equilibrium in its seasonal shape (the contrast's within-chain spread is 0.11–0.14 TWh) and wide
in the level only through the fast uniform `:slevel` draws (0.75–0.79 TWh, the box room); the control's position after
20 000 sweeps is a slow relaxation toward the plateau, not a broad equilibrium (the question of §1.1 and E36 §10.3, answered).
The conversion from the record's Haar coefficients to TWh uses the halves of the cycle and the support size (16 hydro, 21 PHS
nodes); checked on the H18 snapshot against the direct values (within a few per cent; the record averages a block, the snapshot is one state).

## 5. Not verified, open

- At 40 × 24 h the starts meet in the seasonal classes and the contrast's equilibrium at β_v is known (H23, §4.1), in
  operation sweeps at fixed capacities and weather. Not measured: the move in the replica sampler (capacities and weather
  moving; campaign H24: does it bring the sweeps per step down at 76 × 24 h) and at 6 h steps (H24 lines 4 and 5, the
  memory-lean form; its GPU time per sweep at K = 256 is an estimate).
- The scaling with Δt (hourly) and the hierarchy of block instants: not built, not measured.
- Units without a dispatchable at their node (PHS and H₂ at some nodes, every unit at nodes without gas): no
  site; a follower set (the node's merit order, collapsed) would be needed.
- The tempered-transition rung estimate is a scaling estimate from H19's system numbers, not a measurement.
