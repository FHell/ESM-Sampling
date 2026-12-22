# Testing strategy

This document describes how the code is tested: the exactness tests of the CPU sampler, from
deterministic consistency checks to an end-to-end comparison of kernels, and the
verification of the device implementation, whose array form is the ground truth (decided
2026-11-07, the user), with its own deterministic checks and, where a CPU counterpart exists,
against it with mock random numbers. It lists
what each test file checks and how to run the tests. The validation of results (convergence,
comparison with PyPSA-Eur) is in [validation.md](validation.md); the code structure in
[architecture.md](architecture.md).

## 1. Principles

**Deterministic checks are the gate.** The sampler does not target one exact density
([ensemble.md](ensemble.md) §3.1); it is validated against LP-based results
([validation.md](validation.md)). What the tests guarantee is that every move is a correct line
move for the density it is written for, and that is checked without statistics, in seconds,
by the move-consistency suite `test/test_moves.jl` (§5): for every
family, the potential is linear between the walk's points, the incremental cost equals the
global difference, the curve is reversible (the same discrete choices at the new state, −t
returns to the start, inverse Jacobians, equal slice widths in the slice coordinate, symmetric
Metropolis proposals), and the caches equal a rebuild after a threaded sweep. These are the
conditions that the bugs of 2026-11-04 violated (the `kpeak` slice width, misplaced balance
roots on storage lines, the non-reversible storage compensation); none of them was found by
the statistical test below. No new statistical tests are added until the performance work is
much further. Besides the suite, the existing deterministic checks: the incremental cost change of a move equals the global
cost difference; caches stay equal to a rebuild from the coefficients; gradients match
finite differences; the invariants of compensated moves (shares and excess) hold across their
kinks; non-centered weather coordinates reproduce the anomalies.

**Existing distribution checks of single draws.** A single line draw is compared with
quadrature of its conditional (Kolmogorov–Smirnov over many draws of a fixed move), including
the stiff shed case, the two-step SoC case, requirement-tracking kinks, commitment and the
Gaussian weather prior.

**End-to-end comparison, optional diagnostic** (`test/test_exact.jl`, not a gate): on a 3-node sub-network at a 120-hour step
(73 steps) with fixed weather, the full adaptive kernel (all local, flow, learned, long-range
storage and capacity moves, with adaptation) must reproduce the equilibrium of a simple reference chain for a set
of observables within Monte Carlo error ($|z| < 4$ with ESS-based standard errors). The
reference for the operation is the atoms plus the plain linear families, which are exact by
construction (atoms alone do not mix in usable time); the capacity test compares `kscale`
against `kscale` + `kpeak`.

> **Status: deviation.** The capacity part of `test/test_exact.jl` depends on the seed: run
> alone with a fixed seed it gives identical results on main and with the long-range storage
> moves (it does not use them), and it passes with seed 21 ($|z|\le 1.84$) but fails with seed
> 22 (cost $z = -5.6$, gas capacity $-3.9$, line flow $2.7$) on the same code (2026-11-04). Its
> chains do not mix within 2000 steps and its error bars, from the chains' own ESS, are too
> small, so it decides neither whether `kpeak` is exact nor whether a change broke something.
> It needs references that have converged (longer runs, several seeds, or an exact
> enumeration on a smaller problem; ledger P6, H8). The operation test passes.

**The device array form is the ground truth; it is verified deterministically, not
statistically.** Order: (1) the device code on plain Julia arrays, by checks of its own (the
consistency and exactness of the moves on the arrays, the properties of the maps such as the
repair pass leaving the capacities untouched) and, where a CPU counterpart exists and is
unchanged, against it as a regression check: the same prepared moves and the same mock random
numbers drive both sides (a mock `AbstractRNG` on the CPU, input arrays on the device), for a
few rounds; then $t$, node values, caches and costs are compared exactly where the arithmetic is
the same and to round-off otherwise; (2) the same code compiled by Reactant on the CPU backend,
which must equal (1) to round-off from the same input state; (3) the GPU for timings and
production runs. New device kernels have no CPU counterpart and get the checks of (1) on the
arrays (the exactness checks of `test_moves.jl` on the device array code: open, roadmap §5). Over several rounds the compiled chain may part from the arrays: round-off
can flip a discrete choice at a site whose draw is ill-conditioned (case G: one `tdir0` site with
t ≈ −1202 moved by 0.5 after a 4e-11 difference of the state). That is an equally valid sample,
not a defect: `test_comp.jl` then checks every round compiled alone from the array input (the
gate) and reports where the chain parts. Even from the same input, round-off can decide a sign
test so that a guard is set on one side only (case H: one `xpair` site of 2400, the root guard
set on the arrays, not compiled; the device stays where it is set, a valid outcome): the gate
admits such guard flips while they are rare (at most 1 in 1000 sites) and requires every other
site to agree to round-off. No KS tests,
z-tests or many-chain runs for the port; tests take seconds to minutes. The production device
RNG is Reactant's own (`ReactantRNG`), whose stream differs from the CPU's, which is why the
comparison uses given uniforms.

## 2. CPU tests

| file | checks |
|---|---|
| `test/runtests.jl` | level transfers on graph Haar bases (split/merge round trip, block means commute with restriction); FFBS against the exact regime posterior; cost gradients against finite differences on the 40-node data; graph Haar bases |
| `test/test_local.jl` | sparse Haar field bases (orthonormality, sparsity, cell projections, gauge-free angles); segment helpers (`logseg`, truncated exponential); local moves on the 40-node model: cache cost = global cost, `xloc` templates keep the balance except at the leak nodes, cell-level probabilities, recorded walk evaluation bitwise equal to the plain one, incremental cost = global, cache consistency, line draws against quadrature (single-step and linked two-step), the potential linear between the walk's points on lines with storage terms (`spair`, `tsoc`, linked storage moves), scaling moves keep the caches consistent; long-range storage moves (`slong`, `slevel`): incremental cost = global, recorded = plain evaluation, lazy interior = full evaluation, caches after `storage_long_sweep!`, reversibility of the curve and inverse Jacobians (also for `tsoc` and the storage plateaus, across the compensation kink), walk linearity, line draws against quadrature; storage pairs (`sxpair`, `sxlong`, two template settings): footprints contain every touched cell, incremental cost = global, recorded = plain evaluation (bitwise), lazy interior = full evaluation, caches after the threaded `local_sweep!` with `sxpair` and `storage_long_sweep!` with `sxlong`, disjoint footprints within a round (reversibility and walk linearity: their entries in `test_moves.jl`) |
| `test/test_flow.jl` | batched congestion ADMM against a QP; transport modes and angle basis orthonormal and gauge-free; storage shapes; face projection of the modes; flow moves: incremental = global, shares and excess invariant across the kink, caches; adaptive modes update on schedule and give gauge-free directions and zero-end shapes; `kpeak` keeps the caches consistent |
| `test/test_bias.jl` | **Not in the suite** (`runtests.jl`): the learned bias is retired (2026-11-06); kept until the bias code goes to the archive. It checks: the monotone fit gives a non-decreasing implied price within $[-c_{\rm dump}, c_{\rm shed}]$ and $\theta_{u_2}\le0$ (a non-increasing $F_2$); the per-coordinate $\hat h$ (`hsat`, `hcoord`): the quadratic, flat beyond the vertex, continued outside the data range with a clipped slope that never points away from the data, continuous, derivative against differences; $\hat b$ carries $(1-r)\log J$ exactly (global value, cache) and $\hat h$ regresses $s_k-\partial_k\log J-\partial_k\hat g$ with the data range in its sums; the refit floor (`bias_online_min`) and the trust region (the step is a convex combination of the old and the new fit, within the bound over the recent states, satisfies the monotone constraints; a wide region takes the full step); the tables of $F_1$, $F_2$ equal the analytic ramp sums at the grid points, are within the interpolation bound between them, continue linearly and have non-increasing secant slopes; the lift keeps $\theta$, $\bar D$ and the prefix coefficients (and $\hat h$ of capacities without details), resets the sums and redraws the sample steps; the bias cache, with $\hat h$ coordinates in every branch near the state: incremental $\Delta\hat b$ = global difference for capacity changes of renewable, gas and storage units and for fine weather moves of every level, the cache after commits equals a rebuild, and after `kscale`, `kpeak` and weather sweeps equals `bias_term`; $\partial_k\log J$, the design $\nabla\hat g$ in the weather state coordinates and $\partial_k\hat g$ (analytic $\hat g$), $\partial\hat h$ against finite differences, the measure term in $s_k$; post-correction records reproduce $\hat b$; the Metropolis bias correction of a fine weather move: repeated moves of one coordinate against quadrature of the line target with the bias (KS), which differs from the bias-free conditional |
| `test/test_kbox.jl` | `kscale` and `kpeak` at the capacity box, at $\alpha = 0$ and $\alpha = 1$, from a state with raw capacities above their box: per move (inside the box, above it and across its edge; dispatchable and storage units) the line density without its Jacobian against the change of the global log target, the reverse move returns to the start with the opposite density and Jacobian, the local and bias caches equal a rebuild; one `kscale` and one `kpeak` sweep bring the raw capacities above the box toward it |
| `test/test_model.jl` | all model-completion terms on (40 nodes): incremental = global for random local and transport moves, caches, line draws with requirement-tracking kinks and with commitment against quadrature, long-range storage moves with requirement-tracking end steps (incremental = global, caches, a line draw against quadrature), level-0 gradients against finite differences, fine-level weather moves (incremental = global, caches, the non-centered representation and the regime step reproduce the anomalies, line draws with the Gaussian prior), the local $z_0$ quadratic against `logp_z0` |
| `test/test_hpc.jl` | durable files of the CPU driver: an interrupted cache write leaves neither the entry nor a temporary file, a killed writer's temporary file is never read, a complete write appears under its name only, a mirror entry is copied in byte for byte (the mirror untouched), an unreadable entry is recomputed, the environment overrides the cache keys; a process with `ignore_sigterm` survives SIGTERM and exits with its own code (75); a short α = 1 run (2 chains, 40 nodes daily) stopped by the stop file in the level-0 warmup, the fine warmup and production (exit code 75 each time, the stop file consumed, the restart count in the snapshot), each resume starting from exactly the saved states, the last finishing with exit code 0 with the traces before the stops kept; the cache of a resumed run filled from the mirror, byte-identical, no temporary files left |
| `test/test_replica_criterion.jl` | (standalone, not in `runtests.jl`; seconds) the estimators of the end-to-end criterion on replica runs (`scripts/replicas/criterion_lib.jl`, campaign H21) on synthetic trajectories: the meeting step of a relaxing series against its known value, a persistent offset not met (z > 3), equal starts met at once, a slowly wandering series met, the chain order irrelevant; a regional (country) contrast that stays apart while the carrier total meets, and the node contrasts that meet; the net and country coefficients from country totals equal those from node values; the probe lag statistics, the cost parts, the log–log exponents (three rungs, two rungs: none, non-positive values dropped); a synthetic `out.h5` through `read_run`, `criterion_run`, `write_run` and `ladder` |
| `test/test_gap_relax.jl` | (standalone, not in `runtests.jl`; about 1 min) the start-pair estimator (`scripts/replicas/gap_relax_lib.jl`, campaign H28) on synthetic groups of chains (AR(1) noise, chain offsets): a gap relaxing with τ = 300, 600, 1 000 steps: the fitted rate within 3 bootstrap sd of 1/τ, met after 10 τ; a gap that does not decay: not met, τ_lb above the run, the rate's interval reaching 0; one chain crossing half-way: detected, the gap down by about a quarter; chain order and swapped groups; a later window gives the same rate; no start gap: met but uninformative. The script (`gap_relax.jl`): union groups and their errors, `--key`, and on synthetic records of the 40-node system (`model.h5`) the observables, the verdict lines of an added key and the two sweeps conversions |
| `test/test_start_memory.jl` | (standalone, not in `runtests.jl`; about 10 s) the start-memory estimator (`scripts/replicas/start_memory_lib.jl`, campaign H30) on synthetic chains from 4 sources: τ of the mean memory and its inverse, the t quantile; noise-free one mode exact, units dropping out; one mode with noise (τ = 1 300, 2 600, 8 300) within 3 jackknife errors; a mixture with a fast loss (left out by the reference, lowering τ from the planted state); no memory, no decay; 2 chains a source suffice, 1 does not; weights of a partial horizon against the direct mean and jackknife; the stretch tests: verdicts flat, grows, undecided, and a mixture stretched by F accepted as F |
| `test/test_replicas.jl` | the replica–Langevin sampler (§6) |
| `test/test_convergence.jl` | multi-chain diagnostics on synthetic chains: iid passes, AR chains give the expected ESS, location and scale differences raise $\hat R$, random walks fail, warmup detection |
| `test/test_exact.jl` | end-to-end comparison of chains (§1), an optional diagnostic, not a gate (seed-dependent); about 2–3 minutes; skipped with `EXACT_SKIP=1` |

Tests that need `data/processed/model.h5` are skipped if it is absent. The CPU tests a new move
family needs are listed in [moves/adding_a_move.md](moves/adding_a_move.md) §4.

## 3. Device tests (`device/test/`)

| file | checks |
|---|---|
| `test_cost.jl` | device cost = `energy_cost` (all terms), residual = `LocalCost.r`, on arrays and traced |
| `test_sampler.jl` | term-batch $\Delta C(t)$ = CPU `eval_move!` per family; conflict-freeness of every round; at most two sign changes of every secondary quantity on every site (KS only with `KS=1`) |
| `test_mock.jl` | the main comparison: every site of two rounds of every plain family with the same uniforms on both sides; $t$ per draw, node values, $r$ and costs after committing; Reactant against Julia arrays |
| `test_rounds.jl` | one sweep on arrays and traced with the same uniforms (three columns per site: the segment, the offset and the Jacobian draw; the test had two until 2026-11-29, which the compiled kernel's slice of the third column rejected); many sweeps in one compiled program: $r$ cache drift and cost of the downloaded state |
| `test_comp.jl` | compensated families (`:spair`, `:tsocL`, `:tpotL` with all terms; `:tsoc`, `:tpot` without losses and lossy links), storage blocks (`:sblkL2/4`; `:sblk2/4`), cell templates (all levels), and by `CASE` the dense and sparse angle families, the cell–class aggregates of every tree level (K, L: buckets of 2 to 64 units; the CPU's `prep_storage_ms!` takes any unit list), dispatch shapes and the single-instant storage pairs `:sxpair`, `:sxpairn` (F–L, O): the same explicit CPU moves and uniforms, $t$ (own points, and the device sampler on the CPU walk's points), the Jacobian decision, node values, $r$ and costs after committing, the guard rate; then Reactant against arrays. The long-range storage families (`:slong`, `:slongL`, `:slevel`, `:sxlong`, `:sxlongn`; formerly cases M, N and part of O) are not compared with the CPU: the device draws in the first-exit region, the frozen CPU kernel on the whole line, so the draws differ by construction; `test_firstexit.jl` checks them |
| `test_firstexit.jl` | the first-exit region of the long-range storage families (`:slong`, `:slevel`, `:sxlong`, `:sxlongn` without losses; `:slongL`, `:slevel` with all terms; 40 nodes × 24 h and × 6 h; states with instants outside the box, clamped into it, inside it): at $t$ in $R$ (its ends, just inside them, the interior) the site potential = β × the change of the global cost of the committed state and the residual cache = the global residual; at $s(t)$ the bounds are $R - t$, the active kinks the same, the potential the shifted one, the Jacobians inverse, $-t$ returns; the restricted draw in both forms (in $R$, the forms agree, the inverse CDF of an independent analytic integration, linearity between the points); a site with an instant outside its box unchanged and counted by the box guard (`run_rounds_g`); on $R$ the potential and Jacobian of the former full-cycle site (`firstexit_ref.jl`, test-only); a negative control beyond $R$; with `DEVICE_REACTANT=1` Reactant (CPU backend) against arrays, state and guard counts |
| `test_stx.jl` | the space–time transport hierarchy (`:stxs{K}`, `:stxf{K}`, `:stxx{K}`; development note [../st_hierarchy.md](../st_hierarchy.md), not scheduled yet; 40 nodes × 6 h (`setup40`) without losses and commitment): the geometry (the time blocks partition the year at every depth, the tent, the angle profile ψ of every contrast gives the injection pattern on the parts of the cell a line grounds and a zero-sum leak, the line listings of :F and :SF sites sum to zero per step and those of :SF sites cancel the storage's nominal injection on grounded parts, the :S and :X cells of a class and level nested or disjoint, the size buckets, both charts); the rounds of every family conflict-free; per family, kind and chart `check_exact!` of `exact_lib.jl` on the line's region (the hard bounds of the follower charts and of the slack exchange): incremental = global with the residual cache, reversibility (the same kinks, the shifted potential, inverse Jacobians, −t returns), linearity between the slope-jump points, the draw in both forms against an independent integration (a ray on an unbounded side); a `do_round` with given uniforms inside the bounds. `PARTS=geometry` runs check 1 only. Compiled = arrays: phase 2 |
| `test_ehmm.jl` | the trajectory move for storage (`device/src/ehmm.jl`; development note [../valley.md](../valley.md), not scheduled; 40 nodes × 6 h (`setup40`) without losses and commitment; two units each of hydro, PHS, H₂ with gas at their node): the exact draw on a short cycle (every path of the pool product, the kernel's probability against π by enumeration) and on the full cycle (log P_kernel + β Φ constant over drawn, current and arbitrary paths); the pools regenerated from the new state equal the move's (symmetry); incremental = global (`cost_parts`), the residual kept, the cut unchanged, the node's injection unchanged where the follower stays in its box. Compiled = arrays: not yet |
| `test_traj.jl` | the trajectory family `:traj` (`device/src/traj.jl`; 40 nodes × 6 h, or × 24 h with `TRAJ_DAILY=1`; pool size `TRAJ_K`, default 8): the sites (one per long storage unit with a follower, the node's uncommitted dispatchable of the highest marginal cost) and conflict-free rounds; one sweep of `run_rounds_g` with given uniforms equal to `ehmm_apply!` site by site (the ground truth, to 1e-10 relative), no guard, the residual cache; compiled (CPU backend) = arrays; with `FAMILIES_FAST`, `:slevel`, `:slong` the grouped programs = the single sweep bitwise on arrays and compiled = arrays to round-off, guards equal; the memory-lean form: the largest array of the optimised program (`@code_hlo optimize = true`) at most 4 C·B·T·K elements, below the C·B·K²·(T−1) of the step potentials of all instants; off by default (`device_families` without the setting has no `:traj`; the other families' uniforms keep their shape) |
| `test_replica_traj.jl` | the trajectory family in the replica driver (`device_sampler = "replicas"`; device_smoke set-up: 40 × 24 h, 2 chains × 2 replicas + a probe slot, the families `:gen0`, `:pair0`, `:soc`, `:slevel`, `:traj`, K = `REPTRAJ_K`, default 16): A. off by default (`storage_traj` false; with families without `:traj` its keys change neither the plan's tables nor 3 driver steps, bitwise; `REPTRAJ_ALL=1`: with `families = :all` the family list gains `:traj` after `:slevel` with the setting and the other tables are equal); B. on, arrays: the keys reach the site table (K, the ladder), 3 driver steps with the sweep as one program and in groups of 1 and 2 bitwise equal, the storage state moved against the run without `:traj`; C. (`ESM_DEVICE_COMPILE=1`) the operation sweep of the driver's rows after the array steps with given uniforms (`udim`) compiled = arrays, guards equal; the grouped compiled programs = the single one (same seed); a short compiled driver run with `:traj` and a grouped sweep (exit 0, finite, residual drift < 1e-6) |
| `test_sblkg.jl` | (its exactness checks `check_exact!` and the inverse-CDF checks live in `exact_lib.jl`, shared with `test_stx.jl`) the cell–class aggregate blocks on the partition tree (`:sblkg{L}u{U}` without losses, `:sblkgL{L}u{U}` with all terms; 40 nodes × 24 h and × 6 h, 76 and 256 nodes × 24 h, `SETUPS`): the group tables (per class a binary tree: nested or disjoint, two children per group, the top group every unit, the country groups a partition of the countries' units and equal to the former country groups; bucket widths, padding below 2×); the thinning (per length Σ sites × width ≈ budget × S × blocks, every bucket at least one site) and the rounds of every family (conflict-free, the fixed shape, the site count in every draw); a plan's redraws (its shapes, new, reproducible, conflict-free); on sites of every bucket the potential = β × the change of the global cost at several $t$, the residual cache, at $s(t)$ the same kinks, the shifted potential, inverse Jacobians, $-t$ returns; the draw of the slope-jump form on the inverse CDF of an independent integration over its points and rays (evaluated directly, linear between them) and equal to the dense form where that fits; every former country group of two or more units in its bucket family equal to the former site padded to the largest country (`sblkg_ref.jl`, test-only: potential, Jacobian, draw, state); with `DEVICE_REACTANT=1` Reactant (CPU backend) against arrays for L = 2 of every bucket and the longest length of the widest, state and guard counts |
| `test_groups.jl` | the operation sweep as several compiled programs (`groups.jl`, device.md §4.1; 40 nodes daily, the plan's fast families, 7; `GFAMS=all`: every family, long): the grouping helpers (contiguous, size and weight limits, an overweight family alone); on arrays the grouped run (groups of 1, 2, 3, n−1, n families) bitwise equal to `run_sweeps_g` over 3 sweeps (state, guard counter) and the same random stream consumed, and the group programs called by hand with their places in the plan; the name table (`NAME_COUNTS`) an upper bound of the functions of the most frequent name of every family traced alone (`count_names`: trace, no compile) and additive over a group; Reactant (CPU backend): the grouped compiled programs equal the single compiled program from the same state and seed (bitwise in the run: 0 difference) and the compiled group programs equal the arrays on the same given uniforms (one sweep, relative 1e-13), the guard counts equal; prints the compile seconds of both forms. The per-family timing program of `opmix_device.jl` (`FAMTIME`, `run_sweeps` of one family) is not touched. About 10 min |
| `test_reactant_fams.jl` | the compile pass: one program per family on the Reactant CPU backend against the arrays, the same rounds and uniforms (CASE A with all terms, B without line losses and lossy links; `FAMS`, `NSITE`, `NROUND`, `H`) |
| `test_sparse_count.jl` | the sites per step of the sparse families and `:sxpair` as a setting (`sparse_pack`, device.md §3; 40 nodes × 24 h): `resolve_sparse_pack`; the default 8 gives tables and schedules identical to a plan without the setting (and to the commit before it: checksum with `HASH=1`); with 24 and ⌈N/2⌉ per step more sites and rounds of `:xloc`, `:xlocc`, `:sxpair`, `:sxpairn` (`:xpair` unchanged), every round conflict-free, the redraws in the plan's fixed shapes, reproducible, conflict-free, under 5 % of the sites dropped; two sweeps on arrays on the larger count: the incremental residual cache equals the rebuilt one; with `COMPILE=1` `:xloc` with the larger count compiled by Reactant (CPU backend) equal to the arrays on the same uniforms |
| `test_redraw.jl` | the site redraws between device calls (`redraw_tables`): the plan's shapes, conflict-free rounds, new and reproducible draws, few dropped sites, a round on the redrawn tables; two plans in one process do not interfere (static data held by the plan) |
| `test_program.jl` | the merged program (operation sweeps + capacity pass) against the two compiled calls; with `FULL=1` all families in it |
| `test_jump.jl` | the two forms of the line sampler on every round of the compensated, block and cell families (models with and without losses), Julia arrays: the potential linear between consecutive points of either form (midpoints evaluated directly), the slope-jump potential at its points equal to the direct evaluation, the same $t$ from both forms with the same uniforms, the guard rates |
| `test_kmove.jl`, `test_kpeak.jl`, `test_kren.jl` | capacity moves against the CPU Metropolis forms with the same proposals |
| `test_kbox_dev.jl` | `kscale` and `kpeak` from a state with raw capacities above their box against the CPU Metropolis forms (arrays and compiled) |
| `test_kmove_bias.jl`, `test_bias_dev.jl` | not gates: the learned bias is retired (2026-11-06). With the bias lifted to the chains' level: capacity moves with the bias against the CPU Metropolis forms (arrays and compiled); the device bias change of the same proposals against the CPU bias cache (`bias_delta_k`) and against differences of `bias_term`, the aggregates after commits against a fresh pack, and the compiled `delta_bias` against the arrays |
| `test_driver_parts.jl` | device chain parameters = host chain parameters |
| `test_langevin_dev.jl` | replica sampler: capacity scores = `capacity_scores`; the Langevin step with the same normals and the dispatch following = `langevin_capacities`, `follow_capacities!` (2 chains × 2 replicas); the same with the pair-exchange step (`langevin_pair_eta` > 0: the CPU's per-field uniforms and pair normals mapped to the device's units and sorted positions) = `langevin_capacities` with `pair_eta`, and with η_p = 0 the CPU step bitwise the plain one; the weather upload = `compensate_weather!`; then compiled against arrays |
| `test_pairstep.jl` | the capacity pair-exchange step (`pairstep.jl`, sampler.md §11.2 item 5b): (a) the θ-drift against a BigFloat finite difference of log ρ(k(θ)) + log φ(1 − φ) for independent Gamma densities (1e-9); pair_core moves θ by η d; (b) per pair the total kept (1e-14), unpaired, odd and frozen (η_w = 0) units bitwise kept; (c) constructed reflections in θ (the floor of either unit, the upper bound of either unit crossed from inside, none from above or with the box off, the drift clip) and 2000 random interior pairs inside both boxes after one step at η_p = 1e-3, 0.05, 1; (d) the matching from the sort keys an involution within each field, perfect up to one odd unit; on the replica driver's set-up (device_smoke: 40 × 24 h, 2 chains × 2 replicas + probe slot, arrays): (e) η_p = 0 bitwise the plain `lgv_pass` (given noise) and `lgv_pass_rng` (the same stream, nothing more drawn); in the step the pair totals of the Langevin result kept (1e-13); (f) the Langevin program with the pair step compiled by Reactant (CPU backend) = arrays (capacities to 1e-12 relative, all outputs 1e-9 relative), `pair_step` alone compiled = arrays, the RNG form compiled and running |
| `test_replica_driver.jl` | the device replica driver on arrays against `run_replicas`: weather paths and gate schedule bitwise, the residual drift of the checkpoints; per step the scores, gates, weights, Langevin step and dispatch following against the CPU functions; the device probe (exact copy, frozen slot, scores against `capacity_scores`, the record against `lag_probe`'s formulas, the adaptation); the residual rebuild against `cost_parts` and the row-wise weather upload against the full one (bitwise); stop and resume; the Float32 build uploads Float32 only (A–D without the repair pass); the repair pass (the device's definition): capacities untouched, the cost injected by the following lowered |
| `test_replica_start.jl` | planted starts of the device replica driver on arrays (`replica_start_from`, sampler.md §11.1): the entry syntax and its errors, `stream_seed` (0: the former streams bitwise); a chain planted from a snapshot chain holds that chain's replicas bitwise on the host (k, v, m, z0, innovations) and after the upload on the device (download equal to round-off: k 1e-12, v 1e-10), entries cycled and copied; fresh adaptation and gates, Γ at the planted state, this run's streams; a planted run starts at step 0 (its first snapshot holds the planted states, full records, `resumed_at_sweep` −1), its own snapshot resumes it; a snapshot of another seed is refused, the CPU driver refuses the key |
| `test_replica_start_k.jl` | capacity-only planted starts (`k:` entries, sampler.md §11.1) on arrays: the syntax; k bitwise the source chain's, weather and dispatch those of a new chain with this k and these streams (not the source's), fresh adaptation and gates; another seed and number of replicas accepted; refused: another number of space modes, vectors of another length, a basis that does not give the recorded node capacities, a missing chain, the CPU driver; a short run at 40 × 6 h from the 40 × 24 h snapshot |
| `test_replica_groups.jl` | the replica driver with the operation sweep as several compiled programs (device.md §4.1, §6.2): on arrays 3 steps with groups of 1 and 2 of 5 families equal the single program bitwise (state of every row, shared capacities, guard counter, the replicas' k and v); with `ESM_DEVICE_COMPILE=1` the grouped operation programs of `replica_programs` equal the single compiled program from the same input and seed, and (unless `GROUPS_DRIVER=0`) a short compiled driver run with a grouped sweep equals the single-program run (replicas' k to 1e-6, profile with the programs); the arrays part takes about 20 minutes on 4 cores (`GROUPS_ARRAYS=0` skips it) |
| `test_replica_compiled.jl` | the replica driver's six programs compiled against arrays (the probe slots frozen; the operation sweep over all families of `ESM_DEVICE_FAMILIES`, the given uniforms per family of `udim` (`:traj` its 2T + 2) (with more than 12 families, or `ESM_OP_GROUP` set: compiled as the drivers do, one program per group of `plan_groups`, each from the previous group's state; a single program of every family needed over 60 GB), compared after every family's loop, so a difference is localised to the family whose loop first differs; 1e-8 for that chain, which accumulates round-off over the families, 1e-9 for the other programs), the HIGHEST precision of the Float32 contractions, and short compiled runs with probes and the repair pass (its program `rp` runs the operation kernels of the plan's fast families with Reactant's RNG; `ESM_DEVICE_F32=1`: also the Float32 build); only with `ESM_DEVICE_COMPILE=1` |
| `test_residual.jl` | the residual rebuild on arrays against `cost_parts` (bitwise; FP64 and Float32 drift after a few sweeps); with `ESM_DEVICE_COMPILE=1` compiled against arrays, and a compiled Metropolis run stopped and resumed: the drift and the guard counts per chain and checkpoint recorded and continued |
| `test_opmix.jl` | the operation-mixing instrument (not the sampler; [../mixing_ladder.md](../mixing_ladder.md)): A3 the per-unit score table on synthetic series (a persistent difference of 0.3 not below the tolerance, a relaxing gap's `tol_sweep`, the standard error against its formula, the coefficients one by one for net and country only, no table for a record without scores); B the per-unit score coefficients against `unit_scores` of `score_gap.jl` on a state (drift units, orthonormal bases, the net coefficient), their record round trip, a record without scores read and analysed as before; A the time basis of any T equal to `haar_basis` on the path and orthonormal, the FFT lag sums, τ_int and 1 − ρ₁ of seeded AR(1) series (within 7 % and 0.01), a random walk unresolved, a common slow trend on four chains flagged drifting (and plain AR(1) not), the meeting rule on synthetic pairs, the log-log fit; A2 the gap readout of `summary_gaps.csv` (a seeded pair with offset D e^{−t/λ} on AR(1) noise gives the e-folding λ within 20 %, a constant offset no decay, equal starts the noise level and no decay; the class aggregation, the pooled rows, the CSV of a synthetic record); B (40 nodes daily, weather year 2013) a 12 h rung with the daily rung's capacities and daily-mean net load, the field bases equal to the model's, the starts (chains of a start equal, mirror images, no box penalty, the nodal residual kept by the flows), Parseval of the class powers and the subsample against the direct transform, the record round trip (whole and in part); C (`OPMIX_DRIVER=1`, two fresh processes) the driver on arrays stopped by the stop file (exit 75) and resumed |
| `test_exact_dev.jl`, `diag_exact_soc.jl` | statistical runs; off unless `RUN_STAT=1` |

Shared setups: `setup40.jl`, `setup_all_terms.jl` (40 nodes, all model terms), `helpers.jl`
(CPU reference moves built as in `local_sweep!`), `mockrng.jl` (`MockRNG`). The device tests of
a new family: [moves/adding_a_move.md](moves/adding_a_move.md) §6.

## 4. Running

```bash
nice -n 19 julia --project=. -t 4 test/runtests.jl
nice -n 19 julia --project=. -t 4 test/test_exact.jl      # optional diagnostic, not a gate
cd device && nice -n 19 julia --project=. -t 4 test/test_mock.jl
```

A smoke run of the CPU driver: `scripts/run.jl` on a copy of `configs/chains40.toml` (a
mechanics configuration) with small `mlda_warmup` and `nsamples`.

Device tests run traced code on Reactant's CPU backend by default. Each fresh Julia process
costs minutes of start-up and compilation, so iterate in one persistent Julia session and
compile only once the array version passes.

A batch of device tests (a whole pass, not iteration) runs one fresh process per test file and
case: all in one session exceeds 17 GB. `device/test/run_devtests.sh <spec> …` does that, a
spec being a file of `device/test/` with its variables (`test_comp.jl:CASE=G`, short `comp:G`;
`test_reactant_fams.jl:CASE=A,FAMS=all`); locally each process is niced and capped at 12 GB
(`DEVTEST_MEM`; case I needs more than 24 GB, 64 GB suffice). On the PIK cluster the tests run on
login03 (it has the NVIDIA driver; `module load cuda` for GPU work), or on the CPU compute nodes
with a cpu checkout (`ESM_REACTANT_VARIANT=cpu bash hpc/prepare_env.sh <code dir>`, [hpc.md](hpc.md) §3:
the CUDA build of Reactant loads `libcuda.so.1` even for the CPU backend, the nodes lack it):
`sbatch hpc/jobs/devtest.sbatch <code dir> <spec> …` (standby QOS, 8 cores, 32 GB, 12 h); the
checkout's variant selects the depot and Reactant build through `hpc/env.sh`, no `--export`; a
cuda checkout is refused on a node without the driver (job 3812445: `test_rounds.jl` 628 s,
`test_langevin_dev.jl` 269 s, both pass); the log is
`$ESM_SCRATCH/logs/devtests-<job id>.log`.

> **Status: open.** The capacity part of `test/test_exact.jl` cannot detect invariance
> violations of the capacity moves (it missed the `kpeak` slice-width bug, and its result
> depends on the seed, see above); converged references would make it a test
> ([roadmap.md](roadmap.md)).

## 5. Deterministic move checks (`test/test_moves.jl`)

One harness checks, for every move family, the conditions under which a single move leaves
the target invariant, on single moves and without statistics. It exists because the
seed-dependent `test_exact.jl` missed three exactness bugs that each violate a condition
visible on one move: the `kpeak` slice width $w k_0$ (state-dependent, so the stepping-out
was not reversible), balance roots interpolated across storage kinks (up to 262 nats wrong),
and the share-preserving storage compensation on the actual instead of the nominal injection
(`soc_qadj`: the curve back missed the start by 0.9). Reintroduced, each one fails the
suite (the first through the width check, the second through the walk linearity, the third
through the excess, the round trip, the reverse density and the Jacobians).

**Sites.** For every family about 20 sites with fixed seeds; every site draws its discrete
choices (step, unit, partner, interval, direction, template, cell group) from a generator of
its own, so that the same site can be prepared again at another state.

**Checks per site of a line family** (exact walk, `sample_line!`):

1. *Draw consistency.* The potential $\beta\Delta C$ is linear between consecutive walk
   points (at 1/4, 1/2, 3/4 of every segment, $\le 10^{-6}$ nats); the recorded walk evaluation
   equals the plain one bitwise; the cost change reported for the drawn $t$ equals the change of
   the global log target after the commit ($10^{-12}|L| + 10^{-9}(1 + |\beta\Delta C|)$).
2. *Reversibility*, at the drawn $t$ and, for compensated moves, at 1.5 times the distance of
   the nearest compensation kink (within ten times the walk's range; weather moves: within
   80 nats of the potential's minimum with the prior). Prepared again at $s(t)$ with the same
   seed: the same choices (the fixed part of the direction, the compensation shares, the
   steps, entries, kink ids and requirement changes, and the next draw of the site's
   generator); every share-preserving compensation keeps its excess and has its requirement
   shifted by $g t$ ($10^{-6}$ relative); committing $-t$ returns to the start ($10^{-12}$
   relative in the coefficients, and in $z_0$, the innovations and the anomalies for weather
   moves); the reverse line density is the forward one shifted,
   $f_{\rm rev}(u) - f_{\rm rev}(0) = f(t+u) - f(t)$ at four $u$, with the Jacobian, the prior
   quadratic and the bias change ($10^{-6}$ nats plus $10^{-9}$ of the magnitude of the terms);
   the Jacobians of the two directions are inverse ($10^{-9}$); Jacobian terms appear only in
   families whose sweep applies the Jacobian step.
3. *Caches.* After one threaded sweep of the family, `LocalCost` and, where the family changes
   $k$ or $x$, the `BiasCache` equal a rebuild, and the cache cost equals the global cost.

**Capacity families** go through their sweeps restricted to one unit (`select`) with the test
hooks `rec` (the drawn coordinate, the slice width and lower bound, the peak set and the
variant), `probe` (the sampler's log density at given points, evaluated before the commit) and
`fix` (a given slice coordinate instead of a draw); `kop` uses its per-move functions. Checks:
the line density without its Jacobian against the change of the global log target; the
reverse move at $-x$ (slice forms through `fix`, Metropolis forms with the negated proposal)
returns to the start, with the opposite density and Jacobian and the shifted density at three
points; the slice width is identical at both ends and the lower bound shifts by $x$; `kpeak`
gives the same peak set, variant and compensators; `kop` the same units, compensator shares,
excesses and exponents. Then the cache check after a sweep.

**Setups.** A: `configs/haar_poc.toml` at level 1 (40 nodes daily, no flow basis, no losses:
the compensation with a fixed requirement change and `soc_qadj`), with the bias of
`test_kop.jl` at $\alpha = 1$. B: a 5-node sub-network (DE/NL, two DC links, line ratings
× 0.25 so that lines bind) daily, with the flow basis, line losses, soft limits, lossy links,
gas commitment, the physical measure, the bias, and adaptive modes after four adaptive sweeps:
requirement-tracking compensation, the transport, learned and adaptive families.

**Family table** (`FAMILIES`; one entry per family: `name`, `setups`, `kind` (`:line`,
`:kmove`, `:kop`), `prep(c, r)` returning a prepared site `LSite` (mover, Jacobian terms,
signature, prior quadratic, bias change, commit, weather state), `jac` (whether the sweep
applies the Jacobian step), `sweep(c, rng)`; optional `nsites`, `known_lin`):

| entries | setups | prepared by |
|---|---|---|
| `atom` | B | `prep_atom!` (the atom sweep at 40 nodes is $10^5$ moves) |
| `unit`, `pair`, `xpair`, `xloc`, `potential`, `cell`, `cellpair` | A, B | `prep_random!` |
| `xlocc` | A, B | `prep_xloc!` with Jacobian terms |
| `spair`, `tsoc`; `tsocL` | A, B; B | `prep_spair!`, `prep_tsoc!` (linked two-step moves) |
| `splateau`; `sshape`, `splateauL` | A, B; B | `prep_storage_ms!` (one unit or a cell–class aggregate) |
| `slong`, `slevel`; `slongL` | A, B; B | `prep_slong!` |
| `sxpair`; `sxlong`; `sxlongL` | A, B; A, B; B | `prep_sxpair!` (two-step), `prep_sxlong_random!` (interval); every storage unit pairs (`sx_hmin = 0`: setup B has no long-duration capacity) |
| `tpot`; `tpotL`, `tmode`, `tmode0`, `tmodeL`, `tline`, `tline0`, `tlineL`, `tcut`, `tcutL` | A, B; B | `prep_tpot!`, `prep_tmode!`, `prep_tline!`, `prep_tcut!` |
| `amode`, `amode0`, `amodeL`, `acut`, `acutL` | B | `prep_amode!`, `prep_tcut!` on the adapted modes |
| `ashape`, `ashapeL`, `adshape` | B | learned storage shapes (`prep_storage_ms!`), dispatch-pair shapes (`prep_adshape!`) |
| `kscale`, `kscaleMH`, `kpeak`, `kpeakMH`; `kpeakL` | A, B; B | `kscale_sweep!`, `kpeak_sweep!` (slice and Metropolis forms; learned variant) |
| `kop`, `kopC` | A, B | `kop_prepare`, `kop_logdensity`, `kop_commit!` (unit and carrier) |
| `wz0`, `wfine`, `wblock` | A, B | `weather_coord_prepare!` ($z_0$, innovations), `z0_block_prepare!` ($B \le 4$) |

A new family is one entry: a `prep` that draws all its choices from the site's generator and
fills an `LSite` (the helpers `stepsite` for the two-step dispatch of `local_sweep!`, `blocksite`
for block moves), or a capacity entry, plus its sweep.

**Runtime.** About 10 s of checks after the setups (A 2 s, B 5 s) on 4 threads under load
(5.5 s for A, 3.5 s for B) once compiled; in a fresh process the first run compiles every
family: about 2.5 min in all (setups 13 s and 56 s, checks 77 s, mostly compilation).

> **Status: deviation.** The event walk of requirement-tracking moves (`walk!`, the `nonlin`
> branch; every weather move, and the compensated moves with losses or lossy links) places some
> kinks about $10^{-7}$ of the segment off, which leaves the potential up to about
> $10^{-5}$ nats off its linear interpolation between walk points (seen on weather moves in
> setup B; the compensated operation moves stay below $10^{-10}$). The suite reports these as
> broken while they exceed $10^{-6}$ nats ([sampler.md](sampler.md) §3.3).

## 6. The replica sampler (`test/test_replicas.jl`)

Deterministic checks of the building blocks of `src/replicas.jl`, on the 40-node model daily
(heuristic start, physical measure, no bias), about 2 minutes, most of it the three runs of the
snapshot test:

- **Weather process.** The innovation-form generator reproduces `sample_weather` bitwise from the
  same stream; the round trip $z_0\to e\to z_0$ to $10^{-12}$; $\log p(z_0\mid m) + |e|^2/2$ is
  constant over $e$ (constant Jacobian); the implemented pCN step with given noise rotates the
  innovations, its reverse noise undoes it, and $|u|^2+|\xi|^2 = |u'|^2+|\xi'|^2$ (the balance
  identity); the rng form with a `MockRNG` equals the explicit form; the regime window's
  conditionals multiply to the enumerated prior conditional of a 3-step window (inside, at
  $\tau = 1$ and at $T_0$) and the draw with given uniforms is their categorical inversion; the
  weather step from states with other $k$ and $v$ gives the same weather; FFBS keeps $x$.
- **Score.** `capacity_scores` against central differences of the global log target in node
  capacities ($\hat s_k$ against $-\beta_vC+\log J$, $\beta_k\partial K$ against capex; nodes with a
  kink within the step are skipped, at least 10 checked); the two parts add up to `logtarget`.
- **Langevin update** in $w$ with given noise: the drift $\eta((k+\kappa_s)g+1)$, the clip, the
  reflection at $\kappa_{\min}$, at the box when crossing it from below and none from above; the rng
  form (`langevin_capacities` with a `MockRNG`) equals `langevin_update` field by field.
- **Pair-exchange step** (`langevin_pair_update`, given uniforms and normals): the pairs of
  `sortperm(u)` keep their totals, $\theta$ moves by the clipped drift and the noise where no bound
  is in reach, both units stay in $[\kappa_{\min}, \bar k]$, the odd node is kept, the floor
  reflection in $\theta$; in the one-step test the rng form with `pair_eta` > 0 equals
  `langevin_update` then `langevin_pair_update` field by field (per field n uniforms and n ÷ 2
  normals after all the step's normals), and with `pair_eta` = 0 nothing more is drawn.
- **Dispatch-following maps.** Dispatchable generators alone: their output $c(k)\omega$ unchanged
  at every step and the residuals unchanged; all units: the new capacities exact, the local caches
  equal a rebuild, storage keeps its SoC fractions, the cost of the caches equals the state's;
  a replica with other weather gets bitwise the same $k$. `step_costs` sums to `cache_cost`; a
  sweep restricted to time steps (`local_sweep!` with `steps`) changes only them and the step
  before; the repair pass leaves the capacities bitwise, keeps the caches equal to a rebuild and
  does not raise the excess the map added; `repair_dispatch!` respects its rounds.
- **Schedule, gate, weights, adaptation** (no data): the staggered bursts, the composed angle,
  `categorical`, the relaxation indicator and the gate (indicator, `gate_min`, `gate_max`), the
  weights ($\lambda = 0$ equals the uniform weights bitwise, inactive replicas 0), the step
  adaptation on synthetic probe buffers: $\eta = \varepsilon/\Gamma$ with the re-estimated $\Gamma$, a
  resolved large gap shrinks $\varepsilon$ and a small one grows it, an unresolved one holds, two
  unanswered shrinks stall the field and raise the sweeps per step instead, a small gap resets the
  stall, $\tilde D$ above `replica_d_hi` adds a sweep and below `replica_d_lo` removes one, probes
  whose tail did not settle are left out for that field.
- **One step**: with $\Phi$ declared at $\lambda = 0$ the step is bitwise the step without $\Phi$;
  at $\lambda = 2$ the weights and $k$ change, the weather paths do not; the bursting replica's
  gate closes; the initial steps are $\varepsilon/\Gamma$ with the clip in noise units, and the rng
  form of the Langevin step equals `langevin_update` with them.
- **Snapshots** of `run_replicas` (1 chain, 2 replicas): stopped by the stop file in the warmup
  and in production (exit code 75, the stop file consumed, the restart count), each resume from
  exactly the saved states with the saved Langevin steps, the last run finishing with the records
  before the stops kept; the chains driver refuses a replica snapshot; $\varepsilon$, $\Gamma$, the
  sweeps per step and the guard state are written and `restore_set` restores them.

`test/test_moves.jl` has the self-contained entry `:wproc` for the weather process on both of its
setups (pCN reversal and balance identity, the window conditional unchanged at the moved state,
independence of $k$ and $v$, the state evaluated globally).
