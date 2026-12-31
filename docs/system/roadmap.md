# Roadmap and open problems

This document lists the open work: missing pieces, known deviations of the code from the
intended system, and planned experiments, grouped by area. It is the place where the roadmap
lives; each item links to the document that describes the affected part. Items are removed
when done, and the affected document is updated in the same change.

## Current focus: does the sampler scale (2026-11-18)

**Scope** (2026-12-28, the user: "For now we stick to the electricity question. We get back to the rest once we have
actually succeeded in sampling a full resolution hourly system."): other sectors, and changes that only they need, wait
until the full electricity grid (1 730 nodes) has been sampled at hourly steps. Widened on 2026-12-31
(the user, to the theory session: "With the electricity only system basically established, weather and all technologies are
on the table again."): the code for several weather years and for one year split over several cards is built and tested now,
on copies of the fixed year and on small electricity systems only (theory/38, X77, X78). Runs with really different years
and a sector model wait until the full grid has passed (E98); `clusters: all` (1 730 nodes) is the highest resolution studied.

The question that decides the project (the user, 2026-11-18; CLAUDE.md, design rules): is there a
hierarchy of moves whose sweep costs $O(TN\log(TN))$ **and** that mixes, i.e. whose number of
sweeps to an independent sample grows at most by logarithmic factors in $T$ and $N$? The cost half
is §6 (the scaling rule and the redesigns of [../move_scaling.md](../move_scaling.md)). The mixing
half has its baseline (campaign H15, the families before the redesigns): **the present families do
not mix the slow coordinates at any size measured, the smallest included.** At 40 nodes daily two
starts that differ in the seasonal storage pattern and in the regional dispatch shares have not met
after 40 000 sweeps in the seasonal classes of the stored hydro energy, of PHS, of the gas
generation and of the export; the system-wide seasonal hydro and gas coefficients close their gap
with an e-folding of the order of 6–8·10⁴ sweeps (a reading). The slow coordinate is collective:
the season in which the reservoirs of the whole system release, against the gas that covers the
difference. The moves that could carry it change one unit at two end steps. The predicted growth
(as $(\Delta t)^{-2}$ in time for the two-end storage moves, as $N$ for the nodal moves) could not
be tested: no rung resolves these classes, so no exponent is fitted. The hierarchy therefore has to
show first that it mixes at 40 nodes daily; the ladder comes after.

**Where the question stands** (2026-12-29; `barrier/` on the CPU, `barrier/gpu/` on the GPU, not in the device code): for the dispatch at a fixed
weather year and fixed near-optimal capacities, joint rounds over all coordinates (Gaussian rounds, solved by conjugate gradients) mix at every size tried,
judged by the capacity scores of two far-apart starts. The 90 % quantile of their correlation time is 19, 24 and 26 rounds at 40, 256 and 1 730 nodes
(daily steps; 1 730 is the grid without clusters), compatible with logarithmic growth, at 3.1 s per round for the largest on 32 cores. Finer steps mix as well at 40 nodes
(hourly), 256 and 1 730 (3 hours: 24.8 rounds, 8 s each on one H100). Moving capacities at a fixed weather year mix at 40 and 256 nodes, daily, in no more steps at 256. With the capacity steps on the GPU one takes 3.7 s at 256 nodes daily (57 s on 32 cores). At 1 730 nodes hourly, fixed capacities, it mixes too (2026-12-30): 17.5 rounds of 17.6 s on one H100. Open: moving capacities on the full grid (daily: running) and at finer steps. Numbers and rules: [../barrier_test.md](../barrier_test.md). The next paragraphs describe the line moves of the device code.

**Fixed weather first** (the user, 2026-12-22): mixing at a fixed weather year is shown before weather years are sampled; every
stochastic-weather run is on hold (campaign H30). The work now is a ladder of test systems at fixed weather and capacities, from flat slots
to the real dispatch, with moves that shift each half of an exchange by a common price (tilt moves), which are not limited
to one slot's slack as the line moves below are (ledger E48, [../move_ladder.md](../move_ladder.md)).

What the first attempt at a principled hierarchy showed (ledger E36, [../st_hierarchy.md](../st_hierarchy.md);
arrays and predictors only, no GPU run):
- **Coarse line moves do not move more.** A family with one kernel for every tree cell × window of
  the year (storage power as the Haar function, angles on a tabulated local Laplacian profile,
  wall-respecting follower charts) moves 0.1–1.3 GWh of hydro per draw at every level pair, as the
  present moves do: an additive coarse line stops at the nearest of its slots' walls, a scaling
  chart is held by its Jacobian. Not built further.
- **Two-slot exchanges are confined by physical walls in time, not by cost.** The long storage
  move is stopped by zero release, a follower at its bound or shed; no closure rule lets a daily
  hydro exchange move more than about 0.5 GWh per side (median), and none drifts toward the other
  start. In space the gas-against-gas exchange (`:xpair`) is cost-neutral, moves about 10 GWh and
  closes about 0.3 of the regional gap per draw; it runs about once per step.
- **The capacity scores do not see the seasonal valley at 40 nodes.** Per unit, the Langevin drift
  is the same at both starts' positions to within the lag probe's tolerance (0.1 of the capex
  force; gas not resolved). At 256 nodes the solar scores carry the unmet regional mode: ±0.067 of
  the capex force across the first country contrast (7.5 standard errors).
- **The criterion of the mixing half** (settled by the user, 2026-11-28; CLAUDE.md, design rules):
  the relaxation of the per-unit capacity scores and their coarse spatial contrasts, from far-apart
  starts and after a capacity or weather change. Moving along the cost-flat valleys of the
  dispatch is a second goal that does not gate it. The regional mode has to mix at 256 nodes and
  beyond under either.
  Status: missing: the instrument records the scores per carrier only (per unit and per spatial
  contrast are measured by a one-off script, `device/scripts/score_gap.jl`); no measurement of the
  criterion on a ladder, and none of the end-to-end form (replica chains from far-apart capacity
  starts at 76 and 256 nodes and at finer steps: H14 did 40 nodes daily).
- **Neither the Haar angle atoms nor a global temperature ladder closes the seasonal gaps.** With the
  angle atoms scheduled the export and gas gaps stay within a factor 1.5 of the control after 40 000
  sweeps (H18). At 100 times the temperature the seasonal gas classes meet and the hydro gap falls to
  0.3 sd within 10 000 sweeps, but a replica-exchange ladder would need about 460 rungs to 10 times
  and 970 to 100 times the temperature (H19): not viable; tempering a local block is the open option.

The work, in this order, each step measured before the next is built:

1. **The instrument** (ledger E34, campaign H15): operation mixing at fixed $(k, x)$ on the device,
   from two far-apart dispatch starts, with observables ordered by scale (dyadic block contrasts in
   time × the Haar levels of the partition in space, per field) and per scale the integrated
   autocorrelation time, the lag-1 decorrelation and the sweep at which the starts meet; the plan
   counts of every family (check C1 of the note). Run on a ladder: $T$ = 365, 730, 1460, 2920,
   8760 at 40 nodes; $N$ = 40, 76, 256 at daily steps. Built and run (H15): it names the slow
   scales (above) but gives no exponent, because the slow classes are unresolved at every rung.
   The start-pair test is built for the capacity side: chains planted on both sides of a known slow
   coordinate (`replica_start_from`, [sampler.md](sampler.md) §11.1) and the relaxation time of the gap
   between the groups with its error, or its lower bound when it has not decayed
   (`scripts/replicas/gap_relax.jl`, [data.md](data.md) §8); its first pair is the NL/DE solar placement
   at 40 × 24 h, where today's default sampler closes the gap (campaign H28: τ about 1 930 steps, 95 %
   interval 650–5 570). In the ladder runs the coarse solar contrasts are further from mixed at more nodes
   (H21: median split R-hat 1.28, 1.59, 2.12 at 40, 76, 256 nodes over the same number of steps). Status: missing: the same test at more nodes and finer steps (how the
   relaxation time grows with $N$ and $T$), and a start pair for the collective seasonal coordinate of
   the dispatch.
2. **The hierarchy in time**: long storage sites on the first-exit region (built 2026-11-18:
   a site no longer grows with $T$, [../move_scaling.md](../move_scaling.md) §6; open: the box guard
   holds 9–26 % of these sites at $t = 0$ ten to thirty sweeps after the H15 start, because the box
   is soft and the `:soc` atoms leave about 1 % of the instants outside it; campaign H16 measures
   the rate after relaxation, and the remedy if it matters is the region with up to $K$ exits,
   Redesign A′ of the note), then ramped plateau ends with dyadic ramp lengths and block lengths to
   $T/2$ (§6, item 1; the form of the ramps waits for the baseline: a plain ramp stops at the same
   zero-discharge walls as the two-end move, a profile that scales the discharge inside a window
   keeps zeros at zero). Measured on the $T$ ladder.
3. **The hierarchy in space**: the intermediate levels of the partition tree for the aggregate
   storage blocks (built 2026-11-18: groups on every tree level, size buckets, a budget of twice
   the one-unit block set; [../move_scaling.md](../move_scaling.md) §7; on the H100 at 40 nodes
   the aggregate set costs 2.4 times the one-unit blocks daily and 2.8 times hourly, campaign H17;
   the 70-family program at 256 nodes compiles as 5 programs (the sweep split into several compiled
   programs, device.md §4.1, campaign H20: 1 197 s; the single program stopped at Reactant's limit of 10 000
   functions of one name), the 60-family program at 40 nodes in 848 s against 26 minutes), then for the cell
   templates and the Haar angle atoms (the helpers of
   `device/src/hier.jl`), and the local sparse families at $O(N)$ sites per step (§6, items 2–4).
   Measured on the $N$ ladder.
4. The verdict: the fitted exponents with the hierarchy, cost per sweep and sweeps to an
   independent sample, and from them the cost of full Europe hourly; if a scale stays slow, which
   wall holds it (walls replace the quadratic picture in which a hierarchy is known to work:
   [../move_scaling.md](../move_scaling.md) §3.2).

Waiting behind it: H11 at 256 nodes (its reference envelope is complete with H2c, but H11 at 40
nodes says the comparison at 5–10 % budgets needs a colder ensemble first), the retirement of the
bias code, the starvation rule of the step adaptation (decided, small), the Gurobi reruns.

## 1. Correctness of the ensemble

- **The replica–Langevin sampler** ([ensemble.md](ensemble.md) §4, [sampler.md](sampler.md) §11;
  `src/replicas.jl`, `sampler = "replicas"`). Built on the CPU with deterministic tests; not yet
  measured beyond the prototype (ledger E22–E25; its carrier results, offwind in particular,
  came from the `model.h5` with the wind-calibration defect and are to be rechecked on the
  rebuilt data). Open: whether low and high starts meet in all carriers (campaign H4, on the
  rebuilt data), whether gas stays overbuilt (its equilibrated marginal value was ≈ 0
  against its capex in the prototype), the size of the gate's weather dependence (§4.4 of
  ensemble.md), a Rao–Blackwellised score, the relaxation of seasonal storage after a burst, the
  device form, the choice of $\Phi$ and $M$ for the stress tilt (campaign H9); then the retirement
  of the bias code and of `kscale`/`kpeak`/`kop` as joint-density moves, after which the two
  items below go.
- **Bias convergence at $\alpha = 1$.** Short runs stay bounded with the safeguards
  ([sampler.md](sampler.md) §7.1), but the bias is far from converged: refits change it by
  $10^6$ nats over the visited states and the post-correction weight ESS is 1. Open: an $\hat h$
  form that follows $\log Z^u\sim-n_{\rm conf}\log k$ (a log term per unit, like the measure)
  instead of a linear or quadratic one, so that it stops ratcheting a capacity outward with the
  data range (gas with `kop`); dropping the cold-start observations from the sums; long warmups
  that measure how fast the bias converges; a level-0 warmup that learns in the configurations
  (`complete40.toml` has `warmup0` below `bias_start`). On `chains40` with four chains started
  apart (docs/mixing_diagnosis.md §10) the frozen bias still differs from $\log Z$ by millions
  of nats between the chains' regions: its slope along firm capacity is about 8 times that of
  the operating cost in the low-gas chain, which it pays to shed; the trust region, bounded by
  the spread of $\hat b$ over the recent states, admits such changes because that spread is
  itself millions of nats.
- **$\alpha = 1$ end to end.** The weather marginal against exact draws, before and after the
  post-correction. On `chains40` load and wind are within about 1.5 prior sd of the prior
  (offwind up to 4.4), but solar is 6–9 sd high in two or three of four chains: $\hat g$ does
  not cancel the cost's preference for sunny years.
- **Exactness test sensitivity.** The capacity part of `test/test_exact.jl` passes ($|z|\le 2.1$)
  but detected neither the `kpeak` slice-width violation nor the misplaced balance roots of
  storage lines (both fixed 2026-11-04); longer runs and reference states equilibrated in the
  storage and dump directions would make it sensitive to such errors ([testing.md](testing.md)).

## 2. Validation

- **Convergence at scale.** A first screening at 40 nodes daily ($\alpha = 0$, 4 chains × 100
  sweeps) does not converge (max $\hat R$ 4.6, bulk ESS 4–18); the slowest quantities are the
  capacities, the annual weather means and the regimes. Runs long enough for the criterion of
  [validation.md](validation.md) §1 are needed, on the device for 256 nodes.
- **Freeze adaptation before the measurement window** in the drivers (the adaptive
  modes keep updating), and add the weight-ESS condition to the verdict.
- **Comparison with PyPSA-Eur** ([validation.md](validation.md) §2): the time-series import mode
  of the extractor, PyPSA-Eur solves on the imported networks, the low-temperature limit,
  single-year and stacked multi-year optima, MGA envelopes, the resolution ladder. The LP
  baselines are slow at scale (HiGHS's interior point: 13 h per 256 × 24 h optimum, hours per MGA
  solve, stalling maximisations at 40 nodes); a decomposition solver that reuses Benders cuts
  across the MGA extremes is an exploration idea ([../experiments.md](../experiments.md) P7).
- **Weather model validation** on held-out years ([weather_model.md](weather_model.md) §7).

## 3. Model and formulation

- **Reference measure:** decide utilization against physical units per technology class
  ([ensemble.md](ensemble.md) §5).
- **Investable line ratings and storage energy-to-power ratios** (currently fixed; they shape
  the feasible operation).
- **Interannual variability** in the weather model (a per-year latent factor).
- **`co2_cap`** in the device driver.
- **Temperature scaling with resolution:** a fixed $\beta_v$ makes the operational slack per
  unit of cost grow with the number of steps; decide whether $\beta_v$ should scale with the
  number of confined coordinates.

## 4. Sampler efficiency (CPU)

- **Recorded-term evaluation for the model-completion terms** (losses, soft limits, lossy
  links, vintages, commitment, weather entries); with all terms a fine step at 40 nodes × 6 h
  costs about 2.3 times the plain one.
- **Learned dispatch shapes with learned compensation** for faster intraday relaxation from
  far starts.
- **`kop` on by default** once a stable $\alpha = 1$ run with it exists: `kop = false` for now,
  because a wide capacity move follows any non-confining direction of the bias's capacity
  part at once ([moves/capacity.md](moves/capacity.md)).
- **Non-centered regime moves at the fine level** ([moves/weather.md](moves/weather.md)).
- **Parallel tempering:** chains at a ladder of $(\beta_v,\beta_k)$, possibly tempering only
  $\beta_v$ or the bias strength, with swaps.
- **Kept for later, with the condition under which they come back:** per-family diagnostics
  (mean move length against the direction's scale, Jacobian acceptance, time share) if
  convergence at scale is not good enough or one family dominates the profile; learned
  nonlinear compensation if those diagnostics show blocked families; delayed acceptance with
  surrogates for expensive moves (capacity moves at $\alpha = 1$, long storage blocks at hourly
  resolution, fine weather moves) as a cost reduction; learned conditional prolongation for
  starts.

## 5. GPU port

**The device array form is the ground truth (decided 2026-11-07, the user).** The sampler's
kernels are defined by `device/src` on plain Julia arrays; the compiled form must equal it, and
production runs are device runs (GPU, or the Reactant CPU backend). `src/` stays as the host
library (data, model, weather, replica host loop, snapshots, LP). The CPU move kernels and the
chains driver (decided 2026-11-04: frozen, no new CPU-only families) are no longer the reference:
they are not extended to match the device and serve as regression checks only while their
counterparts are unchanged. The same holds for the CPU replica driver `run_replicas` (`scripts/run.jl`,
`sampler = "replicas"`): its operation kernel and repair pass are not the device's
([sampler.md](sampler.md) §11, "Status: deviation"), so CPU-node runs of the replica sampler are
device runs on Reactant's CPU backend ([hpc.md](hpc.md) §5), and `run_replicas` is a regression
reference only. New and changed kernels are written device-first. Open from this:
the exactness checks of `test_moves.jl` on the device array code directly, and the retirement
of the CPU kernels once nothing depends on them.

The remaining parts of [device.md](device.md) §7: scheduling the compensated families and the
cell templates in the driver; the `kop` capacity move (a Metropolis form with per-carrier
proposal scales in the capacity pass); templates for Haar angle atoms, localized modes and local
re-routing; block profiles; host-side adaptation with table uploads; weather moves; then
performance (fused kernels, FP32 intermediates, tiling, multi-GPU) and the full-Europe memory
plan. Also: the array-first offline parts (ADMM, frame projection, principal components) on
the device, and a shared random move order per parity class with node colouring within a
step.

**Compile caching (next, after the device merge; 2026-11-06).** Every process compiles again,
which costs every short job and every test cycle. Where the time goes
(`device/scripts/compile_split.jl` on the device branch; replica driver at 40 nodes daily, 4 ×
8 replicas, the fast families): the start of a run on an A40 takes about 8.5 min, of which
about 270 s is the tracing of the six device programs and about 160 s the host side (data,
weather model, start state, first steps). Both are almost all Julia compilation: run again in
the same process, tracing takes 2.5 s and the host side 17 s. MLIR passes (22 s) and XLA (CPU
3 s; GPU 17 s with autotuning, 10 s with the autotune cache warm) remain. On the CPU backend the
compiles take 297 s, then 29 s. Shapes hardly matter: after 4 × 8 replicas, 1 × 4 traced in
5 s, so one small shape covers the others despite `Val((C, B, 3))`. What Reactant offers
(0.2.304, unchanged in v0.2.306 and on its main branch): (a) the Julia side can go into package
images through PrecompileTools workloads, as Reactant does for its own tracing (`Precompile.jl`:
a CPU client in `@setup_workload`, `compile` in `@compile_workload`; its interpreter caches under
its own token, which package images keep); tracing does not depend on the backend, so a CPU
workload serves the GPU compiles too. (b) XLA's own compilation is not cached as a whole:
`PersistentCompileCache` keeps only the GPU kernel binaries (preference
`persistent_kernel_cache_enabled`, off by default) and the GPU autotuning results (on by
default), in a scratch directory of the shared depot; nothing for the CPU backend. Saving and
loading whole executables exists only as raw PJRT C bindings (`PJRT_Executable_Serialize`,
`DeserializeAndLoad`), used nowhere in Reactant. Done: (1) the split (ledger E30); (2) the
precompile workload, the extension `ESMDeviceWorkload` ([device.md](device.md) §7; E31; on with
`ESM_DEVICE_WORKLOAD` in `prepare_env.sh`): a fresh process starts the 4 × 8 run on the A40 in
108 s instead of 501 s, for 9 minutes of precompilation and 520 MB per worktree and variant
(all three for H5: 52 minutes, 1.3 GB). Open: the host code of the steps (~40 s) stays out,
since the workload cannot execute a program: the `ccall` that Reactant's `execute_sharded`
(`src/xla/PJRT/LoadedExecutable.jl`) uses only while precompiling passes arguments that do not
match the C signature (the input and donation tuples wrapped in two `RefValue`s, the device
pointer by reference, output references of the wrong pointer type); still so on Reactant's main
on 2026-11-06 and not reported upstream. A minimal reproduction with a verified fix (four
arguments converted explicitly) is in `/p/projects/coen/esm/devtest/ReactantPrecompileRepro`
(README, `fix.diff`). An upstream fix (with a Reactant update), or calling the host-side step
functions without the device, would bring it in. Not pursued: the GPU kernel cache (at most
~10 s of XLA per run; user, 2026-11-06).

## 6. Data and scale

- **The scaling rule** (CLAUDE.md, design rules; [moves/README.md](moves/README.md)): every
  move family at most $O(TN\log(TN))$ per sweep, or $O(N^2T\log(NT))$ with a good measured
  coefficient. The device families are within it; two carry
  per-move costs growing with N or T that dominate a full-Europe hourly sweep. Changes, in the
  order of [../move_scaling.md](../move_scaling.md) §4 (E33), all exact line moves:
  1. long storage sites restricted to the first-exit region (every raised instant inside its
     box; two masked reductions give the ends, the interior columns go: O(G) entries per site
     instead of O(T)): built for `:slong`, `:slongL`, `:slevel`, `:sxlong`, `:sxlongn`
     ([moves/storage.md](moves/storage.md)), not yet for the plateau profile of long `:sblk`
     blocks; then **ramped plateau ends** of m steps (dyadic m). The ramps are a mixing requirement: a two-end plateau moves at
     most about k·Δt of energy per draw, so the seasonal energy of hydro, PHS and H₂ relaxes
     about 600 times slower at hourly than at daily steps (prediction; check C6 of the note);
  2. `:sblkg` on bounded groups: built (`:sblkg{L}u{U}`: every level of each storage class's
     tree, power-of-two buckets, thinned to a budget; [moves/storage.md](moves/storage.md));
  3. the local sparse families (`:tcut`, `:xloc`, `:xlocc`, `:sxpair`) at O(N) sites per step
     instead of 8; drop `:xpair` (the local pairs do its job); `:tdir` at one site per step;
  4. intermediate spatial levels (cell templates and Haar angle atoms at the binary-tree levels
     inside countries, size-bucketed): relaxation in polylog instead of O(N) sweeps;
  5. `:tpot`'s constant (degree buckets, the linear rule, padded columns off column 1) after the
     checks of the note (odd-T classes, scatter contention);
  6. full dyadic lengths to T/2, even T, rounds tiled by chain, Float32.
- **Host work per device call must scale too.** The redraw of the random sites between device
  calls (`redraw_tables`) is slower at hourly steps than the ten sweeps it serves (112 s against
  62 s at 40 nodes with every family, H16). Profiled ([../move_scaling.md](../move_scaling.md) §8):
  15–30 µs and 16 KB of allocation per redrawn site in the generic per-site table builders
  (`block_cols` 53 %, `spair` and the cell tables 37 %; the long storage tables 1–4 %), linear in
  the $O(TN)$ sites; two host loops are $O(\text{lines})$ per drawn site (`sparse_source`,
  `sx_source`). Fix not built: fillers into preallocated tables, parallel table building, the
  loops precomputed, smaller uploads. The plan build spends 73 % in `jump_cap`.
- ERA5 weather for full Europe; larger PyPSA-Eur builds (512, 1024 nodes, full); reference
  LPs on the HPC.
- The first full-resolution run, 256 nodes × hourly with ERA5 weather and all model terms
  (`configs/full256_era5.toml`), is prepared and not run: estimated 15–25 minutes per flow
  sweep on 4 threads and 3–8 GB of memory.

## 7. Experiments

The experiments run and planned are listed in [../experiments.md](../experiments.md), the measurement campaigns in [../campaigns.md](../campaigns.md).
After the items above: sweeps to equilibrium against network size (40, 256, then 512 and
1024 nodes); capacity mixing at $\alpha = 1$ with peak-set moves in a full run; wall time to
stationarity against the finest step (24, 12, 6, 3, 1 h); a memory estimate for full Europe
hourly; final profiling once the known bottlenecks are fixed.
