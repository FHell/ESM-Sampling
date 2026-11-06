# Roadmap and open problems

This document lists the open work: missing pieces, known deviations of the code from the
intended system, and planned experiments, grouped by area. It is the place where the roadmap
lives; each item links to the document that describes the affected part. Items are removed
when done, and the affected document is updated in the same change.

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
  single-year and stacked multi-year optima, MGA envelopes, the resolution ladder.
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

**CPU move kernels (decided 2026-11-04).** `src/` stays as the host library (data, model,
weather, replica host loop, snapshots, LP). The CPU move kernels and the chains driver are
frozen as the reference: no new CPU-only move families. They are retired once (1) campaign H5
shows the GPU path delivers, (2) the exactness checks of `test_moves.jl` run on the device array
code directly, and (3) CPU nodes no longer need the CPU kernel (enough GPU capacity, or the
Reactant CPU backend, re-measured after the restructuring, close enough; 5.4·10⁴ against
1.8·10⁵ line moves/s before). New moves are then written device-first.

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
`DeserializeAndLoad`), used nowhere in Reactant. Steps: (1) the split (done, above; ledger E30).
(2) A workload package, shown to work (E31): a package depending on ESMDevice whose
PrecompileTools workload runs `replica_device_setup` at 1 × 4 replicas on the CPU backend; with
it loaded, a fresh process starts the 4 × 8 run on the A40 in 110 s instead of 501 s (tracing
15.6 s, host 58 s, MLIR + XLA 29 s), on the CPU backend in 165 s instead of 560 s. Its costs:
554 s of precompilation and a 498 MB image, once per source path (each campaign worktree, in
`hpc/prepare_env.sh`). The workload cannot execute a program: Reactant 0.2.304's execute path
while precompiling fails (`XLAExecuteSharded` gets a `Ref(Ref(tuple))`), so the host code of the
steps (~40 s) stays out. To build: the package in the repository (a separate one, so that
ESMDevice's own precompile stays short during development), its inputs found from its own
worktree (configurations, `data/`), the families of the runs (fast, `:all`; F32 only if H5
keeps it), loaded by `run_device.jl` and the device test scripts when present. (3) The GPU kernel
cache preference written by `hpc/prepare_env.sh`, after a check that concurrent array tasks can
share the cache file; at most the remaining ≤ 10 s of XLA. Weigh against the run length: 8 min
is about 1 % of a 12-hour H5 line, much more for tests and short jobs.

## 6. Data and scale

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
