# Work log

What was done, by date, with the commits, and the open to-dos that have not been tackled yet.
Design-level open problems are in [system/roadmap.md](system/roadmap.md), experiments in
[experiments.md](experiments.md) and campaigns in [campaigns.md](campaigns.md); this file is the running record of the work and its
concrete next steps. Update it at the end of every work session.

## Handover (2026-11-06: the remaining work from the cluster)

Everything is pushed: `main`, and the device branch as `device-port` on GitHub (main merged into
it). The remaining tests can run on the cluster instead of this machine:
- **CPU suite on the rebuilt model files, stage clock, cost table:** this is H0b (RUNBOOK §2–§4):
  after D1, `bash hpc/new_campaign.sh H0b` at the current `main`, `sbatch hpc/jobs/h0_cpu.sbatch
  H0b` (the suite and a smoke run through `run.sh`), then `bash hpc/collect.sh H0b` and a look at
  `campaigns/H0b/cost.csv` and the run's `stages.csv`. The campaigns wait for it (RUNBOOK §2).
- **Device tests of the branch:** on `device-port`, `hpc/jobs/devtest.sbatch` and
  `device/test/run_devtests.sh` (one Julia process per test file and case on a compute node);
  the commands and the order are in that branch's worklog handover. Merging `device-port`
  into `main` follows once they pass; H5 waits for the merge.
The local worktree paths in the handover below (`results/…` in `.claude/worktrees/…`) exist only
on this machine; the branch now carries the scripts that were there.

## Handover (2026-11-05, afternoon; machine powered off mid-test)

- **Device branch** `worktree-agent-af8bb885e2cc307b7` (f4f5d61 docs and H5 line 13, 6ca96fe test
  fixes): loads; array tests so far: `test_redraw.jl` (incl. two plans in one process) and
  `test_jump.jl` pass; `test_comp.jl` A–E, J, K, L pass. **G fails** compiled vs arrays (θ 0.33,
  r 0.52): per round, also chained, and `:tdirL` alone in `run_rounds` the compiled program equals
  the arrays (≤ 1e-11); open: `:tdir0` alone and both families in one `run_rounds` program
  (`results/dissect_tdir.jl` in that worktree, `CASE=G LOOP=1 SKIP1=1`, needs about 10 GB), and G
  on the pre-branch commit 67de232 (worktree `agent-ae8ec558cca8954cf`) to see whether it predates
  the branch. F, H, I died of memory in the test's dense `root_count` (now chunked, `ROOT_CHUNK`;
  the F device code alone: compiled = arrays, 5.7 GB); M, N failed only the truncation count of the
  CPU walk (now 2000 nats, as O). To run: F, H, I, M, N, O, `test_replica_driver.jl`,
  `test_mock.jl` (one capped process each: `results/run_devtests.sh`, MemoryMax 12G), then the
  compile pass. Logs in that worktree's `results/`. Running all tests in one Julia session OOM-killed
  it (17.5 GB): one process per test file and case.
- **Fused kernels** (Fable, branch `worktree-agent-ac0e7bbc4dd332da8`, 85d3067, 861bfe6, 3ef7f94;
  `docs/fused_kernel_exploration.md` there): the `tpot` global-part kernel and a one-thread-per-site
  `soc` kernel are verified against the package's draws (FP64: round-off; soc bitwise on arrays).
  Laptop GPU: FP64 no gain (FP64-bound); Float32 `tpot` round 1.2× at 400 sites, 0.96× at 2000 (the
  per-column part in XLA is 70–75 % of the round); `soc` kernel: 74 % fewer ops, 5× less temporary
  memory, half the compile time, same speed; barrier-free kernels run on the CPU backend (not by
  raising), barrier kernels only on the GPU. Open: cluster timings, the Float32 `soc` GPU kernel
  (type instability), and a finding for the package's Float32 build: the XLA Float32 `tpot` draw at
  400 sites departs from its own array form at 42 of 400 sites (another segment), not at 2000.
- Merged worktrees removed (their `results/` in `results/worktrees/<name>/`); `main` unchanged
  otherwise, not yet merged with the device branch.

## Handover (2026-11-05, end of session)

State for a fresh session; details in the to-dos and the log below.

**Update at the wind-down (usage limit).** Two agents were stopped mid-work; their branches hold
what they committed:
- `worktree-agent-af8bb885e2cc307b7` (45c4a69 merge of the FMA fix, 8697199 work in progress):
  done in code, untested (not even `using ESMDevice`): the FMA fix merged; `families = :all` =
  every family (storage pairs and `xlocc` left out for lossy models; dispatch shapes only with
  host adaptation; the host adaptation now sets the learned dispatch shapes); L2 (`slevel` its
  own family, `slong` plateaus only, 32 per unit from `storage_long_moves`); M3 (guard counters
  per row, family and guard, `device/guard_*`, `replicas/<c>/guard_*`, a `guards` table in
  `summary_device.toml`; cap margin 1.5 × + 16); M4 (no trace-time globals; the plan carries the
  schedule context; a test that two plans don't interfere). Not done: H5 estimates (the full set
  has 8× the `slong` rounds), the docs (device.md families table, §3/§4/§6/§7 and the M4 note;
  config.md; data.md guard outputs; testing.md; campaigns.md). API changes: `sample_jump` and
  `line_draw` return 4 values, `do_round` 3; `device_table(pl, f, ht)`, `jumpform(pl, f)`,
  `jumpcap(pl, f)`; `test_mock.jl`, `test_sampler.jl`, `test_program.jl` still use the old forms.
  Its test list (in the agent's order): (0) `julia --project=device -e 'using ESMDevice'`;
  (1) `ESM_DEVICE_COMPILE=1 ESM_DEVICE_FAMILIES=<the 16-family list> … test_replica_compiled.jl`,
  then `ESM_DEVICE_FAMILIES=all` (30–60 min); (2) `CASE=A FAMS=all … test_reactant_fams.jl` and
  `CASE=B` (30–60 min each); (3) arrays: `test_comp.jl` CASE=A…O, `test_jump.jl`, `test_redraw.jl`,
  `test_replica_driver.jl`; (4) `ESM_DEVICE_COMPILE=1 … test_residual.jl` (stop and resume with
  guards); (5) the device smoke run through `hpc/run.sh` with default families and `FAMILIES=all`.
- `worktree-agent-ac0e7bbc4dd332da8` (0b09a78; exploratory, not to be merged now): fused-kernel
  prototype for the slope-jump "global part" (fold, payload sort, cap, potential, inverse CDF),
  first for `tpot` (36 % of the full laptop sweep; the same kernel serves blocks, tsoc, cells,
  slong, sx*). Route: a KernelAbstractions kernel inside the Reactant program (separate
  environment `device/experimental/`, Reactant kept at 0.2.304); a test kernel with shared memory
  and barriers ran correctly on the GPU, but `raise=true` fails for such kernels, so the compiled
  check is GPU-only. The code is written, not yet run; next: `timeout 600 nice -n 19 julia
  --project=device/experimental -t 4 device/experimental/tpot_fused.jl` (C=2 H=24 NSITE=200).
  Expected 1.3–1.5× per slope-jump family from this part alone; see
  `docs/fused_kernel_exploration.md` on the branch.

Next, in order: finish and merge the device package; then run **the one big test** (user: no
test runs in between): the CPU suite on the rebuilt model files (`ESM_LP_THREADS=3 nice -n 19
julia --project=. -t 8 test/runtests.jl`), the device array tests (`test_comp.jl`,
`test_jump.jl`, `test_redraw.jl`, `test_replica_driver.jl`), one compile pass
(`test_reactant_fams.jl` cases A and B with every family; `ESM_DEVICE_COMPILE=1
test_replica_compiled.jl` with every family; the compiled section of `test_langevin_dev.jl`), the
device smoke run through `hpc/run.sh`, and a simulated campaign through `run.sh` and
`collect.sh` that checks `stages.csv` and `cost.csv`. Untested on main since the last suite run:
the stage clock, `cost_table.jl`, `collect.sh`, the runbook commands. Do not start the campaigns from
this main before at least the CPU suite has passed: every campaign script and both CPU drivers
now call the untested stage clock (`src/stages.jl`, ec39f58), and `collect.sh` the untested
cost table. The last tested main is 8078aba (with the tests of beab23c for the device).

**Repository.** `main` passes the full CPU suite (`test/runtests.jl`, 43 sets; broken by design:
the 2 event-walk markers in `test_moves.jl` and the 2 bias KS checks in `test_bias.jl`) and the
device array tests (`device/test/test_replica_driver.jl`, `test_redraw.jl`; `test_comp.jl`
cases A–O per the port agent). It is about 80 commits ahead of `origin/main`: the user pushes.
Every agent branch is merged except `worktree-agent-ae8ec558cca8954cf` (one commit, 67de232; see Device, 1).

**Device (Reactant port), the aim of the last session.** All move families are ported and
checked on arrays against the CPU, and every family alone compiles (CPU backend) and equals the
arrays to ≤ 1e-13, `:slong` and `:cellpairu1` included; the review fixes H1–H3, M1, M2, M5 are
in ([device_review.md](device_review.md)). Next, in order:
1. **Combined-program mismatch: diagnosed, fix on a branch, not merged.** Not chaos and not a
   family interaction: FMA contraction in the compiled code leaves ~1e-16 where the arrays have
   exact zeros at SoC clamp points, so the sign tests of the root search (`rootsK`, the residual
   rays) count extra crossings; for `:sxlong` the real-candidate count rose ~6 % above the
   slope-jump cap and the cap guard fired compiled but not on arrays. Fix in branch
   `worktree-agent-ae8ec558cca8954cf`, commit 67de232 (`zsnap`, `flat_tol`, `raytol` in
   `device/src/terms.jl`, `jump.jl`; per-family comparison in `test_replica_compiled.jl`;
   device.md §3 "Round-off and the sign tests"). With it, the guard inputs agree exactly
   compiled vs arrays for all 13 families, and `test_jump.jl`, `test_mock.jl`, `test_comp.jl` pass
   on arrays. **Before merging,** run in that worktree (about 10 min):
   `ESM_DEVICE_COMPILE=1 ESM_DEVICE_FAMILIES=gen0,gen,uc,soc,link,theta,spair,tsoc,sblkg2,tcut,xloc,dshp4,slong,sxpair,sxlong,cell2 nice -n 19 julia --project=device -t 8 device/test/test_replica_compiled.jl`;
   then `test_reactant_fams.jl` (cases A, B) and the CPU suite, then merge. Not yet checked: the
   Float32 build and the GPU with the new tolerances. Inputs and probe scripts for any
   re-dissection: `results/div/` in that worktree (keep it until merged). The review notes are
   in `results/fable_review/`.
2. Review items left: M3 (slope-jump cap from the initial state, no guard counter), M4
   (trace-time module globals → fields of the plan), L2 (`slevel` zero-slope columns;
   `SLONG_MOVES` 4 vs the CPU's 32).
3. `families = :all` is to include the newer families (sparse, aggregates, dispatch shapes,
   slong, storage pairs; user, 2026-11-05): longer compiles (≈ the sum of the per-family times)
   are accepted. Not done yet; H5's `FAMILIES=all` lines then cover the full kernel.
4. Campaign H5 (GPU throughput) is prepared (`campaigns/H5/`); its run set follows 1–3.
Rules: arrays first, one compile pass, every compile under a timeout, no local GPU timings
(memory `device-compile-once`).

**Cluster (the user runs these; `docs/system/hpc.md` §8).** After the push: `git pull`;
rebuild the POWER model files with the wind-calibration fix (D1 `sbatch hpc/jobs/data.sbatch
small`, D2 `... pypsa256`), then D4 (`hpc/prepare_data.sh pypsa256ts`, PyPSA's own series);
then H0b, H4, H10 (two stages), H2 and H2b, H5. Every job asks for a `--time` covering its
estimate; nothing is resubmitted past a QOS limit; campaigns are self-contained.

**Local.** The model files in `data/processed/` were rebuilt with the fixed wind calibration
(2026-11-05; every generator within 0.005 of its target); the old builds are in
`data/processed/backup/pre_windfix/`. The CPU suite has not run on the new files yet (part of the
final big test).
Worktrees of finished agents under `.claude/worktrees/` (all merged) can be removed after a
look at their untracked `results/`; also `.claude/worktrees/gpu-timing`.

**Cost accounting: built (2026-11-05).** `stages.csv` per run (LP optimum, every MGA solve,
burn-in, warmup, production …) and `campaigns/<id>/cost.csv` from `hpc/collect.sh`; the runbook
for the cluster is `hpc/RUNBOOK.md`. Not yet tested (the final big test of the package).
Earlier note:  Each attempt's `run.toml` has the
allocated cores, `elapsed`, `total_cpu` (sacct), `max_rss` and the energy, and the LP summaries
have their solve times and threads; nothing sums them. Wanted (user, 2026-11-05): CPU hours per
line and per campaign, to compare the LP baselines (H2, H2b) with the sampler (H4, H5) — a
`campaigns/<id>/cost.csv` from `hpc/collect.sh` with the allocated core-hours (cores × elapsed,
what fair share charges) and the consumed CPU hours, summed over all attempts including
preempted ones (attempts killed without an end record: from `sacct` by job id), plus energy.

**Exploratory (not to be merged now):** a Fable agent prototypes one move family as a fused
kernel (its choice of family and tool, e.g. KernelAbstractions.jl inside the Reactant program) on
its own branch, with a development note `docs/fused_kernel_exploration.md` there; it does not
touch main or the running work and does not hold up the campaigns.

**Open decisions with the user:** none. Decided 2026-11-05 (see Decisions taken): z0 blocks
on by default; the bias goes to the archive as soon as possible; CO₂ at the cap's dual on
both sides; weather first PyPSA's 2013 series, later several PyPSA-Eur years.

## Open to-dos

- **Compile caching** (user, 2026-11-06; roadmap §5): (1) the split, done: ≈ 430 s of a run's
  8.5-min start is Julia compilation (tracing 270 s, host 160 s), ≈ 32 s MLIR + XLA; one small
  shape serves the others. After the device merge: (2) PrecompileTools workloads in ESMDevice
  (replica driver programs, fast and `:all` families, F32) and ESMSampling (host start), on a
  small generated system; first check that Reactant's traced code survives a package image;
  (3) the GPU kernel cache preference in `prepare_env.sh` after a concurrency check. No Reactant
  version (0.2.304 to main) caches whole executables.

**Sampler design (decided direction, not yet built):**
- Replica–Langevin sampler in `src/replicas.jl` (`sampler = "replicas"`, sampler.md §11,
  ensemble.md §4), with deterministic tests (`test/test_replicas.jl`, `:wproc` in
  `test_moves.jl`). Next: campaign H4 on the cluster (prepared: low/high starts, 40 nodes daily
  M = 8 and 4, 6-hourly M = 8; to be submitted on the rebuilt `model.h5` with the
  wind-calibration fix, after which the prototype's carrier results, offwind in particular, are
  rechecked); from its results the burst size and gate defaults, then 256 nodes
  daily and the comparison with H2. Open: gas overbuilt in the prototype (a gas step of its own or
  a Rao–Blackwellised score), the size of the gate's weather dependence, seasonal storage after a
  burst. Archive the bias code as soon as possible (user, 2026-11-05; not waiting for H4: ĝ, ĥ,
  tables, lift, refits, trust region, post-correction, level-0 warmup, `device/src/bias_dev.jl`) and `kscale`/`kpeak`/`kop` as moves of the α = 0
  density, and make `sampler = "replicas"` the default.
- An explicit, controllable tilt of the weather toward expensive years (stress tests): built in
  `src/replicas.jl` as replica weights exp(λΦ) in the capacity drift (`tilt_lambda`, Φ the
  standardised annual mean residual load); to decide: the functional Φ, and whether M = 8
  replicas give usable weights (self-normalised, ESS); campaign H9.
- Rao-Blackwellized capacity scores (averages over the exact line conditionals) to cut the
  per-sweep score noise.
- Seasonal storage at fixed (k, x) after the long-range moves and the storage pairs (ledger
  E21, E27): per-unit hydro and PHS shapes relax about twice as fast with `sxpair`/`sxlong`
  (equal CPU, chain 4), but the large hydro units and opex still drift over 3000 sweeps; the
  walls are now the reservoirs' zero discharge at the end steps. Next: campaign H10 (prepared,
  self-contained; after D1: stage 1 LP, stage 2 the six runs, docs/campaigns.md); a direction
  whose power change is spread over several steps where the reservoir discharges (selection
  must not depend on v). The device has `slong`/`slevel`, the storage pairs and `soc_qadj`
  (device.md §7).

**Decisions taken:**
- CO₂ in the sampler–PyPSA comparison (user, 2026-11-05): PyPSA solves with the build's cap;
  both sides then run at a fixed price equal to the cap's dual (`co2_price`; the device takes
  it from the host's energy model, so no device feature is needed; `co2_cap` tuning stays
  CPU-only). To do: the comparison configs at the dual instead of 150 €/t, once H2b's cap
  run has its dual (`co2_price_eur_per_t` in its summary).
- Weather in the comparison (user, 2026-11-05): first one year, PyPSA's own 2013 series
  (`model256_pypsa.h5`), the sampler at fixed weather against the MGA envelopes; later several
  PyPSA-Eur weather years (one network per year from ERA5 cutouts, our weather model fitted to
  their imported series; validation.md §2.4) as a data-preparation campaign of its own.
  Ledger rows H11 (one year, fixed weather) and H12 (several years, with the new data step D5).
- z0 block moves stay on by default (`fine_weather_blocks = 1`), also for `chains40` and
  `complete40` (user, 2026-11-05).
- The learned bias goes to the archive as soon as possible, unless there is a very concrete
  reason to keep a part of it (user, 2026-11-05); it no longer waits for H4. No campaign
  config uses it (H4, H5: `use_bias = false`). Do it after the device branch is merged (it
  touches `device/src/kmove.jl`, `driver.jl`, `bias_dev.jl`).
- Reactant stays at 0.2.304 for now (user, 2026-11-05; 0.2.305 of 2026-11-03 has fixes near our trace issues: vararg rewrite in `call_with_reactant`, mixed-type `ifelse`, LLVM leaks in compilation). Binaries that Julia packages install normally (JLL artifacts) are allowed (CLAUDE.md).
- `families = :all` includes every device family, the newer ones too (user, 2026-11-05).
- CPU hours are part of every campaign's results, to compare LP baselines and sampler (user, 2026-11-05).
- PyPSA is upstream (user, 2026-11-04): the PyPSA reference is PyPSA's own `optimize`/`optimize_mga`
  on the network we import from (H2b); PyPSA's time series are imported into a model file so
  that H2 and H2b share the weather; our Julia MGA is held as a secondary check. Built: H2b on
  `optimize_mga`, `model256_pypsa.h5` (D4), the H2 lines on it; to run on the cluster.
- LP against the sampler (user, 2026-11-04): the LP prices curtailment as the sampler does
  (renewables at A·k, excess dumped; storage balance an equality, no free spill; cycling
  disposal reported as the remaining gap, ~0.02 %); comparison runs with losses, soft limits and
  link losses off until the LP has them; CO₂ treatment and a common weather source decided
  when the H2b comparison is set up (validation.md §2.7).
- CPU move kernels frozen as the reference, retired after H5, the device exactness suite and the CPU-node question (user, 2026-11-04; roadmap.md §5).
- The learned bias is retired as part of the target (user, 2026-11-04): work proceeds on the
  replica–Langevin structure. A learned weather-response term may return only as an optional
  control variate for the between-year variance of the Langevin drift (no effect on the
  target; to be measured once the replica sampler is in `src/`).
- `storage_long` stays, on by default (user, 2026-11-04); merged. The `soc_qadj` correction
  changes `tsoc` and the storage plateaus, so the device comparisons of the share-preserving
  `:tsoc`/`:sblk` fail until the device adds it.

**Decisions waiting for the user:** none open.

**Device port:**
- Plan (user, 2026-11-04): implement all missing families on plain arrays against the CPU
  (`slong`/`slevel`, storage pairs, Haar angle atoms and `tcut`/`acut`, local re-routing
  templates, block aggregates, `adshape`; not the learned `kpeak`, weather moves, fused kernels,
  multi-GPU), then one Reactant compile pass (CPU backend) over all device code, then a review
  of the existing and new Reactant code by a Fable agent; GPU timings from H5 on the cluster.
  The precompile workload stays only if it is a clean win. (Of the port agent's 6.2 h, 3.3 h were
  waits on background compile and timing scripts; few compiles broke.)
- Fine-level weather moves: not needed any more (the weather moves on the host by a
  prior-reversible pCN process); marked "not planned" in device.md and moves/README.md.
- All device families are built (storage pairs last); open from the review: the guard rate of
  the slope-jump cap (M3), the trace-time globals into the plan (M4), a level family for
  `slevel` without generator columns (L2).
- Next device restructuring steps (ledger E28): the slot-point sort of the slope-jump form (a
  payload sort per balance slot, now one of the larger kernels), the per-column evaluation at the
  slot points (columns × slot points), the dense form of the plain families (unchanged).
- Whether Float32 (`ESMDevice.F32`) is usable: to be tested empirically (user; H5 lines 2, 4, 11).
  Since 1ea2358 it uploads Float32 throughout (also the replica driver), compiles its
  contractions at HIGHEST precision and rebuilds the residual at every host checkpoint; its drift
  is about 1e-2 MW per sweep (`device/residual_drift`, `replicas/<c>/residual_drift`).
- Replica device runs with `families = :all` (the device probe now measures the device kernel,
  so FAMILIES_FAST adapts η_w to a weaker kernel); the compile cost of the full set in the replica
  driver is to be measured. The probe slot costs 1/M of the batch: its GPU cost and that of
  `SYNC=0` come from H5.
- Hand-written fused kernels: a planned option in device.md §7; not started.
- Device form of the replica sampler: the CPU reference is `src/replicas.jl` (weather process
  with explicit noise, `langevin_update`, `follow_capacities!`; architecture.md §2); it replaces
  the Metropolis capacity pass and the planned `kop` port and per-carrier scales.
- Re-measure the compile times on a quiet machine (239 s / 149 s were measured under load).

**HPC (PIK cluster, [system/hpc.md](system/hpc.md); campaigns H0–H9 in the ledger):**
- `cache_dir` key or `ESM_CACHE_DIR`: one shared, content-addressed cache with atomic writes
  (now per run directory).
- Checkpoint and resume with SIGTERM handling in `run_chains` and `run_device`: both built.
- `hpc/` scripts built (env, prepare, campaigns, run wrapper, collection into git, job
  templates, H0 checks; wrapper mechanics tested locally); cluster values filled in (user
  hellmann, project directory coen, Slurm account icone, julia/1.12.2, CUDA 13 → Reactant 13.1, ERA5 at
  /p/projects/climate_data_central/reanalysis/ERA5, clone at /p/projects/coen/esm/ESM-Sampling).
  Model files built on the cluster (`hpc/prepare_data.sh`, `hpc/jobs/data.sbatch`), no manual
  copy. H0 done except the SIGTERM and snapshot-resume tests (a test bug, fixed in f89c77e):
  rerun as H0b. Next on the cluster: the data jobs (2902883 small, 2902884 pypsa256), H0b, H10;
  then H2 with `scripts/lp_reference.jl` (MGA alternatives still to be scripted).
- Device driver checkpoint (after the device agent's work).

**Data:**
- The POWER model files carry the old wind calibration (scale 4, deep in cut-out, at 9 of 19
  offwind nodes of `model.h5`, 49 of 64 of `model256.h5`; [system/data_sources.md](system/data_sources.md)
  §2). Fixed in `prepare_data.py` (`smallest_root`, shared with the ERA5 build); a fixed
  build of `model.h5` changes exactly the 10 affected columns; the fixed builds of all three
  files (in the session scratchpad) have no scale at 4, every wind series rising with its wind
  speed, and every generator within 0.005 of its target (`model256.h5` offwind mean 0.436,
  ERA5 0.418). To do: replace the local files
  once the running agents are done (they read `data/` through their worktree links), and
  rebuild on the cluster
  (hpc.md §8.3, D1 and D2). Then recheck the physical conclusions of the experiments (the
  ledger's note), in particular offwind in E22–E25.

**Tests and validation:**
- Move-consistency suite `test/test_moves.jl` built and merged (2026-11-04); it replaces
  `test_exact.jl` as the gate (CLAUDE.md, testing.md, adding_a_move.md). No new statistical tests until the
  performance work is much further (user, 2026-11-04).
- The event walk of requirement-tracking moves places kinks about 1e-7 of the segment off (up
  to ~1e-5 nats between walk points on weather moves; `test_moves.jl` reports it as broken);
  an iterated secant made other lines worse. Needs a root placement that is exact where a
  quantity bends at its own root.
- `test_moves.jl` is order-dependent: the families run in sequence on one shared state, and
  entries placed before others changed their outcome (with the storage pairs early, `kopC`'s
  `lo` check missed by 2.1e-12 against an absolute 1e-12, and `wz0`'s sweep accepted no move).
  The storage pairs now run last; better: a fresh copy of the setup state per family, and
  relative tolerances.
- Exactness tests do not detect small invariance violations (missed the `kpeak` width and the
  storage walk bug): longer reference runs (ledger P6).
- Sweeps to equilibrium against network size and resolution; 256-node ERA5 run (ledger P7, P8).

**Housekeeping:**
- `CLAUDE.md` still says many `Config` defaults are legacy values; check and update.
- `docs/reactant_design.md` mentions archived notes by bare file name in its text.
- Worktrees to remove when done: `.claude/worktrees/gpu-timing` (GPU timing copy), and the
  locked worktrees of finished agents whose branches are merged (review 72e12c2, storage
  09790f6; their outputs are copied to `results/review/` and `results/smix/`; storage pairs
  a2ce14d, whose raw runs are in its `results/sxmix/`).
- Julia MCP sessions of agents restart at nice 0 with 16 threads unless every call passes the
  nice wrapper as `julia_cmd`; a CLAUDE.md note or a wrapper default would prevent it.

## Log

### 2026-11-06 (cluster, login03: model files rebuilt, campaigns submitted, device tests)

- **Model files rebuilt** with the wind-calibration fix: D1 2939801 (`small`, 2 min), D2 2939802
  (`pypsa256`, 3 min; snakemake had nothing to do), D4 2939813 (`pypsa256ts`, 6 s; its series
  check max |diff| 3e-8). Every carrier: 0 nodes miss their window target. Not rebuilt:
  `model256_era5.h5` (4 Nov, before the fix, which `prepare_era5.py` shares): `era5.sbatch`
  before H7.
- **Campaigns submitted** at f86d673 (worktrees by `new_campaign.sh`; the data was finished, so
  no data dependencies): H0b 2940010 (the gate); H10 stage 1 2940011, stage 2 2940014 (after
  stage 1 and H0b); H4 2940013 (after H0b); H2 `list_small` 2940012, `list_medium` 2940015,
  `list_large` 2940016; H2b `list` 2940008, `list_6h` 2940009. Left out: the H0b GPU smoke on
  `main` (its device code is pre-merge; the device smoke follows on `device-port`).
- **Cluster facts corrected** (hpc.md §1 and §3, RUNBOOK §3, `env.sh`, `prepare_env.sh`):
  `sacctmgr` limits per user: `io` 2 submitted jobs (pending ones count, so D4 went in after D1),
  `priority` 10 running jobs and 64 cores, `gpushort` 2 jobs. `login03` has an NVIDIA A40
  (46 GB, driver 580).
- **`new_campaign.sh` bug (to fix):** a prepared `campaign.toml` with a placeholder
  `commit = ""` (H10) stops it from adding the cluster fields (its test is `^commit = `); H10's
  filled in by hand. Fix: test for a non-empty commit, replace the placeholder.
- **Device tests** of `device-port` (e3936b2; worktree `/p/projects/coen/esm/devtest/device-port`,
  67de232 in `…/devtest/pre-67de232`): array jobs 2940045 (`comp` F, H, I, M, N, O) and 2940046
  (`test_replica_driver`, `test_mock`, `test_jump`, `test_redraw`); case G on login03 (4 threads,
  nice 19): `comp:G` and `dissect_tdir.jl` (CASE=G, LOOP=1, SKIP1=1) on the branch, `comp:G` at
  67de232. Results: pending. Two steps of the branch's handover fail as written:
  `hpc/jobs/devtest.sbatch` exists only on the branch (call `$D/hpc/jobs/devtest.sbatch`), and
  67de232 has no `run_devtests.sh` (run `test_comp.jl` directly).
- CLAUDE.md: rules for the PIK login nodes (cores by load, no subagents).
- **Device tests cannot run on the CPU compute nodes:** Reactant's CUDA build
  (`libReactantExtra.so`) needs `libcuda.so.1`, which the CPU nodes lack, also with `module
  load cuda` (it has only the toolkit's `stubs/libcuda.so`). Every spec of jobs 2940045, 2940046
  (and 2940286, 2940287 with the module) failed at `using Reactant` in ~20 s; cancelled. The
  device tests run on login03 instead (it has the driver's `libcuda` and the A40; for GPU work
  `module load cuda`), 4 threads each at nice 19. `hpc/jobs/devtest.sbatch` on `device-port`
  thus works only on a node with the driver (and still asks for the `priority` QOS: to fix on
  the branch).
- **First failures, fixed in 394a3b4:** H0b 2940010 failed one check of 468 in `test_local.jl`
  (slong full vs incremental cost: −1.05e-6 € at Δ = 0 against an absolute 1e-6; round-off of
  the full sum, opex ~2e10 €/a): the floor now scales with the operating cost (1e-14 op), here
  and in the same check of the cross-node moves. H10 stage 1 2940011 solved the LP and failed
  writing `summary_lp.toml` (`levels` as tuples): written as arrays. H4 2940013 and H10 stage 2
  2940014 (dependency never satisfied) cancelled. H0b, H4, H10 re-pinned to 394a3b4 (their
  worktrees checked out there and prepared again; nothing had run); resubmitted, all standby:
  H0b 2940407, H10 stage 1 2940408, H4 2940409, H10 stage 2 2940410. H2 and H2b stay at
  f86d673 (`lp_baseline.jl` writes the level as an array).
- **Queues** (user rule): CPU jobs only in the QOS `standby` (allowed only in the partition
  `priority`), never the QOS `priority` (CLAUDE.md; `h0_cpu.sbatch`, `analysis.sbatch` moved,
  162758d); up to 100 standby jobs at a time (array tasks count each): the H2 `list_medium`
  throttle raised from 10 to 46.
- **H0b again** (2940407 at 394a3b4) failed in `test_bias.jl` (no fine weather coordinate with a
  bias change > 1e-3 on the rebuilt files). All later files run here on login03, each caught:
  also `test_wblock.jl` (the same search, z0 blocks with the bias) and `test_lp_baseline.jl:55`;
  the rest pass (`test_kop`, `test_kbox`, `test_moves`, `test_replicas`, `test_model`,
  `test_convergence`, `test_hpc` with SIGTERM and snapshot-resume). H4 2940409 and H10 stage 2
  2940410 cancelled again.
- **The learned bias is retired** (user, 2026-11-06: nothing is to wait for it): `use_bias`
  defaults to `false` (`src/run.jl`), `complete40.toml` off; `test_bias.jl` out of the suite;
  `test_wblock.jl` without the bias (α = 0 only, the bias-correction quadrature removed);
  `config.md`, `testing.md` (also the device bias tests: not gates). No campaign used it. The code
  goes to the archive after the device merge (to-do below), which no longer blocks anything.
- **`test_lp_baseline.jl:55`:** with the same year twice the LP is degenerate and shifts the dual
  between the two copies (0.42 % each, in opposite directions); their average equals the
  single-year dual to 7.6e-8: the test compares the average (rtol 1e-5). The full suite then
  passes here (exit 0).
- **H0b passed** (2940788 at 32ec77c, 7.4 min): the gate is open; H4 2940790 and H10 stage 2
  2940791 started (H10 stage 1 2940789 again from the cache, 65 s). `collect.sh H0b` (5fbaac3): the
  first `cost.csv`; run wall, allocated core-hours, CPU hours and energy agree with sacct; the
  stages cover 39 of 108 s (the rest is Julia start-up, outside every stage).
- **H10 done** (2940791 at 32ec77c, collected 2c13c60): storage pairs halve opex τ from the LP
  start (τ × s/sweep 13.6 s E21, 8.1 s `sx` 8/0.1, 8.9 s `sx` 16/0.2) but leave the slow seasonal
  units alone (hydro CH, FR, AT, CZ, PHS CH: Q1−Q3 τ ≈ 520–616 sweeps for every kernel, at the
  limit of 5000-sweep runs); from the heuristic start opex drifts for all kernels. Single runs.
- **Device array tests of `device-port` pass** (login03, 4 threads, nice 19): `test_comp` F, H, I
  (needs > 24 GB: 64 GB cap, `ROOT_CHUNK=25`), M, N, O, G; `test_replica_driver`, `test_mock`,
  `test_jump`, `test_redraw`. Case G (also at 67de232, bitwise the same numbers, so not from the
  branch's work) and H were round-off, diagnosed by probes: every round compiled alone equals
  the arrays from the same input (≤ 8e-13); over the rounds one ill-conditioned draw parts the
  chains (G: a `tdir0` site with t ≈ −1202 moved by 0.5 after a 4e-11 state difference; H: one
  `xpair` root-guard flip in 1200 sites). User rule (CLAUDE.md, f3032fe): round-off is not a
  defect. `test_comp.jl` now gates on the rounds from the same input (guard flips admitted while
  rare) and reports where the chain parts; `test_replica_driver` ω limit 1e-8 (1.4e-9 at step 2);
  `devtest.sbatch` standby (d7ffc1b on the local `device-port` branch in
  `/p/projects/coen/esm/devtest/device-port`, not pushed). Compile pass with every family started
  on login03 (two streams, 64 GB caps).
- **Compile pass, stream A passed:** `test_reactant_fams` A and B with every family (1351 s,
  1794 s); every family's compiled round equals the arrays to ≤ 5.3e-13.
- **Compile caching step 1 done** (roadmap §5): `device/scripts/compile_split.jl` (on the device
  branch, with a device.md note) splits every compile of a short replica-driver run into
  tracing, MLIR and XLA, two runs in one process. `rep40_c4_m8`: A40 run 1 507 s (tracing 270 s,
  host 180 s, MLIR 20 s, XLA 17 s), run 2 57 s (tracing 2.5 s, host 17 s, MLIR 22 s, XLA 9.5 s);
  CPU backend compiles 297 s then 29 s; `c1_m4` after `c4_m8` traced in 5 s. So ≈ 430 s of a
  run's start is Julia compilation that package-image workloads could hold; ≈ 32 s of MLIR +
  XLA stays. The A40 run added the A40's entries to the shared autotune cache (306 → 797).

### 2026-11-05 (device: storage pairs, site redraws, the compile pass)

- Storage pairs on the device (`device/src/storagepair.jl`: `:sxpair`, `:sxpairn`, `:sxlong`,
  `:sxlongn`): ball templates, leak and `sx_qloss` compensation, footprint rounds over the step
  window τ−2 … τ+1 (a conflict between sites two steps apart in one time class, found by
  `check_conflicts`); equal to the CPU with mock uniforms (`test_comp.jl` O; the CPU walk there
  extended to 2000 nats, since its 40-nat stop truncated 11 % of these lines).
- Host sources and redraws (`device/src/sources.jl`): `set_sources!` in `device_setup`;
  `redraw_tables` between device calls for every family with host-drawn choices (sparse sites,
  storage pairs, `slong` instants and lengths, block offsets and profiles, dispatch shapes,
  `spair` partners, cell carriers), in the plan's shapes; plan and redraws restart-seeded;
  `test_redraw.jl`. Both drivers redraw at every host checkpoint (`replica_redraw!` in the replica
  driver); review finding H1.
- Compile pass (Reactant CPU backend against arrays, `test_reactant_fams.jl` A and B): every family
  equal to round-off. Broke and fixed: `:xlocc`, `:dshp{L}` (`all(f, ::Vector)` of traced arrays
  is a traced reduction); `:slong`/`:slongL`/`:sxlong` (varargs `cat` over O(T) operands: more
  than 40 min and 15 GB at T = 1460, now 12 s; `catn`, stacked `SlotChanges`, review H2).
  `device/scripts/compile_probe.jl` and a "Debugging compile time" paragraph in device.md §7.
  `:cellpairu1` now compiles in about 25 s (3.8 GB) and is in `families = :all`.
- Compiled replica check (`test_replica_compiled.jl`, my families in groups): equal to the arrays to
  ≤ 1e-10 per group; all 16 families in one sweep differ at a few sites (2.6e-2): round-off grows
  over the rounds of a long sweep until a draw changes (each family and each group alone is
  equal). The compiled short run of the replica driver (with the site redraws) passes.
- Compiled Langevin section (`test_langevin_dev.jl`) passes on the merged code; the device smoke
  run through `hpc/run.sh` (`device_smoke.toml`, CPU backend): SIGTERM after the first step gave
  the snapshot, exit 75, status `checkpointed`; the same run id resumed (restart 1, step 8/12)
  and finished with exit 0.
- Open from the review (device.md §7): the slope-jump cap from the initial state and its guard
  rate (M3), trace-time globals into the plan (M4), a separate level family for `slevel` (L2).

### 2026-11-05 (device review fixes: residual rebuild, Float32, replica driver)

- Findings H3, M1, M2, M5 of [device_review.md](device_review.md) fixed (1ea2358): the residual
  cache rebuilt on the device at every host checkpoint of both drivers, its drift recorded
  (FP64 1e-11 MW, Float32 2e-2 MW after 1–3 sweeps at 40 nodes daily); the Float32 build compiled at
  HIGHEST precision (no TF32) and the replica driver's uploads and program scalars converted (the
  F32 replica driver could not be set up before: `lgv_params` mixed float types); the replica driver
  plans with the backend's slope-jump ratios, runs the lag probe on the device in a frozen probe
  slot per chain (weight 0, measures the device's own kernel, about 1/M of the batch instead of 30
  CPU sweeps per chain and probe), uploads the moved replicas' weather rows only, keeps a resident
  zero score accumulator and can run without per-program synchronization (`SYNC=0`); the tdir
  stream restart-seeded, snapshots from downloaded States, the resume and grace-time contract in
  device.md §6.3. Tests on arrays against the CPU, then compiled on the CPU backend (six replica
  programs, the rebuild, compiled runs of both drivers, the Float32 replica driver); no GPU timings.
- Found on the way: the smoke configuration (`hpc/configs/device_smoke.toml`) never has a probe
  candidate (bursts every 4 steps, probes every 4); the compiled test uses `replica_probe_every = 3`.

### 2026-11-04 (night: device; H5 prepared)

- Campaign H5 prepared (`campaigns/H5/`: family profiles at 40 × 6 h and 256 × 24 h in FP64 and
  Float32, the replica driver at 1/4/16 chains × 4/8 replicas and one 256-node run; 12 tasks on
  the new `gpu_array.sbatch`). Array list lines may carry `NAME=value` settings (recorded as
  `line_env`); `run.sh` logs GPU memory for device runs (`gpu_mem.csv`); `run_device.jl` writes
  `summary_device.toml`; `profile_families.jl` writes into the run directory under `run.sh`.
  Smoke: every config parses; one replica config ran on arrays (exit 0).
- Reactant compile debugging (docs and forum): `Reactant.Profiler.@timed_compile`, `@code_hlo`
  (no `stablehlo.while` = unrolled), constants as arguments, `optimize=:none` and the private
  `disable_*` passes, MLIR/XLA dumps, KernelAbstractions kernels raised with `raise=true`; sent to
  the port agent, who adds them to device.md.
- Fable review of the device code ([device_review.md](device_review.md)): the `:slong` compile is
  trace-time inference of Reactant's varargs `cat` over O(T) operands (quadratic; not XLA); every
  host-drawn schedule choice (spair partners, cells, block offsets, slong intervals, …) is drawn
  once per run and never redrawn (a mixing defect, invariance intact); the residual cache is never
  rebuilt (F32 drift); F32 one-hot contractions in TF32 and the replica driver's F32 upload
  without conversion; replica-driver costs (host probe, full weather uploads, family mismatch with
  the probe); slope-jump cap from the initial state; trace-time module globals; snapshot seeding
  gaps. Port agent: the cat fix, schedule redraw, cap counter, globals, slong level columns;
  a second agent: residual rebuild, Float32, replica driver, snapshot gaps.

### 2026-11-04 (evening: PyPSA upstream for the LP references)

- H2b: PyPSA's own `optimize_mga` for every extreme, each from a copy of the solved optimum
  (its budget comes from the current solution's statistics), our HiGHS options and the IPX
  fallback as solver arguments, stop-file exit 75 and resume tested; smoke (14 days): 4
  extremes optimal, 13-18 s each.
- Time-series import: `prepare_data.py --network … --pypsa-series` writes `model256_pypsa.h5`
  (the network's p_max_pu per generator row and its loads, 2013, one weather year; same rows as
  `model256.h5`), checked against the network (3e-8); `hpc/prepare_data.sh pypsa256ts` (D4).
  Local check at 730 h: our LP (brownfield, 150 €/t) against PyPSA (price 150 €/t): onwind,
  offwind and gas within 0.4 %, solar 322 against 369 GW, opex 2 %, new capex + opex 4.6 %
  (validation.md §2.7 lists the causes).
- Our Julia MGA held (PyPSA's is the reference envelope); H2 gets `lp256_pypsa_24h`/`_6h`; H2b
  gets the CO₂-price configuration, a 6 h array on QOS medium, and a held list (6 h MGA, 3 h,
  1 h: beyond a week by estimate).
- Found and fixed: `test/test_moves.jl` setup B `wz0` failed `nacc > 0` since b9b611e (setup A's
  LP start changed with the matched LP, so the bias θ handed to setup B changed): its sweep now
  moves 2 % of the z0 coordinates, and the line families' inverse-Jacobian check is relative to
  |log J| (`wblock` at setup B missed an absolute 1e-9 by round-off); the full suite passes.

### 2026-11-04 (LP baselines: campaigns H2, H2b)

- Our LP on the historical years of the model files, stacked over years (shared capacities,
  storage cyclic per year, equal weights), and MGA envelopes per carrier at ε, on one reused
  model (`src/lp_baseline.jl`, `scripts/lp_baseline.jl`; `solve_lp` split into
  `lp_build`/`lp_operation!`/`lp_extract`, the same LP bitwise); PyPSA's optimum and MGA on its
  composed network (`scripts/pypsa_baseline.py`); `hpc/run.sh` mode `python`; tests in
  `test/test_lp_baseline.jl` (historical weather = the weather model's data; LP cost = the
  sampler's cost at the LP solution plus the curtailment it prices; stacked with one year = the
  single-year LP; MGA within the bound, re-optimized dispatch too, min ≤ optimum ≤ max).
  Campaigns prepared: `campaigns/H2/` (104 lines in four arrays), `campaigns/H2b/` (15 lines);
  validation.md §2.7, data.md §6, campaigns.md H2/H2b; to run on the rebuilt model files.
- Found: with `ESM_LP_THREADS` set, every HiGHS solve failed (`OTHER_ERROR`: "global scheduler
  has already been initialized"), so every LP on the cluster would have failed; fixed in
  `lp_model` (scheduler reset). HiPO ends MGA capacity objectives often with `OTHER_ERROR` at a
  feasible point: retried with IPX without presolve, feasible points within the bound kept.
- Open: MGA maximisation at 40 nodes daily. With the budget unscaled (right-hand side 1e11)
  HiPO and IPX stall ("no progress", infeasible point); with the budget in units of
  10^(⌊log₁₀C⌋−4) onwind min ends optimal, onwind and gas max at feasible points on the bound
  (5–8 min each) in a session, but in the smoke run through `hpc/run.sh` onwind max did not
  finish in 17 min (validation.md §2.7, with a short literature note). The MGA lines are in
  their own array (`campaigns/H2/list_mga.txt`), to submit once the maximisation works. Next:
  IPX with crossover, dual simplex warm-started from a crossed-over optimum, tighter boxes.
- Smoke tests in a simulated layout (`hpc/run.sh`, campaign worktrees, `ESM_JULIA_DEPOT=~/.julia`):
  H2 line (40 × 24 h, 2013, ε 5 %, onwind): optimum 278 s, min optimal 538 s, max stopped after
  17 min, run record and runs index written (status failed, exit 137 after the kill); H2b line
  (14 days, ε 5 %, onwind and gas): 4 MGA solves optimal, 2 min, 0.84 GB; python mode with a
  trivial script: finished, record and archive as in script mode.

### 2026-11-04 (afternoon, device port)

- GPU form choice per backend (`JUMP_RATIO`: CPU 4, GPU 10: `tsoc` and `sblk2` dense on the
  GPU); commitment columns of non-committable units left out (`UC_COLS`).
- Slope-jump form restructured: balance-slot jumps attached to the column entries (no slot
  entries, one residual evaluation per slot), crossings by one side convention (`slot_cross`);
  entry axis first for the payload sort and the scans; two-level scans (Reactant's `cumsum` is a
  reduce-window over the whole axis); sort networks for short point lists.
- Stacked term builders (one gather per field, one scatter per state array) for `tsoc`, `tpot`,
  the blocks and the cells; compile of the large families 5–15 s.
- GPU, full run set at 40 × 6 h with 4 chains: about 24 → 8.7 s per sweep (ledger E28).
- `soc_qadj` ported to the device (`soc_qadj4`), blocks compensate every moved unit (CPU
  4a5a4ea); main merged; `test_comp.jl` A, B, D, E pass against the new CPU reference.
- `ESMDevice.F32`: the whole device program in Float32 (same sources, literals mapped).
- Dense angle families `:tdir`, `:tdirL`, `:tdir0` (`tmode`, `tline`, `amode` and variants),
  directions per site and chain from the host; learned block profiles per season class; host
  adaptation in `run_device(…; adapt=true)` (`HostAdapt`: modes, shapes, β; uploads of the same
  shapes).

### 2026-11-04 (device: replica driver on the src/ sampler)

- The device replica driver (`device_sampler = "replicas"`, device/src/replica_run.jl) now runs
  the CPU sampler's parts: `replica_weather!` without its compensation (weather process, window,
  FFBS, gate reset), `update_gate!`, `drift_weights` with the tilt, `lag_probe` on the host CPU and
  `adapt_step!` (per-chain η_w uploaded), the snapshot layout of `write_replica_snapshot`, the
  outputs and summary of `run_replicas`; settings from the CPU keys (`replicas`, `replica_*`,
  `langevin_*`, `tilt_*`), the `[device_replica]` table and the prototype include removed.
  `compile = false` runs the driver on plain arrays.
- Tests on arrays (`device/test/test_replica_driver.jl`): weather paths and gate schedules equal
  `run_replicas` bitwise; per step scores, gates, weights, Langevin step and dispatch following
  equal the CPU functions to round-off; a probe step; stop (exit 75) and resume. The compiled
  check of the four programs is written, not run (`device/test/test_replica_compiled.jl`,
  `ESM_DEVICE_COMPILE=1`).
- `ren_units`, `pack_ren`, `ren_to_host!` and the renewable structs in `device/src/ren.jl` (out of
  `bias_dev.jl`, `kren.jl`, `driver.jl`).
- Open: the compiled check and a `hpc/run.sh` device smoke run on the new driver (the port agent's
  compile pass); records every `device_sweeps` steps only; the probe runs synchronously on the host.

### 2026-11-04 (device: capacity side of the replica sampler, snapshots)

- Device capacity score (`device/src/score.jl`: `cap_score`, the CPU's capacity gradient term by
  term plus `log_measure_grad`), the Langevin step in w = log(k + κ_s) with reflection and the
  dispatch following (fixed output for dispatchables, the kop curve for renewables and storage),
  the replica batch C = chains × M with the weighted score reduction, and the weather upload with
  the compensated initialisation (`device/src/langevin_dev.jl`); verified on arrays against the
  CPU and the prototype (scores 7e-13 relative, step and commit to round-off) and compiled on the
  CPU backend (`device/test/test_langevin_dev.jl`).
- Replica driver `run_replicas_device` (`device_sampler = "replica"`, table `device_replica`;
  host weather process from the prototype, gates, tilt weights; `configs/device40_replica.toml`).
- Snapshots and resume for both device drivers (`device/src/snapshot_dev.jl`), exit code 75 and
  `ESM_IGNORE_SIGTERM` in `device/scripts/run_device.jl`. Smoke-tested through `hpc/run.sh` in `device` mode on the CPU backend (`hpc/configs/device_smoke.toml`, simulated layout): SIGTERM to the wrapper after checkpoint 1 gave a snapshot, exit 75, status `checkpointed`; the same run id resumed (restart 1) and finished with exit 0, the run archived and indexed. Laptop GPU: score 10 ms, Langevin step 38 ms, weather upload 54 ms per step at 4 × 4 replicas, 40 nodes daily (performance.md §7).
- Open: switch the references and the host weather process to the src/ replica sampler when it is
  merged; the lag probe and the η_w adaptation on the device; `ren_units`/`pack_ren` live in
  `bias_dev.jl` and must move when it is retired; GPU timings of the replica step in campaign H5.

### 2026-11-04 (time limits)

- The time-limit signal (`--signal=B:USR1@900`) went to the templates' batch shell, which ran
  `run.sh` as a child: no stop file, no snapshot. The templates now `exec` `run.sh`, which
  records the signal (`TERM` or `USR1`). A short-lived automatic resubmission past the time
  limit was removed again: jobs are never chained past a QOS limit (user); every job asks for a
  `--time` covering its estimate (standby up to 7 days), H4 for 2 days (CLAUDE.md, hpc.md §5).
  Simulated locally with Slurm stubs.
  CLAUDE.md: the sampler described as weather replicas with a Langevin capacity step.

### 2026-11-04 (ERA5 built; wind calibration fixed)

- `model256_era5.h5` built on the cluster (job 2903048, 8 minutes, 2003, 2010, 2013, 2017;
  every generator within 0.005 of its 2013 target); its comparison with `model256.h5` showed
  POWER offwind anti-correlated with ERA5 (−0.76). Cause, checked node by node against the POWER
  points: `calibrate` returned the scale 4 whenever the window mean at 4 lay below the target,
  deep in cut-out (`model.h5`: 9 of 19 offwind, 1 of 40 onwind; `model76.h5`: 10 of 51, 2 of 76;
  `model256.h5`: 49 of 64, 33 of 256; every such node correlates negatively with its wind
  speed). `prepare_data.py` now takes the smallest root (`smallest_root`, also used by
  `prepare_era5.py`, identical results there) and reports target misses; a rebuild of
  `model.h5` changes exactly the 10 affected columns.
- `hpc.md` §8: the run book (what runs in which order). Rule (user): campaigns are
  self-contained, every input made on the cluster by versioned scripts, no files copied
  between the machines (CLAUDE.md, hpc.md §6); H10 is redesigned accordingly.

### 2026-11-04 (storage pairs across nodes)

- `sxpair` (single instant, local-sweep family, `storage_xpair` 0.1) and `sxlong` (cyclic
  interval in the long-range storage sweep, `storage_xlong` 8 per unit): a second storage unit at
  the same or a partner node absorbs the end-step imbalance, flows re-routed on 1-hop ball
  templates (`storage_xpair_hops`, `storage_xpair_ball`), leak and reservoir losses compensated
  share-preservingly (`sx_qloss`), interval pairs in rounds of disjoint footprints
  (`src/storage_cross.jl`); entries in `test_moves.jl`, checks in `test_local.jl`; E21 protocol
  on chain 4 for 3000 sweeps (ledger E27); the long runs as campaign H10 (`campaigns/H10/`,
  `scripts/mixing/opmix_hpc.jl`, smoke-tested locally through `hpc/run.sh` with a stop and a
  resume).
- H10 made self-contained: the start states are built in the run from `configs/chains40.toml`
  and its seed (heuristic capacities, or the reference LP solved once by a stage-1
  `lp_reference.jl` job into the shared cache), then a common 500-sweep burn-in with the E21
  kernel on its own stream (state hash in the summary), resumable like the main phase; no input
  files, no pinned model hash; `campaigns/H10/chains40_e15.toml` removed; submit lines with
  `--time` (LP 2 h, runs 12 h). Smoke-tested through `hpc/run.sh`: heuristic start with a stop
  in the burn-in and a resume (start hash equal to an uninterrupted run), LP start (burn-in, run,
  summaries). The LP start fails on main with `ESM_LP_THREADS` ≠ HiGHS's default ("global
  scheduler has already been initialized"); the fix (scheduler reset, f2d09a3) is on the
  LP-baseline branch and must be on main before H10's stage 1.

### 2026-11-04 (replica–Langevin sampler in src/)

Commits d833b50, f7d58c3, b7dcc27, a2e4c84, 515b1a1 (branch of the replica agent).

- `src/replicas.jl`: the replica–Langevin sampler as the system's CPU sampler (`run_replicas`,
  `sampler = "replicas"`): the prior-reversible weather process with explicit-noise building
  blocks (pCN in the innovations, regime windows, FFBS option), the capacity score, the Langevin
  update in w with its reflections, the dispatch-following maps, the gate on a measured
  relaxation indicator (bounded by `replica_gate_max`), a lag probe of relaxed replicas averaged
  over `replica_probe_avg` probes, 8 replicas by default, the stress tilt (λ = 0 bitwise
  untilted), snapshots and resume, records and `summary_replicas.txt`. `operation_sweep!`
  factored out of `fine_local_step` (bitwise the same steps). Config keys `sampler`,
  `replica_*`, `langevin_*`, `tilt_*`.
- Tests: `test/test_replicas.jl` (weather-process identities, score against finite differences,
  Langevin update, following maps, gate/weights/adaptation, one step at λ = 0 and 2, snapshots);
  the `:wproc` entry of `test_moves.jl`.
- Campaign H4 prepared (`campaigns/H4/`), smoke-tested through `hpc/run.sh` in a simulated
  layout (preempted twice, resumed from the snapshot).
- Docs: ensemble.md §4 rewritten for the sampled ensemble (the bias in a retired note,
  archived to `archive/learned_bias.md`, entry in retired.md), sampler.md §11, architecture,
  config, data, testing §6, moves/weather.md, roadmap §1.

### 2026-11-04 (deterministic move checks)

- `test/test_moves.jl`: one table-driven harness of single-move exactness checks for every
  family (walk linearity, incremental = global, reversibility with the same choices, excess,
  round trip, shifted density and inverse Jacobians, slice width and bound, Metropolis
  negation, caches after a sweep), on `haar_poc` level 1 and a 5-node all-terms sub-network;
  about 10 s after the setups (ledger E26, testing.md §5). Test hooks: `probe`/`fix` and more
  `rec` fields in `kscale_sweep!`/`kpeak_sweep!`, `weather_coord_prepare!`/`_commit!`,
  `prep_adshape!`.
- Found and fixed: `kop` without the commitment walls of its compensators (`kop_uc`); the walk's
  storage mask with commitment walls before the storage secondaries (`MoveWS.soff`). Open: the
  event walk's root placement (up to ~1e-5 nats, sampler.md §3.3).

### 2026-11-04 (HPC: first data jobs fixed)

- `data.sbatch small` (job 2902805) failed in `prepare_data.py`: `write_completion` checked
  `col in f["generators"]` before a fresh file had that group (only `--augment` worked). It
  now checks the full path (`"generators/k0" in f`). The failed run's 18 KB partial
  `model.h5` is overwritten on rerun.
- `data.sbatch pypsa256` (job 2902812) failed in `uv pip install` of the PyPSA-Eur
  requirements: the user's shell exports `UV_INDEX` (a PyTorch wheel index), Slurm passes it
  into the job, and uv used that index first (`certifi==2026.10.23` not found). `hpc/env.sh`
  now unsets the inherited uv/pip index variables.
- Fixes ba6caee (merged a8673c8); resubmitted as jobs 2902883 (`small`) and 2902884
  (`pypsa256`).

### 2026-11-04 (HPC: shared cache and state snapshots)

- CPU driver for the cluster (`src/checkpoint.jl`, [system/hpc.md](system/hpc.md) §4, §7):
  shared cache (`cache_dir`/`ESM_CACHE_DIR`, read-only mirror `cache_mirror`/`ESM_CACHE_MIRROR`,
  atomic writes of every entry); HDF5 state snapshots in `run_chains` (`checkpoint`,
  `checkpoint_minutes`, `stop_file`; resume from the saved states with re-seeded streams;
  exit code 75 after a stop; `ESM_IGNORE_SIGTERM` in `scripts/run.jl`); `ESM_LP_THREADS` for
  HiGHS; tests in `test/test_hpc.jl`. The device driver's snapshot is still missing.

### 2026-11-04 (seasonal storage)

- Long-range storage moves `slong` (plateau over any cyclic interval, energy between two
  arbitrary steps) and `slevel` (shift of a whole trajectory), `src/storage_long.jl`, in every
  kernel (`storage_long`, `storage_long_moves`, `storage_long_hours`); the nominal storage
  requirement `soc_qadj` in the share-preserving compensation of `tsoc`, the storage plateaus
  and `slong` (the curve was not a coordinate line before); tests in `test_local.jl`,
  `test_model.jl`, `test_exact.jl` (ledger E21).

### 2026-11-04 (afternoon, replica prototype)

- Replica Langevin sampler prototype (`scripts/replicas/`): M weather replicas sharing k,
  prior-reversible weather process (pCN in the non-centred innovations, regime window draws),
  compensated dispatch, gated weather bursts, lag probe with per-carrier step adaptation, stress
  tilt; prior-invariance argument and tests, dispatch-lag scan, low/high run on chains40, tilt
  demonstration (ledger E22–E25, [replica_sampler.md](replica_sampler.md)).

### 2026-11-04 (overnight session and morning)

**Device port and performance**
- Reactant profiling tools (`device/scripts/profile_device.jl`, `profile_families.jl`); a device
  call is 98 % operation sweeps.
- Structure-specialised plain families `:gen0`, `:pair0`, degree-bucketed `:theta` (7916ee0):
  plain sweep 2.26 → 1.00 s on the laptop GPU.
- Term axis of the dense sampler (c11c906): fast set 1.00 → 0.57 s per sweep, `spair`
  2.55 → 1.00 s; end-to-end call of 10 sweeps 22.6 → 6.2 s.
- Memory caps per round (`DENSE_BUDGET`) and storage blocks and `:spair0` in the run set
  (4fd3d2c): the full run set fits the 4 GB card, 54 s per sweep.
- Slope-jump form of the line sampler (ad73f13): full run set 54 → 23 s per sweep; `tpot`
  17.7 → 8.3 s, `sblk16` 15.2 → 1.6 s; the dense form's storage-kink flaw fixed too.
- First compile is mostly one-time Julia JIT (1222643). Numbers in
  [system/performance.md](system/performance.md) §7.

**Correctness**
- CPU line walk wrong on storage lines (balance roots misplaced across storage kinks, up to
  262 nats on 13–18 % of lines): fixed, with a test (71f5720). Found by the device port.
- `kpeak` slice width not reversible: fixed (ee53043).

**Mixing**
- Diagnosis of the CPU sampler at 40 nodes ([mixing_diagnosis.md](mixing_diagnosis.md)): the
  screening was a transient; capacity moves confined; z0 means and regimes slow.
- Storage multiscale sweep in the `local` kernel (ee53043); `kop` capacity move, default off
  (8c67ff2); joint low-frequency z0 block moves, default on, window-capped (ce0ccf7).
- Operation mixing at fixed (k, x): scores fast once equilibrated, seasonal storage slow
  (0493e77, ledger E17).

**Bias and the α = 1 ensemble**
- Level-general bias at the fine level (f46c088) and safeguards (36c5026); bounded runs, weight
  ESS 1, chains far apart (ledger E14, E15).
- Fresh-eye review: the learned bias cannot reach the needed precision at r = 1e-3; Langevin
  capacity step recommended (ledger E16, branch 72e12c2).
- Design principle recorded: no exact density for the decisions, the weather prior fixed
  (ensemble.md §3.1, 50afdd6).

**Docs**
- Box fix: `kscale`/`kpeak` scale utilizations against the clamped capacity, so capacities
  above their box return to it (74f9bb0, merged 489f806; ledger E18).
- Langevin capacity test and weather-refresh relaxation (ledger E19, E20; scripts in
  `scripts/langevin/`).
- Superseded notes archived in `docs/archive/` (5037234); the experiment ledger (e7bb129); this
  work log; the list of retired approaches (`docs/retired.md`).

### Before 2026-11-04

Earlier work (formulations, flow and adaptive kernels, the legacy removal, the first device
phases) is recorded in the archived notes ([archive/README.md](archive/README.md)) and in the
git history up to bbbb97c (merge of the legacy removal).
