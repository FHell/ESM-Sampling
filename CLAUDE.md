# Working notes for agents and sessions

ESM-Sampling is a near-optimal MCMC sampler for an energy-system model built from PyPSA-Eur:
weather, capacities and dispatch are sampled jointly from a two-temperature ensemble, by
weather replicas sharing a Langevin capacity step (the learned bias is being retired). `src/`
is the Julia package `ESMSampling` (the host library and the former CPU reference), `device/` the
device implementation `ESMDevice` (Reactant.jl), whose array form is the ground truth.

## Read first

1. [docs/README.md](docs/README.md), the index.
2. The `docs/system/` documents relevant to the task: [ensemble.md](docs/system/ensemble.md)
   and [sampler.md](docs/system/sampler.md) for anything that touches the target or a move,
   [architecture.md](docs/system/architecture.md) to find the code, the move document of the
   family you work on, [device.md](docs/system/device.md) and
   [testing.md](docs/system/testing.md) for device work.

The other files in `docs/` are development notes, not a description of the system.

## Keep the documents current

- `docs/system/` describes the system as built, or its intended final shape, with
  "Status: missing" or "Status: deviation" notes where the code is not there yet. It does not
  record how the code got there: no history, no superseded designs, no experiment logs.
- Update the relevant document in the same work item as the code change: a new move family
  gets its section in `docs/system/moves/` and a row in `moves/README.md`; a new config key goes
  into [config.md](docs/system/config.md); a new output into [data.md](docs/system/data.md); a
  removed limitation removes its status note.
- Keep the work log [docs/worklog.md](docs/worklog.md) current: add what was done (with
  commits) at the end of a work session, and keep its list of open to-dos up to date.
- Record every experiment (planned, running, done) in the ledger
  [docs/experiments.md](docs/experiments.md), and every measurement campaign (runs that produce
  results, mostly on the cluster) in [docs/campaigns.md](docs/campaigns.md): question, setup,
  one-line result, where the record lives.
- Personal or session notes (memory files, scratch notes, final reports) do not replace these
  documents.
- Code wins over documents. If you find a disagreement, fix the document (or the code, if the
  document states the intended design) and say so in your report.

## Machine rules

- The user works on this machine in parallel. Run Julia at `nice -n 19` with at most 4 threads
  (`julia -t 4`) unless told otherwise; keep other heavy jobs (PyPSA-Eur builds) niced and
  below about 6 cores; do not run several heavy jobs at once.
- Kill processes carefully: select PIDs with `ps -eo pid,args | grep "[p]attern"`; never use
  `pkill -f` or `pgrep -f` with a pattern that also matches your own shell command.
- Long measurements (more than about 15 minutes of compute: convergence and mixing runs, scans,
  LP batches) do not run on this machine. Prepare them as a campaign for the PIK cluster
  (docs/system/hpc.md: configs, a script for `hpc/run.sh`, a list file for the array template,
  a ledger row), smoke-test them locally for a few minutes, and commit; the user runs them
  there.
- Campaigns are self-contained and reproducible: every input (model files, start states,
  reference solutions) is made on the cluster by versioned, documented scripts, as a step of
  the campaign or of the data preparation (docs/system/hpc.md §6, §8). No files are copied
  between this machine and the cluster; code goes up through git, results come back through
  git.
- **Queues** (2026-11-06, the user: "IMPORTANT RULE: Always try to use the preemptible standby
  queue. NEVER use the priority queue."): CPU jobs run in the QOS `standby`, requeued (Slurm
  allows it only in the partition `priority`: `--partition=priority --qos=standby`), GPU jobs in
  `gpupreempt`; never the QOS `priority`, not even for a test or a quick check. Up to 100 jobs
  in `standby` at a time (the user, the same day: "You are allowed to submit up to 100 jobs to
  the preemptable CPU queue."), counting each array task, running or pending; an array's
  throttle (`%k`) may be raised within that.
  GPU jobs are allowed again (2026-12-23, the user: "New rule, you can use preemptable GPU jobs
  again."; this ends the move of all work to the CPU queue of 2026-12-04). A preempted
  `gpupreempt` job is cancelled, not requeued: resume it by hand under its run id
  (docs/system/hpc.md §5).
- Never resubmit or chain jobs to get past a QOS time limit. Each job asks for a `--time` that
  covers its run's estimate, in a QOS that allows it, preemptible (`standby` up to 7 days, see
  the rule above); runs longer than a week are settled with the user first
  (docs/system/hpc.md §5).
- Keep everything inside the project folder (data in `data/`, outputs in `results/`, scratch in
  your scratchpad or `results/`). Install no new external binaries; binaries that Julia packages
  install as part of their normal installation (JLL artifacts, e.g. `Reactant_jll`) don't count.
- Package versions stay as resolved in the Manifests unless the user asks for an update
  (Reactant stays at 0.2.304 for now).

### On a PIK login node

The clone `/p/projects/coen/esm/ESM-Sampling` is also worked on from the cluster's login nodes
(`hostname`: `login01`–`login03`), which many users share. There the rules below replace the core
limits of the first machine rule; the rest (nice, careful kills, long runs as Slurm campaigns)
still applies. A login node has 128 hardware threads (64 cores × 2; `nproc` and the load
average count the 128), so half the machine is 64.

- **Cores by load** (2026-11-06, the user: "As long as load is this low, its fine to use more of
  the machine: You can use half the machine for compiles while it is mostly empty. Once it fills
  up to at least half load you restrict to four cores and sequential work."):
  - Check the load (`/proc/loadavg`) before each compile and before starting jobs side by side.
    The others' load is the load average minus your own running processes.
  - While the others' load is below 64, compiles may spike up to 64 threads (the user, the same
    day: "It is okay to spike up to half machine use. Sustained use should be considerably
    lower."). A spike is a compile's parallel phase, minutes long, e.g. `Pkg.precompile()` with
    `JULIA_NUM_PRECOMPILE_TASKS` raised for that run (`hpc/prepare_env.sh` defaults to 8).
  - Sustained use stays considerably lower: 4 threads per process (`julia -t 4`), at most 16
    threads in all (a reading of "considerably lower"). Compiles one after another (a
    bisection, repeated precompiles) and hour-long builds (PyPSA-Eur) are sustained use.
  - Once the others' load reaches 64: 4 threads, one job at a time.
- **One subagent at a time, the cheapest that can do the work** (2026-11-28, the user: "Use the
  cheapest agent that can get things done, your own judgement. One agent at a time."; it replaces
  the rule of 2026-11-18, "Always use only one Opus subagent for implementation work.").
  Implementation (code, tests, scripts, campaign preparation) goes to a single subagent: one at a
  time, never several side by side; the main session chooses its model by the task (a reading:
  mechanical or tightly specified work to a smaller model, design-heavy work to a larger one).
  The main session plans, takes the decisions, reviews the subagent's work against the code,
  submits the jobs and keeps the documents; the subagent works under the rules of this file, and
  its use of the machine counts as the session's own.
- **Keep the main session's prompt cache warm** (2026-11-28, the user: "Make sure to not let the
  input token cache of the main session go cold during long running agent sessions and
  experiments."). While a subagent or a campaign runs, the main session wakes itself well inside
  the cache lifetime (a scheduled message about every 50 minutes for a one-hour cache), does a
  light check, and schedules the next one; it stops when nothing is in flight.

## Design rules

- **Scaling decides the project** (2026-11-18, the user: "The next goal we want to focus on is
  to figure out if we can get a (hierarchy) of moves that scale like (TxN)log(TxN) and that
  achieve mixing. The entire projects viability essentially hinges on achieving good scaling.").
  Both halves count: the cost of a sweep (the rule below) and the number of sweeps to an
  independent sample, which then may grow at most by logarithmic factors in $T$ and $N$ (a reading
  of "achieve mixing" at that scaling). Work that does not serve this question waits
  (docs/system/roadmap.md, "Current focus").
- **What has to mix** (2026-11-28, the user, on the proposal to judge the operation sampler by the
  relaxation of the per-unit capacity scores and their coarse spatial contrasts, from far-apart
  starts and after a capacity or weather change, instead of by the starts meeting in every dispatch
  coordinate: "Your suggested criterion sounds good... Though exploring flat valleys also sounds
  like something we would want."). The capacity scores are the criterion of the mixing half;
  moving along the cost-flat valleys of the dispatch (the seasonal storage pattern, docs/st_hierarchy.md)
  is wanted as well, as a second goal that does not gate the first.
- **Fixed weather first** (2026-12-22, the user: "We should really make sure we have fixed weather year
  mixing before we do the sampling over weather years."; "cancel all stochastic weather runs for now."):
  no runs with stochastic weather until mixing at a fixed weather year is shown (docs/move_ladder.md).
- **Moves scale linearly in T × N** (2026-11-07, the user: "record the rule that the moves we
  built should be Linear or at most log linear in TxN"): one sweep of every move family costs at
  most $O(TN\log(TN))$ in the time steps $T$ times the nodes $N$ (per chain): the cost per move is
  bounded independently of $N$ and $T$ up to logarithmic factors, and the number of moves per sweep
  is $O(TN)$; a dense move ($O(N)$ per move) is allowed only at $O(T)$ moves per sweep. A new or
  changed family states its cost per sweep in $T$ and $N$ in its document
  (docs/system/moves/adding_a_move.md); families outside the rule carry a "Status: deviation" note
  (docs/system/moves/README.md, "Scaling rule") and are brought within it or replaced before
  full-Europe sizes.
  **Relaxed** (2026-12-23, the user: "Actually N^2 T log NT might also be acceptable if the
  coefficients are good... So don't necessarily rule this type of idea out. Both T and N can grow to
  about 10.000, but typically PyPSA is run with T > N"): $O(TN\log(TN))$ stays the aim;
  $O(N^2T\log(NT))$ per sweep is not ruled out if its measured coefficient is good, judged by
  extrapolation to the target sizes ($N$, $T$ up to about 10 000, typically $T>N$), memory included.
  In $T$ the cost stays linear up to logarithms.
  The same day: "I would strongly prefer NT log NT but if it seems useful to explore N^2T log NT ish
  stuff, do so.": $N^2T$ forms may be explored without asking, e.g. to learn whether a move mixes;
  a plan that builds on one says how it gets to $O(TN\log(TN))$, or why it cannot (a reading).

## Testing rules

- **The device code in its array form is the ground truth implementation** (2026-11-07, the
  user: "Device/array form is now the ground truth implementation."): the sampler's kernels
  (operation moves, the capacity step, the dispatch following and its repair, the probes) are
  defined by `device/src` run on plain Julia arrays; the compiled form must equal it (to
  round-off). The CPU kernels in `src/` are no longer the reference: they are frozen (no new
  CPU-only move families, docs/system/roadmap.md §5), not extended to match the device, and kept
  only as long as their regression checks against the device still serve. New and changed
  kernels are written device-first. `src/` stays the host library (data, model, weather, the
  replica host loop, snapshots, LP).
- CPU: deterministic checks only (`test/runtests.jl`). The gate for every new or changed CPU move
  family is the move-consistency suite `test/test_moves.jl` (about 10 s after its setups): the
  potential linear between the walk's points, incremental = global cost, reversibility of the
  curve (the same discrete choices at the new state, −t returns to the start, inverse
  Jacobians, equal slice widths), caches after a threaded sweep. A new family adds its entry to
  the suite's family table.
- No new statistical tests (KS, z-tests, many-chain runs) until the performance work is much
  further. `test/test_exact.jl` is an optional diagnostic, not a gate: its capacity part depends
  on the seed. The sampler does not target one exact density (docs/system/ensemble.md §3.1); it
  is validated against LP-based results, the optimum and LP-generated near-optimal
  alternatives (docs/system/validation.md). Diagnosing mixing and running chains from far-apart
  starts are the way to judge a change of the sampler.
- Device work, in this order: (1) the device code on plain Julia arrays, checked by
  deterministic tests of its own (exactness and consistency of the moves on the array form;
  where a CPU counterpart exists and is unchanged, the comparison against it with the same
  prepared moves and the same mock random numbers, `MockRNG` on the CPU, input arrays on the
  device, exactly or to round-off, as a regression check); (2) the same code compiled by
  Reactant on the CPU backend (`Reactant.set_default_backend("cpu")`), which must equal (1);
  (3) the GPU for timings and production runs.
  No statistical tests (KS, z-tests, many-chain runs) for the port. Device code uses
  Reactant's own RNG (`ReactantRNG`).
- **Round-off is not a defect** (2026-11-06, the user: "If the divergence is round off it does
  not need to be fixed. We are running a stochastic ensemble, round off differences are not
  worth spending time on."): "must equal (1)" means equal to round-off from the same input
  state. Chains that diverge over several rounds because round-off flipped a discrete choice
  (a sign test, a root count, a guard) are equally valid samples: report it, don't chase it. Only
  a difference from the same input that round-off cannot explain is a bug.
- Work in one persistent Julia session (the Julia MCP server or a REPL): each fresh process
  costs minutes of start-up and compilation. Compile only once the array version passes.

## Where things are

- Roadmap and open problems: [docs/system/roadmap.md](docs/system/roadmap.md).
- System configurations: `configs/complete40.toml` (all model terms, adaptive kernel),
  `configs/chains40.toml` (multi-chain screening), `configs/device40.toml` (device run). Many
  `Config` defaults are legacy values; see [config.md](docs/system/config.md) §1.
- Run from the repository root (configuration paths are relative to it):
  `nice -n 19 julia --project=. -t 4 scripts/run.jl <config>`; device:
  `nice -n 19 julia --project=device -t 4 device/scripts/run_device.jl configs/device40.toml`.
- Data: `scripts/download_data.sh`, then `uv run python scripts/prepare_data.py`
  ([model.md](docs/system/model.md) §5).
