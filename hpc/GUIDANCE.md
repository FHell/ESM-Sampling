# HPC guidance: setting up experiments on the PIK cluster

For an agent (or a person) starting a **new repository** that needs to run experiments on the PIK
HPC2024 cluster (Slurm). It distils what the ESM-Sampling repository built and learned
(`hpc/`, `docs/system/hpc.md`, `hpc/RUNBOOK.md` there) into rules, cluster facts, and a minimal
setup of five small scripts that can be copied as they are. §9 lists what the full ESM-Sampling
machinery adds on top and when it is worth it.

Placeholders: `<group>` the project directory under `/p/projects` (ESM-Sampling: `coen`),
`<proj>` a short name of the new project, `<account>` the Slurm account (ESM-Sampling: `icone`;
`sacctmgr show assoc user=$USER format=account` lists yours).

---

## 1. Rules (from the user; they hold in every repository)

- **Queues.** CPU jobs run in the preemptible QOS `standby`, requeued:
  `--partition=priority --qos=standby --requeue` (Slurm allows `standby` only in the partition
  `priority`). GPU jobs run in `gpupreempt` (`--partition=gpu --qos=gpupreempt --requeue`).
  **Never the QOS `priority`**, not even for a test.
- **At most 100 jobs in `standby`** at a time, each array task counted, running or pending. Use
  array throttles (`--array=1-n%k`) to stay within it.
- **No chaining past time limits.** Every job asks for a `--time` that covers its estimate, in a
  QOS that allows it (`standby` up to 7 days). Never resubmit or chain jobs to get past a limit.
  Runs longer than a week are settled with the user first.
- **Long work does not run on the local workstation**: anything above about 15 minutes of
  compute is prepared as a cluster campaign, smoke-tested locally for a few minutes, committed;
  the user (or a session on a login node) submits it.
- **Self-contained, reproducible campaigns.** Every input (data files, start states, reference
  solutions) is built on the cluster by versioned scripts. No files are copied between the
  workstation and the cluster: code goes up through git, results come back through git.
- **On a login node** (`login01`–`login03`, 128 hardware threads, shared by many users):
  - check `/proc/loadavg` before each compile or parallel start; the others' load is the load
    average minus your own processes;
  - while the others' load is below 64, a compile may spike to 64 threads for minutes
    (`JULIA_NUM_PRECOMPILE_TASKS` raised for that run); sustained use stays at 4 threads per
    process, at most 16 threads in all; once the others' load reaches 64: 4 threads, one job;
  - everything heavy goes through `sbatch`; the login node only clones, prepares environments,
    submits and collects;
  - **no subagents on a login node**: reviews and plans are done in the main session.
- **Processes:** run Julia/Python at `nice -n 19` interactively; kill by PID
  (`ps -eo pid,args | grep "[p]attern"`), never `pkill -f`.
- **Git on the cluster:** commit results there; **never push** from a cluster session: the user
  reviews and pushes. No code changes on the cluster unless a step is broken; then the smallest
  fix on a branch, committed and reported.
- **Records:** every campaign has a row in a campaign list (question, setup, status, one-line
  result, where the record lives); every submission and its job ids go into the work log.

## 2. The cluster in brief

| resource | what | limits that matter |
|---|---|---|
| login nodes `login[01-03]` | 64 cores (EPYC 9354, Zen 4), 768 GB, **internet**; `login03` has an A40 GPU | interactive work, compiling, environment setup. QOS `io` (partition `io`) runs batch jobs *on* a login node with internet: 4 cores, 3 days, **at most 2 submitted jobs per user** (pending ones count; a dependency does not help) |
| CPU nodes | 128 cores (2 × EPYC 9554, Zen 4), 768 GB, **no internet**, shared between jobs | `standby` 7 days, preemptible (our default); `short` 24 h, `medium` 7 days, `long` 30 days (≤ 32 cores) for runs that cannot be preempted |
| GPU nodes (`gpu`, 12) | 4 × H100 80 GB, 128 cores, 1.5 TB, `/localscratch` NVMe | `gpupreempt` 30 days (our default); `gpushort` 24 h (≤ 2 running), `gpumedium` 7 days; `--gres=gpu:N` |
| `$HOME` | backed up, small quota | no job I/O, no package depots |
| `/p/projects/<group>` | permanent, backed up | code, environments, data, archive |
| `/p/tmp/$USER` | fast, not backed up, **inactive files are deleted** | run directories, logs, caches |
| `/p/projects/climate_data_central/reanalysis/ERA5` | shared, read-only | ERA5 monthly files `<var>/<var>_YYYYMM.nc`; read single files by constructed path, never list or scan recursively |

- **Preemption and cancellation** send SIGTERM to every process of the job, SIGKILL 5 minutes
  later; a `--requeue` job is put back in the queue with the **same job id** (and array index),
  `SLURM_RESTART_COUNT` counts the restarts.
- **Fair share** charges *allocated* cores × wall time (memory is free; default ~6 GB per core),
  half-life 7 days. Ask for the cores you use.
- **Software:** `module load julia/1.12.2` (check `module avail julia`); `uv` for Python;
  no licensed solvers (use HiGHS). CUDA module `cuda/13.4.3`; GPU drivers serve CUDA 13.
- Monitoring: `squeue -u $USER`, `sacct -u $USER -S today --format=JobID,JobName,State,Elapsed,AllocCPUS,TotalCPU,MaxRSS,ExitCode`,
  `scontrol show job <id>`, `sshare -U`.

## 3. Principles (each one paid for by a failure)

1. **Compute nodes are offline.** Install, instantiate and precompile everything on a login node
   (or in an `io` job); jobs set `JULIA_PKG_OFFLINE=true`, `UV_OFFLINE=1` and use `uv run --frozen`.
   Downloads of data run in the `io` QOS.
2. **Nothing permanent on `/p/tmp`.** Package depots, virtual environments, data and finished
   results live under `/p/projects`; `/p/tmp` holds only working directories, logs and
   recomputable caches. Finished runs are copied to an archive under `/p/projects`.
3. **Pin the code per campaign.** A campaign runs from a `git worktree` at a fixed commit, with
   its own prepared environment; the wrapper refuses to run when tracked files are modified. The
   main clone can move on (and receive results) without touching queued jobs. Every run records
   its commit.
4. **Threads follow the allocation.** Nodes are shared, and BLAS, OpenMP and solvers size
   themselves from the node's 128 cores, oversubscribing the cores you were given. Set Julia
   threads = `--cpus-per-task`, BLAS/OpenMP to 1 (their parallel regions multiply with Julia's
   threads), solver threads = `--cpus-per-task`, all in the wrapper.
5. **Preemptible means restartable.** A job must survive being killed at any moment: it writes
   checkpoints atomically (temp file + rename) and resumes from the latest one at start. Because
   the run id is derived from the job id, a requeued job finds its own run directory.
6. **Signals.** `--signal=B:USR1@<seconds>` warns before the time limit but reaches **only the
   batch shell**; the template must therefore `exec` the wrapper (otherwise the wrapper is a
   child and never sees it). SIGTERM on preemption reaches *every* process, including your
   program, which by default dies (Julia exits). Either checkpoint often enough that dying is
   fine, or have the program ignore SIGTERM and stop through a stop file the wrapper creates
   (§5).
7. **One entry point.** All jobs run through one wrapper that makes the run directory, writes a
   run record (commit, command, job, node, cores, start/end, exit, status) and archives the
   result. A failed or preempted run leaves a record too.
8. **Inputs not in git are recorded by hash.** Data files are built on the cluster by versioned
   scripts; a run records the path and a hash of what it read.
9. **Shared caches are written atomically.** Concurrent array tasks write a cache entry under a
   temporary name and rename it into place; readers see a whole entry or none.
10. **The shell environment leaks into jobs.** Slurm exports the submitting shell's environment:
    unset package-index variables (`UV_INDEX`, `PIP_INDEX_URL`, …) in the environment file, or
    a personal wheel index will redirect resolution in a job.
11. **GPU-dependent packages pick their variant at install time.** If the preparing login node
    has no (or a different) GPU, request the CUDA variant explicitly (e.g. Reactant:
    `[Reactant_jll] gpu = "cuda"`, `gpu_version = "13.1"` in `LocalPreferences.toml`).
12. **Amortise compilation.** Julia and XLA compile for minutes; a job should do a lot of work
    per process (many chains or seeds in one process) rather than many tiny jobs. Precompile on
    the login node with `JULIA_CPU_TARGET="generic;znver4,clone_all"` so images are valid on the
    login and compute nodes (both Zen 4).
13. **Results come back small.** A collect step copies run records and small summaries (size
    limits: a few MB per file, ~50 MB per campaign) into the repository and commits; large
    outputs stay in the archive on `/p/projects`.

## 4. The minimal setup

Five scripts in `hpc/`, one job template, one directory per campaign. Language-agnostic: a list
file holds one command per line, run in the campaign's pinned worktree.

```
repository (git)
├── hpc/env.sh            paths and variables, sourced by everything
├── hpc/setup.sh          login node: instantiate/precompile/sync an environment
├── hpc/new_exp.sh        login node: pin a campaign's code (worktree) and set it up
├── hpc/job.sbatch        the single Slurm template (arrays; CPU and GPU via flags)
├── hpc/run.sh            the wrapper: run dir, record, signals, archive
├── hpc/collect.sh        login node: copy small results into the repo and commit
└── exps/<id>/            per campaign, committed: README.md (question, design), configs,
    ├── list.txt          one command per line
    └── results/<run id>/ collected records and summaries

/p/projects/<group>/<proj>/        permanent ($PROJ)
├── repo/                          the clone ($CODE)
├── env/                           julia depot, uv cache and Python builds, tool caches
├── data/                          inputs built on the cluster (repo/data links here)
├── exps/<id>/code/                the campaign's worktree at its pinned commit (own .venv)
└── archive/<id>/<run id>/         finished and failed runs, without checkpoints

/p/tmp/$USER/<proj>/               scratch ($SCRATCH), purged when inactive
├── runs/<id>/<run id>/            working directory: run.toml, run.log, outputs, checkpoint*
└── logs/                          Slurm output files
```

### 4.1 `hpc/env.sh`

```bash
# Paths and variables of every job and of the setup. Source it; set a variable before to override.
export PROJ=${PROJ:-/p/projects/<group>/<proj>}     # permanent, backed up
export SCRATCH=${SCRATCH:-/p/tmp/$USER/<proj>}      # fast, purged when inactive
export CODE=${CODE:-$PROJ/repo}                     # the git clone

# Julia: one shared depot (package versions are selected per worktree by its Manifest)
export JULIA_MODULE=${JULIA_MODULE:-julia/1.12.2}
export JULIA_DEPOT_PATH=${JULIA_DEPOT_PATH:-$PROJ/env/julia_depot}
export JULIA_CPU_TARGET=${JULIA_CPU_TARGET:-"generic;znver4,clone_all"}

# Python: uv's caches in the project; the venv stays per worktree (.venv), so campaigns never share one
unset UV_INDEX UV_INDEX_URL UV_EXTRA_INDEX_URL UV_DEFAULT_INDEX UV_FIND_LINKS UV_INDEX_STRATEGY \
      PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_FIND_LINKS
export UV_CACHE_DIR=$PROJ/env/uv_cache UV_PYTHON_INSTALL_DIR=$PROJ/env/uv_python
export XDG_CACHE_HOME=$PROJ/env/xdg_cache MPLCONFIGDIR=$PROJ/env/mpl

load_julia() {
    if type module >/dev/null 2>&1; then module load "$JULIA_MODULE" || return 1; fi
    command -v julia >/dev/null || { echo "env.sh: no julia (JULIA_MODULE=$JULIA_MODULE)" >&2; return 1; }
}
make_dirs() { mkdir -p "$PROJ"/{env,data,exps,archive} "$SCRATCH"/{runs,logs}; }
```

### 4.2 `hpc/setup.sh` (login node)

```bash
#!/bin/bash
# Prepare a code directory on a LOGIN node (internet): everything a job needs, offline afterwards.
#   bash hpc/setup.sh [<code dir>]        (default: the clone)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
make_dirs
cd "${1:-$CODE}"
[ -e data ] || ln -s "$PROJ/data" data                       # git-ignore /data
if [ -f Project.toml ]; then
    load_julia
    JULIA_NUM_PRECOMPILE_TASKS=${JULIA_NUM_PRECOMPILE_TASKS:-8} \
        nice -n 10 julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
fi
if [ -f uv.lock ]; then nice -n 10 uv sync --frozen; fi
echo "setup: $(pwd) at $(git rev-parse --short HEAD) ready"
```

### 4.3 `hpc/new_exp.sh` (login node)

```bash
#!/bin/bash
# Pin the code of campaign <id> at a commit (default: the clone's HEAD) and prepare it.
#   bash hpc/new_exp.sh <id> [<commit>]
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); source "$here/env.sh"; make_dirs
id=${1:?usage: new_exp.sh <id> [<commit>]}; rev=${2:-HEAD}
wt=$PROJ/exps/$id/code
[ -e "$wt" ] && { echo "new_exp: $wt exists" >&2; exit 1; }
git -C "$CODE" worktree add --detach "$wt" "$(git -C "$CODE" rev-parse "$rev")"
bash "$wt/hpc/setup.sh" "$wt"
mkdir -p "$SCRATCH/runs/$id" "$PROJ/archive/$id"
echo "new_exp: $id pinned at $(git -C "$wt" rev-parse --short HEAD)"
```

### 4.4 `hpc/job.sbatch` (the only template)

`#SBATCH` lines cannot use shell variables: write the account and the paths in literally.
The log directory must exist before submitting (Slurm does not create it; `make_dirs` does).

```bash
#!/bin/bash
# One run per line of a list file (path relative to the campaign's worktree). Always an array.
#   CPU: sbatch --array=1-<n>%<k> [-c <cores>] [--mem-per-cpu=<MB>] --time=<estimate> hpc/job.sbatch <id> exps/<id>/list.txt
#   GPU: sbatch --partition=gpu --qos=gpupreempt --gres=gpu:1 -c 16 --mem=160G --array=... --time=... hpc/job.sbatch <id> <list>
# Command-line options override the defaults below.
#SBATCH --account=<account>
#SBATCH --partition=priority
#SBATCH --qos=standby
#SBATCH --requeue
#SBATCH --job-name=<proj>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --output=/p/tmp/%u/<proj>/logs/%x-%A_%a.out
code=/p/projects/<group>/<proj>/exps/$1/code
line=$(sed -n "${SLURM_ARRAY_TASK_ID:-1}p" "$code/$2")
[ -n "$line" ] || { echo "job: no line ${SLURM_ARRAY_TASK_ID:-1} in $2" >&2; exit 2; }
read -r -a cmd <<< "$line"                                    # plain words; no quoting in list lines
if [ -n "${SLURM_GPUS_ON_NODE:-}" ] && [ -d /localscratch ]; then
    export TMPDIR=/localscratch/$USER/$SLURM_JOB_ID; mkdir -p "$TMPDIR"
fi
exec bash "$code/hpc/run.sh" "$1" "${cmd[@]}"                 # exec: the B:USR1 signal must reach run.sh
```

### 4.5 `hpc/run.sh` (the wrapper)

```bash
#!/bin/bash
# The one entry point of every job:  bash hpc/run.sh <id> <command> [args...]
# Runs <command> in the campaign's pinned worktree with RUN_DIR set; records, signals, archive.
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
id=${1:?usage: run.sh <id> <command> [args...]}; shift
code=$PROJ/exps/$id/code
cd "$code" || exit 2
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "run.sh: $code has modified tracked files; refusing to run" >&2; exit 2
fi
if [ -f Project.toml ]; then load_julia || exit 2; fi

# run id from the job id: a requeued job keeps it and finds its checkpoint
job=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local$$}}
export RUN_ID=${RUN_ID:-$id-$job${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}}
export RUN_DIR=$SCRATCH/runs/$id/$RUN_ID
mkdir -p "$RUN_DIR"; rm -f "$RUN_DIR/STOP"

# threads follow the allocation (shared nodes)
n=${SLURM_CPUS_PER_TASK:-4}
export JULIA_NUM_THREADS=$n SOLVER_THREADS=$n OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export JULIA_PKG_OFFLINE=true UV_OFFLINE=1

{   echo "[[attempt]]"
    echo "run_id = \"$RUN_ID\""
    echo "commit = \"$(git rev-parse HEAD)\""
    echo "command = '$*'"
    echo "job = \"${SLURM_JOB_ID:-}\""
    echo "task = \"${SLURM_ARRAY_TASK_ID:-}\""
    echo "qos = \"${SLURM_JOB_QOS:-}\""
    echo "node = \"$(hostname)\""
    echo "cpus = $n"
    echo "gpus = \"${CUDA_VISIBLE_DEVICES:-}\""
    echo "restart = ${SLURM_RESTART_COUNT:-0}"
    echo "start = \"$(date -Iseconds)\""
} >> "$RUN_DIR/run.toml"

# SIGTERM (preemption, scancel) and SIGUSR1 (time limit ahead) ask the program to stop via a file
sig=""
trap 'touch "$RUN_DIR/STOP"; sig=TERM' TERM
trap 'touch "$RUN_DIR/STOP"; sig=USR1' USR1
"$@" >> "$RUN_DIR/run.log" 2>&1 &
pid=$!
while true; do wait "$pid"; rc=$?; kill -0 "$pid" 2>/dev/null || break; done   # a trap interrupts wait
trap - TERM USR1

if   [ "$rc" -eq 0 ];  then status=finished
elif [ "$rc" -eq 75 ]; then status=checkpointed           # stopped cleanly after a checkpoint
elif [ -n "$sig" ];    then status=preempted
else                        status=failed
fi
{   echo "end = \"$(date -Iseconds)\""
    echo "exit = $rc"
    echo "signal = \"$sig\""
    echo "status = \"$status\""
    echo
} >> "$RUN_DIR/run.toml"
if [ "$status" = finished ] || [ "$status" = failed ]; then
    mkdir -p "$PROJ/archive/$id"
    rsync -a --exclude 'checkpoint*' --exclude STOP "$RUN_DIR/" "$PROJ/archive/$id/$RUN_ID/"
fi
[ "$sig" = USR1 ] && echo "run.sh: $RUN_ID hit the time limit; checkpoint kept. The --time was too short: re-estimate, do not chain." >&2
[ -n "${SLURM_GPUS_ON_NODE:-}" ] && [ -n "${TMPDIR:-}" ] && [[ "$TMPDIR" == /localscratch/* ]] && rm -rf "$TMPDIR"
echo "run.sh: $RUN_ID $status (exit $rc)"
exit "$rc"
```

### 4.6 `hpc/collect.sh` (login node)

```bash
#!/bin/bash
# Copy a campaign's run records and small results into the repository and commit (never push).
#   bash hpc/collect.sh <id> [<glob>...]      (default globs: summary* *.csv *.txt)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
id=${1:?usage: collect.sh <id> [globs]}; shift
globs=("$@"); [ ${#globs[@]} -gt 0 ] || globs=('summary*' '*.csv' '*.txt')
max=$(( ${COLLECT_MAX_MB:-5} * 1024 * 1024 ))
dest=$CODE/exps/$id/results
for run in "$PROJ/archive/$id"/*/; do
    out=$dest/$(basename "$run"); mkdir -p "$out"
    cp "$run/run.toml" "$out/"
    for g in "${globs[@]}"; do for f in "$run"/$g; do
        [ -f "$f" ] || continue
        if [ "$(stat -c %s "$f")" -gt "$max" ]; then echo "collect: skip large $f" >&2; continue; fi
        cp "$f" "$out/"
    done; done
done
total=$(du -sm "$dest" | cut -f1)
[ "$total" -le "${COLLECT_TOTAL_MB:-50}" ] || { echo "collect: $total MB, too large; narrow the globs" >&2; exit 1; }
sacct -X -j "$(ls "$PROJ/archive/$id" | sed -E 's/.*-([0-9]+)(_[0-9]+)?$/\1/' | sort -u | paste -sd,)" \
      --format=JobID,State,Elapsed,AllocCPUS,TotalCPU,MaxRSS -P > "$dest/sacct.txt" 2>/dev/null || true
git -C "$CODE" add "exps/$id"
git -C "$CODE" diff --cached --quiet || git -C "$CODE" commit -q -m "exps/$id: results collected on $(hostname) $(date -I)"
echo "collect: $id, $total MB. Review, then the user pushes."
```

### 4.7 `.gitignore` additions

```
/data
results/
.venv/
```

## 5. The program contract

A command in a list file is an ordinary program (`julia --project=. scripts/run.jl configs/a.toml`,
`uv run --frozen python scripts/solve.py configs/b.yaml`). Relative paths resolve in the pinned
worktree. To work under the wrapper it:

1. **writes its outputs into `$RUN_DIR`** (create nothing in the worktree);
2. **checkpoints** to `$RUN_DIR/checkpoint.<ext>` every ~30 minutes, atomically: write
   `checkpoint.<ext>.tmp`, flush, rename over the old one;
3. **resumes** if `$RUN_DIR/checkpoint.<ext>` exists at start (and re-seeds random streams from the
   seed and `SLURM_RESTART_COUNT`, rather than replaying them);
4. **optionally stops cleanly**: at safe points it checks for `$RUN_DIR/STOP`; if present, it
   writes a checkpoint and exits with code **75**. This needs SIGTERM not to kill the program
   first; in Julia, at start of the script:

   ```julia
   if get(ENV, "IGNORE_SIGTERM", "1") == "1"      # the wrapper's trap turns SIGTERM into the STOP file
       ccall(:signal, Ptr{Cvoid}, (Cint, Ptr{Cvoid}), 15, Ptr{Cvoid}(1))          # SIG_IGN
       set = zeros(UInt64, 16); ccall(:sigemptyset, Cint, (Ptr{UInt64},), set)
       ccall(:sigaddset, Cint, (Ptr{UInt64}, Cint), set, 15)
       ccall(:pthread_sigmask, Cint, (Cint, Ptr{UInt64}, Ptr{Cvoid}), 1, set, C_NULL)  # SIG_UNBLOCK
   end
   ```

   (Julia's signal thread otherwise receives SIGTERM with `sigwait` and exits). The time between
   two safe points plus one checkpoint write must fit in the 5-minute grace time on preemption, and
   in the `--signal=B:USR1@<lead>` lead before the time limit.

Without step 4 a preempted run loses the work since its last checkpoint, which is usually fine.
A program that cannot checkpoint at all (a single long LP solve) runs non-preemptible: `--qos=short`
(24 h) or `--partition=standard --qos=medium --no-requeue` (7 days).

## 6. Workflow

**On the workstation** (prepare):

1. Write the campaign: `exps/<id>/README.md` (question, design, resources, estimate per line),
   configs, `exps/<id>/list.txt`. Inputs the runs need are built by scripts that the campaign runs
   on the cluster (a first job, with the runs depending on it), never copied.
2. Smoke-test a line for a few minutes through the wrapper, with a local layout:
   `PROJ=$PWD/results/hpc SCRATCH=$PWD/results/hpc/tmp CODE=$PWD` and a worktree made by
   `new_exp.sh`, interrupt it with `kill -TERM <wrapper pid>`, start again with the same `RUN_ID`,
   check that it resumes.
3. Add a row to the campaign list (status `prepared`), commit; the user pushes.

**On a login node** (run):

```bash
cd /p/projects/<group>/<proj>/repo && git pull
bash hpc/setup.sh                       # first time and when a Manifest / uv.lock changed
bash hpc/new_exp.sh H1                  # pin and prepare the campaign's code
J=$(sbatch --parsable --array=1-12%6 -c 8 --time=2-00:00:00 hpc/job.sbatch H1 exps/H1/list.txt)
echo "H1: $J"                           # note in the work log and the campaign row
```

Stages with dependencies: `sbatch --parsable ...` gives the id; the next stage gets
`--dependency=afterok:$J`. A test job that exits non-zero on failure is a gate. If a stage fails,
dependents show `DependencyNeverSatisfied`: read the log, report, `scancel` them.

Internet downloads (data preparation): a non-array job in `--partition=io --qos=io -c 4`, which
runs on a login node; mind the limit of 2 submitted jobs.

**Results back:** when the runs are done, `bash hpc/collect.sh H1`, review `git log -1 --stat`, fill
in the campaign row (status `done`, one-line result) and the work log, commit; the user pushes,
and pulls on the workstation.

## 7. When something fails

- `status = "failed"` in `run.toml`: read `run.log` in the run directory (or the archive) and the
  Slurm log `/p/tmp/$USER/<proj>/logs/<name>-<job>_<task>.out`. Report with the run id; do not
  rerun blindly.
- `OUT_OF_MEMORY` in sacct: resubmit that task (`--array=<task>`) with more `--mem-per-cpu`.
- Time limit (`signal = "USR1"`): the estimate was wrong. Report it; resubmit only with a
  `--time` covering the whole remaining run, with `RUN_ID=<run id>` exported
  (`sbatch --export=ALL,RUN_ID=<id> --array=<task> ...`) to resume.
- `preempted` / several `[[attempt]]` entries: normal for `standby` and `gpupreempt`.
- "modified tracked files": someone edited the worktree; do not edit worktrees, make a new
  campaign at a new commit.
- Job pending long: `squeue -u $USER --start`, `sprio -u $USER`; `standby` waits behind
  guaranteed QOS.

## 8. Checklist for a new campaign

- [ ] Each line runs with `--cpus-per-task` threads and nothing else (BLAS/OMP = 1).
- [ ] `--time` covers the estimate; ≤ 7 days in `standby`; > 7 days settled with the user.
- [ ] Array throttle keeps the total in `standby` ≤ 100.
- [ ] Program writes only into `$RUN_DIR`, checkpoints atomically, resumes, re-seeds.
- [ ] Every input is built on the cluster by a committed script; its hash is in the outputs.
- [ ] Smoke-tested locally through `hpc/run.sh` including one interrupt and resume.
- [ ] Campaign row and work-log entry with the job ids.

## 9. What the full ESM-Sampling machinery adds, and when to grow into it

The minimal setup above covers what every campaign needs. ESM-Sampling (`/p/projects/coen/esm/ESM-Sampling/hpc/`)
adds the following; copy a piece when the need appears, not before.

| piece | there | worth it when |
|---|---|---|
| config rewriting: the wrapper copies the TOML config into the run dir and sets `out`, `checkpoint`, `stop_file`, cache paths | `run.sh` | every program is driven by one config format (instead of reading `RUN_DIR`) |
| a global runs index (`ledger/runs.jsonl`, one JSON line per attempt, written under `flock`) | `run.sh` | many campaigns, queries across them |
| per-stage CPU accounting (`stages.csv`) and a cost table (wall, allocated core-hours, CPU-h, GPU-h, energy) | `src/stages.jl`, `cost_table.jl` | reporting compute cost, fair-share planning |
| GPU memory log (`nvidia-smi … -l 10` beside the run) | `run.sh` | GPU memory sizing |
| `NAME=value` prefixes on list lines, recorded in the run record | `cpu_array.sbatch` | sweeps over environment switches (`env NAME=value cmd` does it too) |
| run modes (`cpu`, `device`, `script`, `python`) choosing the project and interpreter | `run.sh` | lines too long to write as commands |
| input file hash recorded by the wrapper | `run.sh` | the wrapper knows the input (from the config) |
| content-addressed shared cache on `/p/tmp` with a durable mirror on `/p/projects` | `src/cache.jl`, `env.sh` | expensive intermediate products (LP solutions, fitted models) shared across runs |
| data build with a provenance file (path, hash, commit, command, host) | `prepare_data.sh` | inputs built by long pipelines (PyPSA-Eur, ERA5 cut-outs) |
| fourteen templates with preset resources | `hpc/jobs/` | never needed: one template plus command-line flags does the same |
| a RUNBOOK with the dependency graph and every `sbatch` line | `hpc/RUNBOOK.md` | several campaigns with data dependencies, run by an agent on the cluster |

Two choices of the minimal setup differ deliberately from ESM-Sampling: the Python environment is
per worktree (ESM-Sampling shares one venv, so a later campaign's `uv sync` can change an earlier
campaign's packages), and list lines are full commands (ESM-Sampling's run modes once picked the
wrong Julia project for scripts under `device/`).
