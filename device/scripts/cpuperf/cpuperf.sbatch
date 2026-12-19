#!/bin/bash
# CPU-path performance of the replica device driver (Reactant CPU backend) on a standby CPU node.
# One array task per variant (below); every task takes 32 cores, compiles the 40 x 24 h programs
# (families = all, 4 chains x 8 replicas + probe slot unless NCHAINS is set, 2 init sweeps) once, runs
# NSTEPS replica steps (replica_device_step!, with the driver's host checkpoint every NSPC steps; no
# reports, outputs or snapshots), prints each step's time and the driver's per-part times per step
# (operation, repair, score, langevin, weather, rebuild, download, redraw, host, ...), then times the
# operation program alone (NSW sweeps per call, twice). XLA's thread pool follows the process's
# CPU affinity, so `taskset` sets the cores XLA (and Julia) may use inside the allocation.
# A background `top` sample every 60 s records the process's CPU% (how many cores XLA really uses).
#
# Needs a cpu-variant worktree (the script and config are read from the pinned checkout, the
# code and data from the worktree):
#   ESM_REACTANT_VARIANT=cpu bash hpc/new_campaign.sh H29        (on a login node, once)
# Submit (main session):
#   sbatch --array=1-7 device/scripts/cpuperf/cpuperf.sbatch $ESM_PROJ/campaigns/H29/code
#
#SBATCH --account=icone
#SBATCH --partition=priority
#SBATCH --qos=standby
#SBATCH --requeue
#SBATCH --job-name=esm-cpuperf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --exclude=csp14c08
#SBATCH --chdir=/p/tmp/hellmann/esm
#SBATCH --output=/p/tmp/hellmann/esm/logs/%x-%A_%a.out
set -uo pipefail
code="${1:?usage: sbatch --array=1-7 cpuperf.sbatch <cpu-variant worktree>}"
script=$code/device/scripts/cpuperf/step_profile.jl
cfgsrc=$code/device/scripts/cpuperf/local40.toml
cd "$code"
source hpc/env.sh
esm_load_julia
[ "$ESM_REACTANT_VARIANT" = cpu ] || { echo "not a cpu-variant worktree: $code" >&2; exit 2; }
export JULIA_PKG_OFFLINE=true OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cores=$(taskset -pc $$ | sed 's/.*: //')                 # the allocation's cores
first() { python3 -c "import sys
s=[]
for p in sys.argv[1].split(','):
    a,_,b=p.partition('-'); s+=range(int(a),int(b or a)+1)
print(','.join(map(str,s[:int(sys.argv[2])])))" "$cores" "$1"; }
export NSTEPS=8 NSPC=4 NSW=3
mode=cpu; jt=4; ncore=32
case "$SLURM_ARRAY_TASK_ID" in
  1) ;;                                                   # 32 cores, default XLA, 4 Julia threads
  2) ncore=8 ;;                                           # 8 cores
  3) ncore=1; jt=1; export NSTEPS=3 NSPC=3 NSW=1 ;;       # 1 core: XLA's single-thread speed
  4) export NCHAINS=16 NSTEPS=4 NSW=1 ;;                  # 32 cores, 4x the rows (144): batch scaling
  5) mode=arrays; ncore=1; jt=1; export NSTEPS=2 NSPC=2 NSW=1 ;;  # plain array form, 1 thread
  6) export XLA_FLAGS="--xla_cpu_enable_concurrency_optimized_scheduler=true" ;;
  7) export XLA_FLAGS="--xla_cpu_use_thunk_runtime=false" ;;            # legacy runtime, if still accepted
esac
cl=$(first $ncore)
echo "task $SLURM_ARRAY_TASK_ID: mode $mode, cores $cl, julia -t $jt, XLA_FLAGS=${XLA_FLAGS:-}, NCHAINS=${NCHAINS:-4}, NSTEPS=$NSTEPS, node $(hostname)"
taskset -c "$cl" nice -n 19 julia --project=device -t $jt "$script" "$cfgsrc" "$mode" &
jp=$!
( while sleep 60; do top -b -n 1 -p $jp | awk -v t="$(date +%T)" '$1=="'$jp'"{print t, "julia CPU%", $9, "RES", $6}'; done ) &
mon=$!
wait $jp
rc=$?
kill $mon
exit $rc
