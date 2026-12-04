#!/bin/bash
# Device (Reactant, H100) run, preemptible (gpupreempt). A preempted job is cancelled, not requeued
# (the QOS's preempt mode is `cancel`, so --requeue below has no effect): the run stops with its
# snapshot; submit it again with --export=ALL,RUN_ID=<its run id> to resume (docs/system/hpc.md §5).
#   sbatch hpc/jobs/gpu.sbatch <campaign> <config> [device|script <path> args...]
# One long-lived process batching chains and replicas (Reactant compiles 2–4 min per process).
#SBATCH --account=icone
#SBATCH --partition=gpu
#SBATCH --qos=gpupreempt
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --job-name=esm-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@1800
#SBATCH --chdir=/p/tmp/hellmann/esm
#SBATCH --output=/p/tmp/hellmann/esm/logs/%x-%j.out
ESM_PROJ=${ESM_PROJ:-/p/projects/coen/esm}
export TMPDIR=/localscratch/$USER/$SLURM_JOB_ID ESM_TMPDIR_CLEANUP=1; mkdir -p "$TMPDIR"   # removed by run.sh
c="$1"; cfg="$2"; shift 2
(source "$ESM_PROJ/campaigns/$c/code/hpc/env.sh" && esm_need_variant cuda) || exit 2   # a GPU job needs a cuda checkout
exec bash "$ESM_PROJ/campaigns/$c/code/hpc/run.sh" "$c" "$cfg" "${@:-device}"
