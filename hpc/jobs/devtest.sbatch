#!/bin/bash
# Device tests (arrays and the compile pass on Reactant's CPU backend) on a compute node, one
# Julia process per spec (device/test/run_devtests.sh; docs/system/testing.md):
#   sbatch [--time=…] [--mem=…] hpc/jobs/devtest.sbatch <code dir> <spec> [<spec> ...]
# <code dir> is a checkout prepared by hpc/prepare_env.sh (its data/ link and the precompiled
# device environment), e.g. a worktree of a branch under $ESM_PROJ/devtest/. Not a campaign:
# nothing is collected; the log is $ESM_SCRATCH/logs/devtests-<job id>.log and the Slurm output.
# The specs run one after another; submit several jobs for independent groups. Standby, requeued
# (a preempted job reruns its specs; never the priority QOS, CLAUDE.md). The Reactant variant is
# the checkout's (hpc/env.sh): a cpu checkout (ESM_REACTANT_VARIANT=cpu bash hpc/prepare_env.sh <dir>)
# runs on the CPU compute nodes; a cuda checkout needs the NVIDIA driver (libcuda.so.1) and is
# refused on a node without it.
#SBATCH --account=icone
#SBATCH --partition=priority
#SBATCH --qos=standby
#SBATCH --requeue
#SBATCH --job-name=esm-devtest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --chdir=/p/tmp/hellmann/esm
#SBATCH --output=/p/tmp/hellmann/esm/logs/%x-%j.out
code="${1:?usage: devtest.sbatch <code dir> <spec> ...}"; shift
source "$code/hpc/env.sh"; esm_need_variant cpunode || exit 2; esm_load_julia || exit 2
export JULIA_PKG_OFFLINE=true
export DEVTEST_LOG="$ESM_SCRATCH/logs/devtests-${SLURM_JOB_ID:-local}.log"
exec bash "$code/device/test/run_devtests.sh" "$@"
