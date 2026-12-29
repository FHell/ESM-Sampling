#!/bin/bash
# H102: 1 500 capacity steps on the full grid (1 730 nodes, daily) from each start, on one H100 each; some 16 hours, 7 GB.
#   sbatch --array=1-2 --dependency=aftercorr:<starts> campaigns/H102/steps.sbatch       from the root of the pinned code; the same line without the dependency goes on after a preemption
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h102 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=48:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H102/steps_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs/H102; i=$SLURM_ARRAY_TASK_ID; D=$R/start$i; git log --oneline -1 | cat
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $D/fixed.jls $(ls $D/K_*.jls) 1500 dir=$R/run correctors=4 most=200 way=short patience=30 labels=64 direction=/p/tmp/hellmann/esm/theory/direction_1730_own_w25.jls
