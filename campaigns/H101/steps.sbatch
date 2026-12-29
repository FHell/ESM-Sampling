#!/bin/bash
# H101: 1 500 capacity steps from each start on one H100 each, widths and direction of the chain's own form, no width above 25 w; some 70 minutes.
#   sbatch --array=1-2 --dependency=aftercorr:<starts> campaigns/H101/steps.sbatch       from the root of the pinned code; the same line goes on after a preemption
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h101 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=4:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H101/steps_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs/H101; i=$SLURM_ARRAY_TASK_ID; D=$R/start$i; git log --oneline -1 | cat
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $D/fixed.jls $(ls $D/K_*.jls) 1500 dir=$R/run correctors=4 direction=/p/tmp/hellmann/esm/theory/direction_256_own_w25.jls
