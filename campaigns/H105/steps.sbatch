#!/bin/bash
# H105: H104's runs with rounds in every step (seeds 505, 606), but with 20 rounds thrown away and 5 used, as in the steps with rounds of X58; about 55 minutes on one H100 each.
#   sbatch --array=1-2 campaigns/H105/steps.sbatch       from the root of the pinned code; the same line goes on after a preemption
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h105 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=1:30:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H105/steps_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; seed=$(echo 505 606 | cut -d' ' -f$i); git log --oneline -1 | cat
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $R/H101/start1/fixed.jls $R/H104/start$((2*i-1))/every_$seed.jls 1500 dir=$R/H105/run way=short patience=30 correctors=4 calm=20 relax=5 direction=/p/tmp/hellmann/esm/theory/direction_256_own_w25.jls
