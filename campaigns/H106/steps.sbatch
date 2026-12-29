#!/bin/bash
# H106 = X60: H104's runs with rounds in one step of ten (seeds 505, 606), with the thicker wall at zero (W at least a quarter of the width); 15 minutes on one H100 each.
#   sbatch --array=1-2 campaigns/H106/steps.sbatch       from the root of the pinned code; the same line goes on after a preemption
#   sbatch --array=3 --time=00:10:00 campaigns/H106/steps.sbatch       first: 40 steps without the wall, to be H104's bit by bit
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h106 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=0:30:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H106/steps_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; seed=$(echo 505 606 505 | cut -d' ' -f$i); from=$(echo 2 4 2 | cut -d' ' -f$i); wall=$(echo 0.25 0.25 0 | cut -d' ' -f$i); n=$(echo 1500 1500 40 | cut -d' ' -f$i); dir=$(echo run run same | cut -d' ' -f$i); git log --oneline -1 | cat
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $R/H101/start1/fixed.jls $R/H104/start$from/share_$seed.jls $n dir=$R/H106/$dir way=short patience=30 correctors=4 share=0.1 calm=20 relax=5 wall=$wall direction=/p/tmp/hellmann/esm/theory/direction_256_own_w25.jls
