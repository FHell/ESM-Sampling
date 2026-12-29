#!/bin/bash
# X56 (theory/NEXT_EXPERIMENTS.md): longer capacity steps at 256 nodes daily, 300 steps each from H86's last state of start E68. Some 15 minutes an arm on one H100.
#   before it, on the CPU: start.jl, then barrier/gpu/scripts/prepare_steps.jl runs/X56/start0.1/K_E68.jls runs/X56/fixed.jls
#   sbatch --array=1-4%2 campaigns/X56/steps.sbatch       from the root of the clone; the same line goes on after a preemption
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=x56 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=1:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/X56/arm_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs/X56; case $SLURM_ARRAY_TASK_ID in 1) e=0.1; n=a0.1; O=;; 2) e=0.15; n=a0.15; O=;; 3) e=0.2; n=a0.2; O=;; 4) e=0.15; n=b0.15; O=direction=/p/tmp/hellmann/esm/theory/direction_256_own.jls;; esac
git log --oneline -1 | cat; exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $R/fixed.jls $R/start$e/K_E68.jls 1800 dir=$R/$n correctors=4 $O
