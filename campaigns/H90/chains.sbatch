#!/bin/bash
# H90: a chain of 2 500 rounds at 1 730 nodes x 3 hours on one H100, from the records of starts.sbatch; some 5.5 hours. Rule: docs/gpu_sampler.md, H90.
#   sbatch --array=1 campaigns/H90/chains.sbatch       1: A, 2: B; from the root of the pinned code. A job that was preempted is not queued again: the same line goes on from the last record (every 5 minutes), with the same bits.
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h90 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=100G --time=10:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H90/chain_%a.txt
R=/p/tmp/hellmann/esm/runs/H90; s=$(echo AB | cut -c$SLURM_ARRAY_TASK_ID); git log --oneline -1 | cat; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/chain.jl $R/start/$s/$s.fixed.jls $(ls $R/start/$s/C_${s}_k43_*N128RSVP0_all_t3.jls) 2500 dir=$R/$s minutes=5
