#!/bin/bash
# H99: 40 nodes hourly without skipped level limits, k = 42, alpha = 0.93, 2 500 rounds on one H100 each, some 20 minutes.
#   sbatch --array=1-2 --dependency=afterok:<starts> campaigns/H99/chains.sbatch       1: A, 2: B; from the root of the pinned code; after a preemption the same line goes on from the last record
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h99 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=60G --time=2:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H99/chain_%a.txt
R=/p/tmp/hellmann/esm/runs/H99; s=$(echo AB | cut -c$SLURM_ARRAY_TASK_ID); git log --oneline -1 | cat; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/chain.jl $R/start/$s/$s.fixed.jls $(ls $R/start/$s/search/C_${s}_k42_*RSVP0_n40_t1.jls) 2500 dir=$R/$s minutes=2
