#!/bin/bash
# H95 (X51, theory/NEXT_EXPERIMENTS.md): the two chains of H93 (k = 42) with alpha = 0.93 in place of 0.85, one H100 each, some 15 minutes; 2 500 rounds, the same starts and all else as recorded there.
#   sbatch campaigns/H95/prepare.sbatch, then sbatch --array=1-2 --dependency=afterok:<prepare> campaigns/H95/chains.sbatch       1: A, 2: B; from the root of the pinned code; after a preemption the same line goes on from the last record
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h95 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=60G --time=2:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H95/chain_%a.txt
R=/p/tmp/hellmann/esm/runs/H95; s=$(echo AB | cut -c$SLURM_ARRAY_TASK_ID); git log --oneline -1 | cat; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/chain.jl $R/start/$s.fixed.jls $(ls $R/start/C_${s}_k42_np1_s1netG0.93*P0_n40_t1.jls) 2500 dir=$R/$s minutes=2
