#!/bin/bash
# H93 (X50, theory/NEXT_EXPERIMENTS.md): the two chains of H88 with k = 42 in place of 38, one H100 each, some 20 minutes; 2 500 rounds, the same starts and all else as recorded there.
#   sbatch campaigns/H93/prepare.sbatch, then sbatch --array=1-2 --dependency=afterok:<prepare> campaigns/H93/chains.sbatch       1: A, 2: B; from the root of the pinned code; after a preemption the same line goes on from the last record
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h93 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=60G --time=2:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H93/chain_%a.txt
R=/p/tmp/hellmann/esm/runs/H93; s=$(echo AB | cut -c$SLURM_ARRAY_TASK_ID); git log --oneline -1 | cat; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/chain.jl $R/start/$s.fixed.jls $(ls $R/start/C_${s}_k42_*P0_n40_t1.jls) 2500 dir=$R/$s minutes=2
