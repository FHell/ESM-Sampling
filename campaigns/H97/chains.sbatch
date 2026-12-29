#!/bin/bash
# H97 (X51 at the second size): the two chains of H94 (256 nodes x 3 hours, k = 43) with alpha = 0.93 in place of 0.85, one H100 each, some 18 minutes.
#   sbatch --array=1-2 --dependency=afterok:<prepare> campaigns/H97/chains.sbatch       1: A, 2: B; from the root of the pinned code; after a preemption the same line goes on from the last record
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h97 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=2:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H97/chain_%a.txt
R=/p/tmp/hellmann/esm/runs/H97; s=$(echo AB | cut -c$SLURM_ARRAY_TASK_ID); git log --oneline -1 | cat; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/chain.jl $R/start/$s/$s.fixed.jls $(ls $R/start/$s/C_${s}_k43_np1_s1netG0.93*N128RSVP0_n256_t3.jls) 2500 dir=$R/$s minutes=3
