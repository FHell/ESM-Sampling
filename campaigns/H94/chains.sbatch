#!/bin/bash
# H94: 256 nodes x 3 hours on one H100 each, from the records of starts.sbatch.
#   sbatch --array=1-3 --dependency=afterok:<starts> campaigns/H94/chains.sbatch       1: A, 2: B, k = 43, 2 500 rounds; 3: A with k = 39, 600 rounds, for the iterations alone. From the root of the pinned code; after a preemption the same line goes on from the last record.
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h94 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=4:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H94/chain_%a.txt
R=/p/tmp/hellmann/esm/runs/H94; case $SLURM_ARRAY_TASK_ID in 1) s=A; F=$R/start/A; k=43; n=2500; O=$R/A;; 2) s=B; F=$R/start/B; k=43; n=2500; O=$R/B;; 3) s=A; F=$R/start/A/k39; k=39; n=600; O=$R/A39;; esac
git log --oneline -1 | cat; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/chain.jl $F/$s.fixed.jls $(ls $F/C_${s}_k${k}_*N128RSVP0_n256_t3.jls) $n dir=$O minutes=3
