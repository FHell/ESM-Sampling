#!/bin/bash
# H88 (E81, stage G3): the two chains of H72 on one H100 each, from the records of starts.sbatch: 2 500 rounds with the first, burn=300 keep=2 and all else as recorded there. Some 20 minutes. Rule: docs/gpu_sampler.md, G3.
#   sbatch --array=1-2 [--dependency=afterok:<prepare>] campaigns/H88/chains.sbatch       1: A, 2: B; from the repository root. A job that was preempted is not queued again: the same line with its number goes on from the last record (every 2 minutes), with the same bits.
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h88 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=60G --time=2:00:00 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H88/chain_%a.txt
R=/p/tmp/hellmann/esm/runs/H88; s=$(echo AB | cut -c$SLURM_ARRAY_TASK_ID); git log --oneline -1 | cat; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/chain.jl $R/start/$s.fixed.jls $(ls $R/start/C_${s}_k38_*P0_n40_t1.jls) 2500 dir=$R/$s minutes=2
