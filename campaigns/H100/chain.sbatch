#!/bin/bash
# H100: chain B of X52, every setting that of chain A (H98): 96 more labels learned in 4 rounds, then 2 500 rounds, 300 of them burn-in. Some 12 hours.
#   sbatch [--dependency=afterok:<prepare>] campaigns/H100/chain.sbatch       from the root of the pinned code; the same line goes on after a preemption
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h100 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=200G --time=24:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H100/chain_2.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs/H100; git log --oneline -1 | cat; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; one() { ls $R/learned/C_B_k49_*N160RSVP0_all_t1.jls 2>/dev/null || true; }
[ -n "$(one)" ] || bash barrier/gpu/run.sh 16 barrier/gpu/scripts/learn.jl $R/start/B.fixed.jls $(ls $R/start/C_B_k49_*N64RSVP0_all_t1.jls) $R/learned more=96 most=1500
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/chain.jl $R/learned/B.fixed.jls $(one) ${ROUNDS:-2500} dir=$R/B minutes=5
