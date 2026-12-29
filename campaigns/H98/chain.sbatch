#!/bin/bash
# H98: 1 730 nodes x 8 760 hours on one H100, start A: 96 more labels learned in 4 rounds, then ROUNDS rounds (300: the burn-in): iterations, refusals, memory. If they are good the same chain goes on (ROUNDS=2500) under a rule stated before.
#   sbatch [--dependency=afterok:<prepare>] campaigns/H98/chain.sbatch       from the root of the pinned code; the same line goes on after a preemption
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h98 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=200G --time=6:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H98/chain_1.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs/H98; git log --oneline -1 | cat; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; one() { ls $R/learned/C_A_k49_*N160RSVP0_all_t1.jls 2>/dev/null || true; }
[ -n "$(one)" ] || bash barrier/gpu/run.sh 16 barrier/gpu/scripts/learn.jl $R/start/A.fixed.jls $(ls $R/start/C_A_k49_*N64RSVP0_all_t1.jls) $R/learned more=96 most=1500
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/chain.jl $R/learned/A.fixed.jls $(one) ${ROUNDS:-300} dir=$R/A minutes=5
