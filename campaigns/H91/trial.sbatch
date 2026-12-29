#!/bin/bash
# H91, trial at hourly steps on one H100: labels of their own learned in 4 rounds, then ROUNDS rounds: memory, seconds, iterations, refusals. No claim on mixing. First 20 rounds with digits=0.1 (4185085, out of memory: a million capped limits), then 0.001 (theory/33 §33.17).
#   sbatch [--dependency=afterok:<prepare>] campaigns/H91/trial.sbatch       from the repository root; the same line goes on after a preemption
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h91-trial --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=200G --time=3:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H91/trial.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs/H91; more=${MORE:-96}; N=$((64 + more)); git log --oneline -1 | cat; one() { ls $R/learned/C_A_k45_*N${N}RSVP0_all_t1.jls 2>/dev/null || true; }
[ -n "$(one)" ] || bash barrier/gpu/run.sh 16 barrier/gpu/scripts/learn.jl $R/start/A.fixed.jls $(ls $R/start/C_A_k45_*N64RSVP0_all_t1.jls) $R/learned more=$more most=1500
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/chain.jl $R/learned/A.fixed.jls $(one) ${ROUNDS:-60} dir=$R/trial minutes=5 digits=${DIGITS:-0.001}
