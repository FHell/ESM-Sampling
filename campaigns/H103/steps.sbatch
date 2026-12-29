#!/bin/bash
# H103: 1 500 capacity steps from each start of H101, rounds in one step of ten, seeds exchanged; some 25 minutes on one H100 each.
#   sbatch --array=1-2 campaigns/H103/steps.sbatch       from the root of the pinned code; the same line goes on after a preemption
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h103 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=3:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H103/steps_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; F=$(echo K_E68_e0.15_s1 K_big_e0.15_s2 | cut -d' ' -f$i); O=$(echo K_E68 K_big | cut -d' ' -f$i); seed=$(echo 202 101 | cut -d' ' -f$i); D=$R/H103/start$i; git log --oneline -1 | cat
[ -f $D/$O.jls ] || bash $R/perf/j.sh 2 campaigns/H103/start.jl $R/H101/start$i/$F.jls $D/$O.jls $seed
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $R/H101/start$i/fixed.jls $D/$O.jls 1500 dir=$R/H103/run way=short patience=30 correctors=4 share=0.1 calm=20 relax=5 direction=/p/tmp/hellmann/esm/theory/direction_256_own_w25.jls
