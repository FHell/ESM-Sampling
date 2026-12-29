#!/bin/bash
# H104: 1 500 capacity steps from H101's start E68, seeds 505 and 606 (tasks 1, 2 and 3, 4), rounds in every step (1, 3) or in one of ten (2, 4); 15 to 30 minutes on one H100 each.
#   sbatch --array=1-4 campaigns/H104/steps.sbatch       from the root of the pinned code; the same line goes on after a preemption
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h104 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=3:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H104/steps_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; seed=$(echo 505 505 606 606 | cut -d' ' -f$i); if [ $((i % 2)) = 1 ]; then arm=every; o=""; else arm=share; o="share=0.1 calm=20 relax=5"; fi; D=$R/H104/start$i; git log --oneline -1 | cat
[ -f $D/${arm}_$seed.jls ] || bash $R/perf/j.sh 2 campaigns/H104/start.jl $R/H101/start1/K_E68_e0.15_s1.jls $D/${arm}_$seed.jls $seed
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $R/H101/start1/fixed.jls $D/${arm}_$seed.jls 1500 dir=$R/H104/run way=short patience=30 correctors=4 $o direction=/p/tmp/hellmann/esm/theory/direction_256_own_w25.jls
