#!/bin/bash
# H107: the full grid at daily steps with moving capacities, from H102's starts and with its seeds: rounds in one step of five (X58), the thicker wall at zero (X60), the short way with the newer end; 1 500 steps on one H100 each, some 5 hours and 2 more for the side checks.
#   sbatch --array=1-2 campaigns/H107/steps.sbatch       from the root of the pinned code; the same line goes on after a preemption
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h107 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=12:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H107/steps_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; D=$R/H102/start$i; git log --oneline -1 | cat
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $D/fixed.jls $(ls $D/K_*.jls) 1500 dir=$R/H107/run correctors=4 most=200 way=short shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 patience=0 calm=33 relax=8 shorten=10 share=0.2 checkrounds=80 wall=0.25 labels=64 direction=/p/tmp/hellmann/esm/theory/direction_1730_own_w25.jls
