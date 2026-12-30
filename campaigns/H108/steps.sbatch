#!/bin/bash
# H108 = X62 (a): 40 nodes hourly with moving capacities, H107's settings but eps 0.1 and widths of its own; 1 500 steps on one H100 each.
#   sbatch --array=1-2 --export=ALL,CALM=<c* + 3> campaigns/H108/steps.sbatch       from the root of the pinned code; the same line goes on after a preemption. CALM: from first.sbatch, entered in campaign.toml before the first step
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h108 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=60G --time=8:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H108/steps_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; D=$R/H108/start$i; git log --oneline -1 | cat
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $D/fixed.jls $(ls $D/K_*.jls) 1500 dir=$R/H108/run correctors=4 most=200 way=short shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 patience=0 calm=${CALM:?} relax=8 shorten=10 share=0.2 checkrounds=80 wall=0.25 labels=16 direction=$R/H108/widths/direction.jls
