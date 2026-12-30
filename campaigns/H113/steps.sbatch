#!/bin/bash
# H113 (E99): the unstable gas direction of H107 repaired: from the last states of its two runs 600 more steps with the direction and its width learned from their forces (direction.jl); hold=5, else H107's settings. One H100 each.
#   sbatch --array=1-2 campaigns/H113/steps.sbatch       from the root of the pinned code; the same line goes on after a preemption
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h113 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=100G --time=5:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H113/steps_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; k=(x K_E68 K_big); git log --oneline -1 | cat
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $R/H102/start$i/fixed.jls $R/H107/run/${k[$i]}.jls 2100 dir=$R/H113/run correctors=4 most=200 way=short shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 patience=0 calm=33 relax=8 shorten=10 hold=5 always=1 check=100 checkrounds=80 wall=0.25 labels=64 direction=$R/H113/direction.jls
