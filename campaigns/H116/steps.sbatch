#!/bin/bash
# H116 = X75, arm E: H115's arm N (40 nodes hourly, hourly ways) with rounds in every 50th step, 9 + 20 rounds there, after the first 30; H115's four starts and seeds. One H100 each, some 50 minutes.
#   sbatch --array=1-4 campaigns/H116/steps.sbatch       from the root of the pinned code; the same line goes on after a preemption
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h116 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=60G --time=3:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H116/steps_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; j=$SLURM_ARRAY_TASK_ID
case $j in 1) K=$R/H108/start1/K_E68.jls;; 2) K=$R/H108/start2/K_big.jls;; 3) K=$R/H115/start3/K_E68.jls;; 4) K=$R/H115/start4/K_big.jls;; esac; F=$R/H108/start$(( (j - 1) % 2 + 1 ))/fixed.jls; git log --oneline -1 | cat; echo "task $j: E, M 50"
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $F $K 1500 dir=$R/H116/E/$j hold=50 learned=level rough=0.02 check=23 correctors=4 most=200 way=short shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 patience=0 calm=9 relax=20 shorten=10 checkrounds=80 wall=0.25 labels=16 direction=$R/H108/widths/direction.jls
