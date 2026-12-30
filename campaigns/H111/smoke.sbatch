#!/bin/bash
# H111 before the runs: the learned line in log(1 + kappa / w), rounds in every 5th step, 48 steps at once and with a stop after 40: the same bits, also in what is held. 6 minutes on one H100; fails if they differ, so the runs may depend on it.
#   sbatch campaigns/H111/smoke.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h111-smoke --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=60G --time=0:25:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H111/smoke.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=$R/H111/smoke; G="bash barrier/gpu/run.sh 8 barrier/gpu"; git log --oneline -1 | cat; rm -rf $D
run() { $G/scripts/capacity_chain.jl $R/H101/start1/fixed.jls $R/H104/start1/every_505.jls $2 dir=$D/$1 way=short patience=30 correctors=4 calm=20 relax=5 hold=5 learned=level check=23 direction=/p/tmp/hellmann/esm/theory/direction_256_own_w25.jls; }
run one 48 & p=$!; run two 40; run two 48; wait $p
$G/test/capacity_records.jl $D/one $D/two
