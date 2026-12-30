#!/bin/bash
# H110 before the runs: the shares' test on the card, arm B for 48 steps at once and with a stop after 40 (the same bits), its first 30 steps against H105's (the same rounds: to round-off).
#   sbatch campaigns/H110/smoke.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h110-smoke --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=60G --time=0:30:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H110/smoke.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=$R/H110/smoke; G="bash barrier/gpu/run.sh 16 barrier/gpu"; S=$R/H104/start1/every_505.jls; F=$R/H101/start1/fixed.jls; git log --oneline -1 | cat; git status --short | head
run() { $G/scripts/capacity_chain.jl $F $S $2 dir=$D/$1 way=short patience=30 correctors=4 calm=20 relax=5 hold=5 check=23 direction=/p/tmp/hellmann/esm/theory/direction_256_own_w25.jls; }
rm -rf $D/one $D/two; run one 48; run two 40; run two 48
$G/test/capacity_records.jl $D/one $D/two || echo "RECORDS DIFFER"
bash $R/perf/j.sh 2 $PWD/campaigns/H110/smoke.jl $D/one/every_505.jls $R/H105/run/every_505.jls
$G/test/shares_steps.jl $F $S
