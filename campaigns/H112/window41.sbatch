#!/bin/bash
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-x72 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=150G --time=2:00:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H112/window41_%j.txt
# X72 (theory/NEXT_EXPERIMENTS.md): start big at step 41 and at its first centre
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; G="bash barrier/gpu/run.sh 16 campaigns/H112/window41.jl"; Q="$R/H112/broken41/K_big.jls $R/H109/widths/direction.jls"; git log --oneline -1 | cat
$G $R/H112/big/fixed.jls $R/H112/broken41/K_big.jls $Q 3 0:0 800:2 400:2 1720:2
$G $R/H112/big/fixed.jls $R/H112/big/K_big.jls $Q 2 0:0 800:2 800:0
