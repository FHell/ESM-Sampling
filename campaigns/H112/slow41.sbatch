#!/bin/bash
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-slow --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=200G --time=1:30:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H112/slow41_%j.txt
# slow41.jl for the start big: at step 41 (copy of the broken record, its centre is whole) and at its first centre, step 0
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; G="bash barrier/gpu/run.sh 16 campaigns/H112/slow41.jl"; Q="$R/H112/broken41/K_big.jls $R/H109/widths/direction.jls $R/H91/input/free_all_t1.jls"; git log --oneline -1 | cat
$G $R/H112/big/fixed.jls $R/H112/broken41/K_big.jls $Q $R/H112/slow/big_step41.jls 4 8 16
$G $R/H112/big/fixed.jls $R/H112/big/K_big.jls $Q $R/H112/slow/big_step0.jls 4 8 16
