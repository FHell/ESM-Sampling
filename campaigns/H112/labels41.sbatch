#!/bin/bash
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-diag --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=120G --time=1:00:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H112/labels41_%j.txt
# solver41.jl for the start big at step 41 with the 160 labels of single stores that E68 learned (theory session's variant)
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; git log --oneline -1 | cat
bash barrier/gpu/run.sh 16 campaigns/H112/solver41.jl $R/H112/big/fixed.jls $R/H112/broken41/K_big.jls $R/H109/widths/direction.jls 6 other:10:$R/H112/broken41/K_E68.jls
