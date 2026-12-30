#!/bin/bash
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-diag --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=120G --time=1:30:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H112/solver41_%j.txt
# solver41.jl for both starts at step 41 (copies of the broken records in H112/broken41)
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; G="bash barrier/gpu/run.sh 16 campaigns/H112/solver41.jl"; Q=$R/H109/widths/direction.jls; git log --oneline -1 | cat
$G $R/H112/big/fixed.jls $R/H112/broken41/K_big.jls $Q 6 asrun:10:old digits1000:1000:old anew:10:anew
$G $R/H109/fixed.jls $R/H112/broken41/K_E68.jls $Q 4 asrun:10:old
