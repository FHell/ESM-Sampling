#!/bin/bash
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-win --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=150G --time=1:00:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H112/windows121_%j.txt
# The threshold for a window (window41.jl) at step 121 of the start E68: the rise of the next window is 0.87 there, and the rounds have come to 209 iterations
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; S=$R/H112/state121/K_E68.jls; git log --oneline -1 | cat
bash barrier/gpu/run.sh 16 campaigns/H112/window41.jl $R/H109/fixed.jls $S $S $R/H109/widths/direction.jls 6 0:0 800:1 800:0.8 800:0.6
