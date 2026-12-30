#!/bin/bash
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-late --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=200G --time=1:30:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H112/late121_%j.txt
# X73 (theory/NEXT_EXPERIMENTS.md) at step 121 of the start E68
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; git log --oneline -1 | cat
bash barrier/gpu/run.sh 16 campaigns/H112/late121.jl $R/H109/fixed.jls $R/H112/state121/K_E68.jls $R/H109/widths/direction.jls $R/H91/input/free_all_t1.jls $R/H112/slow/E68_step121_late.jls 35 1.0 0.8 0.6
