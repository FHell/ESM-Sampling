#!/bin/bash
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-shorts --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=200G --time=1:00:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H112/shorts_%j.txt
# X74 (theory/NEXT_EXPERIMENTS.md) for the start E68: at step 121, where the list was made, and at step 201
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; git log --oneline -1 | cat
bash barrier/gpu/run.sh 16 campaigns/H112/shorts.jl $R/H109/fixed.jls ${RECORD:?} $R/H109/widths/direction.jls /p/tmp/hellmann/esm/theory/windows_step121.jls 35
