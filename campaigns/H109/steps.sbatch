#!/bin/bash
# H109: 20 capacity steps on the full grid at hourly steps, timed, with H107's settings: the first with rounds, then a share of 0.2 of them; no side checks. One H100. Exit 3: out of memory on the card.
#   sbatch campaigns/H109/steps.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h109-steps --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=250G --time=5:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H109/steps.txt
set -eo pipefail; D=/p/tmp/hellmann/esm/runs/H109; git log --oneline -1 | cat
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $D/fixed.jls $D/start/K_E68.jls 20 dir=$D/run minutes=15 correctors=4 most=200 way=short shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 patience=0 shorten=10 share=0.2 always=1 wall=0.25 labels=160 direction=$D/widths/direction.jls
