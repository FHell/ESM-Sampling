#!/bin/bash
# H109: the first centre and force on the card, with the blocks of the search and 160 labels of single stores; no rounds to settle. One H100.
#   sbatch campaigns/H109/card.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h109-card --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=250G --time=3:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H109/card.txt
set -eo pipefail; D=/p/tmp/hellmann/esm/runs/H109; git log --oneline -1 | cat
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/first_centre.jl $D/fixed0.jls $D/first.jls $D/K_E68.jls correctors=4 settle=0 labels=160
