#!/bin/bash
# H112: first centre and force of the second start on the card, as H109's card.sbatch. One H100.
#   sbatch campaigns/H112/card_big.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-card --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=250G --time=2:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H112/card_big.txt
set -eo pipefail; D=/p/tmp/hellmann/esm/runs/H112/big; git log --oneline -1 | cat
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/first_centre.jl $D/fixed0.jls $D/first.jls $D/K_big.jls correctors=4 settle=0 labels=160
