#!/bin/bash
# X78, the correction in `build` of capacity_chain.jl: three years on three cards, set up side by side (the first card alone, then the other two), against the same three in turns on one card: the same bits (capacity_records.jl). The years: 40 nodes hourly, that year, the same turned round by 1000 steps (years.jl), that year; every one with its own random numbers.
#   sbatch barrier/gpu/test/years_cards.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:3 --job-name=x78 --nice=2000 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=150G --time=0:30:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/X78/years_%j.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=$R/H108/start1; T=$R/X78/years; rm -rf $T; mkdir -p $T/in; cat commit 2>/dev/null || git log --oneline -1 | cat; run() { bash barrier/gpu/run.sh 16 "$@"; }
run barrier/gpu/test/years.jl $D/fixed.jls $D/K_E68.jls out=$T/in; F=$D/fixed.jls,$T/in/turned.jls,$D/fixed.jls; K=$D/K_E68.jls,$T/in/K_turned.jls,$D/K_E68.jls
for c in 1 3; do run barrier/gpu/scripts/capacity_chain.jl $F $K 5 dir=$T/$c cards=$c hold=3 always=1 learned=level rough=0.02 eps=0.1 correctors=4 most=200 way=short shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 patience=0 calm=9 relax=8 shorten=10 wall=0.25 labels=16 cgmost=1200 window=20 direction=$R/H108/widths/direction.jls; done
run barrier/gpu/test/capacity_records.jl $T/1 $T/3
