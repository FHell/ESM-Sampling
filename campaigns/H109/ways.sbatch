#!/bin/bash
# After the timed steps: their ways once more without rounds. TEST=1: the script at 40 nodes hourly (H108, 5 ways; 8 minutes). Else H109's own: 20 ways with the record's labels and W per hour (gains.jls), then the same first 3 with the zones' labels alone and with pairs of zones. One H100.
#   sbatch [--export=ALL,TEST=1] campaigns/H109/ways.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h109-ways --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=250G --time=2:00:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H109/ways_%j.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=$R/H109; G="bash barrier/gpu/run.sh 16 barrier/gpu/scripts/ways.jl"; git log --oneline -1 | cat
if [ -n "$TEST" ]; then exec $G $R/H108/start1/fixed.jls $R/H108/start1/K_E68.jls $R/H108/run/K_E68.jls ways=5 labels=own,0,-2 gains=$D/gains_40.jls; fi
A="$D/fixed.jls $D/start/K_E68.jls $D/run/K_E68.jls"; $G $A ways=3 labels=own,0,-2; exec $G $A ways=20 gains=$D/gains.jls
