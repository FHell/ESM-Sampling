#!/bin/bash
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-shorts --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=200G --time=1:30:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H112/shorts5_%j.txt
# X74 (c): the short windows from the slowest directions of the round after 5 of step 201 (E68), used in rounds 1 to 3 and in the three after 35
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; Q=$R/H112/again/E68_201/start.jls; O=$R/H112/slow; git log --oneline -1 | cat
bash barrier/gpu/run.sh 16 campaigns/H112/late121.jl $R/H109/fixed.jls $Q $R/H109/widths/direction.jls $R/H91/input/free_all_t1.jls $O/E68_step201_round5.jls 5 1.0
bash $R/perf/j.sh 16 theory/scripts/check_late_windows.jl $O/E68_step201_round5.jls $O/windows_step201_round5.jls
bash barrier/gpu/run.sh 16 campaigns/H112/shorts.jl $R/H109/fixed.jls $Q $R/H109/widths/direction.jls $O/windows_step201_round5.jls 35
