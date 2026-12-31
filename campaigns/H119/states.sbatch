#!/bin/bash
# H119 (X82), second screening: the centres of all years at 16 states of H118's four R runs (rule in barrier/gpu/scripts/screen_states.jl). After a preemption the same line: it goes on from its file.
#   sbatch campaigns/H119/states.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h119-states --nice=2000 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=100G --time=6:00:00 --exclude=csl14c243 --export=ALL --output=/p/tmp/hellmann/esm/runs/H119/states_%j.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; I=$R/H119; H=$R/H118/R; cat commit 2>/dev/null || git log --oneline -1 | cat
bash barrier/gpu/run.sh 16 barrier/gpu/scripts/screen_states.jl $I $I/${OUT:-states}.jls ${YEARS:-$(seq -s, 2001 2022)} against=net2013 from=480 $H/1/K_E68.jls $H/2/K_big.jls $H/3/K_E68.jls $H/4/K_big.jls
