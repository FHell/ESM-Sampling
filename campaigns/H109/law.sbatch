#!/bin/bash
# H109: the law and its widths from the 224 products, the model law at eps 0.1, the file for direction=. CPU, some 20 minutes.
#   sbatch campaigns/H109/law.sbatch
#SBATCH --partition=priority --qos=standby --account=icone --requeue --exclude=csp14c08 --job-name=h109-law --ntasks=1 --cpus-per-task=32 --mem=100G --time=3:00:00 --output=/p/tmp/hellmann/esm/runs/H109/law.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; W=$R/H109/widths; git log --oneline -1 | cat
OPENBLAS_NUM_THREADS=32 /p/projects/coen/esm/env/venv/bin/python -I theory/scripts/check_large_law.py $W/head $W/net.f64 $W/law.f64 r=4.8763e-5 beta=0.03239384615384615 wide=25 few=64+160 got=$W/Y1,$W/Y2 m=1,3 eps=.1
bash $R/perf/j.sh 4 $PWD/theory/scripts/make_direction.jl $W/law.f64 $R/H109/start/K_E68.jls $W/direction.jls m=1 wide=25
