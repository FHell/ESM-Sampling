#!/bin/bash
# 34 §34.13. sbatch --array=1-3 theory/scripts/check_large_eps.sbatch: the capacity step in the law of the full hourly grid (H109's 224 products) with longer steps and more stiff directions
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-theory-eps --ntasks=1 --cpus-per-task=32 --mem=100G --time=1:30:00 --exclude=csp14c10,csp14c08,csp14c11,csp14c06,csp14c12,csp14c15,csp14c16 --output=/p/tmp/hellmann/esm/theory/eps_%a.txt
W=/p/tmp/hellmann/esm/runs/H109/widths; O=("" "m=1 eps=.15,.2" "m=6 eps=.15,.2,.25" "m=24 eps=.2,.25,.3"); i=$SLURM_ARRAY_TASK_ID
OPENBLAS_NUM_THREADS=32 exec /p/projects/coen/esm/env/venv/bin/python -I theory/scripts/check_large_law.py $W/head $W/net.f64 /p/tmp/hellmann/esm/theory/eps_$i.f64 r=4.8763e-5 beta=0.03239384615384615 wide=25 few=64+160 got=$W/Y1,$W/Y2 ${O[$i]}
