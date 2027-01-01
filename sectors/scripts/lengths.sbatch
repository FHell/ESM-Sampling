#!/bin/bash
# S1: the centre by the direct solve for longer pieces of time: Newton steps, seconds a step; memory from sacct (MaxRSS). Task = number of 3-hour steps, from the first one on, without gaps (24: three days; 168: all the file holds).
#   sbatch --array=24,56,168 sectors/scripts/lengths.sbatch      from the root of a checkout
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=s1-length --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=120G --time=12:00:00 --exclude=csp14c08 --open-mode=append --output=/p/tmp/hellmann/esm/runs/S1/length_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; n=$SLURM_ARRAY_TASK_ID; git log --oneline -1 | cat; F=/p/projects/coen/esm/ESM-Sampling/data/raw/carbon_management.nc
bash $R/perf/j.sh 16 sectors/scripts/centre.jl $F $R/S1/c$n.jls steps=1:$n tied=$R/S0/ties.txt betas=9.5e-3,9.5e-2,0.95
