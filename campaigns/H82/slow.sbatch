#!/bin/bash
# What makes the late solves slow (theory/28 par. 28.7, step 1): the slowest Ritz vectors at the arrived state of H74 (256 nodes x 2 920 steps), without and with the coarse space of the levels, and solves with them taken out.
#   sbatch --array=0-1 campaigns/H82/slow.sbatch         from the repository root
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-h82v --ntasks=1 --cpus-per-task=32 --mem=100G --time=6:00:00 --output=/p/tmp/hellmann/esm/runs/H82/slow/%a.txt
I=/p/tmp/hellmann/esm/runs/H74/input; O=("" "zones=16 few=4")
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; git log --oneline -1 | cat; i=$SLURM_ARRAY_TASK_ID; echo "options: ${O[$i]}"
exec julia --startup-file=no --project=. -t 32 barrier/scripts/slow_vectors.jl data=$I/free_256_t3.jls from=$I/near_n256_T2920_b167.jls factor=167 its=2500 n=80 show=20 ${O[$i]}
