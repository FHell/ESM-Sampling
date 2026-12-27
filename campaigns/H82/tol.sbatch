#!/bin/bash
# Looser solves in the capacity solver: H74 again (256 nodes x 2 920 steps, factor 167, tol=1e-3: 307 steps, 82 642 iterations, 11 698 s, cost 6.9472183e10) with other tolerances and with the coarse space of the levels.
# At 40 nodes daily 3e-2 takes the same 56 steps and 1 759 instead of 4 716 iterations; smaller ones save no steps.
#   sbatch --array=0-3 campaigns/H82/tol.sbatch         from the repository root
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-h82x --ntasks=1 --cpus-per-task=32 --mem=100G --time=8:00:00 --output=/p/tmp/hellmann/esm/runs/H82/tol/%a.txt
I=/p/tmp/hellmann/esm/runs/H74/input; O=("tol=1e-2" "tol=3e-2" "tol=1e-1" "tol=3e-2 zones=16 few=4")
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; git log --oneline -1 | cat; i=$SLURM_ARRAY_TASK_ID; echo "options: ${O[$i]}"
exec julia --startup-file=no --project=. -t 32 barrier/scripts/near_optimal.jl data=$I/free_256_t3.jls dir=/p/tmp/hellmann/esm/runs/H82/tol factor=167 most=600 count=off tiny=on save=600 tag=_x$i ${O[$i]}
