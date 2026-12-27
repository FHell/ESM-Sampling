#!/bin/bash
# The coarse space of the levels projected (Joint: project): H74 again (256 nodes x 2 920 steps, factor 167; tol=1e-3 without it: 307 steps, 82 642 iterations, 11 698 s, cost 6.9472183e10), against campaigns/H82/tol.sbatch.
#   sbatch --array=0-3 campaigns/H82/project.sbatch         from the repository root
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-h82p --ntasks=1 --cpus-per-task=32 --mem=100G --time=8:00:00 --output=/p/tmp/hellmann/esm/runs/H82/project/%a.txt
I=/p/tmp/hellmann/esm/runs/H74/input; O=("tol=1e-2 zones=1" "tol=1e-2 zones=1 few=999" "tol=1e-2 zones=16" "tol=3e-2 zones=1")
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; git log --oneline -1 | cat; i=$SLURM_ARRAY_TASK_ID; echo "options: way=projected ${O[$i]}"
exec julia --startup-file=no --project=. -t 32 barrier/scripts/near_optimal.jl data=$I/free_256_t3.jls dir=/p/tmp/hellmann/esm/runs/H82/project factor=167 most=600 count=off tiny=on save=600 way=projected tag=_p$i ${O[$i]}
