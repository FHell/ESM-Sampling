#!/bin/bash
# Steps of the capacity solver with cooling at 256 and 1 730 nodes daily (barrier/scripts/cool.jl).
#   sbatch --array=0-3 campaigns/H82/cool.sbatch         from the repository root
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-h82c --ntasks=1 --cpus-per-task=16 --mem=60G --time=6:00:00 --output=/p/tmp/hellmann/esm/runs/H82/cool/%a.txt
D=/p/projects/coen/esm/campaigns/H58/data; O=("$D/free_256_t24.jls 20.9 1,0.5 1e2,0.5" "$D/free_256_t24.jls 20.9 1e4,0.5 1e3,0.6" "$D/free_all_t24.jls 127 1e2,0.5" "$D/free_all_t24.jls 127 1e4,0.5")
source hpc/env.sh; esm_load_julia; git log --oneline -1 | cat; i=$SLURM_ARRAY_TASK_ID; echo "${O[$i]}"
exec julia --startup-file=no --project=. -t 16 barrier/scripts/cool.jl ${O[$i]}
