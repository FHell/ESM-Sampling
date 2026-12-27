#!/bin/bash
# 27 §27.11. sbatch --array=0-1 theory/scripts/check_capacity_curvature.sbatch   from the repository root (0: 40 nodes, 1: 256 nodes, daily)
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-theory-st --ntasks=1 --cpus-per-task=16 --mem=40G --time=6:00:00 --output=/p/tmp/hellmann/esm/theory/curvature_%a.txt
D=/p/projects/coen/esm/campaigns/H58/data; O=("$D/free_40_t24.jls 3.97" "$D/free_256_t24.jls 20.9")
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1
exec julia --startup-file=no --project=. -t 16 theory/scripts/check_capacity_curvature.jl ${O[$SLURM_ARRAY_TASK_ID]} /p/tmp/hellmann/esm/theory/curvature_$SLURM_ARRAY_TASK_ID.bin
