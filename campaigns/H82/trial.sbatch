#!/bin/bash
# Before the long solve of H82: set-up and the first steps at 1 730 nodes x 2 920 steps: memory alive by part, seconds per iteration (theory session: above 1.4 s means more than 3.5 days, not started).
#   sbatch campaigns/H82/trial.sbatch         from the repository root, after the extraction (campaign.toml: create)
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-h82t --ntasks=1 --cpus-per-task=32 --mem=350G --time=3:00:00 --output=/p/tmp/hellmann/esm/runs/H82/trial.txt
I=/p/tmp/hellmann/esm/runs/H82/input; mkdir -p $I/trial
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; git log --oneline -1 | cat; lscpu | grep "Model name"
exec julia --startup-file=no --project=. -t 32 --heap-size-hint=200G barrier/scripts/near_optimal.jl data=$I/free_all_t3.jls dir=$I/trial factor=1016 tol=1e-3 most=8 count=off tiny=on save=0 memory=8
