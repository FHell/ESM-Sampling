#!/bin/bash
# X39c: seconds per round without and with thin=6 kw=72 in turn on one node (barrier/scripts/thin_time.jl), 50 rounds each from the last state of start A of H80, blocks chosen anew in both, present solver.
#   sbatch campaigns/H83/time.sbatch         from the repository root
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-h83t --ntasks=1 --cpus-per-task=32 --mem=200G --time=6:00:00 --output=/p/tmp/hellmann/esm/runs/H83/time.txt
R=/p/tmp/hellmann/esm/runs; A=$(ls $R/H80/A1/C_A_*.jls)
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; git log --oneline -1 | cat; lscpu | grep "Model name"
exec julia --startup-file=no --project=. -t 32 barrier/scripts/thin_time.jl $R/H74/input/fixed_256_t3.jls $A $A rounds=50 zones=64 solver=now blocks=new thin=6,72
