#!/bin/bash
# X34 (ii): seconds per round of both arms at 3 hours on one node, in turn (barrier/scripts/thin_time.jl), from the ends of start A: H68 without skipping, H69 with thin=6 kw=72.
#   sbatch campaigns/H69/time.sbatch         from the root of the pinned code, after line 3
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-h69t --ntasks=1 --cpus-per-task=32 --mem=60G --time=1:30:00 --output=/p/tmp/hellmann/esm/runs/H69/time.txt
R=/p/tmp/hellmann/esm/runs
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1
exec julia --startup-file=no --project=. -t 32 barrier/scripts/thin_time.jl $R/E76/x34/fixed_40_t3.jls $R/H68/A/C_A_*.jls $R/H69/A6/C_A_*.jls
