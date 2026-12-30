#!/bin/bash
# X70. sbatch --array=1-3 theory/scripts/check_coarse.sbatch: 1: trial, 256 nodes daily with 5 days in one; 2: 40 nodes hourly with 3 and 24 h; 3: 2, 3, 4, 6, 12, 24 h, by days, kept for check_coarse_weeks.jl
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-theory-x70 --ntasks=1 --cpus-per-task=32 --mem=120G --time=1:30:00 --exclude=csp14c10,csp14c08,csp14c11,csp14c06,csp14c12,csp14c15,csp14c16 --output=/p/tmp/hellmann/esm/theory/coarse_%a.txt
R=/p/tmp/hellmann/esm/runs; I=/p/projects/coen/esm/campaigns/H58/data
O=("" "$I/free_256_t24.jls $(ls $R/H86/*_1/K_*.jls | head -1) 20.9 16 365 1101,1106,1121 5 60 /p/tmp/hellmann/esm/theory/coarse_1.jls" "$R/H69/input/free_40_t1.jls $R/H108/run/K_big.jls 95.28 16 52 1420,1425,1440,1460 3,24 0" "$R/H69/input/free_40_t1.jls $R/H108/run/K_big.jls 95.28 16 365 1380,1385,1400,1420,1440,1460 2,3,4,6,12,24 40 /p/tmp/hellmann/esm/theory/coarse_3.jls")
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; exec julia --startup-file=no --project=. -t 32 theory/scripts/check_coarse.jl ${O[$SLURM_ARRAY_TASK_ID]}
