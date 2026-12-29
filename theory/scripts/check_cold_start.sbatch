#!/bin/bash
# 27 §27.15. sbatch --array=1-9 theory/scripts/check_cold_start.sbatch     256 nodes daily, last state of H86, first start: rounds from the centre at 1, 0.5, 0.3, 0.15, 2, 4; 7 to 9: from 1, the first 3, 6, 10 rounds shortened instead of refused
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-theory-cold --ntasks=1 --cpus-per-task=32 --mem=30G --time=1:30:00 --exclude=csp14c10,csp14c08,csp14c11,csp14c06,csp14c12,csp14c15,csp14c16 --output=/p/tmp/hellmann/esm/theory/cold_%a.txt
R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; M=(0 1 0.5 0.3 0.15 2 4 1 1 1); N=(0 0 0 0 0 0 0 3 6 10); export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1
exec julia --startup-file=no --project=. -t 32 theory/scripts/check_cold_start.jl /p/projects/coen/esm/campaigns/H58/data/free_256_t24.jls $(ls $R/H86/*_1/K_*.jls) /p/tmp/hellmann/esm/theory/cold_$i factor=20.9 M=${M[$i]} seeds=12 rounds=60 short=${N[$i]}
