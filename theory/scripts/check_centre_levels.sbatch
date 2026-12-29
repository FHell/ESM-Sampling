#!/bin/bash
# 27 §27.13. sbatch --array=1-2 theory/scripts/check_centre_levels.sbatch     40 nodes daily, both runs of H67
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-theory-lev --ntasks=1 --cpus-per-task=32 --mem=30G --time=1:30:00 --exclude=csp14c10,csp14c08,csp14c11,csp14c06,csp14c12,csp14c15,csp14c16 --output=/p/tmp/hellmann/esm/theory/levels_%a.txt
R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1
exec julia --startup-file=no --project=. -t 32 theory/scripts/check_centre_levels.jl $R/E68/free_n40_t24.jls $(ls $R/H67/*_$i/K_*.jls) /p/tmp/hellmann/esm/theory/level_$i levels=0.5,1,2,4,8,16,32 first=701 every=46 most=50
