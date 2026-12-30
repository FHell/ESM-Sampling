#!/bin/bash
# 34 §34.12. sbatch --array=1-6 theory/scripts/check_early_end.sbatch: 1, 2: 40 nodes hourly; 3, 4: 256 nodes daily; 5, 6: 1 730 nodes daily
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-theory-early --ntasks=1 --cpus-per-task=32 --mem=120G --time=1:30:00 --exclude=csp14c10,csp14c08,csp14c11,csp14c06,csp14c12,csp14c15,csp14c16 --output=/p/tmp/hellmann/esm/theory/early_%a.txt
R=/p/tmp/hellmann/esm/runs; I=/p/projects/coen/esm/campaigns/H58/data; Z=0.02
A="$I/free_256_t24.jls $(ls $R/H86/*_1/K_*.jls | head -1) 20.9"; B="$R/H69/input/free_40_t1.jls $R/H108/run/K_big.jls 95.28"; C="$I/free_all_t24.jls /p/tmp/hellmann/esm/theory/pred_1730.jls 127"
O=("" "$B 1302 5" "$B 1420 5" "$A 1102 6" "$A 901 6" "$C 500 4" "$C 813 4")
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; exec julia --startup-file=no --project=. -t 32 theory/scripts/check_early_end.jl ${O[$SLURM_ARRAY_TASK_ID]} 16 $Z
