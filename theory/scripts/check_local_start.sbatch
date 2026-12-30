#!/bin/bash
# 34 §34.8. sbatch --array=1-7 theory/scripts/check_local_start.sbatch     1, 2: 256 nodes daily; 3, 4: 40 nodes hourly (H108); 5 to 7: 1 730 nodes daily (a copy of H102's record)
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-theory-local --ntasks=1 --cpus-per-task=32 --mem=120G --time=1:00:00 --exclude=csp14c10,csp14c08,csp14c11,csp14c06,csp14c12,csp14c15,csp14c16 --output=/p/tmp/hellmann/esm/theory/local_start_%a.txt
R=/p/tmp/hellmann/esm/runs; I=/p/projects/coen/esm/campaigns/H58/data
A="$I/free_256_t24.jls $(ls $R/H86/*_1/K_*.jls | head -1) 20.9"; B="$R/H69/input/free_40_t1.jls $R/H108/run/K_big.jls 95.28"; C="$I/free_all_t24.jls /p/tmp/hellmann/esm/theory/pred_1730.jls 127"
O=("" "$A 701 4" "$A 1101 4" "$B 1301 3" "$B 1401 3" "$C 500 2" "$C 650 2" "$C 0 2")
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; exec julia --startup-file=no --project=. -t 32 theory/scripts/check_local_start.jl ${O[$SLURM_ARRAY_TASK_ID]}
