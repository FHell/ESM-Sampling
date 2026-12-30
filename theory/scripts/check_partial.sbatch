#!/bin/bash
# 34 §34.10. sbatch --array=1-9 theory/scripts/check_partial.sbatch: every step on all coordinates, no coarse space (1 to 3: 256 nodes daily, 4 to 6: 40 nodes hourly, 7 to 9: 1 730 nodes daily)
# --array=11-16: with the coarse space and in the form of the card, blocks and coarse space added; 21-26: the same, coarse space on both sides; 31-36: as today, all renewed; 41-46: as 21-26, limits of the levels always new
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-theory-partial --ntasks=1 --cpus-per-task=32 --mem=120G --time=1:00:00 --exclude=csp14c10,csp14c08,csp14c11,csp14c06,csp14c12,csp14c15,csp14c16 --output=/p/tmp/hellmann/esm/theory/partial_%a.txt
R=/p/tmp/hellmann/esm/runs; I=/p/projects/coen/esm/campaigns/H58/data
A="$I/free_256_t24.jls $(ls $R/H86/*_1/K_*.jls | head -1) 20.9"; B="$R/H69/input/free_40_t1.jls $R/H108/run/K_big.jls 95.28"; C="$I/free_all_t24.jls /p/tmp/hellmann/esm/theory/pred_1730.jls 127"
O=("" "$A 1102 2" "$A 701 2" "$A 901 2" "$B 1302 1" "$B 1420 1" "$B 1350 1" "$C 500 1" "$C 813 1" "$C 650 1")
W=("$A 1102 2" "$A 901 2" "$B 1302 1" "$B 1420 1" "$C 500 1" "$C 813 1"); for j in 1 2 3 4 5 6; do O[$((10+j))]="${W[$((j-1))]} 3 16 card sum"; O[$((20+j))]="${W[$((j-1))]} 3 16 card both"; O[$((30+j))]="${W[$((j-1))]} 1.5 16 mixed today"; O[$((40+j))]="${W[$((j-1))]} 3,1.5 16 card both levels"; done
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; exec julia --startup-file=no --project=. -t 32 theory/scripts/check_partial.jl ${O[$SLURM_ARRAY_TASK_ID]}
