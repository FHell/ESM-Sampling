#!/bin/bash
# H93: the start records with k = 42 (start.jl) and the fixed data for the card. Some 3 minutes.   sbatch campaigns/H93/prepare.sbatch
#SBATCH --partition=priority --qos=standby --account=icone --requeue --exclude=csp14c08 --job-name=h93-prep --ntasks=1 --cpus-per-task=16 --mem=80G --time=1:00:00 --output=/p/tmp/hellmann/esm/runs/H93/prepare.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; git log --oneline -1 | cat; J="julia --startup-file=no --project=."
$J campaigns/H93/start.jl $R/H88/start $R/H93/start 42
for s in A B; do $J -t 8 barrier/gpu/scripts/prepare.jl $R/H69/input/fixed_40_t1.jls $(ls $R/H93/start/C_${s}_k42_*P0_n40_t1.jls) $R/H93/start/$s.fixed.jls & p[${#p[@]}]=$!; done; for q in ${p[@]}; do wait $q; done
