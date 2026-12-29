#!/bin/bash
# H95: the start records with alpha = 0.93 (start.jl) and the fixed data for the card. Some 3 minutes.   sbatch campaigns/H95/prepare.sbatch
#SBATCH --partition=priority --qos=standby --account=icone --requeue --exclude=csp14c08 --job-name=h95-prep --ntasks=1 --cpus-per-task=16 --mem=80G --time=1:00:00 --output=/p/tmp/hellmann/esm/runs/H95/prepare.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; git log --oneline -1 | cat; J="julia --startup-file=no --project=."
$J campaigns/H95/start.jl $R/H93/start $R/H95/start 0.93
for s in A B; do $J -t 8 barrier/gpu/scripts/prepare.jl $R/H69/input/fixed_40_t1.jls $(ls $R/H95/start/C_${s}_k42_np1_s1netG0.93*P0_n40_t1.jls) $R/H95/start/$s.fixed.jls & p[${#p[@]}]=$!; done; for q in ${p[@]}; do wait $q; done
