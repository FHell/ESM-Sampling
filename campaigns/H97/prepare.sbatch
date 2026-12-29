#!/bin/bash
# H97: the start records of H94 (k = 43) with alpha = 0.93 (campaigns/H95/start.jl) and the fixed data for the card. Some 3 minutes.   sbatch campaigns/H97/prepare.sbatch
#SBATCH --partition=priority --qos=standby --account=icone --requeue --exclude=csp14c08 --job-name=h97-prep --ntasks=1 --cpus-per-task=16 --mem=80G --time=1:00:00 --output=/p/tmp/hellmann/esm/runs/H97/prepare.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; git log --oneline -1 | cat; J="julia --startup-file=no --project=."
one() { D=$R/H97/start/$1; $J campaigns/H95/start.jl $R/H94/start/$1 $D 0.93; $J -t 8 barrier/gpu/scripts/prepare.jl $R/H74/input/fixed_256_t3.jls $(ls $D/C_$1_k43_np1_s1netG0.93*N128RSVP0_n256_t3.jls) $D/$1.fixed.jls; }
one A & a=$!; one B & b=$!; wait $a; wait $b
