#!/bin/bash
# H98: from the hourly centre of the full grid (runs/H91/centre_z4.jls) to the record and the fixed data with k = 49, alpha = 0.93, a variable for every level limit (thin=0), 2 zones. CPU only, some 45 minutes.
#   sbatch campaigns/H98/prepare.sbatch       from the root of the pinned code
#SBATCH --partition=priority --qos=standby --account=icone --requeue --exclude=csp14c08 --job-name=h98-prep --ntasks=1 --cpus-per-task=16 --mem=400G --time=6:00:00 --output=/p/tmp/hellmann/esm/runs/H98/prepare.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; P=$R/H91/input/fixed_all_t1.jls; D=$R/H98/start; mkdir -p $D; git log --oneline -1 | cat
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; J="julia --startup-file=no --project=. -t 16"; one() { ls $D/C_A_k49_*N64RSVP0_all_t1.jls 2>/dev/null || true; }
[ -n "$(one)" ] || $J barrier/gpu/scripts/start_record.jl $P $R/H91/centre_z4.jls $D 49 alpha=0.93 tol=0.03 thin=0 burn=300 keep=5 tag=_all_t1
$J barrier/gpu/scripts/prepare.jl $P $(one) $D/A.fixed.jls zones=2
