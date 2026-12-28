#!/bin/bash
# H91, trial at hourly steps: from the centre on the card (runs/H91/centre_z4.jls, scripts/search.jl zones=4) to a record and the fixed data with 2 zones. CPU only.
#   sbatch campaigns/H91/prepare.sbatch       from the repository root
#SBATCH --partition=priority --qos=standby --account=icone --requeue --exclude=csp14c08 --job-name=h91-prep --ntasks=1 --cpus-per-task=16 --mem=400G --time=6:00:00 --output=/p/tmp/hellmann/esm/runs/H91/prepare.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs/H91; P=$R/input/fixed_all_t1.jls; mkdir -p $R/start; git log --oneline -1 | cat
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; J="julia --startup-file=no --project=. -t 16"; one() { ls $R/start/C_A_k45_*N64RSVP0_all_t1.jls 2>/dev/null || true; }
[ -n "$(one)" ] || $J barrier/gpu/scripts/start_record.jl $P $R/centre_z4.jls $R/start 45 tol=0.03 thin=6 kw=72 burn=300 keep=5 tag=_all_t1
$J barrier/gpu/scripts/prepare.jl $P $(one) $R/start/A.fixed.jls zones=2
