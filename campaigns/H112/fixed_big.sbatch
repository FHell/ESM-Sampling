#!/bin/bash
# H112: the fixed data of the second start with the blocks of its record, after card_big.sbatch; as in H109's centre.sbatch. CPU.
#   sbatch campaigns/H112/fixed_big.sbatch
#SBATCH --partition=priority --qos=standby --account=icone --requeue --exclude=csp14c08 --job-name=h112-fixed --ntasks=1 --cpus-per-task=32 --mem=600G --time=3:00:00 --output=/p/tmp/hellmann/esm/runs/H112/fixed_big.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=$R/H112/big; git log --oneline -1 | cat; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia
[ -f $D/fixed.jls ] || { julia --startup-file=no --project=. -t 32 barrier/gpu/scripts/prepare_steps.jl $D/K_big.jls $D/fixed.new zones=2 near=$R/H109/near.jls; mv $D/fixed.new $D/fixed.jls; }
