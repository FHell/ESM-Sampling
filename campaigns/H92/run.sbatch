#!/bin/bash
# H92 on the CPU: one call of barrier/gpu/scripts/correct.jl.     sbatch campaigns/H92/run.sbatch FIXED.jls MARKS.jls OUT.jls [options]
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=h92 --ntasks=1 --cpus-per-task=32 --mem=64G --time=4:00:00 --exclude=csp14c08
#SBATCH --chdir=/p/projects/coen/esm/ESM-Sampling --output=/p/tmp/hellmann/esm/runs/H92/%x-%j.out
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1
exec julia --startup-file=no --project=. -t 32 barrier/gpu/scripts/correct.jl "$@"
