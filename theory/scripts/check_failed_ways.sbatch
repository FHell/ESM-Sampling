#!/bin/bash
# X60. sbatch --array=1-10 theory/scripts/check_failed_ways.sbatch     the five slowest ways of each start of H102, one per job (a copy of its records, taken at submission)
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-theory-failed --ntasks=1 --cpus-per-task=32 --mem=120G --time=1:00:00 --exclude=csp14c10,csp14c08,csp14c11,csp14c06,csp14c12,csp14c15,csp14c16 --output=/p/tmp/hellmann/esm/theory/failed_ways_%a.txt
K=(K_big K_E68); i=$((SLURM_ARRAY_TASK_ID - 1)); export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1
exec julia --startup-file=no --project=. -t 32 theory/scripts/check_failed_ways.jl /p/projects/coen/esm/campaigns/H58/data/free_all_t24.jls /p/tmp/hellmann/esm/theory/ways_${K[$((i / 5))]}.jls factor=127 only=$((i % 5 + 1))
