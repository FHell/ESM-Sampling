#!/bin/bash
# The search for the centre with and without the coarse space of its solves (search_test.jl), 32 threads on 32 cores, the two ways one after the other on one node.
#   sbatch --array=1-4 barrier/scripts/search_test.sbatch        from the root of the clone
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-search --ntasks=1 --cpus-per-task=32 --mem=200G --time=8:00:00 --output=/p/tmp/hellmann/esm/runs/X49/search_%a.txt
#SBATCH --exclude=csp14c08
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; R=/p/tmp/hellmann/esm/runs; C=/p/projects/coen/esm/campaigns
J="julia --startup-file=no --project=. -t 32 barrier/scripts/search_test.jl"
case $SLURM_ARRAY_TASK_ID in
1) exec $J $C/H58/data/fixed_256_t24.jls ways=16,0;;
2) exec $J $R/H69/input/fixed_40_t1.jls ways=4,0;;
3) exec $J $R/H74/input/fixed_256_t3.jls ways=16,0;;
4) exec $J $C/H60/data/all_t24.jls ways=16,64,0;;
esac
