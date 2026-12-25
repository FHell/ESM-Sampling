#!/bin/bash
# X36, second test (theory/NEXT_EXPERIMENTS.md, rule fixed before the data): 150 rounds at 1 730 nodes solved both ways, 0: the chain goes on with the option, 1: without.
#   sbatch --array=0-1 campaigns/H68/x36_test2.sbatch        from a checkout that stays as it is
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-x36 --ntasks=1 --cpus-per-task=57 --mem=120G --time=3:00:00 --output=/p/tmp/hellmann/esm/runs/X36/test2/%a.txt
X=/p/tmp/hellmann/esm/runs/X36; i=$SLURM_ARRAY_TASK_ID; F=(on off); N=(361 362); source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; lscpu | grep "Model name"; git log --oneline -1 | cat
exec julia --startup-file=no --project=. -t 57 barrier/scripts/pair_tiny.jl /p/projects/coen/esm/campaigns/H60/data/all_t24.jls $X/test2/state.jls /p/tmp/hellmann/esm/runs/perf/blocks_fixed_all_t24.jls_256.jls 150 follow=${F[$i]} seed=${N[$i]} dump=$X/test2
