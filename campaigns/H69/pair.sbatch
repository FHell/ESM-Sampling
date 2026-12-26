#!/bin/bash
# Diagnosis of start A of the hourly run (docs/barrier_test.md, last section): 60 rounds from a copy of its record at round 297, each solved without and with the option tiny (X36). Changes nothing in the runs.
#   sbatch --array=0-1 campaigns/H69/pair.sbatch      from the root of the repository; 0: the chain goes on with the option, 1: without
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-h69p --ntasks=1 --cpus-per-task=32 --mem=100G --time=2:30:00 --output=/p/tmp/hellmann/esm/runs/H69/pair/%a.txt
W=/p/tmp/hellmann/esm/runs/H69; i=$SLURM_ARRAY_TASK_ID; F=(on off); source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1
exec julia --startup-file=no --project=. -t 32 barrier/scripts/pair_tiny.jl $W/input/fixed_40_t1.jls $W/pair/record.jls $W/pair/blocks.jls 60 follow=${F[$i]} seed=$((371 + i))
