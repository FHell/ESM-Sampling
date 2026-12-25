#!/bin/bash
# The check after start A of H68 (theory/NEXT_EXPERIMENTS.md, end of X34): 300 rounds from the last state of the arm with skipping, on the merged code of main.
#   sbatch --array=0-1 campaigns/H68/thin_check.sbatch        from the repository root
#SBATCH --partition=priority --qos=standby --account=icone --requeue --ntasks=1 --cpus-per-task=32 --mem=60G --time=2:00:00 --output=/p/tmp/hellmann/esm/runs/H68/thin_check/%a.txt
Z=(5 6); K=(50 72); D=/p/tmp/hellmann/esm/runs/H68/thin_check; mkdir -p $D
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1
i=$SLURM_ARRAY_TASK_ID; exec julia --startup-file=no --project=. -t 32 barrier/scripts/thin_check.jl /p/tmp/hellmann/esm/runs/E76/x34/fixed_40_t3.jls /p/tmp/hellmann/esm/runs/H68/Athin/C_*.jls 300 ${Z[$i]} ${K[$i]} dump=$D
