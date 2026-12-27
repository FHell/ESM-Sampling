#!/bin/bash
# 31 §31.39: check_crowding_blocks.jl, daily steps: 0, 1: 40 nodes, starts A, B; 2, 3: 256 nodes; 4: 1 730 nodes (start A only).   sbatch --array=0-4 theory/scripts/check_crowding_blocks.sbatch   from the repository root
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-theory-st --ntasks=1 --cpus-per-task=16 --mem=60G --time=2:00:00 --output=/p/tmp/hellmann/esm/theory/blocks2_%a.txt
C=/p/projects/coen/esm/campaigns; R=/p/tmp/hellmann/esm/runs; F() { echo $R/$1/snapshot_C_*.states.f32; }
O=("$C/H58/data/fixed_40_t24.jls $(F H60/H60-n40_t24-4160254_1)" "$C/H58/data/fixed_40_t24.jls $(F H60/H60-n40_t24-4160256_3)" "$C/H58/data/fixed_256_t24.jls $(F H60/H60-n256_t24-4160255_2)" "$C/H58/data/fixed_256_t24.jls $(F H60/H60-n256_t24-4160257_4)"
   "$C/H61/data/fixed_all_t24.jls $(F H61/H61-t24-4160385_2)")
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; echo "${O[$SLURM_ARRAY_TASK_ID]}"
exec julia --startup-file=no --project=. -t 16 theory/scripts/check_crowding_blocks.jl ${O[$SLURM_ARRAY_TASK_ID]}
