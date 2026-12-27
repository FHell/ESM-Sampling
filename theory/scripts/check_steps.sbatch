#!/bin/bash
# 28 §28.8: check_steps.jl at 40 and 256 nodes, daily. sbatch --array=0-19 theory/scripts/check_steps.sbatch   from the repository root; 1 730 nodes daily: sbatch --array=20-21 --time=10:00:00 --mem=60G …
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-theory-st --ntasks=1 --cpus-per-task=16 --mem=40G --time=1:00:00 --output=/p/tmp/hellmann/esm/theory/steps_%a.txt
D=/p/projects/coen/esm/campaigns/H58/data; S="$D/free_40_t24.jls 3.97"; L="$D/free_256_t24.jls 20.9"
O=("$S now" "$S 0,0,0.95,best" "$S 0,3,0.95" "$S 0,3,0.95,best" "$L now" "$L 0,0,0.95" "$L 0,3,0.95" "$L 0,3,0.95,best"
   "$S start=0.5,0.1 now" "$S 0,3,0.95,fit" "$S start=0.5,0.1 0,3,0.95,fit" "$S start=0.5,0.1 0,6,0.95,fit" "$L start=0.5,0.1 now" "$L 0,3,0.95,fit" "$L start=0.5,0.1 0,3,0.95,fit" "$L start=0.5,0.1 0,6,0.95,fit"
   "$L start=0.5,0.1 0,6,0.95,fit,15" "$L start=0.5,0.1 0,3,0.95,fit,15" "$L 0,6,0.95,fit,15" "$L start=0.5,0.1 0,6,0.95,fit,25"
   "$D/free_all_t24.jls 127 now" "$D/free_all_t24.jls 127 start=0.5,0.1 0,3,0.95,fit,25")
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; echo "${O[$SLURM_ARRAY_TASK_ID]}"
exec julia --startup-file=no --project=. -t 16 theory/scripts/check_steps.jl ${O[$SLURM_ARRAY_TASK_ID]}
