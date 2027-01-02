#!/bin/bash
# X87: short_year.jl, 16 draws at four lengths of the time step.   From the root of a checkout: sbatch --array=... theory/scripts/short_year.sbatch       0: 24 h; 1,2: 12 h; 3-6: 6 h; 7-14: 3 h
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=th-short --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=48G --time=12:00:00 --output=/p/tmp/hellmann/esm/theory/short/slurm_%a.txt
. hpc/env.sh >/dev/null 2>&1; export ESM_REACTANT_VARIANT=cpu; esm_load_julia >/dev/null 2>&1; export OPENBLAS_NUM_THREADS=1 ESM_LP_THREADS=$SLURM_CPUS_PER_TASK
V=("24 1:16" "12 1:8" "12 9:16" "6 1:4" "6 5:8" "6 9:12" "6 13:16" "3 1:2" "3 3:4" "3 5:6" "3 7:8" "3 9:10" "3 11:12" "3 13:14" "3 15:16"); set -- ${V[$SLURM_ARRAY_TASK_ID]}
julia --startup-file=no --project=. -t 4 theory/scripts/short_year.jl run dt=$1 draws=$2 out=/p/tmp/hellmann/esm/theory/short data=/p/projects/coen/esm/data/processed/model40_series.h5
