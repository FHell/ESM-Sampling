#!/bin/bash
# 38 §38.4a: passes of a linear solve over linked pieces, on the harder systems. From the repository root: sbatch theory/scripts/cut_system.sbatch       (my own standby job; CPU)
#SBATCH --job-name=cutsys
#SBATCH --partition=priority
#SBATCH --qos=standby
#SBATCH --requeue
#SBATCH --array=0-4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --exclude=csp14c10,csp14c08,csp14c11,csp14c06,csp14c12,csp14c15,csp14c16
#SBATCH --output=/p/tmp/%u/esm/theory/cut_system/%x_%a.txt
export ESM_REACTANT_VARIANT=cpu; . hpc/env.sh; esm_load_julia
A=("h40 1420 2,4" "h40 1420 12,52" "d256 1098 2,4" "d256 1098 12" "d40 1005 2,52")
julia --startup-file=no --project=. -t 16 theory/scripts/check_cut_system.jl ${A[$SLURM_ARRAY_TASK_ID]} OLD=20 short
