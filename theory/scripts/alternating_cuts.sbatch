#!/bin/bash
# 38 §38.4b: turns with moved cuts on the harder systems. From the repository root: sbatch theory/scripts/alternating_cuts.sbatch       (my own standby job; CPU)
#SBATCH --job-name=altcuts
#SBATCH --partition=priority
#SBATCH --qos=standby
#SBATCH --requeue
#SBATCH --array=0-1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --exclude=csp14c10,csp14c08,csp14c11,csp14c06,csp14c12,csp14c15,csp14c16
#SBATCH --output=/p/tmp/%u/esm/theory/cut_system/%x_%a.txt
export ESM_REACTANT_VARIANT=cpu; . hpc/env.sh; esm_load_julia
A=("h40 1420" "d256 1098")
julia --startup-file=no --project=. -t 16 theory/scripts/check_alternating_cuts.jl ${A[$SLURM_ARRAY_TASK_ID]} 2,4,12 KEEP=/p/tmp/$USER/esm/theory/cut_system
