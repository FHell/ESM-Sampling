#!/bin/bash
# The input of the GPU code and the CPU's answers and times for the same state (scripts/export.jl): sbatch barrier/gpu/export.sbatch PROBLEM RECORD OUT [options]
#SBATCH --account=icone
#SBATCH --partition=priority
#SBATCH --qos=standby
#SBATCH --job-name=e81-export
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --chdir=/p/projects/coen/esm/ESM-Sampling
#SBATCH --output=/p/tmp/hellmann/esm/runs/E81/%x-%j.out
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia
exec julia --startup-file=no --project=. -t 32 barrier/gpu/scripts/export.jl "$@"
