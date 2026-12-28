#!/bin/bash
# CPU side of the GPU code on 32 threads: sbatch [--export=ALL,SCRIPT=rounds.jl] barrier/gpu/export.sbatch PROBLEM RECORD OUT [options]   (scripts/export.jl if no SCRIPT is given)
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
exec julia --startup-file=no --project=. -t 32 barrier/gpu/scripts/${SCRIPT:-export.jl} "$@"
