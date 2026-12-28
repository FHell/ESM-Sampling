#!/bin/bash
# Both solvers for the same rounds, on one node: sbatch barrier/scripts/pair_levels.sbatch PROBLEM.jls RECORD.jls ROUNDS options... (pair_levels.jl; from the repository root). Longer runs: --time=..., more cores: --cpus-per-task=...
#SBATCH --account=icone
#SBATCH --partition=priority
#SBATCH --qos=standby
#SBATCH --requeue
#SBATCH --job-name=e80-pair
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --chdir=/p/projects/coen/esm/ESM-Sampling
#SBATCH --output=/p/tmp/hellmann/esm/runs/E80/%x-%j.out
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia
exec julia --startup-file=no --project=. -t $SLURM_CPUS_PER_TASK barrier/scripts/pair_levels.jl "$@"
