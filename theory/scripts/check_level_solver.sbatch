#!/bin/bash
# X46: solve on the levels alone against the present one, on the state of E79; 32 cores, some minutes.
#SBATCH --account=icone
#SBATCH --partition=priority
#SBATCH --qos=standby
#SBATCH --requeue
#SBATCH --job-name=esm-theory-st
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=00:40:00
#SBATCH --chdir=/p/projects/coen/esm/ESM-Sampling
#SBATCH --output=/p/tmp/hellmann/esm/theory/level_solver-%j.out
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; R=/p/tmp/hellmann/esm/runs
exec julia --startup-file=no --project=. -t 32 theory/scripts/check_level_solver.jl $R/H74/input/fixed_256_t3.jls $R/H80/A1/C_A_k39_np1_s1netG0.85W0.35nC4K16Q64RSP0_n256_t3.jls "$@"
