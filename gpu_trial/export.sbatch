#!/bin/bash
# The input of the GPU trial and the CPU's times for the same state (export.jl), 32 cores.
#SBATCH --account=icone
#SBATCH --partition=priority
#SBATCH --qos=standby
#SBATCH --requeue
#SBATCH --job-name=e79-export
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --chdir=/p/projects/coen/esm/ESM-Sampling
#SBATCH --output=/p/tmp/hellmann/esm/runs/E79/%x-%j.out
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; R=/p/tmp/hellmann/esm/runs
exec julia --startup-file=no --project=. -t 32 gpu_trial/export.jl $R/H74/input/fixed_256_t3.jls $R/H80/A1/C_A_k39_np1_s1netG0.85W0.35nC4K16Q64RSP0_n256_t3.jls $R/E79/fixed_256_t3.jls zones=64 blocks=new
