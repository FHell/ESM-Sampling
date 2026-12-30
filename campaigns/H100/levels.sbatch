#!/bin/bash
# H100: the levels of the stores in both chains (second goal), all states in memory: some 230 GB and the problem (levels.jl).
#   sbatch $CLONE/campaigns/H100/levels.sbatch       from the root of the pinned code of H100, after the chains
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=h100-levels --ntasks=1 --cpus-per-task=32 --mem=600G --time=12:00:00 --exclude=csp14c08 --output=/p/tmp/hellmann/esm/runs/H100/levels.txt
R=/p/tmp/hellmann/esm/runs; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1
julia --startup-file=no --project=. --heap-size-hint=450G -t 32 /p/projects/coen/esm/ESM-Sampling/campaigns/H100/levels.jl stores $R/H91/input/fixed_all_t1.jls $R/H98/A/snapshot_C_A_*_all_t1.states.f32 $R/H100/B/snapshot_C_B_*_all_t1.states.f32
