#!/bin/bash
# theory/43 §43.5 (i), X86 prediction 71: passes of a Newton step at the coldest centre of the 168 steps, capacities held, four forms of the elimination through time. No reference: length of each pass's correction.
#   sbatch theory/scripts/own_flows_168.sbatch      from the root of a checkout
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=own-flows --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=180G --time=3:00:00 --exclude=csp14c08 --open-mode=append --output=/p/tmp/hellmann/esm/theory/own_flows/y168.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; git log --oneline -1 | cat; . hpc/env.sh; export ESM_REACTANT_VARIANT=cpu; esm_load_julia
srun nice -n 19 julia --startup-file=no --project=. -t 16 theory/scripts/own_flows_real.jl /p/projects/coen/esm/ESM-Sampling/data/raw/carbon_management.nc $R/S1/y168.jls steps=1:168 every=1 tied=$R/S0/ties.txt which=3 forms=one,two,basis,basistwo digits=64 sparse=2 floor=1e-14 passes=9 reference=0
