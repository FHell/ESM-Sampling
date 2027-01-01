#!/bin/bash
# theory/43 §43.5 (k): correctors on the eight-step cut of the 90-region network, some ten minutes a variant.   From the root of a checkout: sbatch theory/scripts/try_correctors.sbatch
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=th-corr --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=40G --time=1:00:00 --array=0-9 --output=/p/tmp/hellmann/esm/theory/correctors/slurm_%a.txt
. hpc/env.sh >/dev/null 2>&1; export ESM_REACTANT_VARIANT=cpu; esm_load_julia >/dev/null 2>&1
V=("tries=0 noise=1e-2" "tries=1 noise=1e-2" "tries=2 noise=1e-2" "tries=3 noise=1e-2" "tries=1 noise=1e-3" "tries=1 noise=0 wide=0.5" "tries=0 noise=0 bundle=1" "tries=0 noise=1e-3 bundle=1" "tries=0 noise=0 bundle=1 wide=0.6" "tries=2 noise=1e-3 bundle=1"); D=/p/projects/coen/esm/data/raw/sectors
echo "${V[$SLURM_ARRAY_TASK_ID]}"; julia --startup-file=no --project=. -t 4 theory/scripts/try_correctors.jl $D/sec90y2013_3h.nc steps=1:2920 every=365 tied=$D/sec90y2013_3h_ties.txt show=1 ${V[$SLURM_ARRAY_TASK_ID]}
