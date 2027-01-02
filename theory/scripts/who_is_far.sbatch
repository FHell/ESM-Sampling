#!/bin/bash
# theory/43 §43.5 (k): sbatch --export=ALL,STEPS=1:2920,STATES="a b" theory/scripts/who_is_far.sbatch      from the root of a checkout; a year needs some 150 GB
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=th-far --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=180G --time=2:00:00 --output=/p/tmp/hellmann/esm/theory/correctors/far_%j.txt
. hpc/env.sh >/dev/null 2>&1; export ESM_REACTANT_VARIANT=cpu; esm_load_julia >/dev/null 2>&1; D=/p/projects/coen/esm/data/raw/sectors
julia --startup-file=no --project=. -t 8 theory/scripts/who_is_far.jl $D/sec90y2013_3h.nc $D/sec90y2013_3h_ties.txt steps=$STEPS $STATES
