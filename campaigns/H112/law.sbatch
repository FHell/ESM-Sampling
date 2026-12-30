#!/bin/bash
# H112: beside and after again.sbatch. STAGE=net: what every capacity earns at the centre. STAGE=law: the law and its widths from the 224 products, the file for direction=. CPU.
#   sbatch --export=ALL,STAGE=net|law,DIR=… campaigns/H112/law.sbatch
#SBATCH --partition=priority --qos=standby --account=icone --requeue --exclude=csp14c08 --job-name=h112-law --ntasks=1 --cpus-per-task=32 --mem=600G --time=3:00:00 --output=/p/tmp/hellmann/esm/runs/H112/again/%x_%j.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=${DIR:?}; git log --oneline -1 | cat; echo "$STAGE $D"; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; J="julia --startup-file=no --project=. -t 32"
[ $STAGE != net ] || $J theory/scripts/check_centre_prices.jl $R/H91/input/free_all_t1.jls 809.8461538461538 $D/start.jls $D/net.f64
[ $STAGE != law ] || { OPENBLAS_NUM_THREADS=32 /p/projects/coen/esm/env/venv/bin/python -I theory/scripts/check_large_law.py $D/head $D/net.f64 $D/law.f64 r=4.8763e-5 beta=0.03239384615384615 wide=25 few=64+160 got=$D/Y1,$D/Y2 m=1,3 eps=.1,.15; bash $R/perf/j.sh 4 $PWD/theory/scripts/make_direction.jl $D/law.f64 $D/start.jls $D/direction.jls m=1 wide=25; }
