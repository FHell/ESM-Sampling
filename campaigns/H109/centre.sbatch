#!/bin/bash
# H109: from the first centre (card.sbatch) to what the 224 solves for the widths need: the fixed data with the record's blocks, the curvature's file, what every capacity earns at the centre, the first 64 vectors. CPU.
#   sbatch campaigns/H109/centre.sbatch
#SBATCH --partition=priority --qos=standby --account=icone --requeue --exclude=csp14c08 --job-name=h109-centre --ntasks=1 --cpus-per-task=32 --mem=600G --time=6:00:00 --output=/p/tmp/hellmann/esm/runs/H109/centre.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=$R/H109; W=$D/widths; mkdir -p $W; git log --oneline -1 | cat; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; J="julia --startup-file=no --project=. -t 32"
[ -f $D/start/K_E68.jls ] || $J campaigns/H109/tol.jl $D/K_E68.jls $D/start/K_E68.jls 0.03
[ -f $D/fixed.jls ] || $J barrier/gpu/scripts/prepare_steps.jl $D/start/K_E68.jls $D/fixed.jls zones=2 near=$D/near.jls
[ -f $W/data.jls ] || $J barrier/gpu/scripts/prepare_curvature.jl record $D/fixed.jls $D/start/K_E68.jls $W/data.jls
[ -f $W/net.f64 ] || $J theory/scripts/check_centre_prices.jl $R/H91/input/free_all_t1.jls 809.8461538461538 $D/start/K_E68.jls $W/net.f64
$J -e 'using Serialization; d = deserialize(ARGS[1]); open(io -> write(io, Int64(length(d.c)), Int64(0), d.own, d.c, d.lo, d.hi, d.cost), ARGS[2], "w"); open(io -> foreach(x -> println(io, x), d.names), ARGS[2] * ".txt", "w")' $W/data.jls $W/head
OPENBLAS_NUM_THREADS=32 /p/projects/coen/esm/env/venv/bin/python -I theory/scripts/check_large_law.py $W/head $W/net.f64 $W/law.f64 r=4.8763e-5 beta=0.03239384615384615 wide=25 few=64+160 ask=$W/V1
