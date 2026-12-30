#!/bin/bash
# H109 (X62 (b), theory/NEXT_EXPERIMENTS.md): the full grid hourly with free capacities, from the hourly centre of H91 at the capacities of the 3-hour system: the record before its first centre and the fixed data for the card. CPU.
#   sbatch campaigns/H109/start.sbatch       from the root of the pinned code; then card.sbatch
# r: 8 688 capacities / (r beta) = 5.5e9 EUR, beta 0.0323938 (factor 809.846154: constant coldness, as H91).
#SBATCH --partition=priority --qos=standby --account=icone --requeue --exclude=csp14c08 --job-name=h109-start --ntasks=1 --cpus-per-task=32 --mem=600G --time=6:00:00 --output=/p/tmp/hellmann/esm/runs/H109/start.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=$R/H109; I=$R/H82/input; mkdir -p $D; git log --oneline -1 | cat; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; J="julia --startup-file=no --project=. -t 32"
[ -f $D/first.jls ] || $J barrier/gpu/scripts/prepare_first.jl E68 $D/first.jls data=$R/H91/input/free_all_t1.jls near=$I/state_step1092.jls of=$I/free_all_t3.jls centre=$R/H91/centre_z4.jls factor=809.8461538461538 r=4.8763e-5 k=49 alpha=0.85 tol=0.1 acc=5e-2 stop=0.1 calm=33 relax=8 eps=0.1 gamma=0.5 slow=0:0 seed=505 check=0 checkrounds=80
[ -f $D/near.jls ] || $J campaigns/H109/near.jl $R/H91/input/free_all_t1.jls $I/state_step1092.jls $I/free_all_t3.jls $D/near.jls
[ -f $D/fixed0.jls ] || $J barrier/gpu/scripts/prepare_steps.jl $D/first.jls $D/fixed0.jls zones=2 near=$D/near.jls
