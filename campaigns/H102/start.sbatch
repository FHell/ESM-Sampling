#!/bin/bash
# H102: the two starts with the run's settings and the fixed data for the card. CPU, some minutes each.
#   sbatch --array=1-2 campaigns/H102/start.sbatch       from the root of the pinned code
#SBATCH --partition=priority --qos=standby --account=icone --requeue --exclude=csp14c08 --job-name=h102-start --ntasks=1 --cpus-per-task=32 --mem=100G --time=2:00:00 --output=/p/tmp/hellmann/esm/runs/H102/start_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; F=$(echo K_E68_e0.1_s1 K_big_e0.1_s2 | cut -d' ' -f$i); O=$(echo K_E68 K_big | cut -d' ' -f$i); D=$R/H102/start$i; mkdir -p $D; git log --oneline -1 | cat; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; J="julia --startup-file=no --project=. -t 32"
$J campaigns/H102/start.jl $R/G5/start1730/$F.jls $D/$O.jls $((i * 101 + 202))
$J barrier/gpu/scripts/prepare_steps.jl $D/$O.jls $D/fixed.jls zones=64
