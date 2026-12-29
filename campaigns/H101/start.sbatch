#!/bin/bash
# H101: the two starts (centre, blocks, first force) and the fixed data for the card, as H86 but eps 0.15, calm 9, stop 0.1. CPU, some minutes each.
#   sbatch --array=1-2 campaigns/H101/start.sbatch       from the root of the pinned code
#SBATCH --partition=priority --qos=standby --account=icone --requeue --exclude=csp14c08 --job-name=h101-start --ntasks=1 --cpus-per-task=32 --mem=60G --time=2:00:00 --output=/p/tmp/hellmann/esm/runs/H101/start_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; s=$(echo E68 big | cut -d' ' -f$i); D=$R/H101/start$i; mkdir -p $D; git log --oneline -1 | cat; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; J="julia --startup-file=no --project=. -t 32"
$J barrier/scripts/capacity_steps.jl $s 0 data=/p/projects/coen/esm/campaigns/H58/data/free_256_t24.jls near=$R/E76/h58/near_n256_T365_b20.9.jls factor=20.9 r=2.93e-4 k=35 coordinate=mixed direction=$R/E74/size256/direction_256_net.jls learn=0 gamma=0.5 eps=0.15 calm=9 relax=3 stop=0.1 acc=5e-2 slow=100:0.05 seed=$i dir=$D
$J barrier/gpu/scripts/prepare_steps.jl $D/K_${s}_e0.15_s$i.jls $D/fixed.jls
