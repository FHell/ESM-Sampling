#!/bin/bash
# X38, paired test (theory/NEXT_EXPERIMENTS.md, rule fixed before the data): every round solved without and with the option split from the same state. Even tasks: the chain goes on with the option; odd: without.
#   sbatch --array=0-1 campaigns/H73/x38.sbatch        (b) 1 730 nodes daily, from the end of H70, 100 rounds each
#   sbatch --array=2-3 campaigns/H73/x38.sbatch        (a) 40 nodes hourly, from a state of start A of H71, 50 rounds each
# from a checkout that stays as it is
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-x38 --ntasks=1 --cpus-per-task=32 --mem=120G --time=4:00:00 --output=/p/tmp/hellmann/esm/runs/X38/%a.txt
W=/p/tmp/hellmann/esm/runs/X38; i=$SLURM_ARRAY_TASK_ID; F=(on off on off); N=(100 100 50 50); S=(b b a a)
P=(/p/projects/coen/esm/campaigns/H60/data/all_t24.jls /p/projects/coen/esm/campaigns/H60/data/all_t24.jls /p/tmp/hellmann/esm/runs/H69/input/fixed_40_t1.jls /p/tmp/hellmann/esm/runs/H69/input/fixed_40_t1.jls)
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; lscpu | grep "Model name"; git log --oneline -1 | cat; mkdir -p $W/dump_$i
exec julia --startup-file=no --project=. -t 32 barrier/scripts/pair_split.jl ${P[$i]} $W/state_${S[$i]}.jls record ${N[$i]} follow=${F[$i]} seed=$((381 + i)) tiny=on zones=16 dump=$W/dump_$i
