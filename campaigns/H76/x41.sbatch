#!/bin/bash
# X41, paired test (theory/NEXT_EXPERIMENTS.md, rule fixed before the data): every round solved without and with a start from f at the stop (`anew` in cg.jl, at most 5) from the same state, both with the fixed threshold of tiny. Even tasks: the chain goes on with the option; odd: without.
#   sbatch --array=0-3 campaigns/H76/x41.sbatch        0-1: (b) 1 730 nodes daily, from the end of H70, 150 rounds each, split=off; 2-3: (a) 40 nodes hourly, from the state before round 191 of start A of H71 (campaigns/H76/state.jl), 50 rounds each, split=on
# from a checkout that stays as it is
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-x41 --ntasks=1 --cpus-per-task=32 --mem=120G --time=4:00:00 --output=/p/tmp/hellmann/esm/runs/X41/%a.txt
W=/p/tmp/hellmann/esm/runs/X41; i=$SLURM_ARRAY_TASK_ID; F=(on off on off); N=(150 150 50 50); Z=(off off on on)
B=/p/projects/coen/esm/campaigns/H60/data/all_t24.jls; A=/p/tmp/hellmann/esm/runs/H69/input/fixed_40_t1.jls; P=($B $B $A $A); S=(/p/tmp/hellmann/esm/runs/X38/state_b.jls /p/tmp/hellmann/esm/runs/X38/state_b.jls $W/state_a.jls $W/state_a.jls)
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; lscpu | grep "Model name"; git log --oneline -1 | cat; mkdir -p $W/dump_$i
exec julia --startup-file=no --project=. -t 32 barrier/scripts/pair_split.jl ${P[$i]} ${S[$i]} record ${N[$i]} way=anew split=${Z[$i]} follow=${F[$i]} seed=$((421 + i)) tiny=on zones=16 dump=$W/dump_$i
