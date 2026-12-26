#!/bin/bash
# X42, paired test (theory/NEXT_EXPERIMENTS.md, rule fixed before the data): every round solved with the ring as built and with row sums (`sums` in cg.jl) from the same state; both ways with the threshold by weight and with anew. Even tasks: the chain goes on with row sums; odd: without.
#   sbatch --array=0-3 campaigns/H77/x42.sbatch        1 730 nodes daily; 0-1: (a) from pair_on_113 of X40 (campaigns/H76/state.jl), 50 rounds each; 2-3: (b) from the end of H70, 150 rounds each
# from a checkout that stays as it is
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-x42 --ntasks=1 --cpus-per-task=32 --mem=120G --time=4:00:00 --output=/p/tmp/hellmann/esm/runs/X42/%a.txt
W=/p/tmp/hellmann/esm/runs/X42; i=$SLURM_ARRAY_TASK_ID; F=(on off on off); N=(50 50 150 150); S=($W/state_a.jls $W/state_a.jls /p/tmp/hellmann/esm/runs/X38/state_b.jls /p/tmp/hellmann/esm/runs/X38/state_b.jls)
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; lscpu | grep "Model name"; git log --oneline -1 | cat; mkdir -p $W/dump_$i
exec julia --startup-file=no --project=. -t 32 barrier/scripts/pair_split.jl /p/projects/coen/esm/campaigns/H60/data/all_t24.jls ${S[$i]} record ${N[$i]} way=sums soft=on anew=on split=off follow=${F[$i]} seed=$((441 + i)) tiny=on zones=16 dump=$W/dump_$i
