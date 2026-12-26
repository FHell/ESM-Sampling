#!/bin/bash
# X43, paired test (theory/NEXT_EXPERIMENTS.md, rule fixed before the data): every round solved with the chain of the coarse vectors as built and with row sums (`zsums` in cg.jl) from the same state; both ways with the threshold by weight, anew and row sums in the blocks. Even tasks: the chain goes on with the option; odd: without.
#   sbatch --array=0-3 campaigns/H78/x43.sbatch        0-1: (a) 40 nodes hourly from pair_off_45 of X41; 2-3: (b) 1 730 nodes daily from pair_on_113 of X40; 50 rounds each
# the states as records, once before:   campaigns/H76/state.jl runs/X41/state_a.jls runs/X41/dump_3/pair_off_45.jls runs/X43/state_h.jls        (runs/X42/state_a.jls is there from H77)
# from a checkout that stays as it is
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-x43 --ntasks=1 --cpus-per-task=32 --mem=120G --time=4:00:00 --output=/p/tmp/hellmann/esm/runs/X43/%a.txt
R=/p/tmp/hellmann/esm/runs; W=$R/X43; i=$SLURM_ARRAY_TASK_ID; F=(on off on off)
A=$R/H69/input/fixed_40_t1.jls; B=/p/projects/coen/esm/campaigns/H60/data/all_t24.jls; P=($A $A $B $B); S=($W/state_h.jls $W/state_h.jls $R/X42/state_a.jls $R/X42/state_a.jls)
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; lscpu | grep "Model name"; git log --oneline -1 | cat; mkdir -p $W/dump_$i
exec julia --startup-file=no --project=. -t 32 barrier/scripts/pair_split.jl ${P[$i]} ${S[$i]} record 50 way=zsums split=on sums=on soft=on anew=on follow=${F[$i]} seed=$((461 + i)) tiny=on zones=16 dump=$W/dump_$i
