#!/bin/bash
# X40, paired test (theory/NEXT_EXPERIMENTS.md, rule fixed before the data): every round solved with the threshold of tiny as it was and by weight (`soft` in cg.jl) from the same state. Even tasks: the chain goes on with the new one; odd: with the old one.
#   sbatch --array=0-1 campaigns/H75/x40.sbatch        (b) 1 730 nodes daily, from the end of H70, 150 rounds each, split=off
#   sbatch --array=2-3 campaigns/H75/x40.sbatch        (a) 40 nodes hourly, from the state before round 191 of start A of H71 (runs/X41/state_a.jls), 50 rounds each, split=on, both ways with anew=on (X41, taken before)
# from a checkout that stays as it is
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-x40 --ntasks=1 --cpus-per-task=32 --mem=120G --time=4:00:00 --output=/p/tmp/hellmann/esm/runs/X40/%a.txt
W=/p/tmp/hellmann/esm/runs/X40; i=$SLURM_ARRAY_TASK_ID; F=(on off on off); N=(150 150 50 50); Z=(off off on on); Y=(off off on on)
S=(/p/tmp/hellmann/esm/runs/X38/state_b.jls /p/tmp/hellmann/esm/runs/X38/state_b.jls /p/tmp/hellmann/esm/runs/X41/state_a.jls /p/tmp/hellmann/esm/runs/X41/state_a.jls); B=/p/projects/coen/esm/campaigns/H60/data/all_t24.jls; A=/p/tmp/hellmann/esm/runs/H69/input/fixed_40_t1.jls; P=($B $B $A $A)
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; lscpu | grep "Model name"; git log --oneline -1 | cat; mkdir -p $W/dump_$i
exec julia --startup-file=no --project=. -t 32 barrier/scripts/pair_split.jl ${P[$i]} ${S[$i]} record ${N[$i]} way=weight split=${Z[$i]} anew=${Y[$i]} follow=${F[$i]} seed=$((401 + i)) tiny=on zones=16 dump=$W/dump_$i
