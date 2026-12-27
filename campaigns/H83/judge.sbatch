#!/bin/bash
# X39c judged: 256 nodes x 3 hours with thin=6 kw=72, starts A and B of H83; capacity scores with tau=ends (decides) and lag, the 90 % quantile over all scores and without the batteries; levels of the stores (check_crowding.jl, kept states of 5 rounds).
# Rule (theory/NEXT_EXPERIMENTS.md, X39c, before the data): hydrogen levels, median of the slowest direction, at most 75 rounds (15.1 kept states; 2.7 to 3.3 times faster than 226: undecided); 90 % quantile (ends) x ratio of the
# seconds per round (time.sbatch) at most 35.1; the starts agree (at most 1 % of the scores beyond 3 errors, none beyond 5, no contrast beyond 3).
#   sbatch campaigns/H83/judge.sbatch           from the repository root, when both starts are complete
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-h83j --ntasks=1 --cpus-per-task=16 --mem=250G --time=8:00:00
#SBATCH --output=/p/tmp/hellmann/esm/runs/H83/judge.log
R=/p/tmp/hellmann/esm/runs; S=$R/H83/scores; n=n256_t3; P=$R/H74/input/fixed_256_t3.jls; mkdir -p $S/data; ln -sfn $P $S/data/$n.jls
for p in C_ snapshot_C_; do for s in A B; do for f in $R/H83/H83-t3-*/${p}${s}_*W0.35n*_$n.*; do [ -e $f ] && ln -sf $f $S/$(basename $f | sed 's/W0.35n\(ap\)\?//'); done; done; done; ls -l $S
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; J="julia --startup-file=no --project=."
$J -t 6 theory/scripts/check_crowding.jl stores $P $S/snapshot_C_A_*.f32 $S/snapshot_C_B_*.f32 > $S/stores.txt 2>&1 &
# one after the other: the first writes the cache of the scores
for t in ends lag; do $J -t 10 barrier/scripts/scores_c.jl $S $n data=$S/data every=5 window=5 list=1 without=battery tau=$t > $S/scores_$t.txt 2>&1; done
$J -t 1 barrier/scripts/refusals.jl $S/C_A_*.jls $S/C_B_*.jls > $S/refusals.txt 2>&1
wait
