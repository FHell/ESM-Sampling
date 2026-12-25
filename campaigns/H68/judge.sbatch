#!/bin/bash
# X34 judged: relaxation of the levels of the stores (check_crowding.jl stores, in kept states: every 2nd round) and the capacity scores (scores_c.jl, tau=ends and lag), one task per arm.
#   sbatch --array=0 campaigns/H68/judge.sbatch           from the repository root; 0: without skipping, 1: with thin=5 kw=50
# A (centre) and B (tilted centre) have different names, so links under one name.
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-h68j --ntasks=1 --cpus-per-task=16 --mem=150G --time=4:00:00
#SBATCH --output=/p/tmp/hellmann/esm/runs/H68/judge_%a.log
R=/p/tmp/hellmann/esm/runs/H68; i=$SLURM_ARRAY_TASK_ID; Z=("" Z5); S=$R/scores_$i; P=/p/tmp/hellmann/esm/runs/E76/x34/fixed_40_t3.jls; mkdir -p $S/data; ln -sfn $P $S/data/n40_t3.jls
for p in C_ snapshot_C_; do for s in A B; do for f in $R/H68-t3-416117[67]_*/${p}${s}_*W0.35n*; do case $(basename $f) in *Z5*) [ $i = 1 ] || continue;; *) [ $i = 0 ] || continue;; esac; ln -sf $f $S/$(basename $f | sed 's/W0.35n\(ap\)\?//'); done; done; done; ls -l $S
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; J="julia --startup-file=no --project=."
$J -t 6 theory/scripts/check_crowding.jl stores $P $S/snapshot_C_A_*.f32 $S/snapshot_C_B_*.f32 > $S/stores.txt 2>&1 &
for t in ends lag; do $J -t 5 barrier/scripts/scores_c.jl $S n40_t3 data=$S/data every=2 window=5 list=1 tau=$t > $S/scores_$t.txt 2>&1 & done
wait
