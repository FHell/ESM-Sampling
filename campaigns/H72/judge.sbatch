#!/bin/bash
# The hourly runs judged, as campaigns/H69/judge.sbatch: levels of the stores (check_crowding.jl) and capacity scores (tau=ends and lag).
#   sbatch --array=71,72 campaigns/H72/judge.sbatch           from the repository root, each when both starts are complete; 71: without skipping (H71), 72: thin=6 kw=72 (H72)
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-h72j --ntasks=1 --cpus-per-task=16 --mem=250G --time=8:00:00
#SBATCH --output=/p/tmp/hellmann/esm/runs/H72/judge_%a.log
R=/p/tmp/hellmann/esm/runs; H=H$SLURM_ARRAY_TASK_ID; S=$R/$H/scores; n=n40_t1; P=$R/H69/input/fixed_40_t1.jls; mkdir -p $S/data; ln -sfn $P $S/data/$n.jls
for p in C_ snapshot_C_; do for s in A B; do for f in $R/$H/$H-t1-*/${p}${s}_*W0.35n*_$n.*; do [ -e $f ] && ln -sf $f $S/$(basename $f | sed 's/W0.35n\(ap\)\?//'); done; done; done; ls -l $S
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; J="julia --startup-file=no --project=."
$J -t 6 theory/scripts/check_crowding.jl stores $P $S/snapshot_C_A_*.f32 $S/snapshot_C_B_*.f32 > $S/stores.txt 2>&1 &
for t in ends lag; do $J -t 5 barrier/scripts/scores_c.jl $S $n data=$S/data every=2 window=5 list=1 tau=$t > $S/scores_$t.txt 2>&1 & done
wait
