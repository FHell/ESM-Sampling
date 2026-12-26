#!/bin/bash
# X34 next runs judged, as campaigns/H68/judge.sbatch: relaxation of the levels of the stores (kept states: every 2nd round) and the capacity scores (tau=ends and lag).
#   sbatch --array=6 campaigns/H69/judge.sbatch           from the repository root; 6: 3 hours with thin=6 kw=72 (lines 3, 4; compared with runs/H68/scores_0); 1: hourly (lines 5, 6)
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-h69j --ntasks=1 --cpus-per-task=16 --mem=250G --time=8:00:00
#SBATCH --output=/p/tmp/hellmann/esm/runs/H69/judge_%a.log
R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; S=$R/H69/scores_$i; mkdir -p $S/data
if [ $i = 6 ]; then n=n40_t3; P=$R/E76/x34/fixed_40_t3.jls; else n=n40_t1; P=$R/H69/input/fixed_40_t1.jls; fi; ln -sfn $P $S/data/$n.jls
for p in C_ snapshot_C_; do for s in A B; do for f in $R/H69/H69-t*/${p}${s}_*W0.35n*_$n.*; do [ -e $f ] && ln -sf $f $S/$(basename $f | sed 's/W0.35n\(ap\)\?//'); done; done; done; ls -l $S
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; J="julia --startup-file=no --project=."
$J -t 6 theory/scripts/check_crowding.jl stores $P $S/snapshot_C_A_*.f32 $S/snapshot_C_B_*.f32 > $S/stores.txt 2>&1 &
for t in ends lag; do $J -t 5 barrier/scripts/scores_c.jl $S $n data=$S/data every=2 window=5 list=1 tau=$t > $S/scores_$t.txt 2>&1 & done
wait
