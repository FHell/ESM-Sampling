#!/bin/bash
# H99: the scores of the control of X52 (their 90 % quantile is what the full grid is held against) and whether its starts agree; beside H95 (the same with thin=6 kw=72) by the table of campaigns/H95/rule.jl, whose limits do not apply here.
#   sbatch --dependency=afterok:<chains> campaigns/H99/judge.sbatch       from the root of the pinned code
#SBATCH --partition=priority --qos=standby --account=icone --requeue --exclude=csp14c08 --job-name=h99-judge --ntasks=1 --cpus-per-task=16 --mem=80G --time=4:00:00 --output=/p/tmp/hellmann/esm/runs/H99/judge.log
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; n=n40_t1; P=$R/H69/input/fixed_40_t1.jls; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; J="julia --startup-file=no --project=."
S=$R/H99/h99_all; N=k42_np1_s1netG0.93C4K16Q16RP0_$n; mkdir -p $S/data; ln -sfn $P $S/data/$n.jls; for s in A B; do ln -sfn $(ls $R/H99/$s/C_${s}_*_$n.jls) $S/C_${s}_$N.jls; ln -sfn $(ls $R/H99/$s/snapshot_C_${s}_*_$n.states.f32) $S/snapshot_C_${s}_$N.states.f32; done; rm -f results/barrier/e54/h99_all_C_[AB]_$N.jls
for t in ends lag; do $J -t 16 barrier/scripts/scores_c.jl $S $n data=$S/data every=2 window=5 list=1 tau=$t out=$S/$t.jls > $S/scores_$t.txt 2>&1; done
$J campaigns/H95/rule.jl $R/H95/h95_a0.93 $S
