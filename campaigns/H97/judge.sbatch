#!/bin/bash
# H97 judged against H94's files h94_k43 (same code of the scores), by the rule of X51: campaigns/H95/rule.jl.
#   sbatch --dependency=afterok:<chains> campaigns/H97/judge.sbatch       from the root of the pinned code
#SBATCH --partition=priority --qos=standby --account=icone --requeue --exclude=csp14c08 --job-name=h97-judge --ntasks=1 --cpus-per-task=16 --mem=250G --time=6:00:00 --output=/p/tmp/hellmann/esm/runs/H97/judge.log
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; n=n256_t3; P=$R/H74/input/fixed_256_t3.jls; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; J="julia --startup-file=no --project=."
S=$R/H97/h97_a0.93; N=k43_np1_s1netG0.93C4K16Q16RP0_$n; mkdir -p $S/data; ln -sfn $P $S/data/$n.jls; for s in A B; do ln -sfn $(ls $R/H97/$s/C_${s}_*_$n.jls) $S/C_${s}_$N.jls; ln -sfn $(ls $R/H97/$s/snapshot_C_${s}_*_$n.states.f32) $S/snapshot_C_${s}_$N.states.f32; done; rm -f results/barrier/e54/h97_a0.93_C_[AB]_$N.jls
for t in ends lag; do $J -t 16 barrier/scripts/scores_c.jl $S $n data=$S/data every=5 window=5 list=1 without=battery tau=$t out=$S/$t.jls > $S/scores_$t.txt 2>&1; done
$J campaigns/H95/rule.jl $R/H94/h94_k43 $S
