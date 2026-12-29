#!/bin/bash
# H94 judged: scores of the new pair and of H80's by the same code (as campaigns/H80/judge.sbatch), then rule.jl.
#   sbatch --dependency=afterok:<chains> campaigns/H94/judge.sbatch       from the root of the pinned code
#SBATCH --partition=priority --qos=standby --account=icone --requeue --exclude=csp14c08 --job-name=h94-judge --ntasks=1 --cpus-per-task=32 --mem=400G --time=6:00:00 --output=/p/tmp/hellmann/esm/runs/H94/judge.log
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; n=n256_t3; P=$R/H74/input/fixed_256_t3.jls; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; J="julia --startup-file=no --project=."
one() { S=$R/H94/h94_k$1; N=k$1_np1_s1netG0.85C4K16Q16RP0_$n; mkdir -p $S/data; ln -sfn $P $S/data/$n.jls; for q in A:$2 B:$3; do s=${q%%:*}; d=${q#*:}; ln -sfn $(ls $d/C_${s}_*_$n.jls) $S/C_${s}_$N.jls; ln -sfn $(ls $d/snapshot_C_${s}_*_$n.states.f32) $S/snapshot_C_${s}_$N.states.f32; done; rm -f results/barrier/e54/h94_k$1_C_[AB]_$N.jls
  for t in ends lag; do $J -t 16 barrier/scripts/scores_c.jl $S $n data=$S/data every=5 window=5 list=1 without=battery tau=$t out=$S/$t.jls > $S/scores_$t.txt 2>&1; done; }
one 39 $R/H80/H80-t3-4168044_1 $R/H80/H80-t3-4168045_2 & a=$!; one 43 $R/H94/A $R/H94/B & b=$!; wait $a; wait $b
$J campaigns/H94/rule.jl $R/H94/h94_k39 $R/H94/h94_k43 $(ls $R/H94/A39/C_A_k39_*_$n.jls)
