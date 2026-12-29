#!/bin/bash
# H93 judged: scores of the new pair, and of H88's pair by the same code; then the rule of X50 (rule.jl).
#   sbatch campaigns/H93/judge.sbatch       from the root of the pinned code, when both chains are complete
#SBATCH --partition=priority --qos=standby --account=icone --requeue --exclude=csp14c08 --job-name=h93-judge --ntasks=1 --cpus-per-task=16 --mem=120G --time=4:00:00 --output=/p/tmp/hellmann/esm/runs/H93/judge.log
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; n=n40_t1; P=$R/H69/input/fixed_40_t1.jls; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; J="julia --startup-file=no --project=."
one() { S=$R/H93/h93_$1; N=k$3_np1_s1netG0.85Z6C4K16Q16RP0_$n; mkdir -p $S/data; ln -sfn $P $S/data/$n.jls; for s in A B; do ln -sfn $(ls $2/$s/C_${s}_*_$n.jls) $S/C_${s}_$N.jls; ln -sfn $(ls $2/$s/snapshot_C_${s}_*_$n.states.f32) $S/snapshot_C_${s}_$N.states.f32; done; rm -f results/barrier/e54/h93_$1_C_[AB]_$N.jls
  for t in ends lag; do $J -t 8 barrier/scripts/scores_c.jl $S $n data=$S/data every=2 window=5 list=1 tau=$t out=$S/$t.jls > $S/scores_$t.txt 2>&1; done; }
one k38 $R/H88 38 & a=$!; one k42 $R/H93 42 & b=$!; wait $a; wait $b
$J campaigns/H93/rule.jl $R/H93/h93_k38 $R/H93/h93_k42
