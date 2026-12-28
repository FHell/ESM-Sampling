#!/bin/bash
# H90 judged as H70, H80 and H88: capacity scores with tau=ends (decides) and lag, levels of the stores (check_crowding.jl), then the rule (rule.jl).
#   sbatch campaigns/H90/judge.sbatch       from the root of the pinned code, when both chains are complete
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=h90-judge --ntasks=1 --cpus-per-task=16 --mem=500G --time=12:00:00 --exclude=csp14c08 --output=/p/tmp/hellmann/esm/runs/H90/judge.log
R=/p/tmp/hellmann/esm/runs; P=$R/H82/input/fixed_all_t3.jls; S=$R/H90/h90_scores; n=all_t3; N=k43_np1_s1netG0.85C4K16Q16P0_$n; mkdir -p $S/data; ln -sfn $P $S/data/$n.jls
for s in A B; do ln -sfn $(ls $R/H90/$s/C_${s}_*_$n.jls) $S/C_${s}_$N.jls; ln -sfn $(ls $R/H90/$s/snapshot_C_${s}_*_$n.states.f32) $S/snapshot_C_${s}_$N.states.f32; done; ls -l $S
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; J="julia --startup-file=no --project=."; rm -f results/barrier/e54/h90_scores_C_[AB]_$N.jls
$J -t 6 theory/scripts/check_crowding.jl stores $P $S/snapshot_C_A_*.f32 $S/snapshot_C_B_*.f32 > $S/stores.txt 2>&1 &
for t in ends lag; do $J -t 10 barrier/scripts/scores_c.jl $S $n data=$S/data every=5 window=5 list=1 tau=$t > $S/scores_$t.txt 2>&1; done      # one after the other: the second finds the values of the first
$J -t 1 campaigns/H90/rule.jl $S $N; wait
