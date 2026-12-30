#!/bin/bash
# H100: X52 judged as H90: capacity scores with tau=ends (decides) and lag, then the rule (rule.jl). The levels of the stores: levels.sbatch, beside it.
#   sbatch $CLONE/campaigns/H100/judge.sbatch       from the root of the pinned code of H100, when both chains (H98 A, H100 B) are complete
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=h100-judge --ntasks=1 --cpus-per-task=32 --mem=600G --time=12:00:00 --exclude=csp14c08 --output=/p/tmp/hellmann/esm/runs/H100/judge.log
M=/p/projects/coen/esm/ESM-Sampling; R=/p/tmp/hellmann/esm/runs; P=$R/H91/input/fixed_all_t1.jls; S=$R/H100/h100_scores; n=all_t1; N=k49_np1_s1netG0.93C4K16Q2P0_$n; mkdir -p $S/data; ln -sfn $P $S/data/$n.jls
for z in A:H98 B:H100; do s=${z%%:*}; D=$R/${z##*:}/$s; ln -sfn $(ls $D/C_${s}_*_$n.jls) $S/C_${s}_$N.jls; ln -sfn $(ls $D/snapshot_C_${s}_*_$n.states.f32) $S/snapshot_C_${s}_$N.states.f32; done; ls -lL $S
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; J="julia --startup-file=no --project=. --heap-size-hint=400G"; rm -f results/barrier/e54/h100_scores_C_[AB]_$N.jls
for t in ends lag; do $J -t 32 barrier/scripts/scores_c.jl $S $n data=$S/data every=5 window=5 list=1 tau=$t > $S/scores_$t.txt 2>&1; if [ $t = ends ]; then $J -t 1 $M/campaigns/H100/rule.jl $S $N; fi; done
