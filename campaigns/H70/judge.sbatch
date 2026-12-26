#!/bin/bash
# X29 judged at 1 730 nodes: capacity scores of start A (H61) and B (H70), tau=ends (decides) and lag; both together, and each start singly.
#   sbatch campaigns/H70/judge.sbatch           from the repository root, when B is complete
# The starts have different names (another solver setting, the same law), so links under one name. Singly: the start linked as A and as B, so the pooled mean is its own and the distance of the starts 0.
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-h70j --ntasks=1 --cpus-per-task=16 --mem=200G --time=8:00:00
#SBATCH --output=/p/tmp/hellmann/esm/runs/H70/judge.log
R=/p/tmp/hellmann/esm/runs; D=/p/projects/coen/esm/campaigns/H60/data
A=$(echo $R/H61/H61-t24-4160385_2/C_A_*_all_t24.jls); B=$(echo $R/H70/H70-t24-4163899_1/C_B_*_all_t24.jls)
put() { mkdir -p $1; local d=$(dirname $2) b=$(basename $2 .jls); ln -sf $2 $1/C_$3_k39_np1_s1netG0.85P0_all_t24.jls; ln -sf $d/snapshot_$b.states.f32 $1/snapshot_C_$3_k39_np1_s1netG0.85P0_all_t24.states.f32; }
S=$R/H70/h70_scores; put ${S}_AB $A A; put ${S}_AB $B B; put ${S}_AA $A A; put ${S}_AA $A B; put ${S}_BB $B A; put ${S}_BB $B B; ls -lR $R/H70/h70_scores_*
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; J="julia --startup-file=no --project=."
one() { $J -t $2 barrier/scripts/scores_c.jl ${S}_$1 all_t24 data=$D every=5 window=5 list=1 tau=$3 > ${S}_$1/$3.txt 2>&1; }
# one after another within a folder: the first call writes the cache of the scores
for f in "AB 6" "AA 5" "BB 5"; do set -- $f; (one $1 $2 ends; one $1 $2 lag) & done
$J -t 1 barrier/scripts/refusals.jl $A $B > $R/H70/refusals.txt 2>&1
wait
