#!/bin/bash
# H90: the two starts at 1 730 nodes x 3 hours on one H100, from the problem file to what chain.jl goes on from: search for the centre, record, fixed data, labels learned in 4 rounds. Some 40 minutes, half of them on the CPU.
#   sbatch --array=1 campaigns/H90/starts.sbatch                                   A, the centre
#   sbatch --array=2 --dependency=afterok:<chain A> campaigns/H90/starts.sbatch    B, the centre of a cost pushed by the states of A (as H70, H80, H88)
# From the root of the pinned code. A step that is done is left out, the search goes on from its last state: after a preemption the same line again.
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h90-start --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=150G --time=3:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H90/start_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; P=$R/H82/input/fixed_all_t3.jls; s=$(echo AB | cut -c$SLURM_ARRAY_TASK_ID); D=$R/H90/start/$s; mkdir -p $D/search; git log --oneline -1 | cat; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
gpu() { bash barrier/gpu/run.sh 16 "$@"; }
cpu() ( export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; nice -n 19 julia --startup-file=no --project=. -t 16 "$@" )
case $s in
A) O="start=1";;
B) O="start=3 push=$(ls $R/H90/A/snapshot_C_A_*_all_t3.states.f32) side=1 cuts=2,4,14,11,12 D=10 signs=auto";;
esac
gpu barrier/gpu/scripts/search.jl $P $D/search/centre.jls $O zones=16 labels=64
one() { ls $D/search/C_${s}_k43_*N64RSVP0_all_t3.jls 2>/dev/null || true; }
[ -n "$(one)" ] || cpu barrier/gpu/scripts/start_record.jl $P $D/search/centre.jls $D/search 43 tol=0.03 thin=0 burn=300 keep=5 tag=_all_t3
[ -f $D/search/$s.fixed.jls ] || cpu barrier/gpu/scripts/prepare.jl $P $(one) $D/search/$s.fixed.jls
ls $D/C_${s}_k43_*N128RSVP0_all_t3.jls 2>/dev/null || gpu barrier/gpu/scripts/learn.jl $D/search/$s.fixed.jls $(one) $D
