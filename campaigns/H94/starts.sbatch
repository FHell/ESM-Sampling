#!/bin/bash
# H94 (X50 at the second size): the two starts at 256 nodes x 3 hours on one H100, as campaigns/H90/starts.sbatch: search for the centre, record with k = 43, fixed data, labels learned in 4 rounds; A also with k = 39.
#   sbatch --array=1-2 campaigns/H94/starts.sbatch       1: A, the centre; 2: B, the centre of a cost pushed by the states of H80 A, as H80's B. From the root of the pinned code; after a preemption the same line.
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h94-start --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=2:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H94/start_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; P=$R/H74/input/fixed_256_t3.jls; s=$(echo AB | cut -c$SLURM_ARRAY_TASK_ID); D=$R/H94/start/$s; mkdir -p $D/search; git log --oneline -1 | cat; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
gpu() { bash barrier/gpu/run.sh 16 "$@"; }
cpu() ( export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; nice -n 19 julia --startup-file=no --project=. -t 16 "$@" )
case $s in
A) O="start=1";;
B) O="start=3 push=$(ls $R/H80/A1/snapshot_C_A_*_n256_t3.states.f32) side=1 cuts=2,4,14,11,12 D=10 signs=auto";;
esac
gpu barrier/gpu/scripts/search.jl $P $D/search/centre.jls $O zones=16 labels=64
one() { ls $D/search/C_${s}_k43_*N64RSVP0_n256_t3.jls 2>/dev/null || true; }
[ -n "$(one)" ] || cpu barrier/gpu/scripts/start_record.jl $P $D/search/centre.jls $D/search 43 tol=0.03 thin=0 burn=300 keep=5 tag=_n256_t3
[ -f $D/search/$s.fixed.jls ] || cpu barrier/gpu/scripts/prepare.jl $P $(one) $D/search/$s.fixed.jls
ls $D/C_${s}_k43_*N128RSVP0_n256_t3.jls 2>/dev/null || gpu barrier/gpu/scripts/learn.jl $D/search/$s.fixed.jls $(one) $D
[ $s = B ] || [ -f $D/k39/A.fixed.jls ] || { cpu campaigns/H93/start.jl $D $D/k39 39; cpu barrier/gpu/scripts/prepare.jl $P $(ls $D/k39/C_A_k39_*N128RSVP0_n256_t3.jls) $D/k39/A.fixed.jls; }
