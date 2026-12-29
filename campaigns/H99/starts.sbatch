#!/bin/bash
# H99 (control of X52): the two starts at 40 nodes hourly on one H100, a variable for every level limit (thin=0), k = 42, alpha = 0.93; as campaigns/H94/starts.sbatch.
#   sbatch --array=1-2 campaigns/H99/starts.sbatch       1: A, the centre; 2: B, the centre of a cost pushed by the states of H72 A, as H88's B. From the root of the pinned code; after a preemption the same line.
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h99-start --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=2:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H99/start_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; P=$R/H69/input/fixed_40_t1.jls; s=$(echo AB | cut -c$SLURM_ARRAY_TASK_ID); D=$R/H99/start/$s; mkdir -p $D/search; git log --oneline -1 | cat; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
gpu() { bash barrier/gpu/run.sh 16 "$@"; }
cpu() ( export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; nice -n 19 julia --startup-file=no --project=. -t 16 "$@" )
case $s in
A) O="start=1";;
B) O="start=3 push=$(ls $R/H72/A1/snapshot_C_A_*_n40_t1.states.f32) side=1 cuts=2,4,14,11,12 D=10 signs=auto";;
esac
gpu barrier/gpu/scripts/search.jl $P $D/search/centre.jls $O zones=16 labels=16
one() { ls $D/search/C_${s}_k42_*RSVP0_n40_t1.jls 2>/dev/null || true; }
[ -n "$(one)" ] || cpu barrier/gpu/scripts/start_record.jl $P $D/search/centre.jls $D/search 42 alpha=0.93 tol=0.03 thin=0 burn=300 keep=2 tag=_n40_t1
[ -f $D/$s.fixed.jls ] || cpu barrier/gpu/scripts/prepare.jl $P $(one) $D/$s.fixed.jls
