#!/bin/bash
# H100: start B of X52 (1 730 nodes x 8 760 hours): the centre of a cost pushed by the first 100 states of the hourly chain A itself (H98, after its burn-in), D = 12, then its distance from A. The first search (3-hour states, D = 10) ended too near, 11.9 where 18.2 are asked.
# Exit 4: too near again, nothing after it runs. Some 45 minutes; goes on from the search's last state after a preemption.
#   sbatch campaigns/H100/start.sbatch       from the root of the pinned code
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h100-start --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=200G --time=3:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H100/start.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; P=$R/H91/input/fixed_all_t1.jls; D=$R/H100/start; A=$R/H100/A_100.states.f32; cuts=2,4,14,11,12; mkdir -p $D; git log --oneline -1 | cat; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
bash barrier/gpu/run.sh 16 barrier/gpu/scripts/search.jl $P $D/centre.jls start=3 push=$A side=1 cuts=$cuts D=12 signs=auto zones=4 labels=64
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1
nice -n 19 julia --startup-file=no --project=. -t 16 barrier/gpu/scripts/contrasts.jl $P $R/H82/input/fixed_all_t3.jls $(ls $R/H90/A/snapshot_C_A_*_all_t3.states.f32) cuts=$cuts fine=$A start=$D/centre.jls like=$R/H90/start/B/search/centre.jls
