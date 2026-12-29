#!/bin/bash
# H100: start B of X52 (1 730 nodes x 8 760 hours): the centre of a cost pushed along the slow contrasts, then its distance from the hourly chain A (H98), in the spreads of its first 100 states after the burn-in; 18.2 are asked.
# Third search: 3-hour states of H90's A, D = 18. The first (the same states, D = 10) ended at 11.9; the second (A's own 100 states, D = 12) at 15.1: its correlations, from so few states, gave other signs, and gas4 moved by 4 spreads instead of 27.
# Exit 4: too near again, nothing after it runs. Some 45 minutes; goes on from the search's last state after a preemption.
#   sbatch $CLONE/campaigns/H100/start.sbatch       from the root of the pinned code (which has the script of the second search)
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h100-start --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=200G --time=3:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H100/start.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; P=$R/H91/input/fixed_all_t1.jls; D=$R/H100/start; A=$R/H100/A_100.states.f32; B=$(ls $R/H90/A/snapshot_C_A_*_all_t3.states.f32); C=$R/H82/input/fixed_all_t3.jls; cuts=2,4,14,11,12; mkdir -p $D; git log --oneline -1 | cat; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
bash barrier/gpu/run.sh 16 barrier/gpu/scripts/search.jl $P $D/centre.jls start=3 push=$B push_problem=$C side=1 cuts=$cuts D=18 signs=auto zones=4 labels=64
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1
nice -n 19 julia --startup-file=no --project=. -t 16 barrier/gpu/scripts/contrasts.jl $P $C $B cuts=$cuts fine=$A start=$D/centre.jls like=$R/H90/start/B/search/centre.jls
