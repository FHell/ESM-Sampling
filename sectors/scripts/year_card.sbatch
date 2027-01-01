#!/bin/bash
# S1: the solver through time on a card, 8 and 24 steps (TIMES="8 24"); HOME_=0,1 compares the matrices on the card and in main memory.   sbatch sectors/scripts/year_card.sbatch      from the root of a checkout; packs from scripts/year_test.jl pack=
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=s1-card --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=100G --time=0:30:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/S1/card.txt
export JULIA_CUDA_HARD_MEMORY_LIMIT=90%
R=/p/tmp/hellmann/esm/runs; git log --oneline -1 | cat; for p in ${TIMES:-8 24}; do bash barrier/gpu/run.sh 16 sectors/scripts/year_card.jl $R/S1/pack$p.jls which=$([ $p = 8 ] && echo 3,4 || echo 3) home=${HOME_:-0}; done
