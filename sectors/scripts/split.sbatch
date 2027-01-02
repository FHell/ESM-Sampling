#!/bin/bash
# S1: where the time of a factorisation goes: 168 steps, matrices in main memory as in the year, by CUDA's profiler. Ten minutes.   sbatch sectors/scripts/split.sbatch      from the root of a checkout
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=s1-split --nodes=1 --ntasks=1 --cpus-per-task=32 --mem=100G --time=0:20:00 --exclude=csl14c243,csl14c247 --open-mode=append --output=/p/tmp/hellmann/esm/runs/S2/split.txt
export JULIA_CUDA_HARD_MEMORY_LIMIT=90% MALLOC_MMAP_THRESHOLD_=1000000; R=/p/tmp/hellmann/esm/runs; git log --oneline -1 | cat; bash barrier/gpu/run.sh 32 sectors/scripts/year_card.jl $R/S1/pack168.jls which=1 home=1 first=1 passes=2 profile=1
