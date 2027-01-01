#!/bin/bash
# S1: time of one pivot step on a card.   sbatch sectors/scripts/pivot_time.sbatch      from the root of a checkout
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=s1-pivot --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=40G --time=0:30:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/S1/pivot.txt
bash barrier/gpu/run.sh 4 sectors/scripts/pivot_time.jl
