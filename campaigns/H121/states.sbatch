#!/bin/bash
# H121 (X82 g), GPU part: the centres of the years YEARS of SET at the 8 states of H120's first half, no factors, prices, values, levels and demand not served written; a year without a centre is left out and named. After a preemption the same line.
#   from the root of the pinned code:  SET=synthetic YEARS=$(seq -s, 5001 5060) sbatch --export=ALL campaigns/H121/states.sbatch;   SET=drawn YEARS=$(bash campaigns/H121/drawn_years.sh) ... (no prices)
#   AT=0.375: the first four states only (steps 880), with OUT
#   AGAIN=1: states without a centre tried by other ways (head of the script), the year goes on without those that fail; WAY=short: the full steps first; MORE=gas:20000: more of a kind in every state (with OUT); OUT=name: another result file, its prices in prices_name
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h121-states --nice=2000 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=200G --time=8:00:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H121/states_%j.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; I=$R/H121/$SET; H=$R/H118/R; git log --oneline -1 | cat; for x in first fixed; do ln -sf $R/H119/${x}_net2013.jls $I/; done
bash barrier/gpu/run.sh 16 barrier/gpu/scripts/screen_states.jl $I $I/${OUT:-states}.jls $YEARS against=net2013 from=480 states=${AT:-0.375,0.875} band=Inf passes=1 skip=1 again=${AGAIN:-0} ${WAY:+way=$WAY} ${MORE:+more=$MORE} $([ $SET = drawn ] || echo prices=$I/prices${OUT:+_$OUT} problem=$R/X81/free_40_2013.jls) $H/1/K_E68.jls $H/2/K_big.jls $H/3/K_E68.jls $H/4/K_big.jls
