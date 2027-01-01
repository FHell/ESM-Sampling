#!/bin/bash
# S1: centres by the solver through time (src/year.jl), from nothing. Task 8: the spaced 8 steps with the optimum of HiGHS beside it; 24: the first 24 steps, to compare with runs/S1/c24.jls of the plain solver.
#   sbatch --array=8,24 sectors/scripts/year.sbatch      from the root of a checkout; without a card: --partition=priority --qos=standby --requeue --gres=none --cpus-per-task=32 --exclude=csp14c08 --output=.../year_%a_cpu.txt --export=ALL,CPU=1 before the script's name
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=s1-year --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=120G --time=6:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/S1/year_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; n=$SLURM_ARRAY_TASK_ID; git log --oneline -1 | cat; F=/p/projects/coen/esm/ESM-Sampling/data/raw/carbon_management.nc; o="steps=1:$n"; b=9.5e-3,9.5e-2,0.95; [ $n != 8 ] || { o="steps=1:64 every=8 against=$R/S0/t8.jls"; b=$b,9.5; }
[ "$CPU" != 1 ] || exec bash $R/perf/j.sh 32 sectors/scripts/centre.jl $F $R/S1/y${n}_cpu.jls $o tied=$R/S0/ties.txt betas=$b year=1 talk=1
M=/p/projects/coen/esm/ESM-Sampling; JULIA_LOAD_PATH=@:$M:@stdlib bash barrier/gpu/run.sh 16 sectors/scripts/centre.jl $F $R/S1/y$n.jls $o tied=$R/S0/ties.txt betas=$b year=1 card=1 talk=1
