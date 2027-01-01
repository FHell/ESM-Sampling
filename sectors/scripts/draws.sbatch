#!/bin/bash
# S1: what one draw of the study costs (theory/43 §43.5 (j), X86 68 and 69), 24 steps in a row: factorisations of the last centre (n/beta = 0.016 %).
#   sbatch sectors/scripts/draws.sbatch     A: from nothing straight to it; B: capital costs changed (seed 1), from the centre at 1.6 % with the old costs; B0: the same costs from nothing. Goes on after a preemption.
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=s1-draws --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=100G --time=2:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/S1/draws.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; O=$R/S1/draws; mkdir -p $O; git log --oneline -1 | cat; M=/p/projects/coen/esm/ESM-Sampling
go() { o=$1; shift; [ -s $O/$o.jls ] && return; echo "#### $o"; JULIA_LOAD_PATH=@:$M:@stdlib bash barrier/gpu/run.sh 16 sectors/scripts/centre.jl $M/data/raw/carbon_management.nc $O/$o.jls steps=1:24 tied=$R/S0/ties.txt year=1 card=1 talk=1 keep=1 minutes=2 "$@"; }
go first betas=9.5e-3 states=1
go A betas=0.95
go B betas=0.95 shake=1 from=$O/first.jls.state.1
go B0 betas=0.95 shake=1
