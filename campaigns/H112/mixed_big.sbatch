#!/bin/bash
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-mixed --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=250G --time=2:00:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H112/mixed_big_%j.txt
# X71, second part, preparation: barrier/gpu/test/mixed.jl on the full grid, along recorded steps of the arrival (E68)
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; git log --oneline -1 | cat; bash barrier/gpu/run.sh 16 barrier/gpu/test/mixed.jl $R/H109/fixed.jls $R/H112/again/E68_201/start.jls ${STEPS:-201,191,181} $MORE
