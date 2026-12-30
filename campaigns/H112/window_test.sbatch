#!/bin/bash
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-test --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=0:40:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H112/window_test_%j.txt
# X72: barrier/gpu/test/window.jl at 40 nodes hourly
set -eo pipefail; S=/p/tmp/hellmann/esm/runs/H108/start1; git log --oneline -1 | cat; bash barrier/gpu/run.sh 16 barrier/gpu/test/window.jl $S/fixed.jls $S/K_E68.jls
