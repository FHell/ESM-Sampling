#!/bin/bash
# X78 (a): test/split.jl at 40 nodes hourly.   sbatch --gres=gpu:P --export=ALL,A="parts=2 stage=1" barrier/gpu/test/split.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:2 --job-name=x78 --nice=2000 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=120G --time=0:30:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/X78/split_%j.txt
D=/p/tmp/hellmann/esm/runs/H108/start1; git log --oneline -1 | cat; nvidia-smi topo -m | head -8; exec bash barrier/gpu/run.sh 16 barrier/gpu/test/split.jl $D/fixed.jls $D/K_E68.jls $A
