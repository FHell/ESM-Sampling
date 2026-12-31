#!/bin/bash
# X78 (a): test/split.jl at 40 nodes hourly.   A="parts=2,4 stage=1" sbatch --gres=gpu:4 --export=ALL barrier/gpu/test/split.sbatch      (A in --export would end at its first comma)
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:2 --job-name=x78 --nice=2000 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=120G --time=0:30:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/X78/split_%j.txt
D=/p/tmp/hellmann/esm/runs/H108/start1; cat commit 2>/dev/null || git log --oneline -1 | cat; nvidia-smi topo -m | head -8; IFS=';'; for a in $A; do IFS=' '; echo "==== $a"; bash barrier/gpu/run.sh 16 barrier/gpu/test/split.jl $D/fixed.jls $D/K_E68.jls $a; done      # several calls: with ; between them
