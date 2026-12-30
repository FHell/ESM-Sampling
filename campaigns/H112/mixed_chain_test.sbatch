#!/bin/bash
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-chain --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=1:00:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H112/mixed_chain_%j.txt
# X71: capacity_chain.jl with mixed=5 at 40 nodes hourly: 45 steps at once, and 22 then 45 (the same bits), and 45 without mixed
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=$R/H108/start1; T=$R/H112/mixed_chain; rm -rf $T; git log --oneline -1 | cat
go() { bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $D/fixed.jls $D/K_E68.jls $1 dir=$T/$2 correctors=4 most=200 way=short shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 patience=0 calm=9 relax=8 shorten=10 hold=20 always=3 learned=level rough=0.02 check=0 wall=0.25 labels=16 direction=$R/H108/widths/direction.jls ${@:3}; }
go 45 one mixed=5; go 22 two mixed=5; go 45 two mixed=5; go 45 none
bash $R/perf/j.sh 4 campaigns/H112/mixed_same.jl $T
