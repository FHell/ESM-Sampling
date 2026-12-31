#!/bin/bash
# The learned line alone from the later half of its measurements (alone=FROM:EVERY:half of scripts/capacity_chain.jl, theory/34 par. 34.16) in the chain: 40 nodes hourly, 100 steps with hold=4, without the option, with it, and with it in two goes. test/alone.jl compares the force of every step with a least-squares fit from the recorded measurements; campaigns/H112/income_same.jl the run in one go with that in two.
#   sbatch barrier/gpu/test/half.sbatch        from the root of the code to be tested
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=esm-half --nice=2000 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=60G --time=0:40:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/X80/half_%j.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; T=$R/X80/half; D=$R/H108/start1; rm -rf $T; cat commit 2>/dev/null || git log --oneline -1 | cat
go() { mkdir -p $T/$1; bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $D/fixed.jls $D/K_E68.jls $2 dir=$T/$1 correctors=4 most=200 way=short shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 patience=0 shorten=10 learned=level rough=0.02 wall=0.25 cgmost=1200 eps=0.1 calm=9 relax=8 hold=4 always=1 check=20 checks=50:90 labels=16 window=20 direction=$R/H108/widths/direction.jls ${@:3}; }
go without 100; go with 100 alone=16:4:half; go goes 41 alone=16:4:half; go goes 100 alone=16:4:half
bash barrier/gpu/run.sh 4 barrier/gpu/test/alone.jl $T/without/K_E68.jls $T/with/K_E68.jls
bash $R/perf/j.sh 2 campaigns/H112/income_same.jl $T/with/K_E68.jls $T/goes/K_E68.jls 1 100
