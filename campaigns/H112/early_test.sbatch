#!/bin/bash
# Ways ended early in steps without rounds (theory/34 §34.12), at 40 nodes hourly (H108's first start): (1) the chain for 24 steps with hold=5, whole and with rough=0.02; (2) the latter in two halves: the same bits. One H100, some 15 minutes.
#   sbatch campaigns/H112/early_test.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-early --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=1:00:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H112/early/%j.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=$R/H112/early; S=$R/H108/start1; G="bash barrier/gpu/run.sh 16 barrier/gpu/scripts"; git log --oneline -1 | cat
A="correctors=4 most=200 way=short shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 patience=0 calm=25 relax=8 shorten=10 hold=5 always=1 checkrounds=80 check=8 wall=0.25 labels=16 direction=$R/H108/widths/direction.jls"
c() { d=$1; n=$2; shift 2; $G/capacity_chain.jl $S/fixed.jls $S/K_E68.jls $n dir=$D/$d $A "$@"; }
c whole 24; c rough 24 rough=0.02; c halves 12 rough=0.02; c halves 24 rough=0.02
bash $R/perf/j.sh 2 -e 'using Serialization; a, b = deserialize.(ARGS); same = all(k -> isequal(getfield(a, k), getfield(b, k)), (:kap, :vel, :force, :s, :drag, :ok)); println("in two halves the same bits: ", same); same || exit(1)' $D/rough/K_E68.jls $D/halves/K_E68.jls
