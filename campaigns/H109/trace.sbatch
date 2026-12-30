#!/bin/bash
# TEST=1: trace= at 256 nodes daily, 8 steps with and without it (the same bits; 4 minutes). Else H109's first two steps, both with rounds, once more with every round written down (some 35 minutes). One H100.
#   sbatch [--export=ALL,TEST=1] campaigns/H109/trace.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h109-trace --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=250G --time=1:15:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H109/trace_%j.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=$R/H109; G="bash barrier/gpu/run.sh 16 barrier/gpu"; j="bash $R/perf/j.sh 2 campaigns/H109/trace.jl"; git log --oneline -1 | cat
if [ -n "$TEST" ]; then
  T=$D/trace_test; rm -rf $T; run() { d=$1; shift; $G/scripts/capacity_chain.jl $R/H101/start1/fixed.jls $R/H104/start1/every_505.jls 8 dir=$T/$d way=short patience=30 correctors=4 calm=20 relax=5 hold=5 shorten=10 direction=/p/tmp/hellmann/esm/theory/direction_256_own_w25.jls "$@"; }
  run one & p=$!; run two trace=$T/trace.jls; wait $p; $G/test/capacity_records.jl $T/one $T/two; $j $T/trace.jls $T/two/every_505.jls; exit
fi
$G/scripts/capacity_chain.jl $D/fixed.jls $D/start/K_E68.jls 2 dir=$D/run_trace minutes=5 correctors=4 most=200 way=short shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 patience=0 shorten=10 share=0.2 always=1 wall=0.25 labels=160 direction=$D/widths/direction.jls trace=$D/trace.jls
$j $D/trace.jls $D/run_trace/K_E68.jls
