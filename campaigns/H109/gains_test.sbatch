#!/bin/bash
# The option gains= of capacity_chain.jl at 256 nodes daily: 12 steps with and without it (the same bits), and what it writes. Some 4 minutes on one H100.
#   sbatch campaigns/H109/gains_test.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=gains-test --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=60G --time=0:20:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H109/gains_test.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=$R/H109/gains_test; G="bash barrier/gpu/run.sh 16 barrier/gpu"; rm -rf $D
run() { d=$1; shift; $G/scripts/capacity_chain.jl $R/H101/start1/fixed.jls $R/H104/start1/every_505.jls 12 dir=$D/$d way=short patience=0 shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 correctors=4 calm=20 relax=5 hold=5 check=23 direction=/p/tmp/hellmann/esm/theory/direction_256_own_w25.jls "$@"; }
run one & run two gains=$D/gains.jls; wait
$G/test/capacity_records.jl $D/one $D/two || echo "RECORDS DIFFER"
bash $R/perf/j.sh 2 -e 'using Serialization; for (s, W) in deserialize(ARGS[1]); println(s, " ", size(W), " W per step of the way ", round.(vec(sum(W; dims=1)); sigdigits=3), " time steps that hold 90 %: ", [(v = sort(W[:, i]; rev=true); findfirst(>=(0.9sum(v)), cumsum(v))) for i in axes(W, 2)]); end' $D/gains.jls
