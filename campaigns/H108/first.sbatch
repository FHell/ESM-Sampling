#!/bin/bash
# H108: second half of the two starts (centre, settling, blocks, first force) and how fast the prices arrive after a centre at this size (12 seeds of 80 rounds; calm = c* + 3 by the rule of X54). One H100, some 15 minutes.
#   sbatch campaigns/H108/first.sbatch      from the root of the code, after prepare.sh; what is there is not made again
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h108-first --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=1:30:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H108/first.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=$R/H108; G="bash barrier/gpu/run.sh 16 barrier/gpu/scripts"; git log --oneline -1 | cat; n=(x K_E68 K_big)
for i in 1 2; do K=$D/start$i/${n[$i]}.jls
  [ -f $K ] || { $G/first_centre.jl $D/start$i/fixed0.jls $D/start$i/first.jls $K.new correctors=4; mv $K.new $K; }
  [ -f $D/start$i/fixed.jls ] || { bash $R/perf/j.sh 16 barrier/gpu/scripts/prepare_steps.jl $K $D/start$i/fixed.new zones=16; mv $D/start$i/fixed.new $D/start$i/fixed.jls; }
done
$G/quiet_calm.jl $D/start1/fixed.jls $D/start1/K_E68.jls $D/arrival.jls arms=0:1:0,0:1:10 seeds=12 rounds=80 labels=16
