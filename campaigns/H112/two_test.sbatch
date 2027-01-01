#!/bin/bash
# H112: the answer of a round as two numbers (two=1), at 40 nodes hourly: test/two.jl; then three steps of a chain with the option off (the bits of before, off_test/plain) and on. One H100, some 10 minutes.
#   sbatch campaigns/H112/two_test.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-two --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=0:40:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H112/two_test_%j.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=$R/H112/two_test; S=$R/H108/start1; rm -rf $D; mkdir -p $D; git log --oneline -1 | cat
A="correctors=4 most=200 way=short shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 patience=0 calm=25 relax=8 shorten=10 hold=5 always=1 check=23 checks=1:1 wall=0.25 labels=16 learned=slope rough=0.02 direction=$R/H108/widths/direction.jls"
c() { bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $S/fixed.jls $S/K_E68.jls 3 "$@"; }
[ -n "$ONLY" ] || { c dir=$D/off $A; c dir=$D/on two=1 $A
bash $R/perf/j.sh 2 -e 'using Serialization; a, b, c = deserialize.(ARGS); println("off: the bits of before: ", a.kap == b.kap && a.force == b.force); println("on: same decisions ", a.ok == c.ok, ", iterations ", a.its == c.its, ", capacities apart by ", maximum(abs, a.kap .- c.kap), ", forces by ", maximum(abs, a.force .- c.force), " of ", maximum(abs, a.force))' $R/H112/off_test/plain/K_E68.jls $D/off/K_E68.jls $D/on/K_E68.jls; }
bash barrier/gpu/run.sh 16 barrier/gpu/test/two.jl $S/fixed.jls $S/K_E68.jls
