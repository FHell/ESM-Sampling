#!/bin/bash
# the output of off1304.sbatch on a small record first (40 nodes, H108's first start, as unfinished_test.sbatch): the same bits with and without it
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-offt --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=0:40:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H112/off_test.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=$R/H112/off_test; S=$R/H108/start1; rm -rf $D; mkdir -p $D
A="correctors=4 most=200 way=short shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 patience=0 calm=25 relax=8 shorten=10 hold=5 always=1 check=23 checks=1:1 wall=0.25 labels=16 learned=slope rough=0.02 direction=$R/H108/widths/direction.jls"
c() { bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $S/fixed.jls $S/K_E68.jls 3 "$@"; }
c dir=$D/plain $A; ESM_DIAG=1 ESM_PEEK=20 ESM_AGAIN=12 c dir=$D/with trace=$D/trace.jls $A
bash $R/perf/j.sh 2 -e 'using Serialization; a, b = deserialize.(ARGS[1:2]); t = deserialize(ARGS[3]); println("same bits: ", a.kap == b.kap && a.force == b.force); println(length(t), " steps; ", keys(t[1])); println(t[1].starts[1]); println(t[1].starts[end]); println(t[1].why)' $D/plain/K_E68.jls $D/with/K_E68.jls $D/trace.jls
