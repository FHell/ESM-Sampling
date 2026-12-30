#!/bin/bash
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-ctest --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=1:00:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H112/count_test_%j.txt
# count.sbatch in small: 40 nodes hourly, on from a record of the chain itself after 45 steps, other widths and eps, labels as there, side checks in steps 48 to 60 only: 20 steps at once, and 9 then 20 (the same bits)
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=$R/H108/start1; T=$R/H112/count_test; rm -rf $T; git log --oneline -1 | cat
go() { bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $D/fixed.jls $R/H112/mixed_chain/none/K_E68.jls $1 dir=$T/$2 eps=0.05 correctors=4 most=200 way=short shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 patience=0 calm=9 relax=8 shorten=10 hold=5 always=1 learned=level rough=0.02 check=4 checks=48:60 checkrounds=40 wall=0.25 labels=-1 cgmost=1200 window=60; }
go 65 one; go 54 two; go 65 two
bash $R/perf/j.sh 2 -e 'using Serialization; a, b = (deserialize("'$T'/$x/K_E68.jls") for x in ("one", "two")); println("same bits after a restart: ", a.kap == b.kap && a.force == b.force && a.vel == b.vel, "; labels ", length(a.gpu.alone), ", side checks at ", [c.step for c in a.checks], ", rounds at ", [p.step for p in a.gpu.parts if p.ran])'
