#!/bin/bash
# X78 (a), the script: capacity_chain.jl at 40 nodes hourly with the options of H116 and windows. One card with the code before (OLD, a folder with barrier/ and hpc/ of the commit of main the branch is merged with; `ONLY` set: without it, same_bits.sbatch does that) and with this one: the same bits; then on P cards; one card, then P from its record, and back.
#   sbatch --gres=gpu:P --export=ALL,P=2 barrier/gpu/test/split_chain.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:2 --job-name=x78 --nice=2000 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=120G --time=0:30:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/X78/chain_%j.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=$R/H108/start1; T=$R/X78/chain_$P; OLD=$R/X78/old; rm -rf $T; mkdir -p $T; git log --oneline -1 | cat
go() { bash $1/barrier/gpu/run.sh 16 $1/barrier/gpu/scripts/capacity_chain.jl $D/fixed.jls $D/K_E68.jls $3 dir=$T/$2 hold=5 always=2 learned=level rough=0.02 check=4 correctors=4 most=200 way=short shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 patience=0 calm=9 relax=8 shorten=10 checkrounds=20 wall=0.25 labels=16 cgmost=1200 window=96 direction=$R/H108/widths/direction.jls ${@:4}; }
[ -n "$ONLY" ] || go $OLD old 10; go $PWD one 10; go $PWD parts 10 split=$P; go $PWD mixed 4; go $PWD mixed 7 split=$P; go $PWD mixed 10
bash $R/perf/j.sh 2 barrier/gpu/test/split_records.jl $T
