#!/bin/bash
# X78 (a), the script: capacity_chain.jl with split=P at 40 nodes hourly with the options of the full grid, windows of 20 stores among them, side checks at 4 and 8. `one`: one card, ten steps; `parts`: P cards; `stopped`: P cards, ended after five steps and gone on with: the bits of `parts`; `mixed`: one card to step 4, P to 7, one to 10. Compared by split_records.jl. The code of main against this one on one card: same_bits.sbatch.
#   TWO=1 with it: the answers of the rounds as two numbers.
#   P=2 sbatch --gres=gpu:2 barrier/gpu/test/split_chain.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:2 --job-name=x78 --nice=2000 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=120G --time=0:30:00 --exclude=csl14c243 --export=ALL --output=/p/tmp/hellmann/esm/runs/X78/chain_%j.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=$R/H108/start1; T=$R/X78/chain_$P${TWO:+_two}; rm -rf $T; mkdir -p $T; cat commit 2>/dev/null || git log --oneline -1 | cat
go() { bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $D/fixed.jls $D/K_E68.jls $2 dir=$T/$1 hold=3 always=1 learned=level rough=0.02 eps=0.1 check=4 checks=1:10 correctors=4 most=200 way=short shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 patience=0 calm=9 relax=8 shorten=10 checkrounds=20 wall=0.25 labels=16 cgmost=1200 window=20 two=${TWO:-0} direction=$R/H108/widths/direction.jls ${@:3}; }
go one 10; go parts 10 split=$P; go stopped 5 split=$P; go stopped 10 split=$P; go mixed 4; go mixed 7 split=$P; go mixed 10
bash $R/perf/j.sh 2 barrier/gpu/test/split_records.jl $T one parts stopped mixed
