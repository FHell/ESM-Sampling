#!/bin/bash
# X78: does the code with the split year leave the bits of a year on one card alone? capacity_chain.jl with the code before (OLD, a folder with barrier/ and hpc/ of the commit of main the branch is merged with: git archive) and with this one, from the same start on the same card: campaigns/H112/income_same.jl compares every number of the steps.
# 40 nodes hourly, ten steps with the options of the full grid, windows of 20 stores among them (campaigns/H112/income_test.sbatch); then the full grid from H112's record of step 792 to 795 with that campaign's options, but 9 + 8 rounds in the one step that has them.
#   sbatch barrier/gpu/test/same_bits.sbatch        from the root of the code to be tested
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=x78-bits --nice=2000 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=250G --time=1:00:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/X78/bits_%j.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; OLD=$R/X78/old; T=$R/X78/bits; D=$R/H108/start1; rm -rf $T; way="correctors=4 most=200 way=short shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 patience=0 shorten=10 learned=level rough=0.02 wall=0.25 cgmost=1200 eps=0.1 calm=9"
go() { mkdir -p $T/$2; bash $1/barrier/gpu/run.sh 16 $1/barrier/gpu/scripts/capacity_chain.jl $3 $4 $5 dir=$T/$2 $way ${@:6}; }
same() { bash $R/perf/j.sh 2 campaigns/H112/income_same.jl $T/$1/K_E68.jls $T/$2/K_E68.jls $3 $4; }
small="$D/fixed.jls $D/K_E68.jls 10 relax=20 hold=3 always=1 labels=16 window=20 direction=$R/H108/widths/direction.jls"
go $OLD old $small; go $PWD new $small; same old new 1 10
big="$R/H109/fixed.jls $R/H112/long0/K_E68.jls 795 relax=8 hold=20 always=1 check=23 checks=1:1 labels=-1 window=800 direction=$R/H112/again/E68_301/direction.jls"
go $OLD old_big $big; go $PWD new_big $big; same old_big new_big 793 795
