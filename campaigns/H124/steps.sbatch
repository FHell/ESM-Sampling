#!/bin/bash
# H124 (X85), first part: the chain with a fifth of the slack at the true costs from two starts, 40 nodes hourly, fixed weather. One card, about an hour a task. After a preemption the same line.
#   sbatch --array=0,1%1 campaigns/H124/steps.sbatch      from the root of the pinned code, after prepare.sbatch; then judge: SLACK=5 julia campaigns/H124/settled.jl REF 0/run/from.jls 1/run/from.jls 700
# As H123's points: 300 steps with widths from the capacities at the start, then widths from steps 201 to 300 and up to step 1200, the last 700 count; not settled: once to 1600. r, and with it the widths: H108's through the root of 5 (widths.jl).
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h124 --nice=3000 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=60G --time=3:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H124/steps_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; H=campaigns/H124; A=$R/H124/start_$i; I=$R/H124/$i; j="bash $R/perf/j.sh 4"; G="bash barrier/gpu/run.sh 16 barrier/gpu/scripts"; ref=$R/H118/R/1/K_E68.jls; W=$R/H108/widths/direction.jls; export SLACK=5; mkdir -p $I; git log --oneline -1 | cat
K=$A/from.jls; P=$A/fixed.jls; [ -s $K ] || { $G/first_centre.jl $A/fixed0.jls $A/first.jls $K.new correctors=4; mv $K.new $K; }
[ -s $P ] || { ESM_REACTANT_VARIANT=cpu bash $R/perf/j.sh 16 barrier/gpu/scripts/prepare_steps.jl $K $P.new zones=16; mv $P.new $P; }
[ -s $I/widths1.jls ] || $j $H/widths.jl $W $ref $K -1 $K $I/widths1.jls $SLACK
same="learned=level rough=0.02 correctors=4 most=200 way=short shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 patience=0 calm=9 relax=20 shorten=10 checkrounds=80 wall=0.25 labels=-1 cgmost=2000"; go() { $G/capacity_chain.jl $P "$@" $same; }
go $K 300 dir=$I/first always=10 hold=50 check=0 direction=$I/widths1.jls
[ -s $I/widths2.jls ] || $j $H/widths.jl $W $ref $I/first/from.jls 200 $K $I/widths2.jls $SLACK
n=1200; [ -e $I/longer ] && n=1600; go $I/first/from.jls $n dir=$I/run hold=50 check=500 direction=$I/widths2.jls
if ! $j $H/settled.jl $ref $I/run/from.jls && [ ! -e $I/longer ]; then touch $I/longer; go $I/first/from.jls 1600 dir=$I/run hold=50 check=500 direction=$I/widths2.jls; $j $H/settled.jl $ref $I/run/from.jls || echo "START $i NOT SETTLED after 1600 steps"; fi
