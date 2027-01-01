#!/bin/bash
# H123 (X84), part (b): the mean capacities of the last 700 steps of every point at five running costs of gas (65, 92, 130, 206, 326 EUR/MWh). Some minutes. After a preemption the same line.
#   POINTS=19 sbatch campaigns/H123/dispatch.sbatch;   sbatch campaigns/H123/dispatch.sbatch (all 32 tasks of steps.sbatch)
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h123-dispatch --nice=5000 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=60G --time=3:00:00 --exclude=csl14c243 --export=ALL --open-mode=append --output=/p/tmp/hellmann/esm/runs/H123/dispatch.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; I=$R/H123; git log --oneline -1 | cat; l=; for i in ${POINTS:-$(seq 32)}; do f=$I/$i/start/point/fixed.jls; q=$I/$i/run/from.jls; [ $i = 19 ] && { f=$I/19/start/fixed.jls; q=$I/19/end.jls; }; l="$l $f,$q"; done
bash barrier/gpu/run.sh 16 barrier/gpu/scripts/at_prices.jl $R/H69/input/free_40_t1.jls $I/dispatch.jls last=700 fuels=0.5,0.7083333333333334,1,1.5833333333333333,2.5 $l
