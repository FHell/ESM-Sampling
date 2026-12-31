#!/bin/bash
# H120 (X82 f): the centres of all 86 years of ERA5 at the states 880 and 1380 of H118's four R runs, the 8 states of H119's first half; no factors (band=Inf). After a preemption the same line: it goes on from its file. Beside them net2013 as in H119 (its files are linked).
#   sbatch campaigns/H120/states.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h120-states --nice=2000 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=200G --time=6:00:00 --exclude=csl14c243 --export=ALL --output=/p/tmp/hellmann/esm/runs/H120/states_%j.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; I=$R/H120; H=$R/H118/R; cat commit 2>/dev/null || git log --oneline -1 | cat; for x in first fixed; do ln -sf $R/H119/${x}_net2013.jls $I/; done
bash barrier/gpu/run.sh 16 barrier/gpu/scripts/screen_states.jl $I $I/${OUT:-states}.jls ${YEARS:-$(seq -s, 1940 2025)} against=net2013 from=480 states=0.375,0.875 band=Inf passes=1 $H/1/K_E68.jls $H/2/K_big.jls $H/3/K_E68.jls $H/4/K_big.jls
