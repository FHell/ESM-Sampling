#!/bin/bash
# H122 (X83), GPU part: the years of a SET at the 8 states of H120, with two prices, the full steps first; price files with `cut` and `shed`. After a preemption the same line. MORE=gas:20000: every state with so much more of a kind, in files of their own.
#   SET=name YEARS=1941,1963,1987 [MORE=gas:20000] [VIA=8: 1987 had no centre at its state 2 by the four ways]   sbatch --export=ALL campaigns/H122/states.sbatch      from the root of the pinned code
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h122-states --nice=2000 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=200G --time=8:00:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H122/states_%j.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; I=$R/H122/$SET; H=$R/H118/R; x=${MORE:+_${MORE/:/_}}; git log --oneline -1 | cat
bash barrier/gpu/run.sh 16 barrier/gpu/scripts/screen_states.jl $I $I/states$x.jls $YEARS against=net2013 from=480 states=0.375,0.875 band=Inf passes=1 skip=1 again=1 way=short ${MORE:+more=$MORE} ${VIA:+via=$VIA} prices=$I/prices$x problem=$I/free_40_net2013.jls $H/1/K_E68.jls $H/2/K_big.jls $H/3/K_E68.jls $H/4/K_big.jls
