#!/bin/bash
# H112: the five points of X65 for the count.   bash campaigns/H112/judge.sh [steps=N]       from the root of the code; into runs/H112/verdict.txt (with steps= only to the screen). 40 GB
R=/p/tmp/hellmann/esm/runs; j="bash $R/perf/j.sh 4"; S=$R/H112/judge/split; o=/dev/null; [ -n "$1" ] || o=$R/H112/verdict.txt
{ $j $PWD/campaigns/H112/judge.jl $R/H112/count/K_E68.jls $R/H112/count/K_big.jls $S $1; echo "== 4. side checks in steps without rounds: shift of every kind's sum at most 0.25 spreads"; $j $PWD/theory/scripts/check_price_bias.jl $S/E68.jls $S/big.jls first=512; } 2>&1 | tee $o
