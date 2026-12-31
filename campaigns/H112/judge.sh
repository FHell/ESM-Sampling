#!/bin/bash
# H112: the five points of X65 for the count.   bash campaigns/H112/judge.sh [steps=N]; LONG=1 before it: the second count, into verdict_long.txt.       From the root of the code; into runs/H112/verdict.txt (with steps= only to the screen). 40 GB
R=/p/tmp/hellmann/esm/runs; j="bash $R/perf/j.sh 4"; S=$R/H112/judge/split; v=verdict.txt; D=$R/H112/count; [ -z "$LONG" ] || { v=verdict_long.txt; D=$R/H112/long; set -- hold=50 side=side_long "$@"; }; o=/dev/null; case "$*" in *steps=*) ;; *) o=$R/H112/$v ;; esac
{ $j $PWD/campaigns/H112/judge.jl $D/K_E68.jls $D/K_big.jls $S "$@"; echo "== 4. side checks in steps without rounds: shift of every kind's sum at most 0.25 spreads"; $j $PWD/theory/scripts/check_price_bias.jl $S/E68.jls $S/big.jls first=$(cat $S/first); } 2>&1 | tee $o
