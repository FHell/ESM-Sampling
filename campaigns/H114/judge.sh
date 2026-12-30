#!/bin/bash
# H114: the points of X64 against H111's reference.   bash campaigns/H114/judge.sh        into runs/H114/verdict.txt
R=/p/tmp/hellmann/esm/runs; j="bash $R/perf/j.sh 4"; S=$R/H114/split
{ $j $PWD/campaigns/H111/judge.jl $R $S H114 R:20:4; for n in all old; do echo "== point 3, steps without rounds, $n ages (0.25)"; $j $PWD/theory/scripts/check_price_bias.jl $S/R_*_$n.jls; done; } 2>&1 | tee $R/H114/verdict.txt
