#!/bin/bash
# H111: the rule of X64.   bash campaigns/H111/judge.sh        from the root of the code; into runs/H111/verdict.txt
R=/p/tmp/hellmann/esm/runs; j="bash $R/perf/j.sh 4"; S=$R/H111/split
{ $j $PWD/campaigns/H111/judge.jl $R $S; for a in D E; do for n in all old; do f=$(ls $S/${a}_*_$n.jls 2>/dev/null) || continue; echo "== point 3, arm $a, steps without rounds, $([ $n = all ] && echo all ages || echo the older half of the ages) (0.25)"; $j $PWD/theory/scripts/check_price_bias.jl $f; done; done; } 2>&1 | tee $R/H111/verdict.txt
