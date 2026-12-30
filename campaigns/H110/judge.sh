#!/bin/bash
# H110: the rule of X63.   bash campaigns/H110/judge.sh        from the root of the code; into runs/H110/verdict.txt
R=/p/tmp/hellmann/esm/runs; j="bash $R/perf/j.sh 4"; S=$R/H110/split
{ $j $PWD/campaigns/H110/judge.jl $R $S; for a in A B C; do for n in all old; do [ -f $S/${a}_606_$n.jls ] || continue; echo "== point 3, arm $a, steps without rounds, $([ $n = all ] && echo all ages || echo the older half of the ages) (0.25)"; $j $PWD/theory/scripts/check_price_bias.jl $S/${a}_505_$n.jls $S/${a}_606_$n.jls; done; done; } 2>&1 | tee $R/H110/verdict.txt
