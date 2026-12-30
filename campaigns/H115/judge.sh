#!/bin/bash
# H115: the points of its rule; the side checks of arm N in steps without rounds.   bash campaigns/H115/judge.sh        from the root of the code; into runs/H115/verdict.txt
R=/p/tmp/hellmann/esm/runs; j="bash $R/perf/j.sh 4"; S=$R/H115/split
{ $j $PWD/campaigns/H115/judge.jl $R $S; echo "== point 3 of N by its side checks, steps without rounds (0.25)"; $j $PWD/theory/scripts/check_price_bias.jl $S/N_*.jls; } 2>&1 | tee $R/H115/verdict.txt
