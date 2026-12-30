#!/bin/bash
# H116: the points of H115's arm N for E (M 50), against H115's reference.   bash campaigns/H116/judge.sh        from the root of the code; into runs/H116/verdict.txt
R=/p/tmp/hellmann/esm/runs; j="bash $R/perf/j.sh 4"; S=$R/H116/split
{ $j $PWD/campaigns/H115/judge.jl $R $S E:50:H116; echo "== point 3 by its side checks, steps without rounds (0.25)"; $j $PWD/theory/scripts/check_price_bias.jl $S/E_*.jls; echo "== report: the work of the held part"; $j $PWD/theory/scripts/check_held_work.jl $R/H116/E/*/K_*.jls; } 2>&1 | tee $R/H116/verdict.txt
