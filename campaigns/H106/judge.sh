#!/bin/bash
# H106, the whole rule: bash campaigns/H106/judge.sh        from the root of the pinned code; into runs/H106/verdict.txt
R=/p/tmp/hellmann/esm/runs; j="bash $R/perf/j.sh 2"; A=$R/H106/run/share_505.jls; B=$R/H106/run/share_606.jls
{ $j campaigns/H106/judge.jl $R; echo "== points 1 to 6 (H86)"; $j campaigns/H103/judge.jl $A $B; echo "== shifts of the sums by the price errors (0.25)"; $j theory/scripts/check_price_bias.jl $A $B; } 2>&1 | tee $R/H106/verdict.txt
