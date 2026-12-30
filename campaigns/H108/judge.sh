#!/bin/bash
# H108: the points of X53 (H102's judge; its limit in point 4 is replaced by 37 steps), the points of this run's own rule and the shifts of the sums by the price errors apart for steps with rounds (rule, point 6 a: 0.25) and without (a report).   bash campaigns/H108/judge.sh        from the root of the code; into runs/H108/verdict.txt
R=/p/tmp/hellmann/esm/runs; j="bash $R/perf/j.sh 4"; A=$R/H108/run/K_E68.jls; B=$R/H108/run/K_big.jls; S=$R/H108/split
{ $j campaigns/H102/judge.jl $A $B; echo "== more"; $j campaigns/H108/more.jl $R $S; for w in with without; do echo "== shifts of the sums by the price errors, steps $w rounds (0.25)"; $j theory/scripts/check_price_bias.jl $S/E68_$w.jls $S/big_$w.jls; done; } 2>&1 | tee $R/H108/verdict.txt
