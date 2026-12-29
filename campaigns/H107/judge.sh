#!/bin/bash
# H107: the points of X53 (H102's judge), the shifts of the sums by the price errors apart for steps with and without rounds, the wide capacities, and the sums beside those of H102 (a report, no rule).   bash campaigns/H107/judge.sh        from the root of the pinned code; into runs/H107/verdict.txt
R=/p/tmp/hellmann/esm/runs; j="bash $R/perf/j.sh 4"; A=$R/H107/run/K_E68.jls; B=$R/H107/run/K_big.jls; S=$R/H107/split
{ $j campaigns/H102/judge.jl $A $B; echo "== more"; $j campaigns/H107/more.jl $R $S; for w in with without; do echo "== shifts of the sums by the price errors, steps $w rounds (0.25)"; $j theory/scripts/check_price_bias.jl $S/E68_$w.jls $S/big_$w.jls; done; } 2>&1 | tee $R/H107/verdict.txt
