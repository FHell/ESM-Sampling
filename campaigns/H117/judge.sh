#!/bin/bash
# H117: point 1 of X71 against H115's reference and the side checks, then the report on the heat.   bash campaigns/H117/judge.sh        from the root of the code; into runs/H117/verdict.txt
# The lines on sums, velocities and times are those of the run, the same under Y1 and Y2; M, the residuals and the seconds are those of year 1 and year 2 (campaigns/H117/split.jl).
R=/p/tmp/hellmann/esm/runs; j="bash $R/perf/j.sh 4"; S=$R/H117/split
{ $j $PWD/campaigns/H117/split.jl $R; for y in Y1 Y2; do $j $PWD/campaigns/H115/judge.jl $R $S/$y $y:50:H117/split; done; echo "== side checks of the mean force, steps without rounds (0.25)"; $j $PWD/theory/scripts/check_price_bias.jl $S/mean_*.jls; for y in Y1 Y2; do echo "== side checks of $y alone"; $j $PWD/theory/scripts/check_price_bias.jl $S/$y/${y}_*.jls; done
  echo "== report: the work of the held parts; the heat in the mean force is the mean over both years"; $j $PWD/theory/scripts/check_held_work.jl $S/Y*/*/K_*.jls; } 2>&1 | tee $R/H117/verdict.txt
