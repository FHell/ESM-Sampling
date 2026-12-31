#!/bin/bash
# H118: limits 1 to 3 of X80 and its reports.   bash campaigns/H118/judge.sh        from the root of the code; into runs/H118/verdict.txt
R=/p/tmp/hellmann/esm/runs; bash $R/perf/j.sh 4 $PWD/campaigns/H118/judge.jl $R/H118 $R/H116/E 2>&1 | tee $R/H118/verdict.txt
