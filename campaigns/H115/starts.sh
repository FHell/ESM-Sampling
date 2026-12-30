#!/bin/bash
# H115: H108's two starts with a fresh seed each.   bash campaigns/H115/starts.sh        from the root of the code
set -e; R=/p/tmp/hellmann/esm/runs
bash $R/perf/j.sh 2 $PWD/campaigns/H115/start.jl $R/H108/start1/K_E68.jls $R/H115/start3/K_E68.jls 50505
bash $R/perf/j.sh 2 $PWD/campaigns/H115/start.jl $R/H108/start2/K_big.jls $R/H115/start4/K_big.jls 60606
