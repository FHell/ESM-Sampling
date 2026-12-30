#!/bin/bash
# The starts of the fresh seeds, as H104 made its own.   bash campaigns/H111/starts.sh
R=/p/tmp/hellmann/esm/runs; mkdir -p $R/H111/start; for s in 707 808; do bash $R/perf/j.sh 2 $PWD/campaigns/H104/start.jl $R/H101/start1/K_E68_e0.15_s1.jls $R/H111/start/every_$s.jls $s; done
