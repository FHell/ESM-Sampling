#!/bin/bash
# The coarse space of the levels added or projected with the capacities held (theory/28 par. 28.7, Lemma 87), at the arrived state of H74 (256 nodes x 2 920 steps).
#   sbatch campaigns/H82/hold.sbatch         from the repository root
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-h82w2 --ntasks=1 --cpus-per-task=32 --mem=100G --time=4:00:00 --output=/p/tmp/hellmann/esm/runs/H82/slow/hold.txt
I=/p/tmp/hellmann/esm/runs/H74/input
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; git log --oneline -1 | cat
exec julia --startup-file=no --project=. -t 32 barrier/scripts/coarse_ways.jl data=$I/free_256_t3.jls from=$I/near_n256_T2920_b167.jls factor=167 its=1500 zones=1 hold=capacities
