#!/bin/bash
# The capacity solver at the arrived state of H74 (256 nodes x 2 920 steps), two more steps each: iterations and seconds with the coarse space of the levels (zones) added to the blocks, and with larger blocks.
# At 40 nodes daily zones save 2 % of the iterations of a whole run, regions of 8 nodes instead of 4 26 %, of 16 more (late steps 45 instead of 230).
#   sbatch --array=0-4 campaigns/H82/zones.sbatch         from the repository root
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-h82z --ntasks=1 --cpus-per-task=32 --mem=150G --time=2:00:00 --output=/p/tmp/hellmann/esm/runs/H82/zones/%a.txt
I=/p/tmp/hellmann/esm/runs/H74/input; O=("" "zones=16 few=4" "zones=64 few=4" "region=8" "region=16")
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; git log --oneline -1 | cat; i=$SLURM_ARRAY_TASK_ID; echo "options: ${O[$i]}"
exec julia --startup-file=no --project=. -t 32 barrier/scripts/near_optimal.jl data=$I/free_256_t3.jls from=$I/near_n256_T2920_b167.jls dir=/p/tmp/hellmann/esm/runs/H82/zones factor=167 tol=1e-3 stop=1e-6 most=2 count=off tiny=on save=0 tag=_z$i ${O[$i]}
