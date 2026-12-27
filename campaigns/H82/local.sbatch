#!/bin/bash
# Theory/28 par. 28.7: coarse vectors from one eigenproblem per block over the whole year, 40 nodes daily, at the state runs/H82/small (near_optimal.jl factor=3.97 tol=1e-3 stop=1e-2 region=8 tiny=on).
#   sbatch campaigns/H82/local.sbatch         from the repository root
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-h82l --ntasks=1 --cpus-per-task=32 --mem=60G --time=4:00:00 --output=/p/tmp/hellmann/esm/runs/H82/small/local.txt
source hpc/env.sh; esm_load_julia; git log --oneline -1 | cat
exec julia --startup-file=no --project=. -t 32 barrier/scripts/local_vectors.jl data=/p/projects/coen/esm/campaigns/H58/data/free_40_t24.jls from=/p/tmp/hellmann/esm/runs/H82/small/near_n40_T365_b3.97_tiny.jls factor=3.97 full=on
