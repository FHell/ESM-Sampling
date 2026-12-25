#!/bin/bash
#SBATCH --partition=priority --qos=standby --account=icone --requeue
#SBATCH --job-name=esm-h56s --cpus-per-task=8 --mem=120G --time=6:00:00 --array=1-2
#SBATCH --output=/p/tmp/hellmann/esm/runs/H56/scores/slurm_%a.log
# scores of the two starts of X25b (H53 A, H56 B); links made before by campaigns/H56/arms.sh /p/tmp/hellmann/esm/runs/H56/scores
t=$([ "$SLURM_ARRAY_TASK_ID" = 1 ] && echo lag || echo ends)
source /p/projects/coen/esm/ESM-Sampling/hpc/env.sh; esm_load_julia
julia --startup-file=no --project=/p/projects/coen/esm/ESM-Sampling -t 8 /p/projects/coen/esm/ESM-Sampling/barrier/scripts/scores_c.jl /p/tmp/hellmann/esm/runs/H56/scores n256_t3 data=/p/projects/coen/esm/campaigns/H53/data every=5 window=5 list=1 tau=$t > /p/tmp/hellmann/esm/runs/H56/scores/scores_$t.txt
