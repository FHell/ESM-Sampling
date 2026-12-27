#!/bin/bash
# 27 §27.11. sbatch --array=0-1 theory/scripts/check_capacity_curvature.sbatch   from the repository root (0: 40 nodes, 1: 256 nodes, daily); after task 0: --array=2-4 --time=1:00:00 (40 nodes at three other places of the law)
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-theory-st --ntasks=1 --cpus-per-task=16 --mem=40G --time=6:00:00 --output=/p/tmp/hellmann/esm/theory/curvature_%a.txt
D=/p/projects/coen/esm/campaigns/H58/data; Q=/p/tmp/hellmann/esm/theory/curvature_; i=$SLURM_ARRAY_TASK_ID; S="$D/free_40_t24.jls 3.97"
O=("$S $Q$i.bin" "$D/free_256_t24.jls 20.9 $Q$i.bin"); for j in 2 3 4; do O[$j]="$S $Q$i.bin ${Q}0.bin $j 1e-3"; done
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1
exec julia --startup-file=no --project=. -t 16 theory/scripts/check_capacity_curvature.jl ${O[$i]}
