#!/bin/bash
# 27 §27.11. sbatch --array=0-1 theory/scripts/check_capacity_curvature.sbatch   from the repository root (0: 40 nodes, 1: 256 nodes, daily)
# --array=10-16 --time=1:00:00: the 40 nodes of the capacity runs (10: at the centre; 11 to 16: capacities of states 1 to 6 of extract_capacity_states.jl, state_1 to 6.txt; 21 to 26: fresh_1 to 6.txt)
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-theory-st --ntasks=1 --cpus-per-task=16 --mem=40G --time=6:00:00 --output=/p/tmp/hellmann/esm/theory/curvature_%a.txt
D=/p/projects/coen/esm/campaigns/H58/data; Q=/p/tmp/hellmann/esm/theory; i=$SLURM_ARRAY_TASK_ID; S="/p/tmp/hellmann/esm/runs/E68/free_n40_t24.jls 1"
O=("$D/free_40_t24.jls 3.97 $Q/curvature_$i.bin" "$D/free_256_t24.jls 20.9 $Q/curvature_$i.bin"); O[10]="$S $Q/curvature_$i.bin"; for j in 1 2 3 4 5 6; do O[$((10+j))]="$S $Q/curvature_$i.bin $Q/state_$j.txt"; done; for j in 1 2 3 4 5 6; do O[$((20+j))]="$S $Q/curvature_$i.bin $Q/fresh_$j.txt"; done
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1
O[30]="$S $Q/curvature_$i.bin weights"      # 30: the centre with weights that add up to n
for j in 1 2 3 4 5 6 7 8; do O[$((40+j))]="$D/free_256_t24.jls 20.9 $Q/curvature_256.bin part=$j/8"; done      # 41 to 48: 256 nodes in eight parts, about an hour each
O[49]="$D/free_40_t24.jls 3.97 $Q/curvature_part_test.bin part=1/8"      # 49: a test of the parts
O[50]="/p/tmp/hellmann/esm/runs/H69/input/free_40_t1.jls 95.28 $Q/curvature_40_hourly.bin"      # 50: 40 nodes hourly (X59), at the coldness of H69
for j in 1 2 3 4; do O[$((50+j))]="/p/tmp/hellmann/esm/runs/H69/input/free_40_t1.jls 95.28 $Q/curvature_40_hourly.bin part=$j/4"; done      # 51 to 54: the same in four parts, 1.5 hours each (the whole takes 5)
exec julia --startup-file=no --project=. -t ${SLURM_CPUS_PER_TASK:-16} theory/scripts/check_capacity_curvature.jl ${O[$i]}
