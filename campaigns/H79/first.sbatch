#!/bin/bash
# Before X39 (theory/NEXT_EXPERIMENTS.md): an early state of 256 nodes at 3-hour steps with the near-optimal capacities of H74 (start A, 40 rounds, k by the formula: 39), and on it one round's system solved with 16 zones, with vectors per group and zone, and with 64 zones.
#   sbatch campaigns/H79/first.sbatch        from a checkout that stays as it is
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-x39f --ntasks=1 --cpus-per-task=32 --mem=200G --time=8:00:00 --output=/p/tmp/hellmann/esm/runs/H79/first/log.txt
W=/p/tmp/hellmann/esm/runs/H79/first; P=/p/tmp/hellmann/esm/runs/H74/input/fixed_256_t3.jls
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; lscpu | grep "Model name"; git log --oneline -1 | cat; J="julia --startup-file=no --project=. -t 32"
$J barrier/scripts/stage_c.jl A 39 40 seed=1 form=net round=gauss alpha=0.85 init=lewis e=0.35 own=on burn=10 solver=cg tol=0.03 region=4 blocks=coupling most=16 least=0.002 zones=16 tiny=on every=pick settle=50 pairs=off keep=5 dir=$W data=$P tag=_first || exit 1
$J theory/scripts/check_group_coarse.jl $P $W/C_A_*_first.jls z:1:16 sz:1:16:16 sz:1:64:16
