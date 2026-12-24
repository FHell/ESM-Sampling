#!/bin/bash
# E62 with rounds that lose no digits (E64): coupled pairs of chains at 40 nodes x 24 h, k = 40, solver=cg (tol 0.1, blocks of 4 store nodes), 1 200 rounds (barrier/scripts/coupled.jl).
#   sbatch barrier/scripts/e64_coupled.sbatch          from the root of a pinned checkout; tasks: form (burn, net) x seed (1, 2). About 15 minutes each.
# K, PAIRS (environment): another k, pairs in time only in the first PAIRS rounds.
# Written to $OUT/<form>/: coupled_s<seed>.jls and the text s<seed>.txt. A requeued task starts again from the beginning.
#SBATCH --account=icone
#SBATCH --partition=priority
#SBATCH --qos=standby
#SBATCH --requeue
#SBATCH --job-name=e64-coupled
#SBATCH --array=1-4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=1:30:00
#SBATCH --output=/p/tmp/hellmann/esm/logs/%x-%A_%a.out
cd "$SLURM_SUBMIT_DIR" || exit 2
export ESM_REACTANT_VARIANT=cpu; . hpc/env.sh; esm_load_julia || exit 2
i=$((SLURM_ARRAY_TASK_ID - 1)); form=burn; [ $((i / 2)) = 1 ] && form=net; seed=$((i % 2 + 1))
dir="${OUT:-/p/tmp/hellmann/esm/runs/E64/coupled}/$form"; mkdir -p "$dir"
srun julia --startup-file=no --project=. -t 4 barrier/scripts/coupled.jl $seed k=${K:-40} pairs=${PAIRS:-1200} alpha=0.85 rounds=1200 warm=tilt:50 form=$form solver=cg tol=0.1 region=4 dir="$dir" > "$dir/s$seed.txt" 2>&1
