#!/bin/bash
# E64, step 3: the Gaussian round solved by conjugate gradients at 40, 76 and 256 nodes x 365 days on 16 threads: iterations, acceptance, K_t, seconds by part (barrier/scripts/cg_trial.jl).
#   sbatch barrier/scripts/e64_step3.sbatch          from the root of a pinned checkout; tasks: nodes (40, 76, 256) x arrived state of H36 (start A, B). At most 20 minutes each.
# k from 0.25 m sqrt(k) exp(-k/2) <= 0.1 with m limits: 32 (40), 33 (76), 35 (256). Accuracy 0.1, blocks of 4 and 8 store nodes, form without burning, 200 rounds each.
# Then start A alone on 8, 4 and 1 threads, 10 rounds with blocks of 4, on the same node: how every part scales. The texts go to $OUT, a requeued task starts again.
#SBATCH --account=icone
#SBATCH --partition=priority
#SBATCH --qos=standby
#SBATCH --requeue
#SBATCH --job-name=e64-step3
#SBATCH --array=1-6
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=2:00:00
#SBATCH --output=/p/tmp/hellmann/esm/logs/%x-%A_%a.out
cd "$SLURM_SUBMIT_DIR" || exit 2
export ESM_REACTANT_VARIANT=cpu; . hpc/env.sh; esm_load_julia || exit 2
i=$((SLURM_ARRAY_TASK_ID - 1)); H36=/p/tmp/hellmann/esm/runs/H36; s=A; [ $((i % 2)) = 1 ] && s=B
case $((i / 2)) in 0) n=40; k=32; job=4144707; a=1;; 1) n=76; k=33; job=4144707; a=5;; 2) n=256; k=35; job=4144708; a=9;; esac
state=$H36/H36-n${n}_t24-${job}_$((a + i % 2))/C_${s}_k4_np1_s1netL99_n${n}_t24.jls; [ -f "$state" ] || { echo "no $state"; exit 2; }
out="${OUT:-/p/tmp/hellmann/esm/runs/H45/step3}"; mkdir -p "$out"
trial() { srun julia --startup-file=no --project=. -t $1 barrier/scripts/cg_trial.jl "$state" form=net k=$k rounds=$2 data=/p/projects/coen/esm/campaigns/H35/data/n${n}_t24.jls "${@:4}" > "$out/n${n}_${s}_$3.txt" 2>&1; }
trial 16 ${ROUNDS:-200} t16 K=1 cg:0.1:4:0 cg:0.1:8:0 || exit 1
[ $s = A ] && for t in 8 4 1; do trial $t 10 t$t cg:0.1:4:0 || exit 1; done; exit 0
