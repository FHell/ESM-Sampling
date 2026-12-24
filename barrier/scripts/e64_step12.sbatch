#!/bin/bash
# E64, steps 1 and 2 at 40 nodes x 24 h: acceptance and seconds of the solve by conjugate gradients against the exact factor, 300 rounds per setting (barrier/scripts/cg_trial.jl).
#   sbatch barrier/scripts/e64_step12.sbatch          campaign H43, from its pinned code; tasks: form (net, burn) x k (34, 40). About 50 minutes each.
# Per refused round the parts of the ratio are listed: limits below 0, w(y)/w(x), residual (or factor correction). 999: one block over all stores, the exact factor with refinement.
#SBATCH --account=icone
#SBATCH --partition=priority
#SBATCH --qos=standby
#SBATCH --requeue
#SBATCH --job-name=e64-step12
#SBATCH --array=1-4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=2:00:00
#SBATCH --output=/p/tmp/hellmann/esm/logs/%x-%A_%a.out
cd /p/projects/coen/esm/campaigns/H43/code || exit 2
export ESM_REACTANT_VARIANT=cpu; . hpc/env.sh; esm_load_julia || exit 2
form=net; state=/p/tmp/hellmann/esm/runs/H36/H36-n40_t24-4144707_1/C_A_k4_np1_s1netL99_n40_t24.jls
[ $((SLURM_ARRAY_TASK_ID % 2)) = 0 ] && form=burn && state=/p/tmp/hellmann/esm/runs/H35/H35-n40_t24-4144282_2/C_B_k4_np1_s1L99_n40_t24.jls
k=34; [ "$SLURM_ARRAY_TASK_ID" -gt 2 ] && k=40
out=/p/tmp/hellmann/esm/runs/H43; mkdir -p $out
srun julia --startup-file=no --project=. -t 4 barrier/scripts/cg_trial.jl $state form=$form k=$k rounds=300 K=1 exact:0:0:0 exact:0:0:5 cg:0.1:4:0 cg:0.1:4:5 cg:0.3:4:0 cg:1:4:0 cg:0.1:1:0 cg:0.1:8:0 cg:0.1:16:0 cg:0.1:999:0:1 cg:0.1:999:5:1 > $out/n40_${form}_k$k.txt 2>&1
