#!/bin/bash
# H88: what the chains on the GPU need beside the records of starts.sbatch (barrier/gpu/scripts/prepare.jl), some 2 minutes.
#   sbatch --array=1-2 [--dependency=afterok:<starts>] campaigns/H88/prepare.sbatch       1: A, 2: B; from the repository root
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=h88-prep --ntasks=1 --cpus-per-task=16 --mem=80G --time=1:00:00 --output=/p/tmp/hellmann/esm/runs/H88/prepare_%a.txt
R=/p/tmp/hellmann/esm/runs; s=$(echo AB | cut -c$SLURM_ARRAY_TASK_ID); export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; git log --oneline -1 | cat
exec julia --startup-file=no --project=. -t 16 barrier/gpu/scripts/prepare.jl $R/H69/input/fixed_40_t1.jls $(ls $R/H88/start/C_${s}_k38_*P0_n40_t1.jls) $R/H88/start/$s.fixed.jls
