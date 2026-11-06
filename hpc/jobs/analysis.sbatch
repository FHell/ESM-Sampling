#!/bin/bash
# Short analysis job (preemptible standby QOS, requeued; never the priority QOS, CLAUDE.md):
#   sbatch hpc/jobs/analysis.sbatch <campaign> <config> script <path> [args...]
#SBATCH --account=icone
#SBATCH --partition=priority
#SBATCH --qos=standby
#SBATCH --requeue
#SBATCH --job-name=esm-ana
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --chdir=/p/tmp/hellmann/esm
#SBATCH --output=/p/tmp/hellmann/esm/logs/%x-%j.out
ESM_PROJ=${ESM_PROJ:-/p/projects/coen/esm}
exec bash "$ESM_PROJ/campaigns/$1/code/hpc/run.sh" "$@"
