#!/bin/bash
# One H100, preemptible: sbatch gpu_trial/gpu.sbatch SCRIPT args... (a script of this folder; from the repository root)
#SBATCH --account=icone
#SBATCH --partition=gpu
#SBATCH --qos=gpupreempt
#SBATCH --gres=gpu:1
#SBATCH --job-name=e79-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=00:40:00
#SBATCH --chdir=/p/projects/coen/esm/ESM-Sampling/gpu_trial
#SBATCH --output=/p/tmp/hellmann/esm/runs/E79/%x-%j.out
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,clocks.max.mem --format=csv
exec bash /p/projects/coen/esm/ESM-Sampling/gpu_trial/run.sh 16 "$@"
