#!/bin/bash
# One H100, preemptible: sbatch barrier/gpu/gpu.sbatch SCRIPT args... (script: from this folder; from the repository root)
#SBATCH --account=icone
#SBATCH --partition=gpu
#SBATCH --qos=gpupreempt
#SBATCH --gres=gpu:1
#SBATCH --job-name=e81-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=00:20:00
#SBATCH --chdir=/p/projects/coen/esm/ESM-Sampling/barrier/gpu
#SBATCH --output=/p/tmp/hellmann/esm/runs/E81/%x-%j.out
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,clocks.max.mem --format=csv
exec bash /p/projects/coen/esm/ESM-Sampling/barrier/gpu/run.sh 16 "$@"
