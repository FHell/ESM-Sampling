#!/bin/bash
# sectors/data/build_year.sh as a job, submitted from the repository's root (sectors/data/README.md):
#   sbatch sectors/data/build_year.sbatch <regions> [year]                    the build, offline, standby
#   sbatch --partition=io --qos=io --cpus-per-task=4 --mem=16G --time=12:00:00 sectors/data/build_year.sbatch <regions> <year> fetch
#SBATCH --account=icone
#SBATCH --partition=priority
#SBATCH --qos=standby
#SBATCH --requeue
#SBATCH --job-name=esm-sectors
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --exclude=csp14c08
#SBATCH --time=12:00:00
#SBATCH --output=/p/tmp/hellmann/esm/logs/%x-%j.out
bash "${ESM_CODE:-$SLURM_SUBMIT_DIR}/sectors/data/build_year.sh" "$1" "${2:-2013}" "${3:-build}"
