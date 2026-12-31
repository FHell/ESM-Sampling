#!/bin/bash
# European cut-outs of ERA5, one year per task, into the scratch folder (hpc/prepare_data.sh era5cut; 0.63 GB written and about 60 GB read per year). Few at a time: the archive is shared by the institute.
# A task that is requeued keeps the finished months; a year with a missing file ends with exit code 3 and writes nothing.
#   ESM_CODE=<clone> sbatch --array=1940-1942%3 hpc/jobs/era5_cut.sbatch        a trial for time and size; then the rest: --array=1943-2025%4
#   then: ESM_CODE=<clone> sbatch hpc/jobs/era5_long40.sbatch
#SBATCH --account=icone
#SBATCH --partition=priority
#SBATCH --qos=standby
#SBATCH --requeue
#SBATCH --job-name=esm-era5cut
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --chdir=/p/tmp/hellmann/esm
#SBATCH --output=/p/tmp/hellmann/esm/logs/%x-%A_%a.out
export UV_OFFLINE=1; time bash "${ESM_CODE:-/p/projects/coen/esm/ESM-Sampling}/hpc/prepare_data.sh" era5cut "$SLURM_ARRAY_TASK_ID"
