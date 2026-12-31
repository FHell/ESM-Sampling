#!/bin/bash
# model40_era5.h5: 40 nodes with every year of ERA5 that era5_cut.sbatch has made complete (hpc/prepare_data.sh era5long40). All years are in memory at once: about 100 GB for 85 (an estimate from the grid cells that are used).
#SBATCH --account=icone
#SBATCH --partition=priority
#SBATCH --qos=standby
#SBATCH --requeue
#SBATCH --job-name=esm-era5long
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --chdir=/p/tmp/hellmann/esm
#SBATCH --output=/p/tmp/hellmann/esm/logs/%x-%j.out
export UV_OFFLINE=1; time bash "${ESM_CODE:-/p/projects/coen/esm/ESM-Sampling}/hpc/prepare_data.sh" era5long40
