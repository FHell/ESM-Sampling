#!/bin/bash
# 32: one weather year per task (22 years), `sbatch theory/scripts/check_weather_cost.sbatch best` first, then `… fixed` after `check_weather_cost.py caps`.   From the repository root.
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-theory-st --ntasks=1 --cpus-per-task=4 --mem=12G --time=2:00:00 --array=1-22 --exclude=csp14c04,csp14c06,csp14c07,csp14c08,csp14c11 --output=/p/tmp/hellmann/esm/theory/weather/log_%a_%j.txt
O=/p/tmp/hellmann/esm/theory/weather; P="/p/projects/coen/esm/env/venv/bin/python -u -W ignore -I theory/scripts/check_weather_cost.py"; export OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1; y=$((2000+SLURM_ARRAY_TASK_ID))
if [ "$1" = best ]; then $P best $y $O; else for r in ${@:2}; do $P fixed $y $O $O/$r.npy $r & done; wait; fi
