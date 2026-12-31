#!/bin/bash
# H119 (X82), card part: the centres of all years at common capacities, income by kind and week, and the correction of the capacities (rule in barrier/gpu/scripts/screen_years.jl). Not resumable: some minutes to an hour.
#   sbatch campaigns/H119/screen.sbatch       trial with two years: OUT=trial YEARS=2013,2010 sbatch --time=0:30:00 campaigns/H119/screen.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h119-screen --nice=2000 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=100G --time=2:00:00 --exclude=csl14c243 --export=ALL --output=/p/tmp/hellmann/esm/runs/H119/screen_%j.txt
set -eo pipefail; I=/p/tmp/hellmann/esm/runs/H119; cat commit 2>/dev/null || git log --oneline -1 | cat
bash barrier/gpu/run.sh 16 barrier/gpu/scripts/screen_years.jl $I $I/${OUT:-screen}.jls ${YEARS:-$(seq -s, 2001 2022)} beside=net2013
