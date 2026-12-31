#!/bin/bash
# H120 (X82 f), CPU part: as campaigns/H119/prepare.sbatch, for the years 1940 to 2025 of ERA5 (data/processed/model40_era5.h5). About 5 minutes a task. Stops if a year differs from NASA POWER's 2013 in anything but the weather.
#   sbatch --array=1-86%30 campaigns/H120/prepare.sbatch      from the root of the pinned code; year = 1939 + index
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=h120-prep --ntasks=1 --cpus-per-task=4 --mem=24G --time=1:00:00 --exclude=csp14c08 --output=/p/tmp/hellmann/esm/runs/H120/prep_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; I=$R/H120; n=$((1939 + SLURM_ARRAY_TASK_ID)); j="bash $R/perf/j.sh 4"; D=$I/free_40_$n.jls; cat commit 2>/dev/null || git log --oneline -1 | cat
[ -s $D ] || $j barrier/scripts/extract_series.jl campaigns/H69/configs/t1.toml $D data=/p/projects/coen/esm/data/processed/model40_era5.h5 dt=1 year=$n
w=$($j campaigns/H120/same_problem.jl $R/X81/free_40_2013.jls $D | grep "^differ: "); echo "$w"; [ "$w" = "differ: .cren: values | .dnet: values | .free.gens[*].avail: values | .free.load: values | .free.year: values" ] || [ "$w" = "differ: .cren: values | .dnet: values | .free.gens[*].avail: values | .free.load: values" ] || { echo "another problem than NASA POWER's"; exit 1; }
export ESM_REACTANT_VARIANT=cpu; H=$R/H118/R; $j barrier/gpu/scripts/mean_capacities.jl $D $I/mean_$n.jls 480 $H/1/K_E68.jls $H/2/K_big.jls $H/3/K_E68.jls $H/4/K_big.jls
$j barrier/gpu/scripts/prepare_first.jl E68 $I/first_$n.jls data=$D near=$I/mean_$n.jls centre=inside factor=95.28 r=1.0353e-5 k=42 alpha=0.85 tol=0.1 acc=5e-2 stop=0.1 calm=9 relax=8 eps=0.1 gamma=0.5 seed=1
$j barrier/gpu/scripts/prepare_steps.jl $I/first_$n.jls $I/fixed_$n.jls zones=16
