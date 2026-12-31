#!/bin/bash
# H121 (X82 g), CPU part, as campaigns/H120/prepare.sbatch: the years of a file of the theory session (theory/scripts/draw_weather.jl), its demand already with its irregularity. SET: synthetic (runs/H121/synthetic_60.h5, 5001 to 5060) or the name of another file runs/H121/$FILE. About 5 minutes a task.
#   from the root of the pinned code, YEARS a list with commas, PER years a task, one after the other (at most 100 standby tasks in all):
#   SET=synthetic FILE=synthetic_60.h5 YEARS=$(seq -s, 5001 5060) PER=1 sbatch --export=ALL --array=0-59 campaigns/H121/prepare.sbatch
#   SET=drawn FILE=power_drawn_62.h5 YEARS=$(bash campaigns/H121/drawn_years.sh) PER=2 sbatch --export=ALL --array=0-30 campaigns/H121/prepare.sbatch       22 real years, 2 draws of the demand's irregularity each, 8 of 2003, 2010, 2022; numbers 100 x year + draw
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=h121-prep --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=24G --time=2:00:00 --exclude=csp14c08 --output=/p/tmp/hellmann/esm/runs/H121/prep_%A_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; I=$R/H121/$SET; mkdir -p $I; j="bash $R/perf/j.sh 4"; git log --oneline -1 | cat; IFS=, read -ra all <<< "$YEARS"; export ESM_REACTANT_VARIANT=cpu; H=$R/H118/R
for n in "${all[@]:SLURM_ARRAY_TASK_ID*PER:PER}"; do D=$I/free_40_$n.jls; [ -s $I/fixed_$n.jls ] && continue; echo "== $n"
[ -s $D ] || $j barrier/scripts/extract_series.jl campaigns/H69/configs/t1.toml $D data=$R/H121/$FILE dt=1 year=$n
$j campaigns/H120/same_problem.jl $R/X81/free_40_2013.jls $D
$j barrier/gpu/scripts/mean_capacities.jl $D $I/mean_$n.jls 480 $H/1/K_E68.jls $H/2/K_big.jls $H/3/K_E68.jls $H/4/K_big.jls
$j barrier/gpu/scripts/prepare_first.jl E68 $I/first_$n.jls data=$D near=$I/mean_$n.jls centre=inside factor=95.28 r=1.0353e-5 k=42 alpha=0.85 tol=0.1 acc=5e-2 stop=0.1 calm=9 relax=8 eps=0.1 gamma=0.5 seed=1
$j barrier/gpu/scripts/prepare_steps.jl $I/first_$n.jls $I/fixed_$n.jls zones=16
done
