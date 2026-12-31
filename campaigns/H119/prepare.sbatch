#!/bin/bash
# H119 (X82, passes 1 and 2), CPU part: for every weather year the problem file, the start at the mean capacities of H118's four R runs after step 480, and the fixed data for the card. 25 minutes a task at most, about 3 with the problem file made.
#   sbatch --array=1-23 campaigns/H119/prepare.sbatch      from the root of the pinned code; 1 to 22: the years 2001 to 2022 of NASA POWER (data/processed/model40_power.h5), 23: the network's own 2013 (net2013, problem file of H69)
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=h119-prep --ntasks=1 --cpus-per-task=4 --mem=24G --time=1:00:00 --exclude=csp14c08 --output=/p/tmp/hellmann/esm/runs/H119/prep_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; I=$R/H119; i=$SLURM_ARRAY_TASK_ID; j="bash $R/perf/j.sh 4"; cat commit 2>/dev/null || git log --oneline -1 | cat
if [ $i = 23 ]; then n=net2013; D=$R/H69/input/free_40_t1.jls; else n=$((2000 + i)); D=$R/X81/free_40_$n.jls; [ -s $D ] || $j barrier/scripts/extract_series.jl campaigns/H69/configs/t1.toml $D data=/p/projects/coen/esm/data/processed/model40_power.h5 dt=1 year=$n; fi
export ESM_REACTANT_VARIANT=cpu; H=$R/H118/R; $j barrier/gpu/scripts/mean_capacities.jl $D $I/mean_$n.jls 480 $H/1/K_E68.jls $H/2/K_big.jls $H/3/K_E68.jls $H/4/K_big.jls
$j barrier/gpu/scripts/prepare_first.jl E68 $I/first_$n.jls data=$D near=$I/mean_$n.jls centre=inside factor=95.28 r=1.0353e-5 k=42 alpha=0.85 tol=0.1 acc=5e-2 stop=0.1 calm=9 relax=8 eps=0.1 gamma=0.5 seed=1
$j barrier/gpu/scripts/prepare_steps.jl $I/first_$n.jls $I/fixed_$n.jls zones=16
