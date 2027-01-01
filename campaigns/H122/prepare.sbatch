#!/bin/bash
# H122 (X83), CPU part: years with two prices for load not served (barrier/scripts/two_prices.jl), from the problem files another campaign has made; starts at the same mean capacities. One task a year; net2013 is always needed (the year the runs stand on).
#   SRC=folder of free_40_* and mean_*  SET=name  YEARS=1941,1963,1987,net2013  [V2=30000]   sbatch --export=ALL --array=0-3 campaigns/H122/prepare.sbatch     from the root of the pinned code; output runs/H122/SET
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=h122-prep --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=24G --time=1:00:00 --exclude=csp14c08 --output=/p/tmp/hellmann/esm/runs/H122/prep_%A_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; I=$R/H122/$SET; mkdir -p $I; j="bash $R/perf/j.sh 4"; git log --oneline -1 | cat; IFS=, read -ra all <<< "$YEARS"; n=${all[$SLURM_ARRAY_TASK_ID]}; export ESM_REACTANT_VARIANT=cpu
if [ $n = net2013 ]; then f=$R/H69/input/free_40_t1.jls; m=$R/H119/mean_net2013.jls; else f=$SRC/free_40_$n.jls; m=$SRC/mean_$n.jls; fi
$j barrier/scripts/two_prices.jl $f $I/free_40_$n.jls v2=${V2:-30000}
$j barrier/gpu/scripts/prepare_first.jl E68 $I/first_$n.jls data=$I/free_40_$n.jls near=$m centre=inside factor=95.28 r=1.0353e-5 k=42 alpha=0.85 tol=0.1 acc=5e-2 stop=0.1 calm=9 relax=8 eps=0.1 gamma=0.5 seed=1
$j barrier/gpu/scripts/prepare_steps.jl $I/first_$n.jls $I/fixed_$n.jls zones=16
