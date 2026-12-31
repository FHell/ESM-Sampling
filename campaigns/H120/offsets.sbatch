#!/bin/bash
# H120, a check (theory session, 2026-12-31): does it matter where in the season the irregularity of 2013's demand falls? 2022, 2003 and 2010 of NASA POWER with the difference taken 7 and 14 days earlier and later (scripts/own_load.py --shift), at the 8 states of the first half. Reading fixed before: income of gas in 2022 differs by more than a factor 3 between the offsets -> the irregularity must be drawn and averaged over.
#   from the root of the pinned code, once UV_OFFLINE=1 uv sync --frozen (tasks side by side must not each do it); j=$(sbatch --parsable --array=0-11 campaigns/H120/offsets.sbatch);   sbatch --dependency=afterok:$j --partition=gpu --qos=gpupreempt --gres=gpu:1 --cpus-per-task=16 --mem=120G --time=4:00:00 --no-requeue --nice=2000 --exclude=csl14c243 --job-name=h120-offs campaigns/H120/offsets.sbatch
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=h120-offp --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=24G --time=1:00:00 --exclude=csp14c08 --export=ALL --output=/p/tmp/hellmann/esm/runs/H120/offsets_%A_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; I=$R/H120/offsets; H=$R/H118/R; mkdir -p $I; shifts=(-14 -7 7 14); years=(2022 2003 2010); name() { local s=${1#-}; [ $1 -lt 0 ] && echo e$s || echo l$s; }; cat commit 2>/dev/null || git log --oneline -1 | cat
if [ -z "$SLURM_ARRAY_TASK_ID" ]; then for x in first fixed; do ln -sf $R/H119/${x}_net2013.jls $I/; done
  n=$(for y in ${years[@]}; do for s in ${shifts[@]}; do echo ${y}$(name $s); done; done | paste -sd,)
  exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/screen_states.jl $I $I/states.jls $n against=net2013 from=480 states=0.375,0.875 band=Inf passes=1 prices=$I/prices problem=$R/X81/free_40_2013.jls $H/1/K_E68.jls $H/2/K_big.jls $H/3/K_E68.jls $H/4/K_big.jls; fi
a=$SLURM_ARRAY_TASK_ID; y=${years[a / 4]}; s=${shifts[a % 4]}; n=$y$(name $s); P=/p/projects/coen/esm/data/processed; W=$I/model40_power_own_$n.h5; D=$I/free_40_$n.jls; j="bash $R/perf/j.sh 4"
.venv/bin/python scripts/own_load.py --weather $P/model40_power.h5 --own $P/model40_series.h5 --out $W --shift $s
$j barrier/scripts/extract_series.jl campaigns/H69/configs/t1.toml $D data=$W dt=1 year=$y; $j campaigns/H120/same_problem.jl $R/X81/free_40_2013.jls $D; rm $W
export ESM_REACTANT_VARIANT=cpu; $j barrier/gpu/scripts/mean_capacities.jl $D $I/mean_$n.jls 480 $H/1/K_E68.jls $H/2/K_big.jls $H/3/K_E68.jls $H/4/K_big.jls
$j barrier/gpu/scripts/prepare_first.jl E68 $I/first_$n.jls data=$D near=$I/mean_$n.jls centre=inside factor=95.28 r=1.0353e-5 k=42 alpha=0.85 tol=0.1 acc=5e-2 stop=0.1 calm=9 relax=8 eps=0.1 gamma=0.5 seed=1
$j barrier/gpu/scripts/prepare_steps.jl $I/first_$n.jls $I/fixed_$n.jls zones=16
