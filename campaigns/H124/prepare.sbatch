#!/bin/bash
# H124 (X85, theory/43 §43.4), CPU part: starts at given capacities with a fifth of the slack (r five times that of H108: 217 / (r beta) = 1.1e9 EUR). Some minutes a task.
#   sbatch --array=0,1 campaigns/H124/prepare.sbatch      from the root of the pinned code; 0: the mean of H118, n: the start of draw n
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=h124-prep --ntasks=1 --cpus-per-task=4 --mem=24G --time=1:00:00 --exclude=csp14c08 --output=/p/tmp/hellmann/esm/runs/H124/prep_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; I=$R/H124/start_$i; D=$R/H69/input/free_40_t1.jls; j="bash $R/perf/j.sh 4"; mkdir -p $I; git log --oneline -1 | cat; export ESM_REACTANT_VARIANT=cpu
$j campaigns/H124/start.jl /p/tmp/hellmann/esm/theory/x85/hidden_40.jls $R/H118/R/1/K_E68.jls $I/near.jls $i
$j barrier/gpu/scripts/prepare_first.jl E68 $I/first.jls data=$D near=$I/near.jls centre=inside factor=95.28 r=5.1765e-5 k=42 alpha=0.85 tol=0.1 acc=5e-2 stop=0.1 calm=9 relax=20 eps=0.1 gamma=0.5 slow=100:0.05 seed=$((501 + i)) check=500 checkrounds=80
$j barrier/gpu/scripts/prepare_steps.jl $I/first.jls $I/fixed0.jls zones=16
