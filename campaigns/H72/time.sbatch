#!/bin/bash
# X34 at hourly steps: seconds per round of both arms on one node, in turn (barrier/scripts/thin_time.jl), from the ends of start A: H71 without skipping, H72 with thin=6 kw=72, each with the solver settings of its record.
#   sbatch campaigns/H72/time.sbatch         from the repository root
#   sbatch --output=/p/tmp/hellmann/esm/runs/H72/time_now.txt campaigns/H72/time.sbatch solver=now      only if H72 meets the rule: before skipping is a default, both arms with the present solver
#   sbatch --output=/p/tmp/hellmann/esm/runs/H72/time_new.txt campaigns/H72/time.sbatch solver=now blocks=new      the same with blocks chosen again for both arms, and the seconds by part
#   RULE for the last (theory/NEXT_EXPERIMENTS.md, X34, before the data), by the ratio of the seconds per round: at most 1.20: thin=6 kw=72 is the default at hourly steps; to 1.37: a choice of the run; above: only for runs that study the levels.
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-h72t --ntasks=1 --cpus-per-task=32 --mem=60G --time=2:00:00 --output=/p/tmp/hellmann/esm/runs/H72/time.txt
R=/p/tmp/hellmann/esm/runs
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; git log --oneline -1 | cat; lscpu | grep "Model name"
exec julia --startup-file=no --project=. -t 32 barrier/scripts/thin_time.jl $R/H69/input/fixed_40_t1.jls $R/H71/A1/C_A_*.jls $R/H72/A1/C_A_*.jls "$@"
