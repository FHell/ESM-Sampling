#!/bin/bash
# E80 (X46): the same rounds with today's solver and with the solve on the levels alone (`levels` in barrier/src/cg.jl). Rule fixed before the build: docs/barrier_test.md, section on E80.
#   sbatch --array=0-9 campaigns/E80/pairs.sbatch       from a checkout that stays as it is
# 0: 40 nodes hourly, thin=6 kw=72, last state of H72 A; 1: the same from the hard state pair_off_45 (X43); 2, 3: 256 nodes daily, last state of H60 A, solver as recorded / all present options; 4: 256 x 3 h, last state of H80 A; 5: with thin, last state of H83 A;
# 6: 1 730 nodes daily, last state of H70 B, solver as recorded; 7: the hard state pair_on_113 (X42), all present options; 8, 9: the states of 6 and 7 with the present defaults at daily steps (added after the first rounds of 6: the solver recorded there, without soft, anew and row sums, is no longer in use). The chain goes on with the levels' result (follow=on), at the hard states with today's.
# Seeds: B + number; first pairs (4179849, 4179866) B = 800, coarse chain in single; second B = 900, coarse chain in the difference form.
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=e80-pairs --ntasks=1 --cpus-per-task=32 --mem=200G --time=8:00:00 --output=/p/tmp/hellmann/esm/runs/E80/pairs_%A_%a.txt
R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; B=${B:-900}; H=$R/H69/input/fixed_40_t1.jls; M=/p/projects/coen/esm/campaigns/H58/data/fixed_256_t24.jls; T=$R/H74/input/fixed_256_t3.jls; F=/p/projects/coen/esm/campaigns/H60/data/all_t24.jls
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; git log --oneline -1 | cat; lscpu | grep "Model name"
J="julia --startup-file=no --project=. -t 32 barrier/scripts/pair_levels.jl"
case $i in
0) exec $J $H $(ls $R/H72/A1/C_A_*.jls) 100 follow=on seed=$((B + 1)) zones=16 blocks=record solver=now thin=6,72;;
1) exec $J $H $R/X43/state_h.jls 100 follow=off seed=$((B + 2)) zones=16 blocks=record solver=now thin=6,72;;
2) exec $J $M $(ls $R/H60/A256/C_A_*.jls) 100 follow=on seed=$((B + 3)) zones=0 blocks=record solver=record;;
3) exec $J $M $(ls $R/H60/A256/C_A_*.jls) 100 follow=on seed=$((B + 4)) zones=16 blocks=new solver=now;;
4) exec $J $T $(ls $R/H80/A1/C_A_*.jls) 60 follow=on seed=$((B + 5)) zones=64 blocks=new solver=now;;
5) exec $J $T $(ls $R/H83/H83-t3-4172022_1/C_A_*.jls) 60 follow=on seed=$((B + 6)) zones=64 blocks=new solver=now thin=6,72;;
6) exec $J $F $(ls $R/H70/H70-t24-4163899_1/C_B_*.jls) 40 follow=on seed=$((B + 7)) zones=16 blocks=record solver=record;;
7) exec $J $F $R/X42/state_a.jls 40 follow=off seed=$((B + 8)) zones=16 blocks=record solver=now;;
8) exec $J $F $(ls $R/H70/H70-t24-4163899_1/C_B_*.jls) 40 follow=on seed=$((B + 7)) zones=16 blocks=record solver=daily;;
9) exec $J $F $R/X42/state_a.jls 40 follow=off seed=$((B + 8)) zones=16 blocks=record solver=daily;;
esac
