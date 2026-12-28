#!/bin/bash
# H89 (E82, X48): labels of their own in the coarse space for the stores that the slow directions of the solve need: the same rounds with several coarse spaces (barrier/scripts/pair_own.jl). Rule fixed before the data: docs/barrier_test.md, section on E82.
#   sbatch --array=0-3 campaigns/H89/own.sbatch       from a checkout that stays as it is
# 0: 40 nodes hourly, thin=6 kw=72, last state of H72 A; 1: the same from B; 2: 256 nodes x 3 h, last state of H80 A, blocks chosen anew; 3: the same, start B, the blocks of its record. 4: 1 730 nodes x 3 h, the state of H87b, when it is there (RECORD=)
# Second submission: the first (4182285) had tiny=off, which no chain at these steps uses; new seeds.
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=h89-own --ntasks=1 --cpus-per-task=32 --mem=200G --time=8:00:00 --output=/p/tmp/hellmann/esm/runs/X48/own_%A_%a.txt
#SBATCH --exclude=csp14c08
R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; H=$R/H69/input/fixed_40_t1.jls; T=$R/H74/input/fixed_256_t3.jls
export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; git log --oneline -1 | cat; lscpu | grep "Model name"
J="julia --startup-file=no --project=. -t 32 barrier/scripts/pair_own.jl"
case $i in
0) exec $J $H $(ls $R/H72/A1/C_A_*.jls) 60 seed=1111 thin=6,72 ways=16:0,16:16,16:32,4:64;;
1) exec $J $H $(ls $R/H72/H72-t1-4165275_2/C_B_*.jls) 60 seed=1112 thin=6,72 ways=16:0,16:16,16:32,4:64;;
2) exec $J $T $(ls $R/H80/A1/C_A_*.jls) 60 seed=1113 blocks=new ways=64:0,64:16,64:32,16:64;;
3) exec $J $T $(ls $R/H80/H80-t3-4168045_2/C_B_*.jls) 60 seed=1114 ways=64:0,64:16,64:32,16:64;;
4) exec $J $R/H82/input/fixed_all_t3.jls ${RECORD:?} 20 seed=1105 ways=64:0,64:32,16:64;;
esac
