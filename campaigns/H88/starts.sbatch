#!/bin/bash
# H88 (E81, stage G3): the two starts of H72 (40 nodes hourly, thin=6 kw=72), made anew on the CPU: centre, 50 rounds of settling with the choice of blocks, 1 round; the GPU goes on from the records.
#   sbatch --array=1-2 campaigns/H88/starts.sbatch       1: A, the centre; 2: B, the tilted centre pushed by the states of H72 A. As H72 but for solves of the centre to 5e-2 and the present solver.
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=h88-start --ntasks=1 --cpus-per-task=32 --mem=120G --time=12:00:00 --output=/p/tmp/hellmann/esm/runs/H88/start_%a.txt
R=/p/tmp/hellmann/esm/runs; D=$R/H88/start; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; git log --oneline -1 | cat
O="seed=1 thin=6 kw=72 form=net round=gauss alpha=0.85 init=lewis e=0.35 own=on acc=5e-2 burn=300 solver=cg tol=0.03 region=4 blocks=coupling most=16 least=0.002 zones=16 few=16 tiny=on split=on every=pick settle=50 pairs=off keep=2 data=$R/H69/input/fixed_40_t1.jls tag=_n40_t1 dir=$D"
J="julia --startup-file=no --project=. -t 32 barrier/scripts/stage_c.jl"
case $SLURM_ARRAY_TASK_ID in
1) exec $J A 38 1 $O;;
2) exec $J B 38 1 $O push=$R/H72/A1/snapshot_C_A_k38_np1_s1netG0.85W0.35nZ6C4K16Q16RP0_n40_t1.states.f32 side=1 cuts=2,4,14,11,12 D=10 signs=auto;;
esac
