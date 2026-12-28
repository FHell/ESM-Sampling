#!/bin/bash
# The chains of H88 judged, as campaigns/H72/judge.sbatch: levels of the stores (check_crowding.jl) and capacity scores (tau=ends and lag), for three pairs of chains; then the rule of docs/gpu_sampler.md, G3 (rule.jl).
#   sbatch --array=1-3 campaigns/H88/judge.sbatch         from the repository root, when both chains are complete; 1: GPU A and GPU B; 2: GPU A and H72 A; 3: GPU B and H72 B
#   sbatch --array=0 --dependency=afterok:<those> campaigns/H88/judge.sbatch       the rule: runs/H88/judge_0.log
# The folders have names of their own, since scores_c.jl keeps its values in results/barrier/e54 under the names of folder and file. In 2 and 3 the chain of H72 stands as "B".
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=h88-judge --ntasks=1 --cpus-per-task=16 --mem=250G --time=8:00:00
#SBATCH --output=/p/tmp/hellmann/esm/runs/H88/judge_%a.log
R=/p/tmp/hellmann/esm/runs; n=n40_t1; P=$R/H69/input/fixed_40_t1.jls; N=k38_np1_s1netG0.85Z6C4K16Q16RP0_$n; G=${CHAINS:-$R/H88}; W=${JUDGED:-$R/H88}; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; J="julia --startup-file=no --project=."      # CHAINS, JUDGED: other folders, for tests
hung() { for p in C_:jls snapshot_C_:states.f32; do ln -sfn "$(ls $1/${p%:*}$2_*_$n.${p#*:})" $S/${p%:*}$3_$N.${p#*:}; done; }      # the chain START of a folder as start A or B of this comparison
case $SLURM_ARRAY_TASK_ID in
0) exec $J -t 4 campaigns/H88/rule.jl $G $W $R/H72;;
1) S=$W/h88_gpu;   mkdir -p $S/data; hung $G/A A A; hung $G/B B B;;
2) S=$W/h88_h72_A; mkdir -p $S/data; hung $G/A A A; hung $R/H72/A1 A B;;
3) S=$W/h88_h72_B; mkdir -p $S/data; hung $G/B B A; hung $R/H72/H72-t1-4165275_2 B B;;
esac
ln -sfn $P $S/data/$n.jls; ls -l $S; rm -f results/barrier/e54/$(basename $S)_C_[AB]_$N.jls      # values of another chain that stood here
$J -t 6 theory/scripts/check_crowding.jl stores $P $S/snapshot_C_A_*.f32 $S/snapshot_C_B_*.f32 > $S/stores.txt 2>&1 &
for t in ends lag; do $J -t 10 barrier/scripts/scores_c.jl $S $n data=$S/data every=2 window=5 list=1 tau=$t > $S/scores_$t.txt 2>&1; done      # one after the other: the second finds the values of the first
wait; grep -h "verdict\|all scores" $S/scores_*.txt; grep -L "verdict" $S/scores_*.txt | grep . && exit 1; exit 0
