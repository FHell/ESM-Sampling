#!/bin/bash
# H123 (X84), part (a): chains with free capacities at 30 price points, 40 nodes hourly, fixed weather. Task i: point i of theory/x84_points.txt; 31: point 1 with another seed; 32: point 26 from H118 R1. Every run of a task goes on after a preemption with the same line.
#   sbatch --array=1-18,20-32%1 campaigns/H123/steps.sbatch       from the root of the pinned code, once point 19 is done (below)
# Start: the points with hydrogen at 0.35 from the end of point 19 (19/end.jls with the prices of 19/start), the others, 31 and 32 from H118 R1 (step 1500). S: its step.
#   ramp, S to S+100: prices drawn to the point, rounds in every 10th step. Then at the point, as H118's R with its learned line made anew: first, to S+300; run, to S+1200, of which the last 700 count; if they are not settled (settled.jl), to S+1600, once, the last 700 again, marked in the log.
#   widths (widths.jl): for ramp and first from the capacities at S and the prices of the point, for run once more from the steps S+201 to S+300.
#   cgmost: with much hydrogen the solves of the rounds need 400 iterations in the mean (H118: 52 to 79); FIXED's cap of 400 stopped the first try of point 19. fuel = f / 120 as X84 has it; today's running cost of gas is 130.3.
# Point 19 was done first, otherwise: old widths, run from 1600 to 2700 and on to 3500.
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h123 --nice=5000 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=60G --time=4:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H123/steps_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; p=$i; seed=; at=; from=$R/H118/R/1/K_E68.jls; ref=$from; H=campaigns/H123; j="bash $R/perf/j.sh 4"
case $i in 31) p=1; seed=seed=40301;; 32) p=26;; 19) exit 1;; esac; I=$R/H123/$i; read -r _ h f s < <(grep "^$p " theory/x84_points.txt); [ $h = 0.35 ] && [ $i != 32 ] && { from=$R/H123/19/end.jls; at=at=$R/H123/19/start/fixed.jls; }
mkdir -p $I/start; git log --oneline -1 | cat; echo "task $i: point $p, h $h f $f s $s $seed from $from"; [ -s $I/start/from.jls ] || { cp $from $I/start/from.tmp; mv $I/start/from.tmp $I/start/from.jls; }
K=$I/start/from.jls; [ -s $I/start/S ] || $j -e 'using Serialization; q = deserialize(ARGS[1]); write(ARGS[2], string(q.state.step))' $K $I/start/S > /dev/null; S=$(cat $I/start/S)
[ -s $I/start/point/from.jls ] || $j barrier/gpu/scripts/reprice.jl $R/H108/start1/fixed.jls $K $R/H69/input/free_40_t1.jls $I/start/point H2=$h fuel=$(awk "BEGIN{printf \"%.17g\", $f/120}") onwind=$s offwind=$s solar=$s battery=$s $seed $at
P=$I/start/point; W=$R/H108/widths/direction.jls; [ -s $I/start/widths1.jls ] || $j $H/widths.jl $W $ref $P/from.jls $((S-1)) $P/from.jls $I/start/widths1.jls
same="learned=level rough=0.02 correctors=4 most=200 way=short shortmost=80 shorteta=0.3 shortguard=0.25 shortearly=0.02 patience=0 calm=9 relax=20 shorten=10 checkrounds=80 wall=0.25 labels=-1 cgmost=2000"; go() { bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $P/fixed.jls "$@" $same; }
go $P/from.jls $((S+100)) dir=$I/ramp ramp=100 always=5 hold=10 check=0 direction=$I/start/widths1.jls
go $I/ramp/K_E68.jls $((S+300)) dir=$I/first always=10 hold=50 check=0 direction=$I/start/widths1.jls
[ -s $I/start/widths2.jls ] || $j $H/widths.jl $W $ref $I/first/K_E68.jls $((S+200)) $P/from.jls $I/start/widths2.jls
n=$((S+1200)); [ -e $I/longer ] && n=$((S+1600)); go $I/first/K_E68.jls $n dir=$I/run hold=50 check=500 direction=$I/start/widths2.jls
if ! $j $H/settled.jl $ref $I/run/K_E68.jls && [ ! -e $I/longer ]; then touch $I/longer; go $I/first/K_E68.jls $((S+1600)) dir=$I/run hold=50 check=500 direction=$I/start/widths2.jls; $j $H/settled.jl $ref $I/run/K_E68.jls || echo "POINT $p NOT SETTLED after $((S+1600)) steps"; fi
