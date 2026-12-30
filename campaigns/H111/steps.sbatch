#!/bin/bash
# H111 = X64 (theory/NEXT_EXPERIMENTS.md): the held correction with its learned line in log(1 + kappa / w). H105's runs (256 nodes daily): tasks 1, 2 the reference with rounds in every step for the fresh seeds 707, 808 (55 minutes); 3 to 6 arm D (M 20, 20 + 10 rounds; seeds 505, 606, 707, 808; 20 minutes); 7, 8 arm E (M 50, 20 + 20; 505, 606). One H100 each. The starts of the fresh seeds: campaigns/H111/starts.sh.
#   sbatch --array=1-8 campaigns/H111/steps.sbatch       from the root of the pinned code; the same line goes on after a preemption
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h111 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=60G --time=1:30:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H111/steps_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; seed=$(echo 707 808 505 606 707 808 505 606 | cut -d' ' -f$i); held="learned=level check=23"
if [ $i -le 2 ]; then arm=ref; O="relax=5"; elif [ $i -le 6 ]; then arm=D; O="hold=20 relax=10 $held"; else arm=E; O="hold=50 relax=20 $held"; fi
case $seed in 505) S=$R/H104/start1;; 606) S=$R/H104/start3;; *) S=$R/H111/start;; esac; git log --oneline -1 | cat
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/capacity_chain.jl $R/H101/start1/fixed.jls $S/every_$seed.jls 1500 dir=$R/H111/$arm way=short patience=30 correctors=4 calm=20 $O direction=/p/tmp/hellmann/esm/theory/direction_256_own_w25.jls
