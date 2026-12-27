#!/bin/bash
# 27 §27.11: the runs of check_capacity_step.py side by side, half an hour (present 32 20000 0.1 | 0.2: seconds).   sbatch theory/scripts/check_capacity_step.sbatch   from the repository root
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-theory-st --ntasks=1 --cpus-per-task=16 --mem=60G --time=1:00:00 --output=/p/tmp/hellmann/esm/theory/step_%j.txt
T=/p/tmp/hellmann/esm/theory; export OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1; i=0
while read -r a; do i=$((i+1)); /p/projects/coen/esm/env/venv/bin/python -u -W ignore -I theory/scripts/check_capacity_step.py $T/curvature_10.bin $T/curvature_23.bin $T/h67rec $a > $T/step_fine_$i.txt 2>&1 & done <<'L'
new 16 600 0.1
new 16 600 0.2
new 16 600 0.4
new 16 500 0.8
L
wait; cat $T/step_fine_?.txt
