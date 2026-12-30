#!/bin/bash
# H108 (X62 (a), theory/NEXT_EXPERIMENTS.md): widths from 32 + 80 columns of the curvature at the hourly centre (X59) and the first half of the two starts. CPU, some minutes.
#   bash campaigns/H108/prepare.sh          from the root of the code; then first.sbatch, then steps.sbatch
# r by the rule of H67, H86 and X53: capacities / (r beta) = 5.5e9 EUR; 217 capacities, beta 3.8112e-3 (factor 95.28, H69).
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=$R/H108; I=$R/H69/input; mkdir -p $D/widths $D/start1 $D/start2; j="bash $R/perf/j.sh 4"
OPENBLAS_NUM_THREADS=4 nice -n 19 /p/projects/coen/esm/env/venv/bin/python -I theory/scripts/check_large_law.py /p/tmp/hellmann/esm/theory/curvature_40_hourly.bin bounds $D/widths/law.f64 r=1.0353e-5 beta=3.8112e-3 wide=25 m=1,3 eps=.1,.12 few=32+80 | tee $D/widths/law.txt
for s in "1 E68 303" "2 big 404"; do set -- $s; F=$D/start$1/first
  $j barrier/gpu/scripts/prepare_first.jl $2 $F.jls data=$I/free_40_t1.jls near=$I/near_n40_T8760_b95.28.jls factor=95.28 r=1.0353e-5 k=42 alpha=0.85 tol=0.1 acc=5e-2 stop=0.1 calm=36 relax=8 eps=0.1 gamma=0.5 slow=100:0.05 seed=$3 check=25 checkrounds=80 | tee $F.txt
  $j barrier/gpu/scripts/prepare_steps.jl $F.jls $D/start$1/fixed0.jls zones=16 | tee -a $F.txt
done
$j theory/scripts/make_direction.jl $D/widths/law.f64 $D/start1/first.jls $D/widths/direction.jls m=1 wide=25 | tee -a $D/widths/law.txt
