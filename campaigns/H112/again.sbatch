#!/bin/bash
# H112: point (b) of the arrival (X65) and, with MORE=1, the rest of the 224 products: at the centre of DIR/start.jls (a copy of a record at a step with a whole centre). One H100; goes on after a preemption with the same line.
#   sbatch --export=ALL,DIR=…,FIXED=…[,MORE=1] campaigns/H112/again.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-again --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=250G --time=3:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H112/again/%x_%j.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; D=${DIR:?}; G="bash barrier/gpu/run.sh 16"; L="env OPENBLAS_NUM_THREADS=16 /p/projects/coen/esm/env/venv/bin/python -I"; O="r=4.8763e-5 beta=0.03239384615384615 wide=25 few=64+160"; git log --oneline -1 | cat; echo "$D"
[ -f $D/data.jls ] || ( export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; julia --startup-file=no --project=. -t 16 barrier/gpu/scripts/prepare_curvature.jl record ${FIXED:?} $D/start.jls $D/data.jls )
[ -f $D/head.txt ] || bash $R/perf/j.sh 4 campaigns/H112/head.jl $D/data.jls $D/head
[ -f $D/V1 ] || $L theory/scripts/check_large_law.py $D/head bounds /dev/null $O ask=$D/V1
$G barrier/gpu/scripts/curvature.jl $D/data.jls $D/Y1 part=1/1 rel=1e-5 rhs=$D/V1 save=8
$L campaigns/H112/near.py $R/H109/widths $D
[ -z "$MORE" ] || { [ -f $D/V2 ] || $L theory/scripts/check_large_law.py $D/head bounds /dev/null $O got=$D/Y1 ask=$D/V2; $G barrier/gpu/scripts/curvature.jl $D/data.jls $D/Y2 part=1/1 rel=1e-5 rhs=$D/V2 save=8; }
