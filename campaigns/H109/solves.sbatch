#!/bin/bash
# H109: the solves for the widths, STAGE=1: 64 vectors, STAGE=2: 160. One H100; goes on from the saved vectors after a preemption with the same line. Between them campaigns/H109/ask.sh, once the asymmetry of stage 1 has been looked at (up to 0.01 go on, above 0.05 solve tighter: REL).
#   sbatch --export=ALL,STAGE=1 campaigns/H109/solves.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h109-solves --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=200G --time=3:00:00 --exclude=csl14c243 --open-mode=append --output=/p/tmp/hellmann/esm/runs/H109/solves.txt
set -eo pipefail; W=/p/tmp/hellmann/esm/runs/H109/widths; git log --oneline -1 | cat
exec bash barrier/gpu/run.sh 16 barrier/gpu/scripts/curvature.jl $W/data.jls $W/Y$STAGE part=1/1 rel=${REL:-1e-5} rhs=$W/V$STAGE save=8
