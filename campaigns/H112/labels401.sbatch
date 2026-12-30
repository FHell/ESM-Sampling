#!/bin/bash
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-labels --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=120G --time=1:00:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H112/labels401_%a.txt
# X65: are labels of single stores learned after the arrival better than the old ones? 5 equal rounds at the centre of the record of step 401 (solver41.jl); kept only with at least 3 % fewer iterations.   sbatch --array=1-2 campaigns/H112/labels401.sbatch
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; F=(x $R/H109/fixed.jls $R/H112/big/fixed.jls); n=(x E68 big); A=$R/H112/again; git log --oneline -1 | cat
bash barrier/gpu/run.sh 16 campaigns/H112/solver41.jl ${F[$i]} $A/${n[$i]}_401/start.jls $A/${n[$i]}_301/direction.jls 5 old:10:old anew:10:anew
