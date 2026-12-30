#!/bin/bash
# early_rule.jl on ways of three finished chains, one H100 each: 1: 40 nodes hourly (H108), 2: 256 daily (H111, arm D), 3: 1 730 daily (H107).
#   sbatch --array=1-6 campaigns/H112/early_rule.sbatch      4 to 6: the same with the other starts, which the rule had not seen; 7: the full grid hourly (H109), with --mem=250G --time=2:00:00
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=h112-rule --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G --time=1:00:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/H112/early/rule_%a.txt
set -eo pipefail; R=/p/tmp/hellmann/esm/runs; git log --oneline -1 | cat; G="bash barrier/gpu/run.sh 16 campaigns/H112/early_rule.jl"; o=$R/H112/early/rule_$SLURM_ARRAY_TASK_ID.jls
case $SLURM_ARRAY_TASK_ID in
  1) exec $G $R/H108/start1/fixed.jls $R/H108/start1/K_E68.jls $R/H108/run/K_E68.jls $o 60;;
  2) exec $G $R/H101/start1/fixed.jls $R/H104/start1/every_505.jls $R/H111/D/every_505.jls $o 60;;
  3) exec $G $R/H102/start1/fixed.jls $R/H102/start1/K_E68.jls $R/H107/run/K_E68.jls $o 30;;
  4) exec $G $R/H108/start2/fixed.jls $R/H108/start2/K_big.jls $R/H108/run/K_big.jls $o 60;;
  5) exec $G $R/H101/start1/fixed.jls $R/H104/start3/every_606.jls $R/H111/D/every_606.jls $o 60;;
  6) exec $G $R/H102/start2/fixed.jls $R/H102/start2/K_big.jls $R/H107/run/K_big.jls $o 30;;
  7) exec $G $R/H109/fixed.jls $R/H109/start/K_E68.jls $R/H109/run/K_E68.jls $o 10;;
esac
