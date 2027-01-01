#!/bin/bash
# X83, the option of two prices for load not served (barrier/scripts/two_prices.jl): 1985 of ERA5 and net2013 at 40 nodes hourly, all 8 states, with prices; the full steps first (way=short). Made with v2=30000, and as a check with v2=3000: that must give what one price gives.
#   DIR=folder with free_40_*, first_*, fixed_* of both   sbatch --export=ALL barrier/gpu/test/two_prices.sbatch
#SBATCH --partition=gpu --qos=gpupreempt --account=icone --gres=gpu:1 --job-name=x83 --nice=2000 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=120G --time=1:00:00 --exclude=csl14c243 --output=/p/tmp/hellmann/esm/runs/X83/two_%j.txt
set -eo pipefail; H=/p/tmp/hellmann/esm/runs/H118/R; git log --oneline -1 | cat
bash barrier/gpu/run.sh 16 barrier/gpu/scripts/screen_states.jl $DIR $DIR/states.jls 1985 against=net2013 from=480 states=0.375,0.875 band=Inf passes=1 skip=1 again=1 way=short prices=$DIR/prices problem=$DIR/free_40_net2013.jls $H/1/K_E68.jls $H/2/K_big.jls $H/3/K_E68.jls $H/4/K_big.jls
