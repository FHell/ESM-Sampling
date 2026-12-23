#!/bin/bash
# The loop-flow test at 40 and 76 nodes side by side, 2 threads each (login node, about 15 minutes). Output: results/theory/loops/
cd "$(dirname "$0")/../.." && source hpc/env.sh && esm_load_julia
export UPAIR_CACHE=${UPAIR_CACHE:-$ESM_CACHE_DIR}; O=results/theory/loops; mkdir -p $O; J="nice -n 19 julia --project=device -t 2 theory/scripts/loop_check.jl"
(for a in ${ARMS40:-G40+O G40}; do $J configs/device40.toml $a ctrl 7 ${SWEEPS40:-500} $O > $O/n40_$a.log 2>&1; done) &
(for a in ${ARMS76:-G76+O G76}; do $J campaigns/H31/configs/n76_t24.toml $a results/gcomb/start_H31FG76_late.h5 11 ${SWEEPS76:-300} $O > $O/n76_$a.log 2>&1; done) &
wait; tail -qn 2 $O/n*.log
