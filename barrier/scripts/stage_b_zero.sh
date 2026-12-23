#!/bin/bash
# Stage B of E51 at b = 0, the main arm: beta = 2e-4/3, k = 8, one draw per store and pass along the shift of its level path; then the
# store systems without that draw, and k = 2, 4 at one middle size.   bash barrier/scripts/stage_b_zero.sh [stores|grid|extra|all]
# Every process stays below 15 minutes with 4 threads.
cd "$(dirname "$0")/../.." && source hpc/env.sh && esm_load_julia || exit 1
J="nice -n 19 julia --project=. -t 4 barrier/scripts/stage_b.jl"; W=${1:-all}
if [ $W = stores ] || [ $W = all ]; then
    for s in steps:64 steps:4096 season:64 season:256 season:1024 season:4096 short:64 short:256 short:1024 short:4096; do $J $s zero 8 1 16000 1 400; done
fi
if [ $W = grid ] || [ $W = all ]; then for s in grid:16 grid:64 grid:256; do $J $s zero 8 1 16000 1 400; done; $J grid:1024 zero 8 1 14000 1 400; fi
if [ $W = extra ] || [ $W = all ]; then
    for z in season short; do $J $z:64 zeronoshift 8 1 100000 1 400; $J $z:256 zeronoshift 8 1 80000 1 400; $J $z:1024 zeronoshift 8 1 60000 1 400; done
    for s in season:256 short:256 grid:64; do $J $s zero 2,4 1 16000 1 400; done
fi
echo DONE $W
