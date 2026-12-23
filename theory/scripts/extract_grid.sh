#!/bin/bash
# Both extractions side by side, 2 threads each (login node). Output: results/theory/grid{76,40}.h5
cd "$(dirname "$0")/../.." && source hpc/env.sh && esm_load_julia
export UPAIR_CACHE=${UPAIR_CACHE:-$ESM_CACHE_DIR}
mkdir -p results/theory
nice -n 19 julia --project=device -t 2 theory/scripts/extract_grid.jl campaigns/H31/configs/n76_t24.toml far results/theory/grid76.h5 \
    results/gcomb/start_H31FG76_late.h5 $(ls -d results/gcomb/n76_t24_*/ | grep -v far) > results/theory/extract76.log 2>&1 &
nice -n 19 julia --project=device -t 2 theory/scripts/extract_grid.jl ctrl ctrl results/theory/grid40.h5 \
    $(ls -d results/gcomb/n40_t24_*/ | grep -v far) > results/theory/extract40.log 2>&1 &
wait
tail -n 3 results/theory/extract76.log results/theory/extract40.log
