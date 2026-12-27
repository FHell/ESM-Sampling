#!/bin/bash
# H85: widths and direction for direction= from the curvature at the solver's centre. The .txt comes from the theory session's scripts (theory/27 par. 27.11, `check_capacity_curvature.jl` in parts, then `check_capacity_step.py ... widths`).
#   bash campaigns/H85/direction.sh         from the repository root
source hpc/env.sh; esm_load_julia; mkdir -p /p/tmp/hellmann/esm/runs/E74/size256
nice -n 19 julia --startup-file=no --project=. -t 2 barrier/scripts/widths_from_curvature.jl /p/tmp/hellmann/esm/theory/curvature_256_widths_1_r0.000293_cap3.txt /p/projects/coen/esm/campaigns/H58/data/free_256_t24.jls /p/tmp/hellmann/esm/runs/E74/size256/direction_256_cap3.jls factor=20.9 r=2.93e-4
