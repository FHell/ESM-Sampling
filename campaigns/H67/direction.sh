# input of H67: widths and learned direction from H57 and H62 (before the campaign)
M=/p/projects/coen/esm/ESM-Sampling; source $M/hpc/env.sh; esm_load_julia; R=/p/tmp/hellmann/esm/runs
nice -n 19 julia --startup-file=no --project=$M -t 4 $M/barrier/scripts/capacity_direction.jl $R/E74/direction_h67.jls \
  widths=/p/tmp/hellmann/esm/runs/H57/H57-n40_t24-4160195_1/K_E68_e0.1_s1.jls,/p/tmp/hellmann/esm/runs/H57/H57-n40_t24-4160195_2/K_big_e0.1_s1.jls \
  learn=/p/tmp/hellmann/esm/runs/H57/H57-n40_t24-4160195_1/K_E68_e0.1_s1.jls:167:500,/p/tmp/hellmann/esm/runs/H57/H57-n40_t24-4160195_2/K_big_e0.1_s1.jls:167:500,/p/tmp/hellmann/esm/runs/H62/H62-n40_t24-4160382_1/K_E68_e0.1_s2.jls:101:1000,/p/tmp/hellmann/esm/runs/H62/H62-n40_t24-4160382_2/K_big_e0.1_s3.jls:101:1000
