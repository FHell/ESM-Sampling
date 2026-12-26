#!/bin/bash
# X44, the energies of the coarse chain by the forces (`forces` in cg.jl: (gZ)'W U in place of U'W U) against the full products, the same rounds on one node.
# RULE, fixed 2026-12-26 before the data: default in stage_c.jl wherever split is on if, with the same zones, in all four tasks together (1) not more lost rounds (unfinished or log factor beyond 1), (2) at most 2 % more iterations, and
# (3) in every task less time per round, or within 2 %. Then, separately, the zones at 256 nodes x 3 hours are looked at again for runs to come (X39 keeps its setting): the rule of X39b on tasks 0 and 1.
#   sbatch --array=0-3 campaigns/H81/x44.sbatch        0, 1: 256 nodes, 3-hour steps, the two states of X39b, 20 rounds; 2: 40 nodes hourly from pair_off_45 (X43), 50 rounds; 3: 1 730 nodes daily from pair_on_113 (X42), 50 rounds
# from a checkout that stays as it is
# Started first as job 4168171 at commit d65c06d, cancelled after minutes without results: the code now also measures the error of the steps' answers (`same_energies`; the theory session's objection). The rule is unchanged.
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-x44 --ntasks=1 --cpus-per-task=32 --mem=200G --time=4:00:00 --output=/p/tmp/hellmann/esm/runs/H81/%a.txt
R=/p/tmp/hellmann/esm/runs; i=$SLURM_ARRAY_TASK_ID; Z=(64:16:16:0 64:16:16:1 128:16:16:0 128:16:16:1 256:16:16:1)
source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; lscpu | grep "Model name"; git log --oneline -1 | cat; J="julia --startup-file=no --project=. -t 32"; P="way=forces split=on sums=on soft=on anew=on tiny=on zones=16"; mkdir -p $R/H81/dump_$i
case $i in
0) exec $J barrier/scripts/zones_time.jl $R/H74/input/fixed_256_t3.jls $R/H79/first/C_A_k39_np1_s1netG0.85W0.35nC4K16Q16RSP0_first.jls 20 seed=481 ${Z[@]};;
1) exec $J barrier/scripts/zones_time.jl $R/H74/input/fixed_256_t3.jls $R/H79/zones/A_round100.jls 20 seed=482 ${Z[@]};;
2) exec $J barrier/scripts/pair_split.jl $R/H69/input/fixed_40_t1.jls $R/X43/state_h.jls record 50 $P follow=on seed=483 dump=$R/H81/dump_$i;;
3) exec $J barrier/scripts/pair_split.jl /p/projects/coen/esm/campaigns/H60/data/all_t24.jls $R/X42/state_a.jls record 50 $P follow=on seed=484 dump=$R/H81/dump_$i;;
esac
