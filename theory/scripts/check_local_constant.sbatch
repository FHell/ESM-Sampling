#!/bin/bash
# theory/31 par. 31.28, predictions (16), (17): the local constant at the last state of seven runs. sbatch theory/scripts/check_local_constant.sbatch (from the repository root)
#SBATCH --job-name=esm-theory
#SBATCH --partition=priority
#SBATCH --qos=standby
#SBATCH --requeue
#SBATCH --array=1-7
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=06:00:00
#SBATCH --output=/p/tmp/hellmann/esm/theory/local_%A_%a.txt
export ESM_REACTANT_VARIANT=cpu; . hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=32
R=/p/tmp/hellmann/esm/runs; D=/p/projects/coen/esm/campaigns/H60/data
case $SLURM_ARRAY_TASK_ID in
  1) P=$D/n256_t24.jls; X=$(ls $R/H60/*/snapshot_C_A_k35*n256_t24.states.f32 | head -1);;
  2) P=$D/n256_t24.jls; X=$(ls $R/H60/*/snapshot_C_B_k35*n256_t24.states.f32 | head -1);;
  3) P=$R/E76/x34/fixed_40_t3.jls; X=$(ls $R/H69/H69-t3-*/snapshot_C_A_k36*nZ6*n40_t3.states.f32 | head -1);;
  4) P=$R/E76/x34/fixed_40_t3.jls; X=$(ls $R/H69/H69-t3-*/snapshot_C_B_k36*napZ6*n40_t3.states.f32 | head -1);;
  5) P=$D/n40_t24.jls; X=$(ls $R/H60/*/snapshot_C_A_k32*n40_t24.states.f32 | head -1);;
  6) P=$D/n40_t24.jls; X=$(ls $R/H60/*/snapshot_C_B_k32*n40_t24.states.f32 | head -1);;
  7) P=$R/H69/input/fixed_40_t1.jls; X=$(ls $R/H71/H71-t1-4165167_1/snapshot_C_A_k38*n40_t1.states.f32 | head -1);;
esac
G=${X/snapshot_/}; G=${G/.states.f32/.jls}; echo "$P $X $G"; git log --oneline -1; ls -la $G
julia --startup-file=no --project=. -t 32 theory/scripts/check_local_constant.jl $P $X final=$G its=${ITS:-120} worst=${WORST:-300} rule=best hold=${HOLD:-0} prices=${PRICES:-0} why=${WHY:-12} subsets=${SUBSETS:-0} order=${ORDER:-0.0} master=${MASTER:-0} $EXTRA
