#!/bin/bash
# X69. sbatch --array=0-5 theory/prototype_weeks/sampler.sbatch [STEPS] [options of sampler.jl]   from the repository root. 0, 1: law A, seeds 1, 2; 2, 3: law B, 12 blocks; 4, 5: law B, 52 blocks. A restarted job goes on from its last save
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-theory-x69 --ntasks=1 --cpus-per-task=16 --mem=60G --time=4:00:00 --exclude=csp14c10,csp14c08,csp14c11,csp14c06,csp14c12,csp14c15,csp14c16 --output=/p/tmp/hellmann/esm/theory/prototype_weeks/sampler_%a.txt --open-mode=append
i=$SLURM_ARRAY_TASK_ID; B=(1 1 12 12 52 52)
ulimit -c 0; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; exec julia --startup-file=no --project=. -t 16 theory/prototype_weeks/sampler.jl ${B[$i]} $((i % 2 + 1)) ${1:-3000} resume=yes "${@:2}"
