#!/bin/bash
# X68. sbatch --array=0-8 theory/prototype_weeks/solver.sbatch   from the repository root. 0: 40 nodes daily, ten steps; 1 to 4: 40 nodes hourly, 1413 to 1432; 5 to 8: 256 nodes daily, 1093 to 1112
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-theory-x68 --ntasks=1 --cpus-per-task=32 --mem=150G --time=3:00:00 --exclude=csp14c10,csp14c08,csp14c11,csp14c06,csp14c12,csp14c15,csp14c16 --output=/p/tmp/hellmann/esm/theory/prototype_weeks/solver_%a.txt
i=$SLURM_ARRAY_TASK_ID; A=blocks,loose; if [ $i = 0 ]; then O="d40 1001 10"; elif [ $i -le 4 ]; then O="h40 $((1413 + 5 * (i - 1))) 5"; else O="d256 $((1093 + 5 * (i - 5))) 5"; fi
ulimit -c 0; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; exec julia --startup-file=no --project=. -t 32 theory/prototype_weeks/solver.jl $O 12,52 $A
