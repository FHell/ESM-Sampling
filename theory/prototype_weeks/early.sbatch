#!/bin/bash
# X68, ways that end when the force stands. sbatch --array=0-4 theory/prototype_weeks/early.sbatch   from the repository root. 0: 40 nodes daily; 1, 2: 40 nodes hourly, 1413 to 1432; 3, 4: 256 nodes daily, 1093 to 1112
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=esm-theory-x68e --ntasks=1 --cpus-per-task=32 --mem=150G --time=2:00:00 --exclude=csp14c10,csp14c08,csp14c11,csp14c06,csp14c12,csp14c15,csp14c16 --output=/p/tmp/hellmann/esm/theory/prototype_weeks/early_%a.txt
i=$SLURM_ARRAY_TASK_ID; if [ $i = 0 ]; then O="d40 1001 10"; elif [ $i -le 2 ]; then O="h40 $((1413 + 10 * (i - 1))) 10"; else O="d256 $((1093 + 10 * (i - 3))) 10"; fi
ulimit -c 0; export ESM_REACTANT_VARIANT=cpu; source hpc/env.sh; esm_load_julia; export OPENBLAS_NUM_THREADS=1; exec julia --startup-file=no --project=. -t 32 theory/prototype_weeks/early.jl $O 12,52
