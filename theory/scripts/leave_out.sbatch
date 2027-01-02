#!/bin/bash
# theory/43 §43.5 (l): leave_out.jl on the 168-step cut, a few minutes each.   From the root of a checkout: sbatch theory/scripts/leave_out.sbatch
#SBATCH --partition=priority --qos=standby --account=icone --requeue --job-name=th-leave --nodes=1 --ntasks=1 --cpus-per-task=32 --mem=120G --time=0:40:00 --array=0-2 --output=/p/tmp/hellmann/esm/theory/correctors/leave_%a.txt
. hpc/env.sh >/dev/null 2>&1; export ESM_REACTANT_VARIANT=cpu; esm_load_julia >/dev/null 2>&1
V=(c168_n3.jls.state.at100 c168_n3.jls.state.at10 c168_n3.jls); D=/p/projects/coen/esm/data/raw/sectors
julia --startup-file=no --project=. -t 32 theory/scripts/leave_out.jl $D/sec90y2013_3h.nc $D/sec90y2013_3h_ties.txt steps=1:168 every=1 /p/tmp/hellmann/esm/runs/S2/${V[$SLURM_ARRAY_TASK_ID]}
