#!/bin/bash
# run.sh THREADS script args...   Julia in the project of this folder: the depot of the repository, the cluster's CUDA toolkit (LocalPreferences.toml names it)
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$here/../../hpc/env.sh"; esm_load_julia; module load cuda/13.4.3
export JULIA_CUDSS_LIBRARY_PATH=$ESM_PROJ/env/julia_depot/artifacts/5afd2b1a06198aead831b7b34c9f29ee44fde9ba/lib      # fetched once on a login node: gpu_trial/cudss_library.jl
export JULIA_PKG_OFFLINE=${JULIA_PKG_OFFLINE:-true}; t=$1; shift; exec nice -n 19 julia --startup-file=no --project="$here" -t "$t" "$@"
