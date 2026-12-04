#!/bin/bash
# Prepare the environment of a code directory on a LOGIN node (internet), docs/system/hpc.md §3:
# instantiate and precompile both Julia projects into the shared depot, sync the Python
# environment, and record the environment. Compute nodes have no internet; jobs run offline.
#
#   bash hpc/prepare_env.sh [<code dir>]       (default: $ESM_CODE, the clone)
#
# ESM_DEVICE_WORKLOAD=fast,all,f32 (any subset; inherited by the precompile): the device
# extension ESMDeviceWorkload puts the Julia side of a device run's start into its package image
# (docs/system/device.md §7, "Precompile workload"; about 10 minutes per variant). For GPU
# campaigns: ESM_DEVICE_WORKLOAD=fast,all,f32 bash hpc/new_campaign.sh H5.
#
# The Reactant variant (docs/system/hpc.md §3) is ESM_REACTANT_VARIANT=cuda|cpu (default: the one in the
# code directory's device/LocalPreferences.toml, else cuda): cpu is for device tests and runs on the CPU
# compute nodes (no NVIDIA driver there), prepared into the depot $ESM_PROJ/env/julia_depot_cpu (first
# depot; the shared env/julia_depot is read for the packages):
#   ESM_REACTANT_VARIANT=cpu bash hpc/prepare_env.sh <code dir>
#
# First time: clone the repository (the script does it if $ESM_CODE does not exist).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# the variant of the target: explicit, else its device/LocalPreferences.toml (env.sh reads the one of the
# checkout it belongs to, which may be another)
if [ -z "${ESM_REACTANT_VARIANT:-}" ]; then
    _p="${1:-${ESM_CODE:-/p/projects/coen/esm/ESM-Sampling}}/device/LocalPreferences.toml"
    if grep -qE '^[[:space:]]*gpu[[:space:]]*=[[:space:]]*"none"' "$_p" 2>/dev/null; then ESM_REACTANT_VARIANT=cpu; else ESM_REACTANT_VARIANT=cuda; fi
fi
source "$here/env.sh"
esm_dirs

code="${1:-$ESM_CODE}"
if [ ! -d "$code/.git" ] && [ ! -f "$code/.git" ]; then
    [ "$code" = "$ESM_CODE" ] || { echo "prepare_env: $code is not a git checkout" >&2; exit 1; }
    git clone "$ESM_REMOTE" "$ESM_CODE"
fi
cd "$code"
esm_load_julia

# data: the checkout reads data/ from the project space
[ -e data ] || ln -s "$ESM_PROJ/data" data

# Reactant: the variant goes into the preferences (effective because device/Project.toml lists Reactant_jll
# under [extras]; REACTANT_GPU / REACTANT_GPU_VERSION from env.sh override them) and so into the precompile
# cache key of Reactant_jll. The file stays untracked.
mkdir -p "$ESM_PROJ/env/julia_depot_cpu"
cat > device/LocalPreferences.toml <<EOF
[Reactant_jll]
gpu = "$REACTANT_GPU"
gpu_version = "$REACTANT_GPU_VERSION"
EOF
echo "prepare_env: Reactant variant $ESM_REACTANT_VARIANT (REACTANT_GPU=$REACTANT_GPU $REACTANT_GPU_VERSION), depot $JULIA_DEPOT_PATH"

export JULIA_NUM_PRECOMPILE_TASKS=${JULIA_NUM_PRECOMPILE_TASKS:-8}   # shared login node
unset JULIA_PKG_OFFLINE
nice -n 10 julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
nice -n 10 julia --project=device -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'

# the variant Reactant_jll's compiled cache carries (it is fixed at precompile time): after a precompile
# under another variant (e.g. before the variable was set) the cache is stale: drop only the
# Reactant_jll cache files of the first depot and compile again
reactant_check() {
    local out rc
    out=$(nice -n 10 julia --project=device --startup-file=no -e '
        using Reactant
        J = Reactant.Reactant_jll
        g = haskey(J.host_platform, "gpu") ? J.host_platform["gpu"] : "none"
        want = ARGS[1] == "cpu" ? "none" : "cuda"
        println("reactant_variant gpu=", g, " lib=", J.libReactantExtra_path)
        exit(g == want ? 0 : 3)' "$ESM_REACTANT_VARIANT" 2>&1) && rc=0 || rc=$?
    echo "$out" | tail -1
    return $rc
}
if ! reactant_check >/dev/null; then
    echo "prepare_env: Reactant_jll's compiled cache carries the wrong variant; dropping it from the first depot and recompiling" >&2
    first_depot="${JULIA_DEPOT_PATH%%:*}"
    [ -n "$first_depot" ] && rm -f "$first_depot"/compiled/v*/Reactant_jll/*
    nice -n 10 julia --project=device -e 'using Pkg; Pkg.precompile()'
fi
reactant_line=$(reactant_check) || { echo "prepare_env: Reactant still loads the wrong variant (want $ESM_REACTANT_VARIANT): $reactant_line" >&2; exit 4; }
echo "prepare_env: $reactant_line"

if command -v uv >/dev/null 2>&1 && [ -f uv.lock ]; then
    nice -n 10 uv sync --frozen
else
    echo "prepare_env: uv or uv.lock not found; Python environment not synced" >&2
fi

# record
sha() { [ -f "$1" ] && sha256sum "$1" | cut -c1-16 || echo "none"; }
{
    echo "[[prepared]]"
    echo "code = \"$code\""
    echo "commit = \"$(git rev-parse HEAD)\""
    echo "date = \"$(date -Iseconds)\""
    echo "host = \"$(hostname)\""
    echo "julia = \"$(julia --startup-file=no -e 'print(VERSION)')\""
    echo "julia_module = \"${JULIA_BIN:-$JULIA_MODULE}\""
    echo "manifest = \"$(sha Manifest.toml)\""
    echo "manifest_device = \"$(sha device/Manifest.toml)\""
    echo "uv_lock = \"$(sha uv.lock)\""
    echo "reactant = \"$ESM_REACTANT_VARIANT\""
    echo "reactant_gpu = \"$REACTANT_GPU $REACTANT_GPU_VERSION\""
    echo "julia_depot = \"$JULIA_DEPOT_PATH\""
    echo "reactant_check = \"$reactant_line\""
    echo
} >> "$ESM_PROJ/env/ENVIRONMENT.toml"
echo "prepare_env: done for $code ($(git rev-parse --short HEAD)); recorded in $ESM_PROJ/env/ENVIRONMENT.toml"
echo "Next: model files (sbatch hpc/jobs/data.sbatch small), then campaign H0: bash hpc/new_campaign.sh H0;"
echo "      sbatch hpc/jobs/h0_cpu.sbatch H0; sbatch hpc/jobs/h0_gpu.sbatch H0 (logs in $ESM_SCRATCH/logs/)"
