# Environment of every job and of the preparation on the PIK cluster (docs/system/hpc.md).
# Source it:  source hpc/env.sh
# Everything can be overridden by setting the variable before sourcing.

# --- who and where -------------------------------------------------------------------------
export ESM_USER=${ESM_USER:-hellmann}
export ESM_PROJECT=${ESM_PROJECT:-coen}
export ESM_ACCOUNT=${ESM_ACCOUNT:-icone}                      # Slurm account (--account); the project directory is coen
export ESM_PROJ=${ESM_PROJ:-/p/projects/$ESM_PROJECT/esm}      # permanent, backed up
export ESM_SCRATCH=${ESM_SCRATCH:-/p/tmp/$ESM_USER/esm}       # fast, purged when inactive
export ESM_CODE=${ESM_CODE:-$ESM_PROJ/ESM-Sampling}           # the git clone; results are committed here
export ESM_REMOTE=${ESM_REMOTE:-https://github.com/FHell/ESM-Sampling}
export ESM_ERA5=${ESM_ERA5:-/p/projects/climate_data_central/reanalysis/ERA5}   # shared, read-only: never scan it recursively
export ESM_PYPSA_EUR=${ESM_PYPSA_EUR:-$ESM_PROJ/external/pypsa-eur}   # the PyPSA-Eur clone and its build (prepare_data.sh pypsa256)

# --- Julia -----------------------------------------------------------------------------------
# The Manifests are resolved with Julia 1.12.2, the cluster's module julia/1.12.2. JULIA_BIN (a
# julia binary) replaces the module if set.
export JULIA_MODULE=${JULIA_MODULE:-julia/1.12.2}
# The Reactant variant is a property of the checkout (docs/system/hpc.md §3): ESM_REACTANT_VARIANT is
# cuda or cpu, taken (a) from the environment, else (b) from the checkout's device/LocalPreferences.toml
# (gpu = "none": cpu), else (c) cuda. The checkout is the one this file belongs to.
_esm_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -z "${ESM_REACTANT_VARIANT:-}" ]; then
    if grep -qE '^[[:space:]]*gpu[[:space:]]*=[[:space:]]*"none"' "$_esm_here/../device/LocalPreferences.toml" 2>/dev/null; then
        ESM_REACTANT_VARIANT=cpu
    else
        ESM_REACTANT_VARIANT=cuda
    fi
fi
case "$ESM_REACTANT_VARIANT" in cuda|cpu) ;; *) echo "env.sh: ESM_REACTANT_VARIANT must be cuda or cpu, not '$ESM_REACTANT_VARIANT'" >&2; return 1 2>/dev/null || exit 1 ;; esac
export ESM_REACTANT_VARIANT
# Reactant_jll fixes its XLA runtime variant (CPU only / CUDA) when it is precompiled: REACTANT_GPU,
# REACTANT_GPU_VERSION override the preferences (device/LocalPreferences.toml, effective because
# device/Project.toml lists Reactant_jll under [extras]), which override the driver detection. The
# preparing login node need not have a GPU (login03 has an A40), so the variant is always explicit.
# cuda: 12.9 for CUDA 12.x drivers, 13.1 for 13.x; the cluster's CUDA module is cuda/13.4.3, so the
# GPU nodes' driver serves CUDA 13 (H0 checks it with nvidia-smi). Reactant brings its own CUDA
# runtime: the jobs do not load the cuda module. cpu: no CUDA dependency, runs on the CPU nodes.
# The compiled caches of the two variants live in separate depots (the first depot of the cpu
# variant; the shared one is read for the packages).
if [ "$ESM_REACTANT_VARIANT" = cpu ]; then
    export REACTANT_GPU=none
    export REACTANT_GPU_VERSION=none
    export JULIA_DEPOT_PATH=${ESM_JULIA_DEPOT:-$ESM_PROJ/env/julia_depot_cpu:$ESM_PROJ/env/julia_depot}
else
    # a cpu value inherited from the submitting shell (Slurm exports it by default) must not reach a cuda checkout
    [ "${REACTANT_GPU:-}" = none ] && unset REACTANT_GPU REACTANT_GPU_VERSION
    export REACTANT_GPU=${REACTANT_GPU:-cuda}
    export REACTANT_GPU_VERSION=${REACTANT_GPU_VERSION:-13.1}
    export JULIA_DEPOT_PATH=${ESM_JULIA_DEPOT:-$ESM_PROJ/env/julia_depot}
fi
export JULIA_CPU_TARGET=${JULIA_CPU_TARGET:-"generic;znver4,clone_all"}   # login (EPYC 9354) and compute (9554): Zen 4
export JULIA_HISTORY=$ESM_PROJ/env/julia_history

# --- Python (data preparation, PyPSA-Eur) ---------------------------------------------------
# Package indexes from the user's shell (e.g. UV_INDEX for a PyTorch wheel index) reach the jobs
# through Slurm's environment export and would redirect the resolution of the pinned PyPSA-Eur
# requirements; only the default index (PyPI) and uv.lock are used here.
unset UV_INDEX UV_INDEX_URL UV_EXTRA_INDEX_URL UV_DEFAULT_INDEX UV_FIND_LINKS UV_INDEX_STRATEGY \
      PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_FIND_LINKS
export UV_CACHE_DIR=$ESM_PROJ/env/uv_cache
export UV_PROJECT_ENVIRONMENT=$ESM_PROJ/env/venv
export UV_PYTHON_INSTALL_DIR=$ESM_PROJ/env/uv_python               # uv-managed Python builds
export XDG_CACHE_HOME=$ESM_PROJ/env/xdg_cache
export MPLCONFIGDIR=$ESM_PROJ/env/mpl

# --- caches (content-addressed; shared by all runs; the mirror is the durable fallback) ------
export ESM_CACHE_DIR=${ESM_CACHE_DIR:-$ESM_SCRATCH/cache}
export ESM_CACHE_MIRROR=${ESM_CACHE_MIRROR:-$ESM_PROJ/cache}

# --- threads: set per job from the allocation by hpc/run.sh (shared nodes); outside a job ------
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

esm_load_julia() {
    if [ -n "${JULIA_BIN:-}" ]; then
        export PATH="$(dirname "$JULIA_BIN"):$PATH"
    elif type module >/dev/null 2>&1; then
        module load "$JULIA_MODULE" || { echo "env.sh: module $JULIA_MODULE not found; set JULIA_MODULE or JULIA_BIN" >&2; return 1; }
    fi
    local v
    v=$(julia --startup-file=no -e 'print(VERSION.major, ".", VERSION.minor)') || return 1
    if [ "$v" != "1.12" ]; then
        echo "env.sh: julia $v found, the Manifests need 1.12 (set JULIA_MODULE or JULIA_BIN)" >&2
        return 1
    fi
}

esm_dirs() {
    mkdir -p "$ESM_PROJ"/{env/julia_depot,env/julia_depot_cpu,env/uv_cache,env/xdg_cache,env/mpl,data/raw,data/processed,cache,archive,ledger,campaigns} \
             "$ESM_SCRATCH"/{cache,runs,logs}
}

# true if this node has the NVIDIA driver library (the CUDA build of Reactant loads it even for the CPU backend)
esm_has_libcuda() { ldconfig -p 2>/dev/null | grep -q 'libcuda\.so\.1' || [ -e /usr/lib64/libcuda.so.1 ]; }
# device runs need a usable variant on this node: a cuda checkout needs the driver (else: use a cpu checkout),
# a cpu checkout cannot run on the GPU (esm_need_variant cuda)
esm_need_variant() {
    case "$1" in
    cuda) [ "$ESM_REACTANT_VARIANT" = cuda ] || { echo "ERROR: this checkout has the cpu Reactant variant (ESM_REACTANT_VARIANT=cpu), a GPU job needs a cuda checkout (hpc/prepare_env.sh without ESM_REACTANT_VARIANT=cpu)" >&2; return 1; } ;;
    cpunode) if [ "$ESM_REACTANT_VARIANT" = cuda ] && ! esm_has_libcuda; then
        echo "ERROR: device mode on a node without libcuda.so.1 needs a cpu checkout (ESM_REACTANT_VARIANT=cpu bash hpc/new_campaign.sh <id>); this checkout has the cuda variant" >&2; return 1; fi ;;
    esac
}
