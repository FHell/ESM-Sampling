#!/bin/bash
# The PyPSA-Eur network with all sectors for one whole weather year, before any solve
# (resources/<run>/networks/composed_2050.nc: the sector network with its CO2 and transmission
# limits), at a given number of regions and 3-hour steps. Read sectors/data/README.md first.
#
#   bash sectors/data/build_year.sh <regions> [year, default 2013] [check|fetch|build, default check]
#
#   check  snakemake -n: the jobs and downloads that are still open. Downloads and builds nothing; makes the PyPSA-Eur
#          clone for the sector builds if it is missing (a local clone, about 220 MB, no internet).
#   fetch  the downloads alone (needs internet): sbatch --partition=io --qos=io --cpus-per-task=4 --time=12:00:00
#          sectors/data/build_year.sbatch <regions> <year> fetch
#   build  the network, offline: sbatch sectors/data/build_year.sbatch <regions> <year>   (standby)
#
# fetch and build refuse to run outside a Slurm job. One build at a time: all share one clone.
# The clone and its downloads are in the project; resources, logs, snakemake's state and the download cache are in
# /p/tmp (all can be made again). The result: $ESM_PROJ/data/raw/sectors/sec<regions>y<year>_3h.nc, recorded in
# $ESM_PROJ/data/processed/PROVENANCE.toml. Python environment: the one of the electricity builds
# ($ESM_PYPSA_EUR/.venv, made by hpc/prepare_data.sh pypsa256), used read-only.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../../hpc/env.sh"
code="$(cd "$here/../.." && pwd)"

usage() { echo "usage: build_year.sh <regions> [year] [check|fetch|build]" >&2; exit 2; }
regions="${1:-}"; year="${2:-2013}"; mode="${3:-check}"
[[ "$regions" =~ ^[0-9]+$ && "$year" =~ ^(19|20)[0-9][0-9]$ ]] || usage
case "$mode" in check|fetch|build) ;; *) usage ;; esac
[ "$mode" = check ] || [ -n "${SLURM_JOB_ID:-}" ] || { echo "build_year.sh: $mode runs as a Slurm job (sectors/data/build_year.sbatch)" >&2; exit 2; }

old="$ESM_PYPSA_EUR"                                                  # the electricity builds' clone: environment and downloads
pe="${ESM_PYPSA_SECTORS:-$ESM_PROJ/external/pypsa-eur-sectors}"
tmp="$ESM_SCRATCH/sectors"
venv="$old/.venv"
rev=$(cut -d' ' -f1 "$code/configs/pypsa-eur/REVISION")
run="sec${regions}y${year}"
out="$ESM_PROJ/data/raw/sectors/${run}_3h.nc"
cores="${SLURM_CPUS_PER_TASK:-2}"
[ -x "$venv/bin/snakemake" ] || { echo "build_year.sh: no $venv (run hpc/prepare_data.sh pypsa256 first)" >&2; exit 2; }

# The project's quota is shared and was within 0.4 TiB of the soft limit in January 2027: stop with less than 50 GiB free.
quota() {
    local line; line=$(/usr/lpp/mmfs/bin/mmlsquota -j "$ESM_PROJECT" --block-size 1G p | awk '$2=="FILESET"{print $3, $4}')
    echo "build_year.sh: project quota, GiB used and soft limit: $line"
    [ "$mode" = check ] && return 0
    local used soft; read -r used soft <<< "$line"
    [ -n "${ESM_IGNORE_QUOTA:-}" ] || [ $((soft - used)) -ge 50 ] || { echo "build_year.sh: less than 50 GiB below the soft limit" >&2; exit 3; }
}
quota

if [ ! -d "$pe/.git" ]; then
    git -c advice.detachedHead=false clone -q "$old" "$pe"
    git -C "$pe" remote set-url origin https://github.com/PyPSA/pypsa-eur.git
fi
git -C "$pe" -c advice.detachedHead=false checkout -q "$rev"
mkdir -p "$tmp"/{snakemake,cache,xdg,mpl,tmp} "$tmp"/{resources,logs,benchmarks}/"$run"
[ -L "$pe/.snakemake" ] || ln -s "$tmp/snakemake" "$pe/.snakemake"
for d in resources logs benchmarks; do mkdir -p "$pe/$d"; [ -L "$pe/$d/$run" ] || ln -s "$tmp/$d/$run" "$pe/$d/$run"; done
# what the electricity builds already downloaded (the 6.6 GB cutout of 2013 among it): hard links, no space
for d in "$old"/data/*/{archive,primary}; do
    [ -d "$d" ] || continue
    rel="${d#"$old"/}"
    mkdir -p "$pe/$rel"
    cp -aln "$d/." "$pe/$rel/" 2>/dev/null || true
done
# the synthetic demand came from Zenodo, which now refuses the workflow's client; the mirror's file is the same one (MD5 a9b59e5a...)
d="$pe/data/synthetic_electricity_demand"; if [ -d "$d/primary/v2" ]; then mkdir -p "$d/archive/v2"; cp -aln "$d/primary/v2/." "$d/archive/v2/" 2>/dev/null || true; fi

cp "$here/config.year.yaml" "$pe/config/config.year.yaml"
cat > "$pe/config/config.$run.yaml" <<YAML
# written by sectors/data/build_year.sh
run:
  name: $run
snapshots: {start: "$year-01-01", end: "$((year + 1))-01-01", inclusive: left}
atlite: {default_cutout: "europe-$year-sarah3-era5"}
clustering:
  cluster_network: {n_clusters: $regions}
YAML

export PYTHONDONTWRITEBYTECODE=1 PATH="$venv/bin:$PATH"
export XDG_CACHE_HOME="$tmp/xdg" MPLCONFIGDIR="$tmp/mpl" TMPDIR="$tmp/tmp"
target="resources/$run/networks/composed_2050.nc"
cd "$pe"
smk() {
    nice -n 10 "$venv/bin/snakemake" "${goal:-$target}" --cores "$cores" \
        --configfile config/config.year.yaml "config/config.$run.yaml" \
        --rerun-incomplete --rerun-triggers mtime \
        --storage-cached-http-cache "$tmp/cache" "$@"
}
open_downloads() { smk -n --storage-cached-http-skip-remote-checks | sed -nE 's/^(local)?(rule|checkpoint) (retrieve_[a-z0-9_]+):$/\3/p' | sort -u; }

case "$mode" in
check)
    smk -n --storage-cached-http-skip-remote-checks
    echo "build_year.sh: open downloads: $(open_downloads | tr '\n' ' ')"
    ;;
fetch)
    rules=$(open_downloads)
    [ -n "$rules" ] || { echo "build_year.sh: nothing to download"; exit 0; }
    smk --until $rules --retries 2
    ;;
build)
    left=$(open_downloads)
    [ -z "$left" ] || { echo "build_year.sh: downloads missing, run fetch first: $left" >&2; exit 2; }
    smk --unlock --storage-cached-http-skip-remote-checks      # a job that was stopped leaves its lock; one build at a time
    # the line ratings by line_rating.py: minutes in place of hours, and without the rule's gaps in the far north
    base="resources/$run/networks/base.nc"; dlr="resources/$run/dlr.nc"
    goal="$base" smk --storage-cached-http-skip-remote-checks --resources mem_mb=$(( ${SLURM_MEM_PER_NODE:-64000} - 4000 ))
    if [ ! -s "$dlr" ] || [ "$base" -nt "$dlr" ]; then
        "$venv/bin/python" "$here/line_rating.py" "$base" "data/cutout/archive/v1.0/europe-$year-sarah3-era5.nc" "$year" "$dlr.part"
        mv "$dlr.part" "$dlr"
    fi
    goal="$dlr" smk --cleanup-metadata "$dlr" --storage-cached-http-skip-remote-checks || true      # not "incomplete" from a stopped run of the rule
    smk --storage-cached-http-skip-remote-checks --resources mem_mb=$(( ${SLURM_MEM_PER_NODE:-64000} - 4000 ))
    python -I - "$target" <<'PY'
import sys, netCDF4
n = netCDF4.Dataset(sys.argv[1])
steps, buses, links = (len(n.variables[v]) for v in ("snapshots", "buses_i", "links_i"))
print(f"build_year.sh: {steps} steps, {buses} buses, {links} links")
assert steps == 2920, "not a whole year of 3-hour steps"
PY
    mkdir -p "$(dirname "$out")"
    part="${out%.nc}.part.nc"; cp "$target" "$part"
    "$venv/bin/python" "$here/rules.py" "$part" "${out%.nc}_ties.txt"      # what the solve would add: pairs of capacities, the limit on stored CO2
    mv "$part" "$out"
    {
        echo "[[file]]"
        echo "path = \"${out#"$ESM_PROJ"/}\""
        echo "sha256 = \"$(sha256sum "$out" | cut -c1-16)\""
        echo "bytes = $(stat -c %s "$out")"
        echo "commit = \"$(git -C "$code" rev-parse HEAD)\""
        echo "command = \"build_year.sh $regions $year build; PyPSA-Eur $rev, config.year.yaml\""
        echo "date = \"$(date -Iseconds)\""
        echo "host = \"$(hostname)\""
        echo
    } >> "$ESM_PROJ/data/processed/PROVENANCE.toml"
    echo "build_year.sh: wrote $out"
    ;;
esac
