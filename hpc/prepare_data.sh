#!/bin/bash
# Build the model files on the cluster from public sources (docs/system/data_sources.md §5,
# docs/system/hpc.md §4). Needs internet: run it on a login node or as hpc/jobs/data.sbatch
# (QOS io). Writes into $ESM_PROJ/data/ (through the clone's data/ link) and records every file
# in $ESM_PROJ/data/processed/PROVENANCE.toml.
#
#   bash hpc/prepare_data.sh small      model.h5 (40 nodes) and model76.h5 (76 nodes)      [internet: io]
#   bash hpc/prepare_data.sh pypsa256   the PyPSA-Eur build esm256, then model256.h5     [internet: io]
#   bash hpc/prepare_data.sh all        small, then pypsa256                             [internet: io]
#   bash hpc/prepare_data.sh pypsa256ts model256_pypsa.h5: the esm256 network with its own time series
#                                       (2013) as the weather; no internet, needs pypsa256 first
#   bash hpc/prepare_data.sh pypsa40    the PyPSA-Eur build esm40 (config.esm.yaml at 40 clusters,
#                                       overlay config.esm40.yaml), then model40_pypsa.h5 (its own
#                                       series, 2013); reuses the esm256 build's downloads   [io]
#   bash hpc/prepare_data.sh pypsaall   the same without clusters (every bus of the simplified network, 1 730
#                                       nodes; overlay config.esmall.yaml), then modelall_pypsa.h5
#   bash hpc/prepare_data.sh series     model40_series.h5, model256_series.h5, modelall_series.h5: these three networks by one
#                                       recipe (reservoirs below 24 h are run of river, no units below 1 MW); no internet
#   bash hpc/prepare_data.sh power40    model40_power.h5: the esm40 network by the same recipe, but the weather of NASA POWER
#                                       2001-2022 at its nodes instead of its own series (X81); needs pypsa40 first     [internet: io]
#   bash hpc/prepare_data.sh era5 [years, default 2003,2010,2013,2017]
#        model256_era5.h5 from the cluster's ERA5 folder: no internet, needs pypsa256 first;
#        run it on a compute node (hpc/jobs/era5.sbatch, standby). The window year 2013 must be
#        among the years.
#   bash hpc/prepare_data.sh era5cut YEAR   the European cut-outs of one year into the scratch folder $ESM_ERA5_CUTS (0.63 GB a
#        year; made again from the shared folder at any time, so not in the project); a year that lacks a file is refused
#        before anything is read. hpc/jobs/era5_cut.sbatch, an array over the years, few at a time.
#   bash hpc/prepare_data.sh era5long40     model40_era5.h5: the esm40 network with all years that are complete there; needs
#        power40 first; some 100 GB of memory for 85 years (hpc/jobs/era5_long40.sbatch)
#   bash hpc/prepare_data.sh ownload40      model40_power_own.h5, model40_era5_own.h5: these two with the irregularity of the network's
#        own demand of 2013 in every year (scripts/own_load.py); needs series and power40 or era5long40; a minute
#
# Re-running is safe: downloads, NASA POWER points (data/raw/power) and snakemake outputs are
# kept and reused; a requeued job continues where it stopped.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/env.sh"
esm_dirs
what="${1:?usage: prepare_data.sh small|pypsa256|pypsa256ts|pypsa40|pypsaall|series|power40|ownload40|all|era5|era5cut|era5long40}"
cd "$ESM_CODE"
[ -e data ] || ln -s "$ESM_PROJ/data" data
cores="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py() { nice -n 10 uv run --frozen python "$@"; }

record() {   # file, command
    local f="$1"; shift
    {
        echo "[[file]]"
        echo "path = \"$f\""
        echo "sha256 = \"$(sha256sum "$f" | cut -c1-16)\""
        echo "bytes = $(stat -c %s "$f")"
        echo "commit = \"$(git rev-parse HEAD)\""
        echo "command = \"$*\""
        echo "date = \"$(date -Iseconds)\""
        echo "host = \"$(hostname)\""
        echo
    } >> "$ESM_PROJ/data/processed/PROVENANCE.toml"
}

build_small() {
    bash scripts/download_data.sh
    # model.h5: the 10-country example network (40 nodes), then the model-completion datasets
    py scripts/prepare_data.py --raw data/raw --out data/processed/model.h5
    py scripts/prepare_data.py --raw data/raw --out data/processed/model.h5 --augment
    record data/processed/model.h5 "prepare_data.py --out data/processed/model.h5; prepare_data.py --augment"
    # model76.h5: 27 countries of the example network (its 34 without AL, BA, GB, ME, MK, RS, EU)
    local c76="AT,BE,BG,CH,CZ,DE,DK,EE,ES,FI,FR,GR,HR,HU,IE,IT,LT,LU,LV,NL,NO,PL,PT,RO,SE,SI,SK"
    py scripts/prepare_data.py --raw data/raw --out data/processed/model76.h5 --countries "$c76"
    record data/processed/model76.h5 "prepare_data.py --out data/processed/model76.h5 --countries $c76"
}

build_pypsa256() {
    local pe="$ESM_PROJ/external/pypsa-eur"
    local rev; rev=$(cut -d' ' -f1 configs/pypsa-eur/REVISION)
    if [ ! -d "$pe/.git" ]; then
        git clone https://github.com/PyPSA/pypsa-eur.git "$pe"
    fi
    git -C "$pe" fetch -q origin && git -C "$pe" checkout -q "$rev"
    cp configs/pypsa-eur/config.esm.yaml "$pe/config/config.esm.yaml"
    # its Python environment, frozen from the local build (configs/pypsa-eur/requirements.txt)
    if [ ! -x "$pe/.venv/bin/snakemake" ]; then
        uv venv --python 3.12 "$pe/.venv"
        uv pip install --python "$pe/.venv/bin/python" -r configs/pypsa-eur/requirements.txt
    fi
    mkdir -p "$ESM_PROJ/external/cache"/{xdg,tmp,mpl}
    (
        cd "$pe"
        export XDG_CACHE_HOME="$ESM_PROJ/external/cache/xdg" TMPDIR="$ESM_PROJ/external/cache/tmp" \
               MPLCONFIGDIR="$ESM_PROJ/external/cache/mpl" PATH="$pe/.venv/bin:$PATH"
        nice -n 10 snakemake resources/esm256/networks/composed_2050.nc --cores "$cores" \
            --configfile config/config.esm.yaml --rerun-incomplete \
            --storage-cached-http-cache "$ESM_PROJ/external/cache/xdg/snakemake-pypsa-eur"
    )
    py scripts/prepare_data.py --raw data/raw --out data/processed/model256.h5 \
        --network "$pe/resources/esm256/networks/composed_2050.nc"
    record data/processed/model256.h5 "PyPSA-Eur $rev, snakemake composed_2050.nc (config.esm.yaml); prepare_data.py --network composed_2050.nc --out data/processed/model256.h5"
}

build_pypsa256ts() {
    local pe="$ESM_PROJ/external/pypsa-eur"
    local net="$pe/resources/esm256/networks/composed_2050.nc"
    local rev; rev=$(cut -d' ' -f1 configs/pypsa-eur/REVISION)
    [ -f "$net" ] || { echo "prepare_data.sh pypsa256ts: run pypsa256 first ($net)" >&2; exit 2; }
    # the same nodes and generator rows as model256.h5; the weather is the network's p_max_pu and
    # loads (one year, 2013); prepare_data.py checks the written series against the network
    py scripts/prepare_data.py --raw data/raw --out data/processed/model256_pypsa.h5 --network "$net" --pypsa-series
    record data/processed/model256_pypsa.h5 "PyPSA-Eur $rev composed_2050.nc; prepare_data.py --network composed_2050.nc --pypsa-series --out data/processed/model256_pypsa.h5"
}

build_overlay() {   # <run name, e.g. esm40> <model file> <target of this script>: config.esm.yaml with the overlay config.<run name>.yaml
    local run="$1" out="data/processed/$2" target="$3"
    local pe="$ESM_PROJ/external/pypsa-eur"
    local rev; rev=$(cut -d' ' -f1 configs/pypsa-eur/REVISION)
    [ -d "$pe/.git" ] && [ -x "$pe/.venv/bin/snakemake" ] || { echo "prepare_data.sh $target: run pypsa256 first (the PyPSA-Eur clone and its environment)" >&2; exit 2; }
    git -C "$pe" checkout -q "$rev"
    cp configs/pypsa-eur/config.esm.yaml "$pe/config/config.esm.yaml"
    cp configs/pypsa-eur/config.$run.yaml "$pe/config/config.$run.yaml"
    # configs/pypsa-eur/<run name>_*.patch: corrections this build needs, taken back when the script ends (the tracked files are at the
    # pinned revision before and after). esmall: offshore platforms are nodes of their own, without an onshore region to measure distances from.
    git -C "$pe" checkout -q -- scripts rules
    trap 'git -C "$ESM_PROJ/external/pypsa-eur" checkout -q -- scripts rules' EXIT
    local f; for f in "$ESM_CODE"/configs/pypsa-eur/"$run"_*.patch; do [ -e "$f" ] && git -C "$pe" apply "$f"; done
    (
        cd "$pe"
        export XDG_CACHE_HOME="$ESM_PROJ/external/cache/xdg" TMPDIR="$ESM_PROJ/external/cache/tmp" \
               MPLCONFIGDIR="$ESM_PROJ/external/cache/mpl" PATH="$pe/.venv/bin:$PATH"
        nice -n 10 snakemake resources/$run/networks/composed_2050.nc --cores "$cores" \
            --configfile config/config.esm.yaml config/config.$run.yaml --rerun-incomplete \
            --storage-cached-http-cache "$ESM_PROJ/external/cache/xdg/snakemake-pypsa-eur" \
            --storage-cached-http-skip-remote-checks   # the esm256 build's downloads are here; asks no server
    )
    local net="$pe/resources/$run/networks/composed_2050.nc"
    # as pypsa256ts: the network's p_max_pu per generator row and its loads (2013) as the weather
    py scripts/prepare_data.py --raw data/raw --out $out --network "$net" --pypsa-series
    record $out "PyPSA-Eur $rev, snakemake composed_2050.nc (config.esm.yaml + config.$run.yaml, patches ${run}_*.patch if any); prepare_data.py --network composed_2050.nc --pypsa-series --out $out"
}

build_series() {   # model40_series.h5, model256_series.h5, modelall_series.h5: the three PyPSA-Eur networks by one recipe
    local pe="$ESM_PROJ/external/pypsa-eur" z net out
    local opts="--pypsa-series --min-reservoir-hours 24 --min-potential 1"
    for z in 40 256 all; do
        net="$pe/resources/esm$z/networks/composed_2050.nc"; out="data/processed/model${z}_series.h5"
        [ -f "$net" ] || { echo "prepare_data.sh series: $net is missing (pypsa256, pypsa40, pypsaall first)" >&2; exit 2; }
        py scripts/prepare_data.py --raw data/raw --out "$out" --network "$net" $opts
        record "$out" "prepare_data.py --network $net $opts --out $out"
    done
}

build_power40() {   # as model40_series.h5, without --pypsa-series
    local net="$ESM_PROJ/external/pypsa-eur/resources/esm40/networks/composed_2050.nc" out="data/processed/model40_power.h5" opts="--min-reservoir-hours 24 --min-potential 1"
    [ -f "$net" ] || { echo "prepare_data.sh power40: run pypsa40 first ($net)" >&2; exit 2; }
    py scripts/prepare_data.py --raw data/raw --out "$out" --network "$net" $opts
    record "$out" "prepare_data.py --network $net $opts --out $out"
}

cut_year() {   # YEAR FOLDER: one file at a time, paths constructed (never a listing or glob of the shared folder), finished months kept
    local y="$1" out="$2" m v f dst
    for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
        for v in $ERA5_VARS; do
            f=${v}_${y}${m}.nc; dst="$out/$v/$f"
            [ -s "$dst" ] && continue
            mkdir -p "$out/$v"
            ionice -c3 nice -n 10 uv run --frozen python -I scripts/era5_subset.py "$ESM_ERA5/$v/$f" "$dst.part" \
                && mv "$dst.part" "$dst" || { echo "prepare_data.sh: subset of $v/$f failed" >&2; rm -f "$dst.part"; exit 1; }
        done
    done
    echo "prepare_data.sh: year $y cut"
}
ERA5_VARS="2m_temperature 10m_u_component_of_wind 10m_v_component_of_wind surface_solar_radiation_downwards"
ESM_ERA5_CUTS="${ESM_ERA5_CUTS:-/p/tmp/$USER/esm/era5/europe}"

build_era5cut() {
    local y="${1:?prepare_data.sh era5cut YEAR}" m v
    for m in 01 02 03 04 05 06 07 08 09 10 11 12; do for v in $ERA5_VARS; do
        [ -s "$ESM_ERA5/$v/${v}_${y}${m}.nc" ] || { echo "prepare_data.sh era5cut: year $y is not complete: ${v}_${y}${m}.nc" >&2; exit 3; }
    done; done
    cut_year "$y" "$ESM_ERA5_CUTS"
}

build_era5long40() {
    local res="$ESM_PROJ/external/pypsa-eur/resources/esm40" base="data/processed/model40_power.h5" out="data/processed/model40_era5.h5" opts="--min-reservoir-hours 24 --min-potential 1"
    [ -f "$base" ] || { echo "prepare_data.sh era5long40: run power40 first" >&2; exit 2; }
    py scripts/prepare_era5.py --base "$base" --out "$out" --era5 "$ESM_ERA5_CUTS" --network "$res/networks/composed_2050.nc" --resources "$res" --raw data/raw --force $opts
    record "$out" "era5_subset.py from $ESM_ERA5 (complete years in $ESM_ERA5_CUTS); prepare_era5.py --base $base $opts"
}

build_ownload40() {   # the demand of the modelled years gets the irregularity of the network's own 2013
    local x f
    for x in power era5; do f="data/processed/model40_$x.h5"; [ -f "$f" ] || { echo "prepare_data.sh ownload40: no $f, left out" >&2; continue; }
        py scripts/own_load.py --weather "$f" --own data/processed/model40_series.h5 --out "data/processed/model40_${x}_own.h5"
        record "data/processed/model40_${x}_own.h5" "own_load.py --weather $f --own data/processed/model40_series.h5"; done
}
build_era5() {
    local years="${1:-2003,2010,2013,2017}"
    local pe="$ESM_PROJ/external/pypsa-eur"
    local out="$ESM_PROJ/data/raw/era5/europe"
    [ -f data/processed/model256.h5 ] && [ -d "$pe/resources/esm256" ] \
        || { echo "prepare_data.sh era5: run pypsa256 first (model256.h5 and the esm256 resources)" >&2; exit 2; }
    [[ ",$years," == *",2013,"* ]] || { echo "prepare_data.sh era5: the years must include 2013 (the calibration window)" >&2; exit 2; }
    local y; for y in ${years//,/ }; do cut_year "$y" "$out"; done
    py scripts/prepare_era5.py --base data/processed/model256.h5 --out data/processed/model256_era5.h5 \
        --era5 "$out" --years "$years" --network "$pe/resources/esm256/networks/composed_2050.nc" \
        --resources "$pe/resources/esm256" --raw data/raw --force
    record data/processed/model256_era5.h5 "era5_subset.py from $ESM_ERA5 ($years); prepare_era5.py --base model256.h5 --years $years"
}

case "$what" in
    small)    build_small ;;
    pypsa256) build_pypsa256 ;;
    pypsa256ts) build_pypsa256ts ;;
    pypsa40)  build_overlay esm40 model40_pypsa.h5 pypsa40 ;;
    pypsaall) build_overlay esmall modelall_pypsa.h5 pypsaall ;;
    series)   build_series ;;
    power40)  build_power40 ;;
    all)      build_small; build_pypsa256 ;;
    era5)     build_era5 "${2:-}" ;;
    era5cut)  build_era5cut "${2:-}" ;;
    era5long40) build_era5long40 ;;
    ownload40) build_ownload40 ;;
    *)        echo "prepare_data.sh: small, pypsa256, pypsa256ts, pypsa40, pypsaall, series, power40, ownload40, all, era5 [years], era5cut YEAR or era5long40" >&2; exit 2 ;;
esac
echo "prepare_data.sh: done ($what); provenance in $ESM_PROJ/data/processed/PROVENANCE.toml"
