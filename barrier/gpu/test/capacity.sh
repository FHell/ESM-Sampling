#!/bin/bash
# Capacity steps stopped and started again give the same bits (scripts/capacity_chain.jl; deterministic).   bash test/capacity.sh FIXED.jls RECORD.jls DIR [options of capacity_chain.jl, e.g. labels=8]
# whole: 8 steps; parts: 3, then to 8; killed: a record after every step, killed (SIGKILL) in the middle of a step, some tenths of a second after the 4th was printed, then to 8. The three at once on one card; then the records are compared, all but seconds and memory.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; F=$1; R=$2; D=$3; shift 3; rm -rf "$D"/{whole,parts,killed}; mkdir -p "$D"/{whole,parts,killed}; run() { bash "$here/run.sh" 5 "$here/scripts/capacity_chain.jl" "$F" "$R" "$@"; }
run 8 dir=$D/whole "$@" > $D/whole/log 2>&1 &
(run 3 dir=$D/parts "$@" > $D/parts/log1 2>&1; run 8 dir=$D/parts "$@" > $D/parts/log2 2>&1) &
(bash "$here/run.sh" 5 "$here/scripts/capacity_chain.jl" "$F" "$R" 8 dir=$D/killed minutes=0 "$@" > $D/killed/log1 2>&1 & p=$!; while kill -0 $p 2>/dev/null && ! grep -q "^step  *4 " $D/killed/log1; do sleep 0.02; done; sleep 0.4; kill -9 $p; ls -l $D/killed; run 8 dir=$D/killed "$@" > $D/killed/log2 2>&1) &
wait; tail -n 14 $D/*/log* | cut -c1-260; exec bash "$here/run.sh" 4 "$here/test/capacity_records.jl" $D/whole $D/parts $D/killed
