#!/bin/bash
# A chain stopped and started again gives the same bits (scripts/chain.jl; deterministic).   sbatch --job-name=... wrap: bash test/chain.sh FIXED.jls RECORD.jls DIR [options of chain.jl, e.g. anew=on burn=4 keep=2]
# whole: 12 rounds; parts: 6, then to 12; killed: saves whenever it can, killed (SIGKILL) after 7 rounds or more, then to 12. Part of a state is left behind the last whole one, as a kill while it is written would. The three at once on one card; then test/chain.jl compares records and states.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; F=$1; R=$2; D=$3; shift 3; rm -rf "$D"/{whole,parts,killed}; mkdir -p "$D"/{whole,parts,killed}; run() { bash "$here/run.sh" 5 "$here/scripts/chain.jl" "$F" "$R" "$@"; }
run 12 dir=$D/whole "$@" > $D/whole/log 2>&1 &
(run 6 dir=$D/parts "$@" > $D/parts/log1 2>&1; run 12 dir=$D/parts "$@" > $D/parts/log2 2>&1) &
(bash "$here/run.sh" 5 "$here/scripts/chain.jl" "$F" "$R" 12 dir=$D/killed minutes=0 "$@" > $D/killed/log1 2>&1 & p=$!; while kill -0 $p 2>/dev/null && ! grep -q "^round  *7 " $D/killed/log1; do sleep 0.02; done; kill -9 $p; ls -l $D/killed; head -c 3000000 /dev/zero >> $D/killed/snapshot_*.f32; run 12 dir=$D/killed "$@" > $D/killed/log2 2>&1) &
wait; tail -n 30 $D/*/log*; exec bash "$here/run.sh" 4 "$here/test/chain.jl" $D/whole $D/parts $D/killed
