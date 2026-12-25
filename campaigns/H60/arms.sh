# Starts A (centre) and B (centre of the cost tilted along the slow contrasts) have different names, so links under one name, for scores_c.jl and table_r.jl.
#   bash campaigns/H60/arms.sh OUTDIR
S=$1; R=/p/tmp/hellmann/esm/runs/H60; mkdir -p $S
for p in "C_" "snapshot_C_"; do for f in $R/H60-*/${p}A_* $R/H60-*/${p}B_*; do [ -e "$f" ] && ln -sf "$f" "$S/$(basename "$f" | sed 's/W0.35n\(ap\)\?/W0.35n/')"; done; done
