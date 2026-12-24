# Campaign H53: starts A (centre) and B (line draws) have different names, so links under one name, for scores_c.jl and table_r.jl.
#   bash campaigns/H53/arms.sh OUTDIR
S=$1; R=/p/tmp/hellmann/esm/runs/H53; mkdir -p $S
for s in A B; do for p in "C_" "snapshot_C_"; do for f in $R/*/${p}${s}_*; do [ -e "$f" ] && ln -sf "$f" "$S/$(basename "$f" | sed 's/W0.35n//')"; done; done; done
