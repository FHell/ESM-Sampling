# X25b: start A (H53, centre) and start B (H56, tilted centre) have different names, so links under one name, for scores_c.jl and table_r.jl.
#   bash campaigns/H56/arms.sh OUTDIR
S=$1; R=/p/tmp/hellmann/esm/runs; mkdir -p $S
for p in "C_" "snapshot_C_"; do for f in $R/H53/*/${p}A_* $R/H56/*/${p}B_*; do [ -e "$f" ] && ln -sf "$f" "$S/$(basename "$f" | sed 's/W0.35n\(sp\)\?//')"; done; done
