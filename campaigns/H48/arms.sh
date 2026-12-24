# Campaign H48: ample and optimal capacities give the same file names. Links to the records per arm, so that table_r.jl, phs_modes.jl, memory_pairs.jl report long= see one arm each.
#   bash campaigns/H48/arms.sh OUTDIR        makes OUTDIR/ample (with the 40-node lines 5-8 of H45) and OUTDIR/optimal
S=$1; R=/p/tmp/hellmann/esm/runs; rm -rf $S/ample $S/optimal; mkdir -p $S/ample $S/optimal
for i in $(seq 1 12); do ln -s $R/H48/*_$i/{C_*.jls,snapshot_*.f32} $S/ample/ 2>/dev/null; done; for i in 5 6 7 8; do ln -s $R/H45/H45-n40_t24-4156372_$i/{C_*.jls,snapshot_*.f32} $S/ample/; done
for i in $(seq 13 28); do ln -s $R/H48/*_$i/{C_*.jls,snapshot_*.f32} $S/optimal/ 2>/dev/null; done
