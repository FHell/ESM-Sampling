# The states a planted start would take (`replica_start_from`, docs/system/sampler.md §11.1): per chain of
# a replica snapshot its start kind, step, the solar placement x = (k_NL1_1 − k_DE1_9)/(k_NL1_1 + k_DE1_9)
# (h26_read.jl; the NL/DE solar mode of H21 line 1, worklog 2026-12-04) with its basin (NL: x > 0.5, DE:
# x < −0.5, else split), the two nodes' solar capacities and the carrier totals. The snapshot is read with
# the reader of the planted start (`read_replica_snapshot`: same seed and levels as the configuration).
#
#   julia --project=. scripts/replicas/planted_check.jl <config.toml> <snapshot.h5> [<snapshot.h5> ...]
#
# Run from the repository root (the config's data path). Exit code 1 when a snapshot cannot be read.
using Printf, Random
import ESMSampling
const ML = ESMSampling

"Indices of the solar rows of NL1 1 and DE1 9 in the stacked `knodes` vector (field by field, support nodes)."
function placement_rows(P)
    sys = P.E.sys
    sups = [sp.B.support for sp in P.E.kspecs]
    off = vcat(0, cumsum(length.(sups)))
    fi = findfirst(sp -> occursin("solar", string(sp.name)), P.E.kspecs)
    na = off[fi] + findfirst(n -> sys.nodes[n] == "NL1 1", sups[fi])
    nb = off[fi] + findfirst(n -> sys.nodes[n] == "DE1 9", sups[fi])
    return na, nb
end
placement(kn, na, nb) = (kn[na] - kn[nb]) / (kn[na] + kn[nb])
basin(x) = x > 0.5 ? "NL" : x < -0.5 ? "DE" : "split"

function main(args)
    length(args) >= 2 || error("usage: planted_check.jl <config.toml> <snapshot.h5> ...")
    cfg = ML.load_config(args[1]); cfg.verbose = false
    P = first(ML.setup(cfg; rng=MersenneTwister(cfg.seed)))
    na, nb = placement_rows(P)
    carriers = [ML.kcarrier(sp) for sp in P.E.kspecs]
    for path in args[2:end]
        snap = ML.read_replica_snapshot(path, cfg, P)
        snap === nothing && (println("no snapshot $path"); exit(1))
        println("#### $path  ($(snap.where_), step $(snap.it), $(length(snap.sets)) chains)")
        println("carriers: ", join(carriers, " "))
        for (c, sv) in enumerate(snap.sets)
            s = sv.reps[1]
            kn = reduce(vcat, ML.knodes(P, s.ℓ, s.k))
            same = all(r -> r.k == s.k, sv.reps)
            x = placement(kn, na, nb)
            tot = [sum(k) for k in ML.knodes(P, s.ℓ, s.k)]
            @printf("chain %d (%-5s): x %+.3f (%s), solar NL1 1 %.1f GW, DE1 9 %.1f GW; totals [%s] GW; replicas %d (k shared: %s), ε [%s], inner %d\n",
                    c, snap.kinds[c], x, basin(x), kn[na] / 1e3, kn[nb] / 1e3, join((@sprintf("%.1f", t / 1e3) for t in tot), ", "),
                    length(sv.reps), same, join((@sprintf("%.3g", e) for e in sv.ε), ", "), sv.inner)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
