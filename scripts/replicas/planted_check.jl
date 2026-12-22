# The states a planted start would take (`replica_start_from`, docs/system/sampler.md §11.1): per chain of
# a replica snapshot its start kind, step, the carrier totals and the adaptation state; where the system has
# NL1 1 and DE1 9 the solar placement x = (k_NL1_1 − k_DE1_9)/(k_NL1_1 + k_DE1_9) (h26_read.jl; the NL/DE solar
# mode of H21 line 1, worklog 2026-12-04) with its basin (NL: x > 0.5, DE: x < −0.5, else split) and the two
# nodes' solar capacities; per `--key` contrast ("<carrier> net#1" or "<carrier> c<d>#<j>", the names of
# gap_relax.jl) its coefficient in GW. A snapshot is read with the reader of the planted start
# (`read_replica_snapshot`: same seed and levels as the configuration); an argument `k:<snapshot>` with the
# reader of the capacity-only start (`read_snapshot_capacities`: same k basis, any time levels).
#
#   julia --project=. scripts/replicas/planted_check.jl [--key <contrast>]... <config.toml> [k:]<snapshot.h5> ...
#
# Run from the repository root (the config's data path). Exit code 1 when a snapshot cannot be read.
using Printf, Random
import ESMSampling
const ML = ESMSampling
include(joinpath(@__DIR__, "criterion_lib.jl"))       # field_bases

"Indices of the solar rows of NL1 1 and DE1 9 in the stacked `knodes` vector; nothing where a node is absent."
function placement_rows(P)
    sys = P.E.sys
    sups = [sp.B.support for sp in P.E.kspecs]
    off = vcat(0, cumsum(length.(sups)))
    fi = findfirst(sp -> occursin("solar", string(sp.name)), P.E.kspecs)
    ia = findfirst(n -> sys.nodes[n] == "NL1 1", sups[fi])
    ib = findfirst(n -> sys.nodes[n] == "DE1 9", sups[fi])
    (ia === nothing || ib === nothing) && return nothing
    return off[fi] + ia, off[fi] + ib
end
placement(kn, na, nb) = (kn[na] - kn[nb]) / (kn[na] + kn[nb])
basin(x) = x > 0.5 ? "NL" : x < -0.5 ? "DE" : "split"

"The rows and weights of a contrast \"<carrier> <label>#<j>\" in the stacked `knodes` vector."
function contrast(P, name)
    sys = P.E.sys
    sups = [collect(sp.B.support) for sp in P.E.kspecs]
    off = vcat(0, cumsum(length.(sups)))
    carriers = [ML.kcarrier(sp) for sp in P.E.kspecs]
    m = match(r"^(\S+) (net|c\d+)#(\d+)", name)
    m === nothing && error("planted_check: --key \"$name\" is not \"<carrier> <net|c<d>>#<j>\"")
    f = findfirst(==(m[1]), carriers)
    f === nothing && error("planted_check: no carrier $(m[1]) among $(join(carriers, ", "))")
    B = field_bases(P.E.parts, sups, ML.transfer_edges(sys))[f]
    j = parse(Int, m[3])
    (j <= length(B.labels) && B.labels[j] == m[2]) || error("planted_check: $(m[1]) has no coefficient $(m[2])#$j")
    return off[f]+1:off[f+1], B.U[:, j]
end

function main(args)
    keys = String[]; rest = String[]
    i = 1
    while i <= length(args)
        if args[i] == "--key"; push!(keys, args[i+1]); i += 1
        else push!(rest, args[i])
        end
        i += 1
    end
    length(rest) >= 2 || error("usage: planted_check.jl [--key <contrast>]... <config.toml> [k:]<snapshot.h5> ...")
    cfg = ML.load_config(rest[1]); cfg.verbose = false
    P = first(ML.setup(cfg; rng=MersenneTwister(cfg.seed)))
    L = ML.nlevels(P) - 1
    rows = placement_rows(P)
    cons = [(k, contrast(P, k)...) for k in keys]
    carriers = [ML.kcarrier(sp) for sp in P.E.kspecs]
    describe(kn) = begin
        io = IOBuffer()
        if rows !== nothing
            na, nb = rows
            x = placement(kn, na, nb)
            @printf(io, "x %+.3f (%s), solar NL1 1 %.1f GW, DE1 9 %.1f GW; ", x, basin(x), kn[na] / 1e3, kn[nb] / 1e3)
        end
        for (nm, r, u) in cons
            @printf(io, "%s %+.1f GW; ", nm, sum(u .* kn[r]) / 1e3)
        end
        sups = [length(sp.B.support) for sp in P.E.kspecs]
        off = vcat(0, cumsum(sups))
        @printf(io, "totals [%s] GW", join((@sprintf("%.1f", sum(kn[off[f]+1:off[f+1]]) / 1e3) for f in eachindex(sups)), ", "))
        return String(take!(io))
    end
    for arg in rest[2:end]
        konly = startswith(arg, "k:")
        path = String(konly ? chopprefix(arg, "k:") : arg)
        isfile(path) || (println("no snapshot $path"); exit(1))
        if konly
            src = ML.read_snapshot_capacities(path, cfg, P)
            println("#### $path  (capacities only, $(length(src.k)) chains)")
            println("carriers: ", join(carriers, " "))
            for (c, k) in enumerate(src.k)
                println("chain $c: ", describe(reduce(vcat, ML.knodes(P, L, k))))
            end
            continue
        end
        snap = ML.read_replica_snapshot(path, cfg, P)
        println("#### $path  ($(snap.where_), step $(snap.it), $(length(snap.sets)) chains)")
        println("carriers: ", join(carriers, " "))
        for (c, sv) in enumerate(snap.sets)
            s = sv.reps[1]
            same = all(r -> r.k == s.k, sv.reps)
            @printf("chain %d (%-5s): %s; replicas %d (k shared: %s), ε [%s], inner %d\n",
                    c, snap.kinds[c], describe(reduce(vcat, ML.knodes(P, s.ℓ, s.k))), length(sv.reps), same,
                    join((@sprintf("%.3g", e) for e in sv.ε), ", "), sv.inner)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
