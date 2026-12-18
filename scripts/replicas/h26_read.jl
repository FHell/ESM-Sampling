# H26/H27 readouts P (solar placement NL1 1 vs DE1 9) and rule 5 (carrier totals pooled vs control, pair clip rate),
# campaigns/H26/campaign.toml and campaigns/H27/campaign.toml. Usage, from the repository root:
#   julia --project=. scripts/replicas/h26_read.jl <run dir> [<run dir> ...]     (archive dirs with out.h5)
# CPU runs record every step (record_every 1); device runs every device_sweeps steps (10), with npclip the sum over the interval
# (data.md): the clip rate is npclip / (steps per record x pairs).
using Statistics, Printf, Random
import ESMSampling
const ML = ESMSampling
const H5 = ML.HDF5
max1(x) = max(1, x)

function readrun(dir)
    cfg = ML.load_config(joinpath(dir, "config.toml"))
    H5.h5open(joinpath(dir, "out.h5"), "r") do f
        nch = length(filter(k -> tryparse(Int, k) !== nothing, keys(f["replicas"])))
        spc = haskey(f, "replicas/record_every") ? Int(read(f["replicas/record_every"])) : 1
        ch = [(; start=string(read(f["chains/$c/start"])), ktot=read(f["replicas/$c/ktot"]), knodes=read(f["replicas/$c/knodes"]),
                 npclip=haskey(f, "replicas/$c/npclip") ? vec(read(f["replicas/$c/npclip"])) : zeros(length(read(f["replicas/$c/inner"]))), active=vec(sum(read(f["replicas/$c/active"]); dims=1)), inner=vec(read(f["replicas/$c/inner"]))) for c in 1:nch]
        (; cfg, spc, ch, carriers=read(f["replicas/carriers"]))
    end
end

const Pc = Dict{String,Any}()
for dir in ARGS
    R = readrun(dir); cfg = R.cfg
    P = get!(Pc, cfg.data * string(cfg.levels)) do; first(ML.setup(cfg; rng=MersenneTwister(cfg.seed))); end
    sys = P.E.sys; sups = [sp.B.support for sp in P.E.kspecs]; off = vcat(0, cumsum(length.(sups)))
    fi = findfirst(sp -> occursin("solar", string(sp.name)), P.E.kspecs)
    na = off[fi] + findfirst(n -> sys.nodes[n] == "NL1 1", sups[fi]); nb = off[fi] + findfirst(n -> sys.nodes[n] == "DE1 9", sups[fi])
    pairs = sum(length(s) ÷ 2 for s in sups)
    nw = cfg.mlda_warmup ÷ R.spc
    println("\n#### $(basename(dir))  pair_eta=$(cfg.langevin_pair_eta)  seed=$(cfg.seed)  records $(size(R.ch[1].ktot, 2)) (warm-up $nw)  pairs/step $pairs")
    println("carriers: ", join(R.carriers, " "))
    for (c, C) in enumerate(R.ch)
        x = (C.knodes[na, :] .- C.knodes[nb, :]) ./ (C.knodes[na, :] .+ C.knodes[nb, :])
        xp = x[nw+1:end]; nb30 = length(xp) ÷ (30 ÷ R.spc |> max1)
        bl = [mean(xp[(i-1)*(30÷R.spc|>max1)+1:i*(30÷R.spc|>max1)]) for i in 1:nb30]
        pl(v) = v > 0.5 ? "NL" : v < -0.5 ? "DE" : "split"
        @printf("chain %d (%-6s) x: end warm-up %+.2f (%s), prod mean %+.2f, blocks NL %d / DE %d / split %d of %d, last %+.2f;  kNL %.1f kDE %.1f GW (prod mean)\n",
                c, C.start, x[nw], pl(x[nw]), mean(xp), count(>(0.5), bl), count(<(-0.5), bl), count(v -> -0.5 <= v <= 0.5, bl), nb30, x[end],
                mean(C.knodes[na, nw+1:end]) / 1e3, mean(C.knodes[nb, nw+1:end]) / 1e3)
        npc = mean(C.npclip[nw+1:end]) / R.spc          # per step (device: the record sums the interval's R.spc steps)
        @printf("          pair clip: npclip mean %.2f per step = %.2f %% of %d pairs; active replicas %.2f of 8, sweeps per step %.2f\n",
                npc, 100 * npc / pairs, pairs, mean(C.active[nw+1:end]), mean(C.inner[nw+1:end]))
    end
    m = [mean(C.ktot[:, nw+1:end]; dims=2)[:] for C in R.ch]          # chain means per carrier
    M = reduce(hcat, m)
    println("carrier totals (GW), production, pooled over chains: mean, between-chain SE (sd/2):")
    for (i, cr) in enumerate(R.carriers)
        @printf("  %-8s %9.2f  ±%6.2f   chains [%s]\n", cr, mean(M[i, :]) / 1e3, std(M[i, :]) / sqrt(size(M, 2)) / 1e3, join((@sprintf("%.1f", v / 1e3) for v in M[i, :]), ", "))
    end
end
