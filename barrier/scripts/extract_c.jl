# Stage C, step 1 (device environment): the 40 nodes x 24 h of campaign H32 as plain arrays, for barrier/scripts/stage_c.jl.
#   nice -n 19 julia --project=device -t 4 barrier/scripts/extract_c.jl [CONFIG] [OUT.jls] [STATE.h5 ...] [capacities=lp]
# capacities=lp: the optimum of the reference LP of that year instead of the heuristic capacities (threads of HiGHS: ESM_LP_THREADS, default 1).
# Reads the problem as device/scripts/ladder_real.jl does (same setup function), the two far starts, and the given H32 states with the
# observables and cost parts that the device code computes for them (the comparison of the definitions, barrier/scripts/check_c.jl).
get!(ENV, "ESM_LP_THREADS", "1")
include(joinpath(@__DIR__, "..", "..", "device", "scripts", "ladder_real.jl"))
using Serialization
let src = read(joinpath(@__DIR__, "..", "..", "device", "scripts", "step_lp.jl"), String)
    i = findfirst("\"Fixed data of a problem", src)[1]; j = findfirst("\"The LP of one step", src)[1]      # problem, storage_step, sampled_step, copper_step
    include_string(Main, src[i:j-1], "step_lp.jl (part)")
end
function extract(args)
    caps = [split(a, "="; limit=2)[2] for a in args if startswith(a, "capacities=")]; args = filter(!startswith("capacities="), args)
    capacities = isempty(caps) ? "heuristic" : String(only(caps))
    cfgfile = length(args) >= 1 ? args[1] : "campaigns/H32/configs/n40_t24.toml"
    out = length(args) >= 2 ? args[2] : "results/barrier/n40_t24.jls"
    cfg = ML.load_config(cfgfile); isempty(cfg.cache_dir) && (cfg.cache_dir = get(ENV, "UPAIR_CACHE", "results/upair/cache"))
    V = upair_setup("far"; cfg, capacities); G_ = gpair_setup(V); p = problem(V); M = V.M; G = G_.G
    merges = DV.gas_merges(M.N, collect(zip(G.bus0, G.bus1)), collect(zip(G.lbus0, G.lbus1)), V.P.E.parts[1:end-1]); cuts = tree_cuts(merges)
    same(x) = maximum(abs, x .- x[1:1, :]); same(p.kg) == 0 && same(p.ks) == 0 || error("chains differ in capacity")
    function state(S, label)
        r, parts = DV.cost_parts(M, S); L, K, sc = observe_upair(V, S, parts); H = history_row(V, L, K, sc)
        H = hcat(H, cut_row(V, G, S, cuts), net_export(V, G, S, H[:, findfirst(==("exph"), HCOLS)]), cost_row(V, G, S, parts))
        (; label, theta=Array(S.θ), omega=Array(S.ω), uc=Array(S.uc), u=Array(S.u), e=Array(S.e), r=Array(r), op=Array(parts.op), history=H, columns=collect(LCOLS), L, K,
           penalty=Array(parts.penalty), storage=Array(parts.storage), gen=Array(parts.gen), shed=Array(parts.shed), dump=Array(parts.dump))
    end
    states = Any[state(V.S, "far")]
    for f in args[3:end]
        S = deepcopy(V.S); c = read_opmix_snapshot!(f, S); c === nothing && error("no state $f")
        maximum(abs, Array(S.dnet) .- Array(V.S.dnet)) == 0 || error("other weather")
        push!(states, state(S, f))
    end
    d = (; N=p.N, T=p.T, C=p.C, dt=M.Δt, beta=p.βv isa Number ? float(p.βv) : collect(p.βv), c_shed=M.c_shed, c_dump=M.c_dump, c_viol=M.c_viol, kappa0=M.κ0,
         bus0=p.bus0, bus1=p.bus1, lbus0=p.lbus0, lbus1=p.lbus1, b=p.b, lim=p.lim, kcap=p.kcap, mc=p.mc, unode=p.unode, ucar=String.(p.ucar), Acap=p.Acap[1, :], kg=p.kg[1, :],
         snode=p.snode, scar=String.(p.scar), ks=p.ks[1, :], h=collect(M.sh), etain=collect(M.sηin), etaout=collect(M.sηout), qt=collect(M.sqt), smc=collect(M.smc),
         cren=Array(V.S.cren), dnet=Array(V.S.dnet), phi=collect(V.φ), obsq=V.obsq, pairs=[(u.q, u.g, u.n) for u in V.units], cuts, hcols=collect(LCOLS), states, config=cfgfile,
         gav=collect(M.gav), long_hours=cfg.storage_long_hours)
    mkpath(dirname(out)); serialize(out, d)
    println("N $(d.N) T $(d.T) dt $(d.dt) beta $(d.beta) shed $(d.c_shed) dump $(d.c_dump) viol $(d.c_viol) kappa0 $(d.kappa0); lines $(length(d.b)) links $(length(d.kcap)); cren $(d.cren)")
    println("gas line: 1/(beta viol dt) = $(1 / (d.beta[1] * d.c_viol * d.dt)) MW")
    for c in unique(d.ucar); i = findall(==(c), d.ucar); println("units $c: $(length(i)), with capacity $(count(>(1e-6), d.Acap[i])), sum $(sum(d.Acap[i])) MW, price $(extrema(d.mc[i]))"); end
    for c in unique(d.scar); i = findall(==(c), d.scar); j = [q for q in i if d.ks[q] > 1e-6]; println("stores $c: $(length(i)), with capacity $(length(j)), power $(sum(d.ks[j])) MW, energy $(sum(d.ks[j] .* d.h[j]) / 1e6) TWh, hours $(isempty(j) ? 0 : extrema(d.h[j])), etas $(unique(zip(d.etain[j], d.etaout[j]))), smc $(unique(d.smc[j])), qt per unit $(isempty(j) ? 0 : extrema(d.qt[j])), pairs $(count(x -> d.scar[x[1]] == c, d.pairs)), smallest ks $(isempty(j) ? 0 : minimum(d.ks[j]))"); end
    show(stdout, "text/plain", [d.lim d.b]); println()
    for s in states; println(s.label); for c in 1:d.C; println("  chain $c ", join(("$(n) $(round(s.history[c, j]; sigdigits=7))" for (j, n) in enumerate(d.hcols) if !occursin("cut", n)), ", ")); end; end
end
extract(ARGS)
