# The problem and the base state of an operation-mixing run (ledger E34, campaign H15;
# docs/mixing_ladder.md §1): one historical weather year at every time resolution, the capacities
# of that year at the network's daily reference level. Pure ESMSampling (no Reactant): included by
# device/scripts/opmix_lib.jl and by scripts/mixing/opmix_lp.jl (the reference LP as a CPU stage).
using Random
import ESMSampling

"""
    opmix_reference(cfg, P, capacities) -> NamedTuple (year, ref, lk, lv, Wd, lp, kvals, vvals)

The reference level ref (the first spatially complete level of `cfg.levels`: the daily level in
every ladder config), the historical weather of `cfg.weather_year` aggregated to it (the data file's
hourly series of that calendar year, block means, after the data map: `historical_weather`,
`datamapped`), and the capacities and dispatch of the reference solution at that weather:
"heuristic" (`heuristic_start`: proxy renewables, gas at the nodal peak load, batteries at 5 % of
it, no H₂, the interior centre) or "lp" (the zero-temperature LP, `solve_lp_cached`, cached under a
key of the data, the reference level, the year, the cost and model keys). `kvals`, `vvals` as
`setup` makes them: capacities clamped into (10⁻³, 1 − 10⁻³) of the potential, dispatch 0.98 × the
solution + 0.02 × the interior centre.
"""
function opmix_reference(cfg, P, capacities::AbstractString)
    ML_ = ESMSampling
    capacities in ("heuristic", "lp") || error("capacities = $capacities: heuristic or lp")
    year = cfg.weather_year
    year > 0 || error("opmix: set weather_year (the historical weather year of every rung, e.g. 2013)")
    E = P.E
    ref = findfirst(l -> l[1] >= cfg.levels[end][1], cfg.levels)
    M, h = cfg.levels[ref]
    lk, lv = ML_.Layout(E.kspecs, M, h), ML_.Layout(E.vspecs, M, h)
    Wd = ML_.datamapped(E, ML_.historical_weather(E, lv, year))
    lp = if capacities == "heuristic"
        ML_.heuristic_start(E, lk, lv, Wd)
    else
        key = hash((ML_.data_fingerprint(E.sys, cfg.data), (M, h), year, cfg.c_shed, cfg.c_dump, cfg.c_viol, cfg.storage, cfg.renewables,
                    cfg.basis, cfg.measure, ML_.model_key(cfg), :opmix_lp))
        ML_.solve_lp_cached(E, lk, lv, Wd, joinpath(ML_.cache_dir(cfg), "lp$(ML_.LP_VERSION)_opmix_$(string(key; base=16)).h5");
                            mirror=ML_.cache_mirror(cfg))
    end
    δ = 0.02
    center = ML_.interior_center(E, lv)
    vvals = [(1 - δ) .* lp.v[f] .+ δ .* center[f] for f in eachindex(center)]
    kvals = [clamp.(lp.k[f], 1e-3 .* E.kspecs[f].hi, (1 - 1e-3) .* E.kspecs[f].hi) for f in eachindex(lp.k)]
    return (; year, ref, lk, lv, Wd, lp, kvals, vvals)
end

"""
    opmix_problem(cfg, capacities) -> NamedTuple (P, s0, ref, info)

The run's problem (`ML.setup` of `cfg` with `init = "heuristic"`: no LP at the run's levels; the
weather model of its levels) and its base state s0 at the finest level:

* **weather**: the historical year `cfg.weather_year` (`historical_weather_state`: the model
  coordinates of that year's training data at the finest level, so the device sees the data file's
  series of that year aggregated to the run's step). Every rung of a T ladder sees the same
  physical year: the daily means of a finer rung's weather are the daily rung's weather (up to the
  data map's clamps), and a finer rung adds the intra-day detail of the same year;
* **capacities**: those of the reference solution at the daily reference level and that year
  (`opmix_reference`): the same k at every T of one network;
* **base dispatch**: the reference solution's dispatch refined in time: utilizations, angles and
  links constant within a reference step, states of charge interpolated linearly (cyclic), so the
  reference powers are kept (no intra-day cycle).
"""
function opmix_problem(cfg, capacities::AbstractString)
    ML_ = ESMSampling
    cfgr = deepcopy(cfg)
    cfgr.init = "heuristic"
    P, sL, info = ML_.setup(cfgr; rng=MersenneTwister(cfg.seed))
    E = P.E
    L = ML_.nlevels(P) - 1
    R = opmix_reference(cfg, P, capacities)
    m, z0, ws = ML_.historical_weather_state(P.W, E.sys.years, L, R.year)
    lk, lv = P.lk[L+1], P.lv[L+1]
    k = ML_.to_modes(lk, E.kspecs, [reshape(x, :, 1) for x in R.kvals])
    Ys = Matrix{Float64}[]
    socf = Set(st.fe for st in E.stors)
    for f in eachindex(E.vspecs)
        Yk = R.vvals[f]
        Tk, T = size(Yk, 2), lv.T
        r = T ÷ Tk
        r * Tk == T || error("opmix_problem: T = $T is not a refinement of the reference $(Tk)")
        Y = zeros(size(Yk, 1), T)
        for d in 1:Tk, j in 1:r
            τ = (d - 1) * r + j
            Y[:, τ] .= f in socf ? Yk[:, d] .+ (j - 1) / r .* (Yk[:, mod1(d + 1, Tk)] .- Yk[:, d]) : Yk[:, d]
        end
        push!(Ys, Y)
    end
    v = ML_.to_modes(lv, E.vspecs, Ys)
    s0 = ML_.evaluate!(P, ML_.make_state(P, L, m, z0, ws, k, v))
    return (; P, s0, ref=R, info, src=Symbol(capacities))
end
