# How cold the dispatch is per variable, on the real problem files (theory/30 par. 30.7): q_a = beta x price x width of a limit pair x hours of a step, for gas units,
# for shedding-free load (value 50 EUR/MWh) and for the stores (per step and for the whole content); and the mean excess cost n / beta against the running cost scale.
#   . hpc/env.sh; esm_load_julia; julia --project=. -t 1 theory/scripts/check_coldness.jl [SIZE ...]     half a minute per size; reads campaigns/H35/data beside the repository
const ROOT = normpath(joinpath(@__DIR__, "..", "..")); include(joinpath(ROOT, "barrier/src/Barrier.jl")); using Printf, Serialization, Statistics
const BR = Barrier; const D = joinpath(dirname(rstrip(ROOT, '/')), "campaigns/H35/data"); const PRICE = 50.0
q3(v) = isempty(v) ? "-" : @sprintf("%.3g / %.3g / %.3g", quantile(v, .1), median(v), quantile(v, .9))
for size_ in (isempty(ARGS) ? ["n40_t24", "n76_t24", "n256_t24", "n40_t3"] : ARGS)
    d = deserialize("$D/$size_.jls"); R = BR.real_system(d; burn=false); P = BR.weigh(R.sys, "zero"); n = BR.ncoord(P); β = P.beta; gas = [g for g in R.units if d.ucar[g] == "gas"]; big = [q for q in R.stores if d.scar[q] in ("PHS", "hydro")]; bat = [q for q in R.stores if d.scar[q] == "battery"]
    load = [mean(abs, @view d.dnet[1, :, i]) for i in 1:d.N]
    @printf("%-9s n %8d, limits %8d, beta %.2e per EUR, n/beta %.2e EUR, dt %g h\n", size_, n, length(P.a0), β, n / β, d.dt)
    @printf("    10 %% / median / 90 %% of beta x value: gas unit, one step %s; net load of a node, one step %s; battery, one step at full power %s\n", q3([β * d.mc[g] * d.Acap[g] * d.dt for g in gas]), q3(β * PRICE * d.dt .* load), q3([β * PRICE * d.ks[q] * d.dt for q in bat]))
    @printf("    pumped stores and reservoirs: one step at full power %s, whole content %s, steps to empty %s\n", q3([β * PRICE * d.ks[q] * d.dt for q in big]), q3([β * PRICE * d.ks[q] * d.h[q] for q in big]), q3([d.h[q] / d.dt for q in big]))
end
