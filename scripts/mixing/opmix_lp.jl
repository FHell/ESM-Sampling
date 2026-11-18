# Stage 1 of campaign H15 (docs/mixing_ladder.md §1): the reference LP of the "lp" capacity
# configuration, at the network's daily reference level and the historical weather year of the
# config (`weather_year`), solved with HiGHS into the shared cache (or read from it), so that the
# array tasks only read it. Root project (no Reactant: runs on the CPU nodes).
#
#   julia --project=. -t <n> scripts/mixing/opmix_lp.jl <config.toml>
# (on the cluster through hpc/run.sh in script mode, e.g. hpc/jobs/build.sbatch)
using ESMSampling, Random, Printf, TOML
const ML = ESMSampling
include(joinpath(@__DIR__, "opmix_problem.jl"))

cfg = ML.load_config(ARGS[1])
cfg.init = "heuristic"                                  # the run's own set-up needs no LP; the reference LP is opmix_reference's
clock = ML.StageClock(dirname(abspath(cfg.out)))
t0 = time()
P, _, _ = ML.setup(cfg; rng=MersenneTwister(cfg.seed))
ML.stage!(clock, "setup")
R = opmix_reference(cfg, P, "lp")
ML.stage!(clock, "reference LP")
E = P.E
cap = Dict(String(sp.name) => sum(R.kvals[f]) for (f, sp) in enumerate(E.kspecs))
summ = Dict("config" => ARGS[1], "data" => cfg.data, "data_sha" => get(ENV, "ESM_DATA_SHA", ""), "commit" => get(ENV, "ESM_COMMIT", ""),
            "run_id" => get(ENV, "ESM_RUN_ID", ""), "weather_year" => R.year, "reference_level" => collect(cfg.levels[R.ref]),
            "objective_eur_per_a" => R.lp.objective, "capex_eur_per_a" => R.lp.capex, "capacity_total_MW" => cap, "seconds" => time() - t0)
open(io -> TOML.print(io, summ), joinpath(dirname(abspath(cfg.out)), "summary_lp_opmix.toml"), "w")
@printf("opmix reference LP (weather year %d, level %s): objective %.4e €/a, capex %.4e €/a\n", R.year, string(cfg.levels[R.ref]),
        R.lp.objective, R.lp.capex)
