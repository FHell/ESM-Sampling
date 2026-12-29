# 16 §16.5: how far does HiGHS get, and when, if a larger error is allowed? One capacity-expansion program, one method, one tolerance, with HiGHS's own log (cost of both sides, infeasibility, time per iteration).
#   julia --project=. -t N theory/scripts/check_highs_gap.jl data=FILE.h5 nodes=40 dt=24 [year=2013] [solver=ipm|hipo|ipx|pdlp|hipdlp] [tol=1e-7] [limit=SECONDS] [bound_scale=0] [log=FILE]
# Natural form: `lp_build` of src/lp.jl, as in campaign H2 (no crossover, HiGHS's own scaling and presolve, no fallback). tol: `kkt_tolerance` and `ipm_optimality_tolerance`, `pdlp_optimality_tolerance` with it.
# ESM_LP_THREADS: threads of HiGHS. bound_scale: `user_bound_scale` (powers of two), as HiGHS advises at the top of its log. No repair of the answer: what is printed at the end is HiGHS's own account of it, also when it does not call the answer optimal.
using ESMSampling, JuMP, HiGHS, Printf
const ML = ESMSampling
function main(args)
    o = Dict(String.(split(a, "="; limit=2)) for a in args); bad = setdiff(keys(o), ["data", "nodes", "dt", "year", "solver", "tol", "limit", "log", "bound_scale"]); isempty(bad) || error("options $bad")
    dt = parse(Int, get(o, "dt", "24")); solver = get(o, "solver", "ipm"); tol = parse(Float64, get(o, "tol", "1e-7")); limit = parse(Float64, get(o, "limit", "3000")); t0 = time()
    N = parse(Int, o["nodes"]); file = tempname() * ".toml"
    write(file, "data = \"$(o["data"])\"\nout = \"results/theory/highs/out.h5\"\nlevels = [[$(min(10, N)), $dt], [$N, $dt]]\ninit = \"lp\"\n")
    cfg = ML.load_config(file); sys = ML.load_system(cfg.data); sys.N == N || error("$(sys.N) nodes in the data"); E = ML.energy_model(cfg, sys); lv = ML.Layout(E.vspecs, cfg.levels[end]...)
    W = ML.datamapped(E, ML.historical_weather(E, lv, parse(Int, get(o, "year", "2013")))); m = ML.lp_build(E, lv, [W]; silent=false, time_limit=limit, solver).model
    if tol != 1e-7; set_attribute(m, "kkt_tolerance", tol); set_attribute(m, "ipm_optimality_tolerance", tol); set_attribute(m, "pdlp_optimality_tolerance", tol); end
    haskey(o, "bound_scale") && set_attribute(m, "user_bound_scale", parse(Int, o["bound_scale"]))
    haskey(o, "log") && set_attribute(m, "log_file", o["log"])
    @printf("%s; solver %s, tolerance %g, limit %g s, threads %s; %d variables, %d constraints; built in %.0f s\n", join(args, " "), solver, tol, limit, get(ENV, "ESM_LP_THREADS", "default"), num_variables(m), num_constraints(m; count_variable_in_set_constraints=false), time() - t0); flush(stdout)
    t = @elapsed optimize!(m); h = unsafe_backend(m).inner
    info(k) = (r = Ref{Cdouble}(NaN); HiGHS.Highs_getDoubleInfoValue(h, k, r); r[])
    @printf("END %s after %.0f s; model status %d; cost %.8g\n", termination_status(m), t, HiGHS.Highs_getModelStatus(h), has_values(m) ? objective_value(m) : NaN)
    for k in ("objective_function_value", "max_primal_infeasibility", "sum_primal_infeasibilities", "max_dual_infeasibility", "sum_dual_infeasibilities", "max_relative_primal_infeasibility", "max_relative_dual_infeasibility", "max_primal_residual_error", "max_dual_residual_error", "primal_dual_objective_error"); @printf("  %s %.4g\n", k, info(k)); end
    @printf("process %.1f GB\n", Sys.maxrss() / 2^30)
end
main(ARGS)
