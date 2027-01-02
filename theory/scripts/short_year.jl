# X87 (theory/NEXT_EXPERIMENTS.md): do the optimal systems of the same hidden costs agree between coarse and fine time steps of one year? HiGHS, natural form (src/lp.jl), interior point without crossover, 40 nodes.
#   julia --project=. -t 4 theory/scripts/short_year.jl run dt=24 draws=1:16 out=DIR [data=data/processed/model40_series.h5] [hidden=.../hidden_40.jls] [year=2013]     writes DIR/short_<dt>_<draw>.jls
#   julia --project=. theory/scripts/short_year.jl judge DIR                                          squared correlations over the draws, finest dt against the others
using ESMSampling, JuMP, HiGHS, Printf, Serialization, Statistics
const ML = ESMSampling
function run_(o)
    dt = parse(Int, o["dt"]); a, b = parse.(Int, split(o["draws"], ":")); data = get(o, "data", "data/processed/model40_series.h5"); q = deserialize(get(o, "hidden", "/p/tmp/hellmann/esm/theory/x85/hidden_40.jls")); N = 40; file = tempname() * ".toml"
    write(file, "data = \"$data\"\nout = \"results/theory/highs/out.h5\"\nlevels = [[10, $dt], [$N, $dt]]\ninit = \"lp\"\n"); cfg = ML.load_config(file); sys = ML.load_system(cfg.data); sys.N == N || error("nodes"); E = ML.energy_model(cfg, sys); lv = ML.Layout(E.vspecs, cfg.levels[end]...)
    W = ML.datamapped(E, ML.historical_weather(E, lv, parse(Int, get(o, "year", "2013")))); p = ML.lp_build(E, lv, [W]; silent=true, time_limit=20000.0, solver="ipm"); m = p.model; at = Dict((c.carrier, c.node) => i for (i, c) in enumerate(q.caps))
    vars = Tuple{VariableRef,Float64,Int}[]; for (k, x) in p.kv; nm = string(E.kspecs[k].name); for i in eachindex(x); push!(vars, (x[i], coefficient(objective_function(m), x[i]), get(at, (replace(nm, r"^[kK]_?" => ""), E.kspecs[k].B.support[i]), 0))); end; end
    println("dt $dt: capacities $(length(vars)), with a hidden cost $(count(v -> v[3] > 0, vars)); kinds ", unique(string(s.name) for s in E.kspecs)); flush(stdout); count(v -> v[3] > 0, vars) == length(q.caps) || error("not all hidden costs have their capacity")
    for d in a:b; f = joinpath(o["out"], "short_$(dt)_$d.jls"); isfile(f) && continue; for (x, c, i) in vars; i > 0 && set_objective_coefficient(m, x, c * q.factor[i, d]); end
        t = @elapsed optimize!(m); ok = termination_status(m) == MOI.OPTIMAL; K = zeros(length(q.caps)); has_values(m) && for (x, c, i) in vars; i > 0 && (K[i] = value(x)); end; cost = zeros(length(q.caps)); for (x, c, i) in vars; i > 0 && (cost[i] = c); end
        serialize(f, (; dt, d, ok, K, cost, total=has_values(m) ? objective_value(m) : NaN, seconds=t)); @printf("draw %d: %s, %.0f s, cost %.6g\n", d, termination_status(m), t, has_values(m) ? objective_value(m) : NaN); flush(stdout); end
end
function judge(dir)
    R = Dict{Tuple{Int,Int},Any}(); for f in readdir(dir); startswith(f, "short_") || continue; r = deserialize(joinpath(dir, f)); r.ok && (R[(r.dt, r.d)] = r); end; dts = sort(unique(first.(keys(R)))); fine = dts[1]; caps = deserialize("/p/tmp/hellmann/esm/theory/x85/hidden_40.jls").caps; kinds = unique(c.carrier for c in caps)
    for dt in dts[2:end]; D = [d for d in 1:64 if haskey(R, (fine, d)) && haskey(R, (dt, d))]; length(D) < 6 && continue; A = reduce(hcat, [R[(fine, d)].K for d in D]); B = reduce(hcat, [R[(dt, d)].K for d in D]); c = R[(fine, D[1])].cost; va = vec(var(A; dims=2)) .* c .^ 2; r2(x, y) = (s = cor(x, y); isnan(s) ? 0.0 : max(s, 0.0)^2); q = [r2(A[i, :], B[i, :]) for i in axes(A, 1)]
        share = mean(R[(dt, d)].seconds for d in D) / mean(R[(fine, d)].seconds for d in D); @printf("\n%d h against %d h, %d draws, seconds %.3f of the fine one: squared correlation of single capacities, weighted by the variance of their cost %.2f; of the kinds' sums: %s\n", dt, fine, length(D), share, sum(va .* q) / sum(va), join((@sprintf("%s %.2f", k, r2(vec(sum(A[[c_.carrier == k for c_ in caps], :]; dims=1)), vec(sum(B[[c_.carrier == k for c_ in caps], :]; dims=1)))) for k in kinds), "  "))
        println("  single ones by kind: ", join((@sprintf("%s %.2f", k, (I = findall(c_ -> c_.carrier == k, caps); sum(va[I] .* q[I]) / max(sum(va[I]), eps()))) for k in kinds), "  ")); r = sum(va .* q) / sum(va); ck = dt == fine ? 1.0 : fine / dt
        @printf("  gain for averages of single capacities if a coarse draw costs %.3f of a fine one: %.1f\n", ck, 1 / (sqrt(1 - r) + sqrt(r * ck))^2); end
end
ARGS[1] == "run" ? run_(Dict(String.(split(a, "="; limit=2)) for a in ARGS[2:end])) : judge(ARGS[2])
