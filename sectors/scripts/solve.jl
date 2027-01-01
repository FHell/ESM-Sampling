# The optimum of a program read from a network file, by HiGHS (ipx converges, its newer interior point and simplex did not on 8 steps), and both checks of it (S0; the reference of S1). Small pieces of time only.
# usage: julia sectors/scripts/solve.jl FILE OUT.jls steps=1:24 [every=1] [tied=ties.txt] [solver=ipx] [tol=1e-7] [scale=0]
# OUT: (; steps, v, e, K, lam, mu, cost), in the order of the program of `part_of(read_network(FILE), steps)`.
using SparseArrays, Printf, Serialization, JuMP, HiGHS
include(joinpath(@__DIR__, "..", "src", "network.jl")); using .SectorNetwork; include(joinpath(@__DIR__, "..", "src", "checks.jl")); using .Checks
option(k, d) = (i = findfirst(startswith(k * "="), ARGS); i === nothing ? d : String(split(ARGS[i], "="; limit=2)[2]))
steps = (r = parse.(Int, split(option("steps", "1:24"), ":")); collect(r[1]:parse(Int, option("every", "1")):r[end])); tied = (f = option("tied", ""); f == "" ? Tuple{String,String,Float64}[] : [(a, b, parse(Float64, x)) for (a, b, x) in split.(readlines(f), '\t')])
n = part_of(read_network(ARGS[1]; tied), steps); foreach(l -> println("  ", l), n.left); T, nu, ns, nk = n.T, length(n.unit), length(n.level), length(n.caps)
# money in units of 1000 EUR
m = Model(HiGHS.Optimizer); set_attribute(m, "solver", option("solver", "ipx")); set_attribute(m, "run_crossover", "off"); set_attribute(m, "threads", Threads.nthreads()); tol = parse(Float64, option("tol", "1e-7")); set_attribute(m, "ipm_optimality_tolerance", tol); option("scale", "0") == "0" || set_attribute(m, "user_bound_scale", parse(Int, option("scale", "0")))
@variable(m, x[1:nu, 1:T]); @variable(m, y[1:ns, 1:T]); @variable(m, n.caps[k].lo <= K[k=1:nk] <= n.caps[k].hi)
function bound!(x, lo, hi, s, k)
    if k == 0; isfinite(lo * s) && set_lower_bound(x, lo * s); isfinite(hi * s) && set_upper_bound(x, hi * s); return; end
    lo == 0 ? set_lower_bound(x, 0.0) : isfinite(lo) && @constraint(m, x >= lo * s * K[k]); isfinite(hi) && @constraint(m, x <= hi * s * K[k]); return
end
for u in 1:nu, t in 1:T; bound!(x[u, t], n.lo[u, t], n.hi[u, t], n.size[u], n.cap[u]); end; for s in 1:ns, t in 1:T; bound!(y[s, t], n.levello[s, t], n.levelhi[s, t], n.levelsize[s], n.levelcap[s]); end
at = [AffExpr(-n.load[b, t]) for b in eachindex(n.bus), t in 1:T]; for (b, u, c) in zip(findnz(n.B)...), t in 1:T; add_to_expression!(at[b, t], c, x[u, t]); end; for (b, u, c) in n.varying, t in 1:T; add_to_expression!(at[b, t], c[t], x[u, t]); end; balance = @constraint(m, at .== 0)
into = [AffExpr(n.inflow[s, t]) for s in 1:ns, t in 1:T]; for (s, u, c) in zip(findnz(n.C)...), t in 1:T; add_to_expression!(into[s, t], c, x[u, t]); end
for s in 1:ns, t in 1:T; @constraint(m, y[s, t] - n.keep[s, t] * (t > 1 ? y[s, t-1] : n.cyclic[s] ? y[s, T] : n.first[s]) == n.wl[t] * into[s, t]); end
for c in axes(n.X, 1); q = n.X[c, :]; for t in 1:T; @constraint(m, sum(a * x[u, t] for (u, a) in zip(q.nzind, q.nzval)) == 0); end; end
lim = map(n.limits) do l; f = AffExpr(0.0); for (u, c) in l.unit, t in 1:T; add_to_expression!(f, c * n.wg[t], x[u, t]); end; for (s, c) in l.last; add_to_expression!(f, c, y[s, T]); end; for (k, c) in l.cap; add_to_expression!(f, c, K[k]); end; z = 1e-3; l.less ? @constraint(m, z * f <= z * l.bound) : @constraint(m, z * f >= z * l.bound); end
@objective(m, Min, sum(1e-3n.w[t] * n.mc[u, t] * x[u, t] for u in 1:nu, t in 1:T if n.mc[u, t] != 0) + sum(1e-3c.cost * K[k] for (k, c) in enumerate(n.caps))); println("variables ", num_variables(m)); flush(stdout)
took = @elapsed optimize!(m); println(termination_status(m), ", ", round(took; digits=1), " s")
v, e, K_ = value.(x), value.(y), value.(K); lam = 1e3dual.(balance) ./ n.w'; mu = Dict(l.name => dual(c) for (l, c) in zip(n.limits, lim)); cost = residuals(n, v, e, K_, mu)
@printf("(2) cost %.10e EUR, of it capacities %.4e; the solver's %.10e\n", cost, sum(c.cost * k for (c, k) in zip(n.caps, K_)), 1e3objective_value(m)); serialize(ARGS[2], (; steps, v, e, K=K_, lam, mu, cost)); total = gaps(n, v, e, K_, lam, mu); @printf("  all gaps together %.3e EUR, %.1e of the cost\n", total, total / cost)
