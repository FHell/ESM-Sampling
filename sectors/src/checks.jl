# Two checks of a solution (v, e, K) of a program of network.jl: does it keep every constraint, and is every object's plan the best it could do at the prices (lam per bus and step, EUR/MWh; mu per limit)?
# The gap of an object is what its plan costs at the prices, less the least it could; all gaps together are the distance of the solution from the optimum. A flow without a limit must earn nothing in every step; a free capacity must earn exactly its cost.
# cut: the solution is a piece of a longer one: what ties the ends of the time together, and what capacities earn over the whole of it, cannot be checked and is not counted.
module Checks
using ..SectorNetwork, SparseArrays, Printf, Statistics, JuMP, HiGHS
export residuals, gaps, is_unit
is_unit(n, s) = any(u -> n.unit[u].part == :dispatch, n.C[s, :].nzind)
function residuals(n, v, e, K, mu; cut=false)
    T = n.T
    sizeof_(s, c) = [c[i] == 0 ? s[i] : s[i] * K[c[i]] for i in eachindex(s)]; su, sl = sizeof_(n.size, n.cap), sizeof_(n.levelsize, n.levelcap); edge(b, s) = isinf(b) ? b : b * s
    worst(title, x, scale) = @printf("  %-34s largest %.2e, of its size %.1e\n", title, x, x / scale)
    println("(1) constraints"); flow = n.B * v; for (b, u, x) in n.varying; flow[b, :] .+= x .* v[u, :]; end
    r = abs.(flow .- n.load); i = argmax(r); worst("balances (MW)", r[i], maximum(abs, n.load)); println("    at ", n.bus[i[1]])
    over(lo, hi, s, x) = [max(edge(lo[i, t], s[i]) - x[i, t], x[i, t] - edge(hi[i, t], s[i]), 0.0) for i in axes(x, 1), t in 1:T]
    b = over(n.lo, n.hi, su, v); i = argmax(b); worst("bounds (MW)", b[i], maximum(abs, v)); println("    at ", n.unit[i[1]].name)
    b = over(n.levello, n.levelhi, sl, e); i = argmax(b); worst("bounds of levels (MWh)", b[i], maximum(abs, e)); println("    at ", n.level[i[1]].name)
    d = e .- n.keep .* hcat([n.cyclic[s] ? e[s, T] : n.first[s] for s in axes(e, 1)], e[:, 1:T-1]) .- n.wl' .* (n.C * v .+ n.inflow); cut && (d[:, 1] .= 0); i = argmax(abs.(d)); worst("levels (MWh)", abs(d[i]), maximum(abs, e)); println("    at ", n.level[i[1]].name)
    c = abs.(n.X * v); worst("cycles of the lines", maximum(c), maximum(abs.(n.X) * abs.(v)))
    worst("capacities (MW)", maximum(max(x.lo - k, k - x.hi, 0.0) for (x, k) in zip(n.caps, K)), maximum(K))
    held(l) = sum((x * sum(n.wg .* v[u, :]) for (u, x) in l.unit); init=0.0) + sum((x * e[s, T] for (s, x) in l.last); init=0.0) + sum((x * K[k] for (k, x) in l.cap); init=0.0)
    for l in n.limits; @printf("  limit %-28s %.8e %s %.8e, price %.4f\n", l.name, held(l), l.less ? "<=" : ">=", l.bound, get(mu, l.name, NaN)); end
    return sum(n.w' .* [n.mc[u, t] for u in axes(v, 1), t in 1:T] .* v) + sum(x.cost * k for (x, k) in zip(n.caps, K))
end
function gaps(n, v, e, K, lam, mu; cut=false)
    T, nu = n.T, length(n.unit); isunit = Set(s for s in eachindex(n.level) if is_unit(n, s)); mc = [n.mc[u, t] for u in 1:nu, t in 1:T]
    red = mc .* n.w' .- (n.B' * lam) .* n.w'; for (b, u, x) in n.varying; red[u, :] .-= x .* lam[b, :] .* n.w; end
    last_, capx = zeros(length(n.level)), [x.cost for x in n.caps]       # the limits' prices: cost - mu * (held - bound)
    for l in n.limits; m = get(mu, l.name, 0.0); for (u, x) in l.unit; red[u, :] .-= m * x .* n.wg; end; for (s, x) in l.last; last_[s] -= m * x; end; for (k, x) in l.cap; capx[k] -= m * x; end; end
    gap = Dict{Tuple{String,String},Vector{Float64}}(); note!(part, carrier, g) = push!(get!(gap, (String(part), carrier), Float64[]), g); free = [Dict{Symbol,Any}(:z => x, :at => 0.0) for x in capx]; loose = Dict{Tuple{String,String},Vector{Float64}}(); joint = Set{Int}()
    "an object's reduced costs r over its plan x between lo and hi times its size: into the gap, or into what its capacity earns"
    function settle!(part, carrier, r, x, lo, hi, s, k)
        least = 0.0; for t in 1:T; (isinf(lo[t]) && r[t] > 0 || isinf(hi[t]) && r[t] < 0) && (push!(get!(loose, (String(part), carrier), Float64[]), abs(r[t]) / n.w[t]); continue); q = r[t] > 0 ? r[t] * lo[t] : r[t] == 0 ? 0.0 : r[t] * hi[t]; least += q; end
        here = sum(r .* x); k == 0 ? note!(part, carrier, here - least * s) : (free[k][:z] += least * s; free[k][:at] += here)
    end
    row(s, i) = [s[i, t] for t in 1:T]; lines = [u for u in 1:nu if n.unit[u].part == :line]
    theta = zeros(length(n.level), T)
    for s in eachindex(n.level); s in isunit && continue; u = only(n.C[s, :].nzind)
        if n.unit[u].part == :generator      # a year's energy of a generator: the best plan uses it in the steps where it earns most
            (n.cap[u] == 0 && last_[s] == 0 && n.C[s, u] == -1) || error("$(n.level[s].name): not a fixed generator with a year's energy"); left = n.first[s]; low = [n.lo[u, t] * n.size[u] for t in 1:T]; left -= sum(n.wl .* low); least = sum(red[u, :] .* low)
            for t in sortperm(red[u, :] ./ n.wl); (red[u, t] >= 0 || left <= 0) && break; x = min(left / n.wl[t], n.hi[u, t] * n.size[u] - low[t]); least += red[u, t] * x; left -= n.wl[t] * x; end
            note!(:level, n.level[s].carrier, sum(red[u, :] .* v[u, :]) - least); red[u, :] .= 0; continue; end
        theta[s, :] = red[u, :] ./ (-n.C[s, u] .* n.wl) .* -1; red[u, :] .= 0       # the flow of a store has no bound: its level is worth what its bus pays
        r = [theta[s, t] - (t < T ? n.keep[s, t+1] * theta[s, t+1] : n.cyclic[s] ? n.keep[s, 1] * theta[s, 1] : 0.0) for t in 1:T]; r[T] += last_[s]; cut && (r[T] = 0.0); settle!(:level, n.level[s].carrier, r, e[s, :], row(n.levello, s), row(n.levelhi, s), n.levelsize[s], n.levelcap[s]); end
    for u in 1:nu; n.unit[u].part in (:generator, :link, :short, :dump) && settle!(n.unit[u].part, n.unit[u].carrier, red[u, :], v[u, :], row(n.lo, u), row(n.hi, u), n.size[u], n.cap[u]); end
    "storage units one by one and all lines together: the best plan at the prices, solved as small programs"
    function best(us, ss)
        m = Model(HiGHS.Optimizer); set_silent(m); set_attribute(m, "threads", Threads.nthreads()); set_attribute(m, "solver", "simplex"); ks = sort!(unique(filter(>(0), vcat(n.cap[us], n.levelcap[ss])))); kx = Dict(k => i for (i, k) in enumerate(ks)); @variable(m, n.caps[k].lo <= kk[k in ks] <= min(n.caps[k].hi, 2K[k] + 100)); @variable(m, x[us, 1:T]); @variable(m, y[ss, 1:T])
        size_(c, s) = c == 0 ? s : s * kk[c]; for u in us, t in 1:T; @constraint(m, x[u, t] >= n.lo[u, t] * size_(n.cap[u], n.size[u])); @constraint(m, x[u, t] <= n.hi[u, t] * size_(n.cap[u], n.size[u])); end
        for s in ss, t in 1:T; @constraint(m, y[s, t] >= n.levello[s, t] * size_(n.levelcap[s], n.levelsize[s])); @constraint(m, y[s, t] <= n.levelhi[s, t] * size_(n.levelcap[s], n.levelsize[s])); q = n.C[s, :]; before = t > 1 ? y[s, t-1] : n.cyclic[s] ? y[s, T] : n.first[s]; @constraint(m, y[s, t] == n.keep[s, t] * before + n.wl[t] * (sum(c * x[u, t] for (u, c) in zip(q.nzind, q.nzval)) + n.inflow[s, t])); end
        isempty(ss) && for c in axes(n.X, 1); q = n.X[c, :]; for t in 1:T; @constraint(m, sum(a * x[u, t] for (u, a) in zip(q.nzind, q.nzval)) == 0); end; end
        scale = 1e-3; @objective(m, Min, scale * (sum(red[u, t] * x[u, t] for u in us, t in 1:T) + sum(last_[s] * y[s, T] for s in ss; init=0.0) + sum(capx[k] * kk[k] for k in ks; init=0.0))); optimize!(m); is_solved_and_feasible(m) || error("no best plan for $([n.unit[u].name for u in us[1:min(end, 2)]]): $(termination_status(m)), $(raw_status(m)), $(primal_status(m)), reduced costs up to $(maximum(abs, red[us, :])), sizes $(K[ks][1:min(end, 3)])")
        return sum(red[us, :] .* v[us, :]) + sum(last_[s] * e[s, T] for s in ss; init=0.0) + sum(capx[k] * K[k] for k in ks; init=0.0) - objective_value(m) / scale
    end
    cut || for s in isunit; us = n.C[s, :].nzind; note!("storage unit", n.level[s].carrier, best(us, [s])); end
    cut || isempty(lines) || (note!("lines together", "", best(lines, Int[])); nothing); union!(joint, filter(>(0), n.cap[lines]), filter(>(0), n.levelcap[collect(isunit)]))
    for l in n.limits; held = sum((x * sum(n.wg .* v[u, :]) for (u, x) in l.unit); init=0.0) + sum((x * e[s, T] for (s, x) in l.last); init=0.0) + sum((x * K[k] for (k, x) in l.cap); init=0.0); cut || note!("limit", l.name, get(mu, l.name, 0.0) * (held - l.bound)); end
    println("  flows without a limit: what a unit earns or loses per MWh, should be 0"); for k in sort!(collect(keys(loose))); x = loose[k]; @printf("    %-10s %-36s %7d times, middle %.1e, 99 %% %.1e, largest %.1e\n", k..., length(x), median(x), quantile(x, 0.99), maximum(x)); end
    byk = Dict{Tuple{String,String},Vector{NTuple{3,Float64}}}(); for (k, c) in enumerate(n.caps); k in joint && continue; z, K_ = free[k][:z], K[k]; push!(get!(byk, (String(c.part), c.carrier), NTuple{3,Float64}[]), (capx[k] * K_ + free[k][:at] - min(z * c.lo, isinf(c.hi) ? (z < 0 ? z * K_ : z * c.lo) : z * c.hi), z / max(abs(capx[k]), 1.0), (c.lo + 1 < K_ < c.hi - 1) ? 1.0 : 0.0)); end
    println("  free capacities: number, gap (EUR), what is missing of the cost (share; > 0: does not pay) among those inside their bounds (number, middle, largest), worst surplus of all without ceiling or floor reached"); total = 0.0
    for k in sort!(collect(keys(byk))); x = byk[k]; g = sum(first, x); cut || (total += g); a = [y[2] for y in x if y[3] == 1]; @printf("    %-10s %-36s %4d  %10.3e   %4d %9.1e %9.1e   %9.1e\n", k..., length(x), g, length(a), isempty(a) ? NaN : median(a), isempty(a) ? NaN : maximum(abs, a), minimum(y[2] for y in x)); end
    println("  fixed sizes: number, gap (EUR), largest"); for k in sort!(collect(keys(gap))); x = gap[k]; total += sum(x); @printf("    %-14s %-32s %4d  %10.3e %10.3e\n", k..., length(x), sum(x), maximum(abs, x)); end
    return total
end
end
