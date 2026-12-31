# As screen_years.jl, but at capacities of single states of capacity runs in place of their mean: the income of a kind that is scarce now and then (gas) is far from linear in the capacities, and the law's income is the mean over its states (X82, second screening; theory/38). Deterministic but for the choice of the states.
#   run.sh 16 scripts/screen_states.jl DIR OUT.jls NAME,NAME,... against=NAME from=480 [states=0.375,0.875:0.125,0.625] [band=1.3] [within=0.1] [passes=6] [correctors=4] [prices=DIR problem=FILE.jls] RECORD.jls ...       DIR: as there, the starts at the mean capacities; RECORD: runs of scripts/capacity_chain.jl on the same capacities
# States: of every RECORD the steps with rounds nearest to these shares of the stretch after step `from`; no income is looked at. The halves (before and after the colon) are computed one after the other over all years, so that each is a result of its own and their difference shows the error.
# Correction, fixed before any number of this screening (theory session, 2026-12-31, after three trial numbers at the mean capacities): R of a kind = its mean income over years and states over that in the year `against` (the one the runs were made with) over the same states. A kind with R outside 1/band to band in pass 1 gets one factor, on all states, until R is within `within` of 1; first R^(1/4), then by the slope between two passes.
# Income: what the price sum pays beyond the running cost, (s / beta - (K - capital cost)) kappa, EUR/a.
# OUT: names, against, kinds, caps, states (run, step, c), halves, passes: (; factor, cells: Dict((year, state) => (; income (kinds x weeks, of the price sums, in units of 1 / beta), earn (per kind), s, cost, capital, logs, limits, value = beta cost - logs, miss, steps))). Saved after every year and half; the same line goes on from there.
# prices=DIR: of every cell of pass 1 also the hourly prices of the centre, DIR/NAME_STATE.jls, Float32, EUR/MWh: (; name, state, run, step, nodes, price, stores, value, net, level). price (steps x nodes): what a MWh more of demand costs there, the prices of the node's dump limits over beta less the cost of dump. stores: (carrier, node) of every store; value (steps x stores): what a MWh more in the store after the step is worth, from the prices of the limits on its change in that step, and their part of the costs (the small kink of the cost at rest left out); net: price of the level's lower limit less that of the upper one at the start of the step, so value[t-1] - value[t] = net[t], around the year; level: MWh at the start of the step.
# problem: a problem file of the same network (barrier/scripts/extract_series.jl), for costs and efficiencies. Every file is checked: the renewables' price sums made from it (1e-6), and the last equation: printed, root mean square of what is left over that of value (the centre is not exact; an error above 0.2).
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Serialization, Printf, Statistics, LinearAlgebra; const BG = BarrierGPU
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end] if occursin("=", z)); runs = [z for z in a[4:end] if !occursin("=", z)]; all(in(("against", "from", "states", "band", "within", "passes", "correctors", "prices", "problem")), keys(o)) && !isempty(runs) || error("options"); num(k, v) = parse(typeof(v), get(o, k, string(v))); band, within, most, correctors, from = num("band", 1.3), num("within", 0.1), num("passes", 6), num("correctors", 4), num("from", 480)
    names_ = String.(split(a[3], ",")); against = o["against"]; all_ = [against; names_]; t0 = time(); D = Dict(n => deserialize("$(a[1])/fixed_$n.jls") for n in all_); S = Dict(n => (s = deserialize("$(a[1])/first_$n.jls"); (; s.state, s.set, s.law, s.beta, s.caps)) for n in all_)
    caps = S[against].caps; car = [z.carrier for z in caps]; same(z) = (z.carrier, z.node, z.cost); all(s -> s.state.kap == S[against].state.kap && same.(s.caps) == same.(caps) && s.beta == S[against].beta && s.set == S[against].set, values(S)) || error("years at other capacities or with other options"); cost = [z.cost for z in caps]; hi = [minimum(s.caps[i].hi for s in values(S)) for i in eachindex(caps)]
    parts = [parse.(Float64, split(x, ",")) for x in split(get(o, "states", "0.375,0.875:0.125,0.625"), ":")]; states = NamedTuple[]; halves = Vector{Int}[]
    Q = [(q = deserialize(f); same.(q.caps) == same.(caps) || error("$f: other capacities"); (; q.kap, ran=findall(q.gpu.share.ran) .+ q.gpu.first_, last=q.state.step)) for f in runs]
    for h in parts; push!(halves, Int[]); for x in h, (i, q) in enumerate(Q); late = filter(>(from), q.ran); at = from + x * (q.last - from); step = late[argmin(abs.(late .- at))]; push!(states, (; run=runs[i], step, c=q.kap[:, step+1])); push!(halves[end], length(states)); end; end      # column 1 is step 0
    println("states (run, step): ", join(("$(findfirst(==(z.run), runs)):$(z.step)" for z in states), " ")); allunique((z.run, z.step) for z in states) || error("a state twice")
    old = isfile(a[2]) ? deserialize(a[2]) : nothing; old === nothing || old.names == names_ && old.against == against && [(z.run, z.step) for z in old.states] == [(z.run, z.step) for z in states] || error("$(a[2]) is of another screening"); passes = old === nothing ? NamedTuple[] : old.passes; kinds = unique(car); moved = old === nothing ? nothing : old.moved; centre = Dict{String,Any}()
    save() = (serialize(a[2] * ".tmp", (; names=names_, against, kinds, caps, states, halves, band, within, from, moved, passes)); mv(a[2] * ".tmp", a[2]; force=true)); capacities(f, z) = [min(z.c[i] * f[findfirst(==(car[i]), kinds)], 0.999hi[i]) for i in eachindex(cost)]
    "the start of a year: its centre at the capacities of DIR, once"
    function first_centre!(n)
        d, s = D[n], S[n]; C = BG.Centre(BG.Solver(BG.Problem(d; digits=1.0)), d; s.state.x, s=s.state.u, rel=s.set.acc, tol=0.0, correctors); off = maximum(abs.(Array(C.u ./ C.s .- 1))); off < 1e-6 || error("$n: the start stands at other capacities, by $off"); k = 0
        BG.first_prices!(C); C.due = true; BG.plain_centre!(C; tol=s.set.stop, dual=min(0.01, s.set.stop), on=_ -> (k += 1)) || error("$n: no centre after $k steps"); P = C.S.P; x, u, p = BG.to_cpu(P, C.x), BG.limits_back(P, C.u), BG.limits_back(P, C.p); centre[n] = merge(s.state, (; x, u, p, cx=x, cu=u)); BG.release!(C.S); C = nothing; GC.gc(); CUDA.reclaim()
    end
    function cells!(cells, n, f, J)
        haskey(centre, n) || first_centre!(n); s = S[n]; L = BG.LongSteps(BG.Solver(BG.Problem(D[n]; digits=1.0)), D[n], centre[n]; s.set, s.law.w, W=BG.Widths(s.state.sig, Float64[], 1.0), correctors); L.weeks.kinds == kinds || error("kinds in another order")
        for j in J
            c = capacities(f, states[j]); k = BG.jump!(L, c).steps; BG.to_centre!(L); sc = BG.centre_sums(L)[1]; earn = (sc ./ s.beta .- (L.host.K .- cost)) .* c; z = BG.total_cost(L); u = L.centre.u; logs = sum(log, u)
            cells[(n, j)] = (; income=BG.centre_income(L) ./ s.beta, earn=[sum(earn[car.==k]) for k in kinds], s=sc, cost=z, capital=dot(cost, c), logs, limits=length(u), value=s.beta * z - logs, miss=maximum(abs, BG.products(L) .- 1), steps=k)
            if haskey(o, "prices") && length(passes) == 1; y, off = prices(L, n, sc); @printf("%s, state %d: prices checked, off by %.1g and %.1g\n", n, j, off...); mkpath(o["prices"]); serialize("$(o["prices"])/$(n)_$j.jls", (; name=n, state=j, states[j].run, states[j].step, y...)); end
        end
        st = BG.state(L); centre[n] = merge(centre[n], (; st.x, st.u, st.p, cx=st.x, cu=st.u, kap=copy(L.kap))); BG.free!(L); L = nothing; GC.gc(); CUDA.reclaim(); return
    end
    known = if haskey(o, "prices")      # per store: carrier, node, cost of a unit of its change that every step has alike
        d = deserialize(o["problem"]); I = eachindex(D[against].kink); f(q) = d.etain[q] > 0 ? 1 / d.etain[q] : d.etaout[q]; can(q) = d.etain[q] > 0; g = d.etaout; kink = [can(q) ? S[against].beta * (d.smc[q] * (f(q) + g[q]) - d.c_dump * (f(q) - g[q])) / 2 : 0.0 for q in I]
        isapprox(abs.(kink), abs.(D[against].kink); atol=1e-9) || error("$(o["problem"]): other stores"); (; dump=d.c_dump, stores=[(d.scar[q], d.snode[q]) for q in I], cost=[can(q) ? d.smc[q] * (f(q) - g[q]) / 2 - d.c_dump * (f(q) + g[q]) / 2 : -(d.smc[q] + d.c_dump) * g[q] for q in I]); end
    "the prices of the last centre at the nodes and of the stores, checked: see the head; sc: the price sums"
    function prices(L, n, sc)
        q = D[n].steps; g = D[n].g; P = L.C.S.P; (; T, mx, ns) = P.dims; p = BG.limits_back(P, L.C.p) ./ S[n].beta; Y = reshape(@view(p[1:mx*T]), mx, T); Z = reshape(@view(p[mx*T+1:end]), 2, T, ns); nodes = sort(unique(z.node for z in caps)); price = fill(NaN, T, length(nodes)); worst = 0.0
        for k in eachindex(q.part_cap); j = q.part_cap[k]; car[j] in ("onwind", "solar", "offwind") || continue; v = vec(sum(@view(Y[q.part_row[q.part_p[k]:q.part_p[k+1]-1], :]); dims=1)); h = q.prof[q.part_prof[k], :]; i = findfirst(==(caps[j].node), nodes); isnan(price[1, i]) && (price[:, i] = v)
            price[:, i] == v || error("$n: two prices at node $(nodes[i])"); top = max.(L.big, L.small ./ (L.kap[j] .* h)) ./ S[n].beta; worst = max(worst, abs(S[n].beta * dot(h, min.(v, top)) / sc[j] - 1)); end
        any(isnan, price) && error("$n: a node without a price"); worst < 1e-6 || error("$n: the prices do not give the price sums, off by $worst")
        value = [known.cost[s] + sum(g.v[z] * Y[g.i[z], t] for z in g.p[s]:g.p[s+1]-1; init=0.0) for t in 1:T, s in 1:ns]; net = Z[1, :, :] .- Z[2, :, :]; off = sqrt(mean(abs2, circshift(value, (1, 0)) .- value .- net) / mean(abs2, value)); off < 0.2 || error("$n: values and prices of the stores do not fit, off by $off")
        level = reshape(BG.limits_back(P, L.C.u)[mx*T+1:end], 2, T, ns)[1, :, :]; return (; nodes, price=Float32.(price .- known.dump), known.stores, value=Float32.(value), net=Float32.(net), level=Float32.(level)), (worst, off)
    end
    R(cells, J) = [mean(cells[(n, j)].earn[k] for n in names_, j in J) / mean(cells[(against, j)].earn[k] for j in J) for k in eachindex(kinds)]; say(v) = join((@sprintf("%s %.3f", k, x) for (k, x) in zip(kinds, v)), " ")
    for i in 1:most
        length(passes) < i && push!(passes, (; factor=i == 1 ? ones(length(kinds)) : next_factor(passes, R, eachindex(states), moved), cells=Dict{Tuple{String,Int},NamedTuple}())); (; factor, cells) = passes[i]
        for (h, J) in enumerate(halves); for n in all_; todo = [j for j in J if !haskey(cells, (n, j))]; isempty(todo) && continue; t = @elapsed cells!(cells, n, factor, todo); save(); capital = [mean(dot(cost[car.==k], capacities(factor, states[j])[car.==k]) for j in J) for k in kinds]
                @printf("pass %d, half %d, %-8s income over capital cost, mean of %d states: %s; %d steps, products within %.1g; %.0f s\n", i, h, n, length(J), say([mean(cells[(n, j)].earn[k] for j in J) for k in eachindex(kinds)] ./ capital), sum(cells[(n, j)].steps for j in J), maximum(cells[(n, j)].miss for j in J), t); flush(stdout); end
            println("pass $i, half $h, R: ", say(R(cells, J))); end
        r = R(cells, eachindex(states)); moved === nothing && (moved = .!(1 / band .<= r .<= band)); save(); println("pass $i, all states, R: ", say(r), "; factors ", say(factor)); flush(stdout)
        far = moved .& (abs.(r .- 1) .> within); any(far) || (println(any(moved) ? "within the limits after pass $i" : "no kind outside 1/$band to $band: no second pass"); break); i == most && println("NOT within the limits after $most passes: ", kinds[far])
    end
    @printf("%d years, %d states, %d passes, %.0f s, %.1f GB in the process\n", length(all_), length(states), length(passes), time() - t0, Sys.maxrss() / 1e9)
end
"the factors of the next pass from R of the last one or two"
function next_factor(passes, R, J, moved)
    f = copy(passes[end].factor); v = R(passes[end].cells, J); for k in findall(moved)
        if length(passes) == 1; f[k] *= clamp(v[k], 0.06, 16)^0.25; else; w = R(passes[end-1].cells, J)[k]; x = log(passes[end].factor[k] / passes[end-1].factor[k]); e = x == 0 ? -4.0 : clamp(log(v[k] / w) / x, -20.0, -0.5); f[k] *= exp(clamp(-log(max(v[k], 1e-3)) / e, -0.7, 0.7)); end; end; return f
end
main(ARGS)
