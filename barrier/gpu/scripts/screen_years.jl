# Which weather years, and which of their weeks, pay for what (X82, pass 1 and 2; theory/38): at capacities common to all years the centre of every year and from its prices the income by kind of capacity and week. Deterministic: no rounds, no step of a chain, no random numbers.
#   run.sh 16 scripts/screen_years.jl DIR OUT.jls NAME,NAME,... [beside=NAME,...] [above=1.3] [within=0.1] [passes=6] [correctors=4]       DIR/first_NAME.jls: prepare_first.jl's with centre=inside, all at the same capacities; DIR/fixed_NAME.jls: prepare_steps.jl's of it
# beside: made like the years, but not in the mean that the capacities are corrected by.
# Correction, a rule fixed before any number was seen (theory session, 2026-12-31): the capacities were found with one year, in harsher ones they are too small and the prices exaggerated. A kind whose income, in the mean over the years, is above `above` times its capital cost in pass 1 is multiplied by one factor until the mean is within `within` of its capital cost;
# all other kinds stay. First trial factor (income / capital cost)^(1/4), then by the slope between the last two passes in the logarithms of both, for every kind by itself.
# Income of a capacity: what its price sum pays beyond its running cost: (s / beta - (K - capital cost)) kappa, EUR/a. The centre is that of the barrier's weights 1; its constant per kind against the rounds (34 §34.16) is not in it.
# OUT: names, beside, kinds, caps, passes: a list of (; c, factor (per kind), ratio (kinds x years: income over capital cost), years: per name (; income (kinds x weeks, of the price sums s: EUR/a as in gpu.income, in units of 1 / beta), s, cut, cost, capital (EUR/a), logs (sum of the logarithms of the distances), limits, beta, value = beta cost - logs, steps, miss))
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Serialization, Printf, Statistics, LinearAlgebra; const BG = BarrierGPU
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end]); all(in(("beside", "above", "within", "passes", "correctors")), keys(o)) || error("options"); num(k, v) = parse(typeof(v), get(o, k, string(v))); above, within, most, correctors = num("above", 1.3), num("within", 0.1), num("passes", 6), num("correctors", 4)
    names_ = String.(split(a[3], ",")); beside = String.(split(get(o, "beside", ""), ","; keepempty=false)); all_ = [names_; beside]; t0 = time(); D = [deserialize("$(a[1])/fixed_$n.jls") for n in all_]; S = [(s = deserialize("$(a[1])/first_$n.jls"); s) for n in all_]
    c0 = S[1].state.kap; caps = S[1].caps; car = [z.carrier for z in caps]; same(z) = (z.carrier, z.node, z.cost); all(s -> s.state.kap == c0 && same.(s.caps) == same.(caps) && s.beta == S[1].beta && s.set == S[1].set, S) || error("years at other capacities or with other options"); cost = [z.cost for z in caps]; hi = [minimum(s.caps[i].hi for s in S) for i in eachindex(caps)]
    kinds = nothing; states = Any[merge(s.state, (;)) for s in S]; passes = NamedTuple[]; far = trues(length(all_))
    "year y at the capacities c: from the last centre, or the first time from far"
    function year(y, c)
        d, s = D[y], S[y]; W = BG.Widths(s.state.sig, Float64[], 1.0); steps = 0
        if far[y]
            C = BG.Centre(BG.Solver(BG.Problem(d; digits=1.0)), d; states[y].x, s=states[y].u, rel=s.set.acc, tol=0.0, correctors); off = maximum(abs.(Array(C.u ./ C.s .- 1))); off < 1e-6 || error("$(all_[y]): the start stands at other capacities, by $off")
            BG.first_prices!(C); C.due = true; BG.plain_centre!(C; tol=s.set.stop, dual=min(0.01, s.set.stop), on=_ -> (steps += 1)) || error("$(all_[y]): no centre after $steps steps"); P = C.S.P; x, u, p = BG.to_cpu(P, C.x), BG.limits_back(P, C.u), BG.limits_back(P, C.p); states[y] = merge(states[y], (; x, u, p, cx=x, cu=u)); BG.release!(C.S); C = nothing; GC.gc(); CUDA.reclaim(); far[y] = false
        end
        L = BG.LongSteps(BG.Solver(BG.Problem(d; digits=1.0)), d, states[y]; s.set, s.law.w, W, correctors); if c != L.kap; steps += BG.jump!(L, c).steps; BG.to_centre!(L); end
        BG.CUDA.synchronize(); sc, cut, _ = BG.centre_sums(L); kinds = L.weeks.kinds; J = BG.centre_income(L) ./ L.host.beta; P = L.C.S.P; miss = maximum(abs, BG.products(L) .- 1); st = BG.state(L); logs = sum(log, st.u); z = BG.total_cost(L); states[y] = merge(states[y], (; st.x, st.u, st.p, cx=st.x, cu=st.u, kap=copy(c)))
        earn = (sc ./ L.host.beta .- (L.host.K .- cost)) .* c; r = [sum(earn[car .== k]) / dot(cost[car .== k], c[car .== k]) for k in kinds]; BG.free!(L); L = nothing; GC.gc(); CUDA.reclaim()
        return (; income=J, s=sc, cut, cost=z, capital=dot(cost, c), logs, limits=length(st.u), S[y].beta, value=S[y].beta * z - logs, steps, miss), r
    end
    c = copy(c0); factor = nothing; moved = Bool[]
    for n in 1:most
        Y = NamedTuple[]; ratio = Vector{Float64}[]; for y in eachindex(all_); t = @elapsed q = year(y, c); push!(Y, q[1]); push!(ratio, q[2]); w = vec(sum(q[1].income; dims=1)); @printf("pass %d, %-8s %4d steps, products within %.1g; income over capital cost: %s; dearest week %d; cost %.4g; logs %.6g; %.1f s\n", n, all_[y], q[1].steps, q[1].miss, join((@sprintf("%s %.2f", k, v) for (k, v) in zip(kinds, q[2])), " "), argmax(w), q[1].cost, q[1].logs, t); flush(stdout); end
        R = reduce(hcat, ratio); m = vec(mean(R[:, 1:length(names_)]; dims=2)); n == 1 && (factor = ones(length(kinds)); moved = m .> above); push!(passes, (; c=copy(c), factor=copy(factor), ratio=R, years=Y)); serialize(a[2], (; names=names_, beside, kinds, caps, above, within, moved, passes))
        @printf("pass %d, mean over the years: %s; factors %s\n", n, join((@sprintf("%s %.3f", k, v) for (k, v) in zip(kinds, m)), " "), join(round.(factor; digits=4), " ")); flush(stdout); open_ = findall(moved .& (abs.(m .- 1) .> within)); if isempty(open_); println(any(moved) ? "within the limits after pass $n" : "no kind above $above: no second pass"); break; end; n == most && (println("NOT within the limits after $most passes: ", kinds[open_]); break)
        for k in findall(moved); v = m[k]; if n == 1; f = v^0.25; else; q = passes[end-1]; w = mean(q.ratio[k, 1:length(names_)]); x = log(factor[k] / q.factor[k]); e = x == 0 ? -4.0 : clamp(log(v / w) / x, -20.0, -0.5); f = exp(clamp(-log(max(v, 1e-3)) / e, -0.7, 0.7)); end; factor[k] *= f; end
        c = [min(c0[i] * factor[findfirst(==(car[i]), kinds)], 0.999hi[i]) for i in eachindex(c0)]
    end
    @printf("%d years, %d passes, %.0f s, %.1f GB in the process\n", length(all_), length(passes), time() - t0, Sys.maxrss() / 1e9)
end
main(ARGS)
