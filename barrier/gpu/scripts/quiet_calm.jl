# How the prices arrive after the centre of one record, and how many rounds are refused and why, when the first `quiet` rounds keep nothing of the old scores (alpha = 0, `schedule!`). No capacity moves; arrival.jl does the like at many states of a finished run.
#   run.sh 16 scripts/quiet_calm.jl FIXED.jls RECORD.jls OUT.jls [arms=0:1,3:1] [seeds=12] [from=100] [rounds=80] [labels=64] [spreads=FACTOR]
# An arm is quiet:aim or quiet:aim:shorten; in the first `shorten` rounds a refused one goes a part of its way (`shorten!`); aim the product distance x price at the centre the rounds start from (1: that of every step; less: colder, nearer to the cheapest dispatch); the ways between the aims are reported.
# The seeds are from + 1, .... Per arm and seed `rounds` rounds from the centre of RECORD, the price sums of every round. Reference: the later half of the rounds of all arms (the law is the same). The same seeds for every arm.
# D (theory/NEXT_EXPERIMENTS.md, X54): the error of the mean of rounds c + 1 to c + 3, in shares of the capital cost, times the spread of the kind's sum in units of w. The spreads: those of H86 (256 nodes, 1 344 capacities) times the root of the ratio of the numbers of capacities, or times FACTOR: an estimate until a run at the size exists.
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Serialization, Printf, Statistics; const BG = BarrierGPU
const SPREADS = Dict("gas" => 26.0, "battery" => 25.0, "H2" => 20.0, "onwind" => 67.0, "solar" => 68.0, "offwind" => 21.0)      # check_price_bias.jl on H86, for this report alone
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end]); all(in(("arms", "seeds", "from", "rounds", "labels", "spreads")), keys(o)) || error("options"); num(k, v) = parse(Int, get(o, k, string(v)))
    d, s = deserialize(a[1]), deserialize(a[2]); set = s.set; d.k == set.k && d.alpha == set.alpha || error("made of another record"); arms = [(q = split(z, ":"); (parse(Int, q[1]), parse(Float64, q[2]), length(q) > 2 ? parse(Int, q[3]) : 0)) for z in split(get(o, "arms", "0:1,3:1"), ",")]; seeds, N = num("seeds", 12), num("rounds", 80); h = N ÷ 2
    W = BG.Widths(s.state.sig, s.law.q, s.law.rho); P = BG.Problem(d); make(P) = BG.LongSteps(BG.Solver(P), d, s.state; set, s.law.w, W, correctors=4); L = make(P)
    q = BG.learn(L); alone = d.stores[q.stores[1:min(num("labels", 64), end)]]; BG.free!(L); L = make(BG.Problem(P, d.lists, BG.zones_of(d, alone))); R = L.R; n = length(s.caps)
    capital = [z.cost for z in s.caps] .* L.kap; car = [z.carrier for z in s.caps]; kinds = unique(car); I_ = [findall(==(k), car) for k in kinds]; share(p) = [sum(p[i] * L.kap[i] for i in I) / (s.beta * sum(capital[I])) for I in I_]
    grow = parse(Float64, get(o, "spreads", string(sqrt(n / 1344)))); sd = [get(SPREADS, k, NaN) * grow for k in kinds]; Q = Dict{Any,Any}(); now = 1.0; C = L.C
    @printf("k %g, alpha %g, tolerance %g; %d seeds of %d rounds; spreads taken: %s\n", set.k, set.alpha, set.tol, seeds, N, join((@sprintf("%s %.0f", k, x) for (k, x) in zip(kinds, sd)), ", ")); flush(stdout)
    for arm in arms
        quiet, aim, shorten = arm; parts = Float64[]
        if aim != now      # `jump!` with other weights, at the same capacities
            S_ = C.S; S_.P = L.Pc; (; mx, ns, ml) = S_.P.dims; view(C.h, mx+2ns+1:ml, :) .= 0; C.half = true; C.due = false; empty!(C.its); C.gave = 0; C.g .= aim; C.s .= C.u; m = Ref(0)
            t = @elapsed (ok = BG.weighted_centre!(C; tol=set.stop, dual=min(0.01, set.stop), most=300, on=_ -> (m[] += 1))); ok || error("no centre with the aim $aim after $(m[]) steps"); low, high = extrema(Array(C.u .* C.p)); @printf("from the aim %g to %g: %d steps, %d iterations, %.1f s; products %.3f to %.3f\n", now, aim, m[], sum(C.its), t, low, high); now = aim
        end
        S = zeros(length(kinds), N, seeds); each = zeros(Float32, n, N, seeds); ok = falses(N, seeds); its = zeros(Int, N, seeds); left = zeros(Int, N, seeds); why = fill(:none, N, seeds)
        t = @elapsed for j in 1:seeds; BG.to_centre!(L; seed=num("from", 100) + j, round=0, quiet); for i in 1:N; p = BG.price_round!(L; shorten=i <= shorten)[1]; haskey(R.last, :part) && push!(parts, R.last.part); S[:, i, j] .= share(p); each[:, i, j] .= p; ok[i, j] = R.last.ok; its[i, j] = R.solved.its; left[i, j] = R.last.low > 0 ? 0 : R.last.outside; why[i, j] = R.solved.why; end; end
        Q[arm] = (; S, each, ok, its, left, why); no = .!ok; tens(f) = join((@sprintf("%.2f", mean(f[i:min(i + 9, N), :])) for i in 1:10:N), " ")
        @printf("quiet %d, aim %g: %.2f s a round, iterations %.0f; accepted by round %s; by tens %s\n   refused %d: %d with limits below 0 (at most %d limits), %d otherwise, solve unfinished in %d\n", quiet, aim, t / (N * seeds), mean(its), join((@sprintf("%.2f", mean(ok[i, :])) for i in 1:18), " "), tens(ok), count(no), count(left[no] .> 0), maximum(left), count(left[no] .== 0), count(why[no] .!= :none)); flush(stdout); shorten > 0 && @printf("   first %d rounds: %d shortened, %.1f per seed, to %.2f of their way on average, least %.2g, %d to the whole of it\n", shorten, length(parts), length(parts) / seeds, mean(parts), minimum(parts; init=1.0), count(==(1), parts)); flush(stdout); serialize(a[3], (; set, kinds, sd, res=Q, kap=copy(L.kap), args=a))
    end
    late = [mean(mean(q.S[k, h+1:N, :]) for q in values(Q)) for k in eachindex(kinds)]
    for arm in arms
        q = Q[arm]; println("quiet $(arm[1]), aim $(arm[2]), shorten $(arm[3]): D of rounds c + 1 to c + 3 and its error by the seeds\n    c  ", join(rpad.(kinds, 15)))
        for c in filter(<=(h), [0:2:12; 15:3:h]); x = [sd[k] * (mean(q.S[k, c+1:c+3, j]) - late[k]) for k in eachindex(kinds), j in 1:seeds]; println(lpad(c, 5), "  ", join((@sprintf("%-15s", @sprintf("%+.2f(%.2f)", mean(x[k, :]), std(x[k, :]) / sqrt(seeds))) for k in eachindex(kinds)))); end
    end
    println("later half of each arm in two parts against the reference, as D:"); for arm in arms; q = Q[arm]; println("   quiet $(arm[1]), aim $(arm[2]), shorten $(arm[3]): ", join((@sprintf("%s %+.2f %+.2f", kinds[k], (sd[k] * (mean(q.S[k, r, :]) - late[k]) for r in (h+1:h+N÷4, h+N÷4+1:N))...) for k in eachindex(kinds)), ", ")); end
end
main(ARGS)
