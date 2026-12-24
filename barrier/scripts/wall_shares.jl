# Which limits hold a slow store in the Gaussian rounds (E65; the theory session's recipe of 2026-12-24)? M = k sum rho_a^2 a a' is the matrix of a round, v the half-year level contrast of
# one store. M y = v; share of limit a: k rho_a^2 (a.y)^2 / (v.y); they add up to 1 with the drawn walls of the kink. v.y: the variance of v under the Gaussian of the round, given beside the
# variance over the long run: their ratio is about the number of independent rounds that a pass over the spread needs.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/wall_shares.jl DIR data=FILE [carrier=PHS] [draws=3] [top=2]
# DIR: records C_*.jls of stage_c.jl of one system and form (without burning). For the `top` stores with the largest spread and the median one; from the last state of every record, `draws` draws each.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, LinearAlgebra
const BR = Barrier
"node of every limit, as in coupled.jl"
function limit_nodes(R)
    d = R.d; K = string.(R.sys.kind); ms = length(K) ÷ d.T; seen = Dict{String,Int}(); node = zeros(Int, ms)
    for a in 1:ms
        c = seen[K[a]] = get(seen, K[a], 0) + 1; q = split(K[a], "_")
        node[a] = K[a] == "line" ? d.bus0[cld(c, 2)] : K[a] == "link" ? d.lbus0[cld(c, 2)] : K[a] in ("shed", "dump") ? c : K[a] == "dump_branch" ? 0 :
                  q[1] in ("level", "charge", "release") ? d.snode[[s for s in R.stores if d.scar[s] == q[2]][c]] : d.unode[[u for u in R.units if d.ucar[u] == q[1]][c]]
    end
    return K, repeat(node, d.T), repeat(1:d.T; inner=ms)
end
function main(args)
    o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); car = get(o, "carrier", "PHS"); nd = parse(Int, get(o, "draws", "3")); top = parse(Int, get(o, "top", "2"))
    recs = [deserialize(joinpath(args[1], f)) for f in sort(readdir(args[1])) if startswith(f, "C_") && endswith(f, ".jls")]; d = deserialize(o["data"]); R = BR.real_system(d; burn=false); sys = R.sys; P = BR.weigh(sys, "zero")
    recs = filter(r -> length(r.x) == BR.ncoord(P) && r.passes > r.burn + 100, recs); lp = BR.LocalPlan(sys, P); pl = BR.Plan(P; order=sys.order); PM = BR.PairMoves(pl, sys.lines); nc = BR.ncoord(P); K, node, step = limit_nodes(R)
    id = findall(startswith("K $car "), recs[1].names); sd = [sqrt(mean(var(r.X[i, r.burn+2:end]) for r in recs)) for i in id]; so = sortperm(sd; rev=true); pick = unique([so[1:top]; so[cld(length(so), 2)]])
    println("$(length(recs)) records, k $(recs[1].k); stores by spread: ", join((@sprintf("%s %.3g", recs[1].names[id[i]], sd[i]) for i in so[1:min(6, end)]), ", "))
    acc = Dict(i => (vy=Float64[], kind=Dict{String,Float64}(), month=zeros(12), wall=Float64[], big=Float64[], num=Float64[]) for i in pick); pair = BR.PairMoves
    for (j, r) in enumerate(recs), q in 1:nd
        x = zeros(nc); x[lp.pl.S.perm] .= r.x; G = BR.Gauss(BR.Chain(pl, x; k=r.k, seed=77 + 100j + q); alpha=0.0, lines=reduce(vcat, PM.groups)); C = G.C; C.round = 1; BR.auxiliaries!(G)
        BR.factor!(C, Mx -> BR.add_walls!(Mx, G.W, G.S.k)); hk = G.S.k
        for i in pick
            v = BR.dense(sys.obs[findfirst(p -> p.first == recs[1].names[id[i]], sys.obs)].second, nc)[pl.S.perm]; y = copy(v); BR.forward!(y, C); BR.backward!(y, C); vy = dot(v, y); A = acc[i]; push!(A.vy, vy); own = parse(Int, split(recs[1].names[id[i]])[3]); s = zeros(length(C.u))
            for a in eachindex(C.u)
                e = 0.0; for z in pl.Ap[a]:pl.Ap[a+1]-1; e += pl.Av[z] * y[pl.Ai[z]]; end; s[a] = C.r[a]^2 / hk * e^2 / vy
                b = pl.lperm[a]; key = K[b] * (node[b] == own ? " (own node)" : ""); A.kind[key] = get(A.kind, key, 0.0) + s[a]; A.month[clamp(ceil(Int, 12step[b] / d.T), 1, 12)] += s[a]
            end
            push!(A.wall, sum(G.W.h[z]^2 / hk * (y[G.W.j[z]] - y[G.W.i[z]])^2 for z in eachindex(G.W.h)) / vy); push!(A.big, maximum(s)); push!(A.num, 1 / sum(abs2, s))
        end
    end
    for i in pick
        A = acc[i]; n = length(A.vy); @printf("\n%s: spread over the long run %.4g, of one draw %.4g (ratio of variances %.0f); walls of the kink hold %.2f; largest single share %.3f, effective number of limits %.0f\n", recs[1].names[id[i]], sd[i], sqrt(mean(A.vy)), sd[i]^2 / mean(A.vy), mean(A.wall), mean(A.big), mean(A.num))
        println("   by kind: ", join((@sprintf("%s %.3f", k, v / n) for (k, v) in sort(collect(A.kind); by=last, rev=true)[1:min(14, end)]), ", ")); println("   by month: ", join((@sprintf("%.2f", v / n) for v in A.month), " "))
    end
end
main(ARGS)
