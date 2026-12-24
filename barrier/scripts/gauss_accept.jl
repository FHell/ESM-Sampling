# E61: how often is a draw of the whole year (src/gauss.jl) accepted on a real system, why not, and what does a round cost? For each k and alpha some rounds from
# one state: a kept state of H35 (form=burn) or H36 (form=net) that has arrived, or the far starts A, B. Shift and pairs run between the draws. No tau: too short.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/gauss_accept.jl STATE [form=burn|net] [k=20,24,30] [alpha=0,0.7,0.85] [rounds=10] [data=FILE] [full=0|1] [walls=1|0] [thin=0] [kw=50]
# STATE: a C_*.jls of stage_c.jl (dirs=local or round=gauss), or A, B. full=1: the whole Metropolis-Hastings ratio also without lost pivots. walls=0: the kinks of form=net in the test instead of walls. thin, kw: level limits without a variable (src/thin.jl, E63).
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, LinearAlgebra
const BR = Barrier
function main(args)
    o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); opt(k, v) = String(get(o, k, v)); state = args[1]; net = opt("form", "burn") == "net"; n = parse(Int, opt("rounds", "10"))
    d = deserialize(opt("data", "/p/projects/coen/esm/campaigns/H35/data/n40_t24.jls")); R = BR.real_system(d; burn=!net); sys = R.sys; P = BR.weigh(sys, "zero")
    t = @elapsed pl = BR.Plan(P; order=sys.order); q = BR.op_counts(pl.S); PM = BR.PairMoves(pl, sys.lines); sh = BR.level_shifts(sys); kinds = sys.kind[pl.lperm]
    x0 = state in ("A", "B") ? BR.from_device(R, d.states[1], state == "A" ? 1 : 3; inner=0.02) : (r = deserialize(state); y = similar(r.x); y[(get(r, :gauss, nothing) === nothing || get(r.gauss, :solver, "full") == "cg" ? BR.LocalPlan(sys, P).pl : pl).S.perm] .= r.x; y)
    @printf("%s, form %s: n %d, limits %d, entries of L %.3g (%.2f GB), %.3g multiply-adds per factorisation, plan %.1f s, threads %d\n", basename(state), net ? "net" : "burn", BR.ncoord(P), BR.nlimit(P), q.nnzL, 8e-9q.nnzL, q.factor, t, Threads.nthreads())
    for k in parse.(Float64, split(opt("k", "20,24,30"), ",")), al in parse.(Float64, split(opt("alpha", "0,0.7,0.85"), ","))
        C = BR.Chain(pl, x0; k, seed=7, shifts=sh); G = BR.Gauss(C; alpha=al, walls=opt("walls", "1") == "1", lines=reduce(vcat, PM.groups), always=opt("full", "0") == "1", thin=parse(Float64, opt("thin", "0")), kw=parse(Float64, opt("kw", "50"))); share = Dict{String,Vector{Float64}}(); L = NamedTuple[]; tp = 0.0; neg = Dict{Symbol,Int}(); far = Dict{Symbol,Int}(); worst = 0.0
        for i in 1:n
            e = @elapsed BR.pairs!(C, PM); BR.step!(G); i == 1 ? (G.time .= 0) : (tp += e); push!(L, G.last)
            G.thin === nothing || for (s, c) in zip(G.thin.stores, G.thin.count); push!(get!(share, String(kinds[s.lev[1, 1]])[7:end-3], Float64[]), c / length(s.lev)); end
            G.last.ok || for a in eachindex(kinds); h = kinds[a]; G.un[a] <= 0 && (neg[h] = get(neg, h, 0) + 1); abs(G.tn[a] - 1) > 5 / sqrt(k) && (far[h] = get(far, h, 0) + 1); worst = max(worst, abs(G.tn[a] - 1)); end
        end
        s(f) = (v = [getfield(l, f) for l in L if isfinite(getfield(l, f))]; @sprintf("%.3g ± %.2g", mean(v), std(v))); ms = 1e3 .* vcat(G.time, tp) ./ max(n - 1, 1)
        top(D) = join(("$h $c" for (h, c) in first(sort(collect(D); by=last, rev=true), 8)), ", ")
        @printf("k %2g alpha %.2f: accepted %.2f of %d, expected without the kinks %.2f; draws outside %.2f (limits below 0: %s); log w ratio %s; kinks %s; ratio by lost pivots %s (pivots %.1f per round); walls %s, below 0 %s | ms: t and shifts %.0f, factor %.0f, solves %.0f, products and test %.0f, pairs %.0f\n",
                k, al, G.accepted / n, n, mean(l.outside > 0 ? 0.0 : min(1.0, exp(l.logw + l.fix)) for l in L), G.outside / n, s(:outside), s(:logw), s(:kink), s(:fix), C.lost / n, s(:walls), s(:hit), ms...)
        isempty(share) || println("      level limits with a variable: ", join((@sprintf("%s %.3f", c, mean(v)) for (c, v) in share), ", "))
        G.accepted < n && println("      refused draws: largest |t - 1| $(round(worst; sigdigits=3)); limits below 0: ", top(neg), "; |t - 1| > 5/sqrt(k): ", top(far)); flush(stdout)
    end
    @printf("process %.2f GB\n", Sys.maxrss() / 2^30)
end
main(ARGS)
