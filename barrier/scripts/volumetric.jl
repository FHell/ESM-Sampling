# E67 (X21, X22 of theory/NEXT_EXPERIMENTS.md, theory/29): the volumetric centre of a real system (src/volumetric.jl) and, if asked for, its means and prices against long runs.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/volumetric.jl [data=FILE] [form=burn] [solver=full|cg] [region=4] [soltol=] [rel=0.1] [implied=keep|drop] [passes=8] [probes=8] [e=0] [seed=1] [dir=DIR] [tag=]
#                                                                   [long=RUN.jls,RUN.jls,...] [centre=FILE] [draws=N] [rounds=0,1,3,10,30] [k=34] [alpha=0.85]
# e: exponent of the weights in the metric of the leverages (theory/29 §29.8). rel: accuracy of a solve inside the steps, relative to its solution. implied=drop: limits that others imply at every state do not take part in the centre (`implied`).
# Written to DIR/centre_<solver><tag>.jls: x, u, prices and weights in the order of the polytope. centre=FILE: such a file is read instead of solving.
# long: records of stage_c.jl with round=gauss, form=burn, the states file beside each. Observables: (centre - mean) / spread, the error of the mean in the same units (tau_of over all runs).
# Rows with * are not linear in the coordinates: their value at a mean is not their mean. Coordinates: root mean square per kind. Prices of the capacity limits, summed over the steps, against the unclipped ones.
# draws=N (X22): independent draws, the centre with random weights, reached from the volumetric centre, then rounds of gauss.jl (exact factor, pairs and shifts); the observables after
# `rounds` go to DIR/draws_<solver><tag>.jls. Only steps, iterations, acceptance are printed: the comparison with long runs, by its own rule (docs/barrier_test.md, X22), is draws_compare.jl.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, LinearAlgebra
const BR = Barrier
BLAS.set_num_threads(1)
const CAPEX = 43900.0                                     # annual capital cost of a gas unit, EUR/MW: the unit of the scores since E54
const CURVED = ("op", "dump_TWh", "shed_TWh", "burnt_TWh", "burnt_PHS", "burnt_battery", "burnt_H2")
"kind of every coordinate"
function kinds(R)
    d = R.d; k = fill("", BR.ncoord(R.sys.P)); put(M, f) = for t in axes(M, 2), i in axes(M, 1); M[i, t] > 0 && (k[M[i, t]] = f(i)); end
    put(R.idx.theta, _ -> "angle"); put(R.idx.link, _ -> "link flow"); put(R.idx.shed, _ -> "shed"); put(R.idx.unit, i -> "output $(d.ucar[R.units[i]])")
    put(R.idx.lev, i -> "level $(d.scar[R.stores[i]])"); put(R.idx.ch, i -> "charge $(d.scar[R.stores[i]])"); return k
end
"mean, spread and error of the mean (batches, five per run) of every coordinate over the kept states"
function state_moments(files, n)
    B = Vector{Float64}[]; q = zeros(n); m = 0; y = zeros(Float32, n); y0 = zeros(n)
    for f in files
        N = filesize(f) ÷ 4n; filesize(f) == 4n * N || error("$f: states of another system")
        open(f) do io
            for b in 1:5; s = zeros(n); l = 0
                for i in (N*(b-1))÷5:(N*b)÷5-1; seek(io, 4n * i); read!(io, y); m == 0 && (y0 .= y); @. s += y - y0; @. q += (y - y0)^2; l += 1; m += 1; end; push!(B, s ./ l)
            end
        end
    end
    mu = mean(B); return y0 .+ mu, sqrt.(max.(q ./ m .- mu .^ 2, 0)), [std(b[i] for b in B) / sqrt(length(B)) for i in 1:n], m
end
function main(args)
    o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); opt(k, v) = String(get(o, k, v)); cgs = opt("solver", "full") == "cg"; opt("solver", "full") in ("full", "cg") || error("solver"); opt("form", "burn") == "burn" || error("form=burn only: the other form is not log-concave (src/volumetric.jl)")
    dir = opt("dir", "/p/tmp/hellmann/esm/runs/E67"); mkpath(dir); name = opt("solver", "full") * opt("tag", ""); seed = parse(Int, opt("seed", "1")); region = parse(Int, opt("region", "4"))
    d = deserialize(opt("data", "/p/projects/coen/esm/campaigns/H35/data/n40_t24.jls")); R = BR.real_system(d); sys = R.sys; P = BR.weigh(sys, "zero"); nc, T = BR.ncoord(P), d.T
    D = cgs ? BR.LocalPlan(sys, P) : BR.Plan(P; order=sys.order); pl = cgs ? D.pl : D; x0 = BR.from_device(R, d.states[1], 1; inner=0.02); perm, lperm = pl.S.perm, pl.lperm
    opt("implied", "keep") in ("keep", "drop") || error("implied"); on = opt("implied", "keep") == "drop" ? BR.implied(R)[lperm] : ones(Bool, length(P.a0))
    all(on) || println("left out, implied by others: ", join(("$(count(a -> !on[a] && sys.kind[lperm[a]] == q, eachindex(on))) $q" for q in unique(sys.kind[lperm[.!on]])), ", "))
    V = BR.Centring(BR.Chain(D, x0; k=1), sys; region, (haskey(o, "soltol") ? (; tol=parse(Float64, o["soltol"])) : (;))..., rel=parse(Float64, opt("rel", "0.1")), on); back(v, p) = (z = similar(v); z[p] .= v; z)
    @printf("%s, %s: n %d, m %d, threads %d; accuracy of a solve %g (norm of its matrix), in the steps or relative %g\n", sys.name, name, nc, length(P.a0), Threads.nthreads(), V.tol, V.rel)
    if haskey(o, "centre")
        c = deserialize(o["centre"]); x, u, p, w = c.x[perm], c.u[lperm], c.p[lperm], c.w[lperm]; plain = c.plain
    else
        t0 = time(); last_ = Ref(0); mats = Ref(0); lost = Ref(0); trace = NamedTuple[]
        function show_(i, y, w, change)
            its = V.its[last_[]+1:end]; g = extrema(w); r = V.range; Kt = ""
            if cgs; N = BR.step_numbers(V.K, V.C, zeros(0, 0), 1:T); Kt = @sprintf("; K_t median %.3g, 99 %% %.3g, largest %.3g, p_t largest %.3g", quantile(N[1, :], [0.5, 0.99, 1])..., maximum(N[2, :])); end
            @printf("pass %d: steps %d, matrices %d, solves %d with %.1f iterations (largest %d, in all %d), gave up %d, pivots lost %d; weights %.2g to %.3g, sum %.0f; last matrix p/u %.2g to %.2g; A'p = c to %.1e; largest change of a weight %.3f, rms %.4f%s; %.0f s\n", i, y.steps, V.matrices - mats[], length(its), mean(its), maximum(its), sum(its), V.gave, V.lost - lost[],
                    g..., sum(w), r..., y.dual, maximum(abs, change), sqrt(mean(abs2, change)), Kt, time() - t0); flush(stdout)
            push!(trace, (; pass=i, y.steps, its, range=r, x=Float32.(back(y.x, perm)))); last_[] = length(V.its); mats[] = V.matrices; lost[] = V.lost
        end
        r = BR.volumetric(V, x0[perm]; passes=parse(Int, opt("passes", "8")), probes=parse(Int, opt("probes", "8")), e=parse(Float64, opt("e", "0")), seed, show=show_); x, u, p, w = r.x, r.u, r.p, r.w; plain = back(r.plain.x, perm)
        @printf("volumetric centre: %d steps %s, %d matrices, %d solves, %d iterations, %.0f s (matrices %.0f, solves %.0f); process %.2f GB\n", sum(r.steps), r.steps, V.matrices, length(V.its), sum(V.its), time() - t0, V.time..., Sys.maxrss() / 2^30)
        println("limits by leverage: below 0.01 $(count(<(0.01), w)), 0.01 to 0.1 $(count(z -> 0.01 <= z < 0.1, w)), 0.1 to 0.9 $(count(z -> 0.1 <= z <= 0.9, w)), above $(count(>(0.9), w))")
        serialize(joinpath(dir, "centre_$name.jls"), (; x=back(x, perm), u=back(u, lperm), p=back(p, lperm), w=back(w, lperm), plain, plainp=back(r.plain.p, lperm), steps=r.steps, trace, solver=name, seconds=time() - t0))
        plainp = r.plain.p
    end
    haskey(o, "centre") && (plainp = c.plainp[lperm])
    F = permutedims(reduce(hcat, [BR.dense(q.second, nc) for q in sys.obs])); f0 = [q.second.c for q in sys.obs]; names = vcat([q.first for q in sys.obs], collect(BR.EXTRA)); value(y) = vcat(F * y .+ f0, collect(BR.extras(R, y)))
    if haskey(o, "long")
        files = split(o["long"], ","); runs = [deserialize(f) for f in files]; burn = runs[1].burn; vc, vp = value(back(x, perm)), value(plain); at = [findfirst(==(q), runs[1].names) for q in names]
        println("\nlong runs: ", join(("$(basename(f)) $(r.passes) rounds" for (f, r) in zip(files, runs)), ", "), "; burn $burn\nobservable: (volumetric - mean) / spread ± error of the mean (tau; largest difference of a run from the mean of all, in its own errors) | plain centre"); rows = []
        for (i, nm) in enumerate(names)
            xs = [r.X[at[i], burn+2:end] for r in runs]; a = reduce(vcat, xs); mu, sd = mean(a), std(a); sd > 1e-12 * max(abs(mu), 1) || continue; tau = BR.tau_of(xs); se(n) = sd * sqrt(max(tau.τ, 1) / n)
            push!(rows, (; nm, off=(vc[i] - mu) / sd, se=se(length(a)) / sd, tau, z=maximum(abs(mean(y) - mu) / se(length(y)) for y in xs), plain=(vp[i] - mu) / sd, mu, sd, v=vc[i]))
        end
        single(q) = occursin(r"^[KL] ", q.nm); for q in rows; single(q) || @printf("  %-14s %6.2f ± %.2f  (%.0f%s; %.1f) | %6.2f   mean %.6g, spread %.3g, centre %.6g\n", q.nm * (q.nm in CURVED ? "*" : ""), q.off, q.se, q.tau.τ, q.tau.flag, q.z, q.plain, q.mu, q.sd, q.v); end
        for c in ("K PHS", "K hydro", "L PHS", "L hydro")
            S = [q for q in rows if startswith(q.nm, c * " ")]; isempty(S) && continue; top = sort(S; by=q -> -q.sd)[1:min(4, end)]; far = sort(S; by=q -> -abs(q.off))[1:min(3, end)]; f(q) = @sprintf("%s %.2f ± %.2f", q.nm, q.off, q.se)
            @printf("  %-8s %d single stores: rms %.3f (noise %.3f), plain %.2f; largest spread: %s; farthest: %s\n", c, length(S), sqrt(mean(q.off^2 for q in S)), sqrt(mean(q.se^2 for q in S)), sqrt(mean(q.plain^2 for q in S)), join(f.(top), ", "), join(f.(far), ", "))
        end
        mu, sd, se, ns = state_moments([joinpath(dirname(f), "snapshot_" * replace(basename(f), ".jls" => ".states.f32")) for f in files], nc); off = (back(x, perm) .- mu) ./ sd; ofp = (plain .- mu) ./ sd; K = kinds(R)
        println("coordinates, $ns states: rms of (centre - mean) / spread (noise of the mean) | average offset, 1 % and 99 % | plain centre, rms"); rms(v) = sqrt(mean(abs2, v))
        for (q, g) in vcat([("all", 1:nc)], [(q, findall(==(q), K)) for q in unique(K)]); @printf("  %-15s %6.3f (%.3f) | %6.3f, %6.2f %6.2f | %.2f   (%d)\n", q, rms(off[g]), rms(se[g] ./ sd[g]), mean(off[g]), quantile(off[g], [0.01, 0.99])..., rms(ofp[g]), length(g)); end
        ms = length(sys.kind) ÷ T; slot = runs[1].gauss.lamslot; sums(v) = (z = zeros(ms); b = back(v, lperm); for a in eachindex(b); z[mod1(a, ms)] += b[a]; end; z[slot]); un = 1 / (P.beta * CAPEX)
        drop = 0; L = zeros(length(slot), 0)      # a round whose factor lost its digits gives prices of 1e10: left out, by the largest price of the round
        for r in runs, b in 1:5; l = size(r.gauss.lam, 2) - burn; Z = Float64.(@view r.gauss.lam[:, burn+(l*(b-1))÷5+1:burn+(l*b)÷5]); good = [maximum(abs, z) * un < 1e3 for z in eachcol(Z)]; drop += count(!, good); L = hcat(L, vec(mean(Z[:, good]; dims=2))); end
        lm = vec(mean(L; dims=2)); le = vec(std(L; dims=2)) ./ sqrt(size(L, 2)); pv, pp = sums(p), sums(plainp)
        println("prices of the capacity limits, sum over the steps, in capital costs of gas ($CAPEX EUR/MW a; level limits per MW x step): mean of the runs | average offset of the centre ± noise, relative, rms (noise) | plain centre: average offset; rounds left out (a price above 1000): $drop")
        for q in unique(runs[1].gauss.lamkind); g = findall(==(q), runs[1].gauss.lamkind); D_ = (pv[g] .- lm[g]) .* un
            @printf("  %-20s %9.4f | %8.4f ± %.4f, %6.1f %%, rms %.4f (%.4f) | %8.4f   (%d)\n", q, mean(lm[g]) * un, mean(D_), rms(vec(mean(L[g, :]; dims=1)) .- mean(lm[g])) / sqrt(size(L, 2) - 1) * un, 100mean(D_) / (mean(lm[g]) * un), rms(D_), rms(le[g]) * un, mean(pp[g] .- lm[g]) * un, length(g)); end
        kl = [string(sys.kind[a]) for a in lperm]; println("leverages (the weights) by kind of limit: median, share between 0.1 and 0.9, share above 0.9, sum")
        for q in unique(string.(sys.kind[1:ms])); g = findall(==(q), kl); @printf("  %-20s %.3f  %.2f  %.2f  %.0f of %d\n", q, median(w[g]), mean(0.1 .<= w[g] .<= 0.9), mean(w[g] .> 0.9), sum(w[g]), length(g)); end
        serialize(joinpath(dir, "compare_$name.jls"), (; rows, off=Float32.(off), noise=Float32.(se ./ sd), K, lam=lm, lamerr=le, lamcentre=pv, lamplain=pp, lamkind=runs[1].gauss.lamkind)); flush(stdout)
    end
    N = parse(Int, opt("draws", "0")); N == 0 && return
    at = parse.(Int, split(opt("rounds", "0,1,3,10,30"), ",")); k, alpha = parse(Float64, opt("k", "34")), parse(Float64, opt("alpha", "0.85")); full = cgs ? BR.Plan(P; order=sys.order) : pl; PM = BR.PairMoves(full, sys.lines); lines = reduce(vcat, PM.groups); sh = BR.level_shifts(sys)
    Y = fill(NaN, length(names), length(at), N); info = NamedTuple[]; X = zeros(Float32, nc, length(at), N)
    for i in 1:N
        i0 = length(V.its); l0 = V.lost; g0 = V.gave; t1 = @elapsed q = BR.weighted_centre(V, BR.random_weights(V, w; key=i, seed), x, u, p; tol=0.1); its = V.its[i0+1:end]; q.ok || println("draw $i: NOT REACHED in $(q.steps) steps")
        z = back(q.x, perm); G = BR.Gauss(BR.Chain(full, z; k, seed=1000seed + i, shifts=sh); alpha, lines); acc = Bool[]
        t2 = @elapsed for r in 0:maximum(at); r > 0 && (BR.pairs!(G.C, PM); push!(acc, BR.step!(G))); j = findfirst(==(r), at); j === nothing || (y = BR.coordinates(G.C); Y[:, j, i] .= value(y); X[:, j, i] .= y); end
        push!(info, (; q.steps, q.ok, q.dual, solves=length(its), its, range=V.range, low=minimum(q.u), lost=V.lost - l0, gave=V.gave - g0, acc, solve=t1, rounds=t2))
        @printf("draw %d: steps %d, solves %d, iterations %d, per solve %.1f (largest %d), gave up %d, pivots lost %d, p/u %.2g to %.2g, smallest distance %.2g MW, A'p = c to %.1e, %.1f s; %d of %d rounds accepted (first ten %d), %.1f s\n", i, q.steps, length(its), sum(its), mean(its), maximum(its), V.gave - g0, V.lost - l0, V.range..., minimum(q.u), q.dual, t1, sum(acc; init=0), length(acc), sum(acc[1:min(10, end)]; init=0), t2); flush(stdout)
    end
    serialize(joinpath(dir, "draws_$name.jls"), (; names, at, Y, X, info, k, alpha, seed, centre=value(back(x, perm)))); @printf("%d draws: steps %.1f, most %d, iterations per draw %.0f; comparison: draws_compare.jl\n", N, mean(q.steps for q in info), maximum(q.steps for q in info), mean(sum(q.its) for q in info))
end
main(ARGS)
