# 33 §33.11: the start by cooling with the sampler's own rounds. Damped rounds (theory/22 §22.5: a round without its accept test, the step of the mean shortened so that no distance loses more than half; only a start)
# from a far start, with the cost over a temperature that falls to 1; against the same rounds at temperature 1 throughout, and against the plain centre. Then exact rounds: how many until the cost is within 2 spreads of its mean.
#   nice -n 19 julia --project=. -t 4 theory/scripts/check_annealing.jl PROBLEM.jls [far=1] [arms=centre,cool:0.7,cool:0.5,cold] [k=38] [most=200] [after=200] [zones=4]        about 1 minute at 40 nodes daily after compiling
# The solves are those of the search for the centre (`Centring`) with zones; kinks are left out until the exact rounds, as there.
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
BR.first_guess!(z, V::BR.Centring, R) = V.K !== nothing && V.K.coarse !== nothing && (BR.precondition!(z, V.K, V.C, R; start=true); true)
"one damped round of G at the present cost; two solves with V's matrix. Returns the share of the step of the mean that was taken, and whether none was needed"
function damped!(G, V; part=0.5, calm=0.9)
    C = G.C; al = G.alpha; C.round += 1; C.pass = 1; C.round > 1 && BR.refresh!(C); BR.auxiliaries!(G); h = C.r .^ 2 ./ C.q; n, m = length(C.x), length(C.u); f, g, dv, dw = zeros(n), zeros(n), zeros(m), zeros(m)
    BR.force!(f, C, G.t, G.W, G.W.t); BR.matrix!(V, h); xi = zeros(m); BR.normals!(xi, C, C.round, (1 << 28) + 1); BR.columns!(g, V.B, sqrt.(h) .* xi, V.n); v = BR.solve(V, f); w = BR.solve(V, g); BR.rows!(dv, V.B, v, V.n); BR.rows!(dw, V.B, w, V.n)
    need = (1 + al) * max(maximum(-dv ./ C.u), 1e-300); th = min(1.0, part / need); w .= sqrt(1 - al^2) .* w .+ th * (1 + al) .* v; un = C.u .+ sqrt(1 - al^2) .* dw .+ th * (1 + al) .* dv; ok = minimum(un) > 0
    if ok; C.x .+= w; C.u .= un; for a in 1:m; G.t[a] = C.r[a] / C.q[a] * un[a]; G.z[a] = BR.to_score(BR.scores(G, a), G.t[a]); end; end
    return (; ok, theta=th, calm=need <= calm)
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[2:end]); num(k, v) = parse(typeof(v), get(o, k, string(v))); d = deserialize(a[1]); R = BR.real_system(d; burn=false); sys = R.sys; P = BR.weigh(sys, "zero"); s2 = BR.straight(sys); lp2 = BR.LocalPlan(s2, BR.weigh(s2, "zero")); lp = BR.LocalPlan(sys, P)
    PM = BR.PairMoves(lp.pl, sys.lines); x0 = BR.from_device(R, d.states[1], num("far", 1); inner=0.02); k = num("k", 38); Z = num("zones", 4); after = num("after", 200); c = P.beta .* P.c; cost(x) = dot(c, x); runs = []; nt = Threads.nthreads(); println("$(basename(a[1])): $(length(c)) coordinates, $(length(P.a0)) limits"); flush(stdout)
    blocks() = (; tol=0.03, region=4, zones=Z, tiny=true, anew=5, soft=true, sums=true, zsums=true, forces=true, split=true, few=16, levels=true)
    for arm in split(get(o, "arms", "centre,cool:0.7,cool:0.5,cold"), ",")
        w = split(arm, ":"); t0 = time(); C = BR.Chain(lp2, x0; k=w[1] == "centre" ? 1 : k, seed=101, ntask=nt); V = BR.Centring(C, s2; region=4, rel=5e-2, lag=2); V.K = BR.Cheap(C, s2, 4; zones=Z, dense=48, split=true, few=16, sums=true, zsums=true, forces=true); E = [cost(x0)]; n = quiet = lost = 0; T = 1.0; path = String[]
        if w[1] == "centre"
            s = zeros(length(C.u)); BR.rows!(s, V.B, C.x, V.n); s .+= V.C.pl.a0; y = BR.plain_centre(V, copy(C.x), s); C.x .= y.x; n = y.steps
        else
            bc = copy(C.pl.bc); B1 = BR.absolute(V.B); f = zeros(length(bc)); BR.columns!(f, B1, 1 ./ C.u, nt); w[1] == "cool" && (T = max(1.0, quantile([abs(bc[j]) / f[j] for j in eachindex(bc) if bc[j] != 0], 0.9))); push!(path, @sprintf("T from %.3g", T)); G = BR.Gauss(C; alpha=0.85, cg=blocks(), sys=s2)
            while quiet < 5 && n < num("most", 200)
                C.pl.bc .= bc ./ T; q = damped!(G, V); n += 1; lost += !q.ok; push!(E, cost(BR.coordinates(C))); n % 20 == 0 && push!(path, @sprintf("%d: T %.3g step %.2g", n, T, q.theta)); quiet = q.calm && T == 1 ? quiet + 1 : 0; w[1] == "cool" && q.calm && q.ok && (T = max(1.0, T * parse(Float64, w[2])))
            end
            C.pl.bc .= bc
        end
        x = BR.coordinates(C); t1 = time() - t0; D = BR.Chain(lp, x; k, seed=202, shifts=BR.level_shifts(sys), ntask=nt); G = BR.Gauss(D; alpha=0.85, lines=reduce(vcat, PM.groups), cg=blocks(), sys); ok = Bool[]; push!(E, cost(x)); at = length(E)
        for i in 1:after; BR.pairs!(D, PM); BR.step!(G); push!(ok, G.last.ok); push!(E, cost(BR.coordinates(D))); end; push!(runs, (; arm, at, E, ok))
        @printf("%-9s: %d %s%s, %d refused, %d solves, %d iterations, %.0f s; then accepted %.2f in the first 20, %.2f in %d rounds, %.0f s   %s\n", arm, n, w[1] == "centre" ? "steps" : "rounds", w[1] != "centre" && quiet < 5 ? " NOT ENDED" : "", lost, length(V.its), sum(V.its), t1, mean(ok[1:20]), mean(ok), after, time() - t0 - t1, join(path, "; ")); flush(stdout)
    end
    last_(r) = r.E[end-after÷3:end]; good = [r for r in runs if mean(r.ok[end÷2:end]) > 0.5]; m = mean(mean(last_(r)) for r in good); s = mean(std(last_(r)) for r in good); @printf("beta cost: mean %.8g, spread %.4g (last third of the runs that move); sqrt(coordinates) %.4g\n", m, s, sqrt(length(c)))
    for r in runs; e = (r.E .- m) ./ s; run10 = [mean(e[max(r.at, i-9):i]) for i in r.at:length(e)]; i = findfirst(j -> all(abs.(run10[j:min(end, j + 20)]) .< 2), eachindex(run10)); @printf("%-9s excess in spreads: far start %.3g, first exact round %.3g, after 20, 50, 100: %.2g %.2g %.2g; within 2 from exact round %s\n", r.arm, e[1], e[r.at], (run10[min(end, 1 + q)] for q in (20, 50, 100))..., i === nothing ? "-" : string(i - 1)); end
end
main(ARGS)
