# 28 §28.8: how many steps the capacity solver needs with a start that fits the costs and with more correctors per matrix. Own loop, uses matrix! and solve of barrier/src as they are; nothing there is changed.
#   julia --project=. -t 4 theory/scripts/check_steps.jl DATA FACTOR way ...     way: now (weighted_centre as it is) | M0,K,share[,best|,fit[,cheap]]   M0: products at the start, 0: beta x cost / limits; K: correctors after the predictor's own; share of the way to the wall
# Loop: predictor towards products 1; M = max(1, (mean after the predictor / mean now)^3 x mean now); corrector with the predictor's second-order term; then up to K times the outliers of the products pulled back into [0.1 M, 10 M] (Gondzio), kept while the step grows.
# cheap: correctors only while the last solve took at most this many iterations.
# best: the direction is linear in the target M (two solves give it for all M); the M of a grid from M/mean = 0.01 to 1 whose step leaves the least mean product (plus the unmet share of A'p = beta c while that is above 1 %), in place of the cube rule.
# fit: M = f x mean; f is taken down (x 0.6, x 0.85) after a step longer than 0.8, 0.5 of the way and up (x 1.5) after one shorter than 0.2, between 0.1 and 0.9.
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, SparseArrays, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
function own(F, M0, K, share, rule, cheap; most=900, every=10)
    best = rule == 1; f_ = 0.5
    V = BR.Joint(F; tiny=true, zones=1, split=true, project=true, rel=1e-2, tol=0.0); P = F.P; pl = V.pl; nt = V.n; m, n = BR.nlimit(P), BR.ncoord(P); back = invperm(pl.S.perm); x = F.x0[pl.S.perm]; s = (P.A * F.x0 .+ P.a0)[pl.lperm]
    M0 > 0 || (M0 = max(1.0, P.beta * BR.total_cost(F, F.x0) / m)); p = M0 ./ s; e = zeros(n); D = zeros(n); w = zeros(m); B1 = BR.absolute(V.B); t0 = time(); solves = 0; r0 = 1.0; met = near = its_near = 0; t_near = 0.0
    long(v, dv) = min(1.0, share / max(1e-12, maximum(a -> -dv[a] / v[a], 1:m)))
    for step in 1:most
        BR.columns!(e, V.B, p, nt); rd = pl.bc .- e; BR.matrix!(V, p ./ s); mu = dot(s, p) / m
        function direction(tc); w .= tc ./ s; b = zeros(n); BR.columns!(b, V.B, w, nt); b .-= rd; y = BR.solve(V, b); solves += 1; ds = zeros(m); BR.rows!(ds, V.B, y, nt); return y, ds, (tc .- p .* ds) ./ s; end
        if best
            d0 = direction(-s .* p); b = zeros(n); BR.columns!(b, V.B, 1 ./ s, nt); yc = BR.solve(V, b); solves += 1; dsc = zeros(m); BR.rows!(dsc, V.B, yc, nt); dpc = (1 .- p .* dsc) ./ s; top = (Inf, 1.0, 0.0, 0.0)
            for f in (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0)
                M_ = max(1.0, f * mu); ds = d0[2] .+ M_ .* dsc; dp = d0[3] .+ M_ .* dpc; a1, a2 = long(s, ds), long(p, dp); left = dot(s .+ a1 .* ds, p .+ a2 .* dp) / m / mu + (r0 > 0.01 ? 1 - a2 : 0.0); left < top[1] && (top = (left, M_, a1, a2)); M_ == 1.0 && f * mu > 1 && break
            end
            M = top[2]; first_ = (ap, ad) = top[3:4]; d = (d0[1] .+ M .* yc, d0[2] .+ M .* dsc, d0[3] .+ M .* dpc)
        elseif rule == 2
            M = max(1.0, f_ * mu); d = direction(M .- s .* p); first_ = (ap, ad) = (long(s, d[2]), long(p, d[3]))
        else
            d = direction(1.0 .- s .* p); ap, ad = long(s, d[2]), long(p, d[3]); aff = dot(s .+ ap .* d[2], p .+ ad .* d[3]) / m; M = max(1.0, min(1.0, (aff / mu))^3 * mu); first_ = (ap, ad)
        end
        tc = M .- s .* p .- clamp.(ap * ad .* d[2] .* d[3], -10M, 10M); d = direction(tc); ap, ad = long(s, d[2]), long(p, d[3]); used = 0
        for k in 1:K
            (min(ap, ad) > 0.9 || V.its[end] > cheap) && break; bp, bd = min(1.0, 1.5ap + 0.1), min(1.0, 1.5ad + 0.1); v = (s .+ bp .* d[2]) .* (p .+ bd .* d[3]); t2 = tc .+ clamp.(clamp.(v, 0.1M, 10M) .- v, -10M, 10M)
            d2 = direction(t2); cp, cd = long(s, d2[2]), long(p, d2[3]); cp + cd > ap + ad + 0.02 || break; d, ap, ad, tc = d2, cp, cd, t2; used += 1
        end
        a_ = min(ap, ad); f_ = clamp(f_ * (a_ > 0.8 ? 0.6 : a_ > 0.5 ? 0.85 : a_ < 0.2 ? 1.5 : 1.0), 0.1, 0.9)
        x .+= ap .* d[1]; p .+= ad .* d[3]; BR.rows!(s, V.B, x, nt); s .+= pl.a0; BR.columns!(e, V.B, p, nt); BR.columns!(D, B1, p, nt); r = maximum(j -> abs(pl.bc[j] - e[j]) / (abs(pl.bc[j]) + D[j]), 1:n); r0 = r; lo, hi = extrema(s .* p); met == 0 && r < 0.01 && (met = step); near == 0 && dot(s, p) / m < 10 && (near = step; its_near = sum(V.its); t_near = time() - t0)
        ok = lo > 0.9 && hi < 1.1 && r < 0.01; (step % every == 0 || step < 4 || ok) && (@printf("  %3d: mean %.3g -> M %.3g | predictor %.3f %.3f, taken %.3f %.3f, correctors %d | cost %.5g | A'p %.0e | products %.0e %.0e | its %d\n", step, mu, M, first_..., ap, ad, used, BR.total_cost(F, x[back]), r, lo, hi, V.its[end]); flush(stdout))
        ok && (@printf("M0 %.3g, correctors %d, share %g%s: %d steps, %d solves, %d iterations, %.1f s (matrices %.1f, solves %.1f), cost %.8g; prices fit the costs at step %d, mean product below 10 at step %d (%d iterations, %.1f s)\n", M0, K, share, ("", ", best M", ", fitted M")[rule+1], step, solves, sum(V.its), time() - t0, V.time[1], V.time[2], BR.total_cost(F, x[back]), met, near, its_near, t_near); return)
    end
    println("not within $most steps")
end
function now(F)
    V = BR.Joint(F; tiny=true, zones=1, split=true, project=true, rel=1e-2, tol=0.0); P = F.P; pl = V.pl; x = F.x0[pl.S.perm]; s = (P.A * F.x0 .+ P.a0)[pl.lperm]; t0 = time(); r = BR.weighted_centre(V, ones(length(s)), x, s, 1 ./ s; tol=0.1, most=900); @printf("as it is: %d steps, %d iterations, %.1f s, cost %.8g\n", r.steps, sum(V.its), time() - t0, BR.total_cost(F, r.x[invperm(pl.S.perm)]))
end
# start=share,margin before the ways: capacities of the start at this share of the way from lo to hi (0.5 as it is); shedding as needed plus margin x the node's mean load (at least 1 MW) in place of 1000 MW. -1: as it is
"start with less shedding: the same point but for the shed, which only its own limit and those of the node's dump see"
function closer!(F, d, margin)
    P, R = F.P, F.R; T, N = d.T, d.N; ms = length(R.sys.kind) ÷ T; load = abs.(d.free.load); u = P.A * F.x0 .+ P.a0; At = P.A
    for i in 1:N; de = max(1.0, margin * mean(@view load[i, :])); for t in 1:T; j = R.idx.shed[i, t]; rows_ = rowvals(At)[nzrange(At, j)]; vals = nonzeros(At)[nzrange(At, j)]; own_ = F.x0[j]; room = minimum(u[a] / v for (a, v) in zip(rows_, vals) if v > 0; init=Inf); any(<(0), vals) && error("a limit that shedding pushes"); F.x0[j] -= max(0.0, min(own_, room) - de); end; end
    minimum(P.A * F.x0 .+ P.a0) > 0 || error("start not inside"); return F
end
args = copy(ARGS[3:end]); share0, margin = 0.5, -1.0; startswith(args[1], "start=") && ((share0, margin) = parse.(Float64, split(popfirst!(args)[7:end], ",")))
t0 = time(); d = deserialize(ARGS[1]); F = BR.free_system(d; start=share0, factor=parse(Float64, ARGS[2])); c1 = BR.total_cost(F, F.x0); margin > 0 && closer!(F, d, margin)
@printf("%d limits, set up %.0f s; start: cost %.4g, with less shedding %.4g; beta x cost / limits %.4g\n", BR.nlimit(F.P), time() - t0, c1, BR.total_cost(F, F.x0), F.P.beta * BR.total_cost(F, F.x0) / BR.nlimit(F.P))
for a in args; a == "now" ? now(F) : (q = parse.(Float64, split(replace(a, "best" => "1", "fit" => "2"), ",")); own(F, q[1], Int(q[2]), q[3], length(q) > 3 ? Int(q[4]) : 0, length(q) > 4 ? q[5] : Inf)); end
