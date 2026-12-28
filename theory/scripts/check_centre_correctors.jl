# 33 §33.13: more solves per matrix in the search for the centre, now that a solve costs a fraction of a matrix. Plain centre with a falling aim (X47) and the first pass (weights of the exponent 0.35),
# with up to c further correctors per step (Gondzio): lengthen the step just found by d, bring the products that would leave [aim / 10, 10 aim] back to it, solve for that, keep the result if both ways together grow by at least d / 10.
#   julia --project=. -t 32 theory/scripts/check_centre_correctors.jl PROBLEM.jls [arms=0,2,4,8,4:0.3] [zones=16] [acc=5e-2]        an arm: c or c:d (d = 0.1); own labels and blocks as `Centring` chooses them; nothing is written but the output
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
mean_product(s, ds, ap, p, dp, ad) = sum(a -> (s[a] + ap * ds[a]) * (p[a] + ad * dp[a]), eachindex(s)) / length(s)
"the centre with weights g; fall: the aim starts at the mean product and falls (plain centre), else it is g, up to `hot` times it, as in weighted_centre"
function search(V, g, x, s, p; fall, c=0, d=0.1, reach=0.95, tol=0.3, dual=0.01, most=300)
    pl = BR.plan(V); nt = V.n; m, n = length(s), length(x); x, s, p = copy(x), copy(s), copy(p); u, e, dx, D, e_ = zeros(m), zeros(m), zeros(n), zeros(n), zeros(n); B1 = BR.absolute(V.B); extra = 0
    u_!() = (BR.rows!(u, V.B, x, nt); u .+= pl.a0); left!() = (BR.columns!(e_, V.B, p, nt); BR.columns!(D, B1, p, nt); maximum(j -> abs(pl.bc[j] - e_[j]) / (abs(pl.bc[j]) + D[j]), 1:n)); long(v, dv, f=reach) = min(1.0, f / max(1e-9, maximum(a -> -dv[a] / v[a], 1:m))); u_!()
    for step in 1:most
        BR.columns!(e_, V.B, p, nt); rd = pl.bc .- e_; rp = u .- s; h = p ./ s; BR.matrix!(V, h)
        function direction(tc); e .= tc ./ s .- h .* rp; BR.columns!(dx, V.B, e, nt); y = BR.solve(V, dx .- rd); ds = zeros(m); BR.rows!(ds, V.B, y, nt); ds .+= rp; BR.watch_iterations!(V); return y, ds, (tc .- p .* ds) ./ s; end
        if fall
            now = dot(s, p) / m; q = direction(.-s .* p); aim = mean_product(s, q[2], long(s, q[2], 1.0), p, q[3], long(p, q[3], 1.0)); mu = max(1.0, clamp((aim / now)^3, 1e-3, 1.0) * now); goal = mu .* g; tc = mu .- s .* p .- clamp.(q[2] .* q[3], -10mu, 10mu); q = direction(tc); ap, ad = long(s, q[2]), long(p, q[3])
        else
            mu = min(10.0, max(1.0, maximum(a -> abs(rp[a] / s[a]), 1:m))); goal = mu .* g; tc = goal .- s .* p; q = direction(tc); ap, ad = long(s, q[2]), long(p, q[3]); m1 = mu .* max.(g, 0.1)
            t1 = tc .- clamp.((s .+ q[2]) .* (p .+ q[3]) .- goal, -0.9 .* m1, 3 .* m1); q1 = direction(t1); bp, bd = long(s, q1[2]), long(p, q1[3]); bp + bd > ap + ad && ((q, ap, ad, tc) = (q1, bp, bd, t1))
        end
        for i in 1:c
            ap + ad > 1.9reach && break; bp, bd = min(1.0, ap + d), min(1.0, ad + d); far = (s .+ bp .* q[2]) .* (p .+ bd .* q[3]); t1 = tc .+ max.(clamp.(far, 0.1 .* goal, 10 .* goal) .- far, -10 .* goal); q1 = direction(t1); extra += 1; bp, bd = long(s, q1[2]), long(p, q1[3])
            bp + bd >= ap + ad + 0.1d || break; q, ap, ad, tc = q1, bp, bd, t1
        end
        x .+= ap .* q[1]; s .+= ap .* q[2]; p .+= ad .* q[3]; u_!(); r = left!(); fall && mu == 1 && (fall = false; continue)      # the aim has arrived: the rest as weighted_centre
        !fall && all(a -> u[a] > 0 && abs(u[a] / s[a] - 1) < 0.01 && abs(s[a] * p[a] - g[a]) < tol * max(g[a], 0.1), 1:m) && r < dual && return (; x, u, p, steps=step, ok=true, extra)
    end
    return (; x, u, p, steps=most, ok=false, extra)
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[2:end]); d = deserialize(a[1]); R = BR.real_system(d; burn=false); sys = BR.straight(R.sys); P = BR.weigh(sys, "zero"); t0 = time(); lp = BR.LocalPlan(sys, P); acc = parse(Float64, get(o, "acc", "5e-2")); Z = parse(Int, get(o, "zones", "16")); x0 = BR.from_device(R, d.states[1], 1; inner=0.02)
    @printf("%s: %d coordinates, %d limits; plan in %.0f s\n", basename(a[1]), length(P.c), length(P.a0), time() - t0); base = nothing; w = nothing; flush(stdout)
    for arm in split(get(o, "arms", "0,2,4,8,4:0.3"), ",")
        c, dd = occursin(":", arm) ? (parse(Int, split(arm, ":")[1]), parse(Float64, split(arm, ":")[2])) : (parse(Int, arm), 0.1); C = BR.Chain(lp, x0; k=1, ntask=Threads.nthreads()); V = BR.Centring(C, sys; region=4, rel=acc, lag=2, zones=Z); m = length(C.u); pl = V.C.pl
        s = zeros(m); BR.rows!(s, V.B, C.x, V.n); s .+= pl.a0; p = 1 ./ s; D = zeros(length(C.x)); BR.columns!(D, BR.absolute(V.B), p, V.n); q = sort!([abs(pl.bc[j]) / D[j] for j in eachindex(D) if pl.bc[j] != 0]); p .*= max(1.0, q[ceil(Int, 0.9length(q))]); t0 = time()
        y = search(V, ones(m), C.x, s, p; fall=true, c, d=dd); t1 = time() - t0; n1, i1, v1 = length(V.its), sum(V.its), copy(V.time); w === nothing && (V.pick.due = true; w = max.(BR.leverages(V, y.u, ones(m); e=0.35, probes=8, key=1), 1e-3)); V.pick.due = true; n2 = length(V.its); i2 = sum(V.its); t0 = time()
        z = search(V, w, y.x, y.u, y.p; fall=false, c, d=dd); base === nothing && (base = (y.u, z.u)); r = z.u ./ base[2]
        @printf("correctors %-6s centre: %3d steps%s, %3d solves (%d further), %5d iterations, %4.0f s (matrices %.0f, solves %.0f) | first pass: %3d steps%s, %3d solves (%d further), %5d iterations, %4.0f s | ratio of distances 1 %% to 99 %%: %.3f to %.3f\n", arm, y.steps, y.ok ? "" : " NOT REACHED", n1, y.extra, i1, t1, v1..., z.steps, z.ok ? "" : " NOT REACHED", length(V.its) - n2, z.extra, sum(V.its) - i2, time() - t0, quantile(r, 0.01), quantile(r, 0.99)); flush(stdout)
    end
end
main(ARGS)
