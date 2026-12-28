# X47 (theory/NEXT_EXPERIMENTS.md): how many steps the search for the plain centre takes, as built and with a falling target for the products s p.
#   julia --project=. -t 4 theory/scripts/check_centre_steps.jl PROBLEM.jls [far=1] [arms=built,falling,falling+clip:1+reach:0.99+pick:1+power:2+mu0:10] [region=0] [most=300]
# As in centre_start (barrier/src/volumetric.jl): the form without burning, all weights 1, from a far state. Nothing is written but the output.
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
"the mean product after a step of ap in s and ad in p; a function of its own, since inside `falling` Julia would run the sum untyped"
after(s, ds, ap, p, dp, ad) = sum(a -> (s[a] + ap * ds[a]) * (p[a] + ad * dp[a]), eachindex(s)) / length(s)
"""
Primal-dual steps with a falling target (Mehrotra): products s p start at mu0 >= 1, mu0 as large as the costs ask for at the start; every step aims at mu = max(1, sigma * mean product), sigma = (mean product
after the longest pure Newton step / mean product now)^3, with the second-order correction of that step. Two solves with one matrix per step, as `weighted_centre`, which takes over once the aim is 1.
"""
function falling(V, x, s; tol=0.3, dual=0.01, most=300, mu0=0.0, clip=10.0, pick=false, power=3, reach=0.95, show=(_...) -> nothing)
    pl = BR.plan(V); nt = V.n; m, n = length(s), length(x); x, s = copy(x), copy(s); u, e, dx, D, e_ = zeros(m), zeros(m), zeros(n), zeros(n), zeros(n); B1 = BR.absolute(V.B)
    u_!() = (BR.rows!(u, V.B, x, nt); u .+= pl.a0); left!() = (BR.columns!(e_, V.B, p, nt); BR.columns!(D, B1, p, nt); maximum(j -> abs(pl.bc[j] - e_[j]) / (abs(pl.bc[j]) + D[j]), 1:n))
    long(v, dv, f=0.95) = min(1.0, f / max(1e-9, maximum(a -> -dv[a] / v[a], 1:m))); u_!(); p = 1 ./ s; BR.columns!(e_, V.B, p, nt); BR.columns!(D, B1, p, nt)
    mu0 = mu0 > 0 ? mu0 : max(1.0, quantile([abs(pl.bc[j]) / D[j] for j in 1:n if pl.bc[j] != 0], 0.9)); p .*= mu0; @printf("   first product %.3g\n", mu0)
    for step in 1:most
        BR.columns!(e_, V.B, p, nt); rd = pl.bc .- e_; rp = u .- s; h = p ./ s; BR.matrix!(V, h); now = dot(s, p) / m
        function direction(tc)
            e .= tc ./ s .- h .* rp; BR.columns!(dx, V.B, e, nt); y = BR.solve(V, dx .- rd); ds = zeros(m); BR.rows!(ds, V.B, y, nt); ds .+= rp; return y, ds, (tc .- p .* ds) ./ s
        end
        d = direction(.-s .* p); ap, ad = long(s, d[2], 1.0), long(p, d[3], 1.0); aim = after(s, d[2], ap, p, d[3], ad); mu = max(1.0, clamp((aim / now)^power, 1e-3, 1.0) * now); m1 = mu
        cut = d[2] .* d[3]; d = direction(mu .- s .* p .- clamp.(cut, -clip * m1, clip * m1)); ap, ad = long(s, d[2], reach), long(p, d[3], reach)
        if pick                                            # one more solve: the products after the step just found, brought back to within a factor of 10 of the aim (Gondzio)
            bp, bd = min(1.0, ap + 0.1), min(1.0, ad + 0.1); far = (s .+ bp .* d[2]) .* (p .+ bd .* d[3]); d1 = direction(mu .- s .* p .- clamp.(cut, -clip * m1, clip * m1) .+ max.(clamp.(far, 0.1mu, 10mu) .- far, -10mu)); bp, bd = long(s, d1[2], reach), long(p, d1[3], reach)
            bp + bd > ap + ad && ((d, ap, ad) = (d1, bp, bd))
        end
        x .+= ap .* d[1]; s .+= ap .* d[2]; p .+= ad .* d[3]; u_!(); r = left!(); show(step, (; u, s, p, ap, ad, dual=r, mu, now))
        if mu == 1                                         # the target has arrived: the rest as built, whose first direction aims at the centre and not at the optimum
            @printf("   aim 1 after %d steps\n", step); y = BR.weighted_centre(V, ones(m), x, s, p; tol, dual, most=most - step, show=(i, z) -> show(step + i, z))
            return (; y.x, y.u, y.p, steps=step + y.steps, y.ok, y.dual)
        end
    end
    return (; x, u, p, steps=most, ok=false, dual=left!())
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[2:end]); d = deserialize(a[1]); R = BR.real_system(d; burn=false); sys = BR.straight(R.sys); P = BR.weigh(sys, "zero"); t0 = time()
    C = BR.Chain(BR.LocalPlan(sys, P), BR.from_device(R, d.states[1], parse(Int, get(o, "far", "1")); inner=0.02); k=1, ntask=Threads.nthreads()); V = BR.Centring(C, sys; region=parse(Int, get(o, "region", "4")), rel=parse(Float64, get(o, "acc", "1e-2")), lag=5)
    x = copy(C.x); s = zeros(length(C.u)); BR.rows!(s, V.B, x, V.n); s .+= V.C.pl.a0; most = parse(Int, get(o, "most", "300")); every = parse(Int, get(o, "every", "10")); @printf("%s: %d coordinates, %d limits, %d steps of the year; set up in %.0f s\n", basename(a[1]), length(x), length(s), C.loc.lp.T, time() - t0); flush(stdout); base = nothing
    for arm in split(get(o, "arms", "built,falling"), ",")
        t0 = time(); n0 = length(V.its); show(i, z) = i % every == 0 && (@printf("   %3d: way %.2g %.2g, A'p = c to %.1e, products %.2g to %.3g%s, %d iterations; %.0f s\n", i, z.ap, z.ad, z.dual, extrema(z.s .* z.p)..., hasproperty(z, :mu) ? @sprintf(", aim %.3g", z.mu) : "", sum(V.its[n0+1:end]), time() - t0); flush(stdout))
        y = arm == "built" ? BR.weighted_centre(V, ones(length(s)), x, s, 1 ./ s; tol=0.3, dual=0.01, most, show) : falling(V, x, s; most, show, (Symbol(k) => (k == "pick" ? w == "1" : parse(Float64, w)) for (k, w) in (split(z, ":") for z in split(arm, "+")[2:end]))...)
        @printf("%-28s: %d steps%s, %d solves, %d iterations, %.0f s", arm, y.steps, y.ok ? "" : " NOT REACHED", length(V.its) - n0, sum(V.its[n0+1:end]), time() - t0); base === nothing ? (base = y) : @printf("; distances against the first arm: median ratio %.3f, 1 %% to 99 %%: %.2f to %.2f", quantile(y.u ./ base.u, (0.5, 0.01, 0.99))...); println(); flush(stdout)
    end
end
main(ARGS)
