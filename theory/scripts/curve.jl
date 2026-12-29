# included by check_warm_way.jl and check_curve_search.jl; `BR` is Barrier
"""
Newton's method on the curve s p = g of every limit, without any step length: of the full step the limit takes the part of that one of s and p that grows, the other is g over it. So both stay positive and the product exact;
what is wrong on the way are s = u and the balance A'p = beta c only. One solve per step (twice: a second one, no use so far). 27 §27.13. len(step) < 1: a shortened step, the same rule for the shortened change (27 §27.14). shrink: no s falls below s / (1 + shrink) in one step.
"""
function curve(V, g, x, s, p; tol, dual, most=60, twice=false, show=false, len=k -> 1.0, shrink=Inf)
    pl = V.C.pl; nt = V.n; m, n = length(s), length(x); x, s, p = copy(x), copy(s), copy(p); u, e, dx, D, e_, ds = zeros(m), zeros(m), zeros(n), zeros(n), zeros(n), zeros(m); B1 = BR.absolute(V.B); u_!() = (BR.rows!(u, V.B, x, nt); u .+= pl.a0); u_!()
    for step in 1:most
        BR.columns!(e_, V.B, p, nt); rd = pl.bc .- e_; rp = u .- s; h = p ./ s; BR.matrix!(V, h); function direction(tc); e .= tc ./ s .- h .* rp; BR.columns!(dx, V.B, e, nt); y = BR.solve(V, dx .- rd); BR.rows!(ds, V.B, y, nt); ds .+= rp; BR.watch_iterations!(V); return y; end
        tc = g .- s .* p; y = direction(tc)
        if twice      # what the straight step misses of the curve, asked for in a second solve with the same matrix
            @inbounds for a in 1:m; dp = (tc[a] - p[a] * ds[a]) / s[a]; if ds[a] > 0; miss = s[a] * (g[a] / (s[a] + ds[a]) - p[a] - dp); else; miss = p[a] * (g[a] / (p[a] + dp) - s[a] - ds[a]); end; tc[a] += clamp(miss, -3g[a], 3g[a]); end; y = direction(tc)
        end
        l = len(step); l < 1 && (y .*= l; ds .*= l); x .+= y; turned = 0
        @inbounds for a in 1:m; if ds[a] > 0; s[a] += ds[a]; p[a] = g[a] / s[a]; else; turned += ds[a] < -s[a]; ds[a] = max(ds[a], -shrink * s[a]); p[a] = (g[a] - p[a] * ds[a]) / s[a]; s[a] = g[a] / p[a]; end; end
        u_!(); BR.columns!(e_, V.B, p, nt); BR.columns!(D, B1, p, nt); r = maximum(j -> abs(pl.bc[j] - e_[j]) / (abs(pl.bc[j]) + D[j]), 1:n); off = maximum(a -> abs(u[a] / s[a] - 1), 1:m)
        show && (@printf("      %2d  past the limit %d, outside %d, s against u %.1e, balance %.1e, %d iterations\n", step, turned, count(<=(0), u), off, r, V.its[end]); flush(stdout))
        off < 0.01 && r < dual && return (; x, u, p, steps=step, ok=true)
    end
    return (; x, u, p, steps=most, ok=false)
end
