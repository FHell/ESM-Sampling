# included by check_warm_way.jl and check_curve_search.jl; `BR` is Barrier
const APPROX = Ref{Any}(BR.approx!)      # the preconditioner of `solve_even`
"""
`solve` of volumetric.jl with another end. There the error may be a share of the whole step, and a few limits that go a hundred distances are nearly all of it. Here, with d = ds / s, it is measured
share > 0: against the root of sum g min(|d|, 1)^2, a limit that goes further than its distance counting as one that goes just that; share < 0: against W / |d|, W = sum g d^2 / (1 + |d|), which is the V of Theorem 123 if every limit arrives, |d|^2 = sum g d^2: then the solve adds at most |share| W to V.
ds, the change of the distances (start: what is wrong with s = u, rp), comes along at one more axpy per iteration, the sum is taken every `lag` iterations. 27 §27.13.
"""
function solve_even(V, b, share, g, s, ds; tol=V.tol)
    y = zeros(length(b)); R, z, q, Aq, h, nt = V.R, V.z, V.q, V.Aq, V.h, V.n; R .= b; rz = 0.0; done = false; tries = 0; gains = Float64[]; goal = Inf
    guess!() = BR.first_guess!(z, V, R) && (y .+= z; BR.rows!(Aq, V.B, z, nt); ds .+= Aq; Aq .*= h; BR.columns!(q, V.B, Aq, nt); R .-= q); guess!()
    while length(gains) < V.most
        APPROX[](z, V, R); new = BR.psum(j -> z[j] * R[j], nt, length(y)); new == 0 && (done = true; break)
        if !(new > 0); (tries += 1) > 3 && break; BR.rows!(Aq, V.B, y, nt); Aq .*= h; BR.columns!(R, V.B, Aq, nt); R .= b .- R; rz = 0.0; guess!(); APPROX[](z, V, R); new = BR.psum(j -> z[j] * R[j], nt, length(y)); new > 0 || break; end
        b_ = rz == 0 ? 0.0 : new / rz; rz = new; q .= z .+ b_ .* q; BR.rows!(Aq, V.B, q, nt); al = rz / BR.psum(a -> h[a] * Aq[a]^2, nt, length(Aq)); isfinite(al) || break
        y .+= al .* q; ds .+= al .* Aq; push!(gains, al * rz); Aq .*= h; BR.columns!(z, V.B, Aq, nt); R .-= al .* z; length(gains) >= V.lag || continue
        length(gains) % V.lag == 0 && (goal = max(tol^2, share^2 * (share > 0 ? BR.psum(a -> g[a] * min(abs(ds[a] / s[a]), 1.0)^2, nt, length(s)) : BR.psum(a -> (r = abs(ds[a] / s[a]); g[a] * r^2 / (1 + r)), nt, length(s))^2 / BR.psum(a -> g[a] * (ds[a] / s[a])^2, nt, length(s))))); isfinite(goal) && sum(@view gains[end-V.lag+1:end]) < goal && (done = true; break)
    end
    push!(V.its, length(gains)); V.gave += !done; return y
end
"""
Newton's method on the curve s p = g of every limit, without any step length: of the full step the limit takes the part of that one of s and p that grows, the other is g over it. So both stay positive and the product exact;
what is wrong on the way are s = u and the balance A'p = beta c only. One solve per step (twice: a second one, no use so far). 27 §27.13. len(step) < 1: a shortened step, the same rule for the shortened change (27 §27.14). shrink: no s falls below s / (1 + shrink) in one step. even: the solves end by `solve_even` at that share (0: by `solve`), at `tail` once every |u / s - 1| is below 1. bold > 0: a limit whose last change and this one, d = ds / s, are both beyond bold, this one below 1, goes to the point where the part that shrinks is as the solve has it: p (1 - d) for d > 0, s (1 + d) for d < 0 (34 §34.8). guard > 0: W = sum g d^2 / (1 + |d|), what a step removes of V, has risen since the last step: this one is shortened to last W / W, at least guard. prepare: makes the matrix and its helpers for the weights h (34 §34.10: in part). seen: gets W and the length of every step. watch(step, s, p, largest |u / s - 1|, balance): called after every step; true: the end, if x is inside.
"""
function curve(V, g, x, s, p; tol, dual, most=60, twice=false, show=false, len=k -> 1.0, shrink=Inf, even=0.0, tail=even, watch=(_...) -> nothing, guard=0.0, seen=nothing, bold=0.0, prepare=h -> BR.matrix!(V, h))
    pl = V.C.pl; nt = V.n; m, n = length(s), length(x); x, s, p = copy(x), copy(s), copy(p); u, e, dx, D, e_, ds = zeros(m), zeros(m), zeros(n), zeros(n), zeros(n), zeros(m); B1 = BR.absolute(V.B); u_!() = (BR.rows!(u, V.B, x, nt); u .+= pl.a0); u_!(); off = Inf; last_W = Inf; before = bold > 0 ? zeros(Float32, m) : Float32[]
    for step in 1:most
        BR.columns!(e_, V.B, p, nt); rd = pl.bc .- e_; rp = u .- s; h = p ./ s; prepare(h); function direction(tc); e .= tc ./ s .- h .* rp; BR.columns!(dx, V.B, e, nt); y = even != 0 ? solve_even(V, dx .- rd, off < 1 ? tail : even, g, s, copyto!(ds, rp)) : BR.solve(V, dx .- rd); BR.rows!(ds, V.B, y, nt); ds .+= rp; BR.watch_iterations!(V); return y; end
        tc = g .- s .* p; y = direction(tc)
        if twice      # what the straight step misses of the curve, asked for in a second solve with the same matrix
            @inbounds for a in 1:m; dp = (tc[a] - p[a] * ds[a]) / s[a]; if ds[a] > 0; miss = s[a] * (g[a] / (s[a] + ds[a]) - p[a] - dp); else; miss = p[a] * (g[a] / (p[a] + dp) - s[a] - ds[a]); end; tc[a] += clamp(miss, -3g[a], 3g[a]); end; y = direction(tc)
        end
        l = len(step); W = BR.psum(a -> (r_ = abs(ds[a] / s[a]); g[a] * r_^2 / (1 + r_)), nt, m); guard > 0 && step > 1 && W > last_W && (l = min(l, max(guard, last_W / W))); last_W = W; seen === nothing || push!(seen, (; W, l)); l < 1 && (y .*= l; ds .*= l); x .+= y; turned = 0
        if bold > 0; @inbounds for a in 1:m; dl = ds[a] / s[a]; again = bold < abs(dl) < 1 && abs(before[a]) > bold; before[a] = dl; again || continue; if dl > 0; p[a] *= 1 - dl; s[a] = g[a] / p[a]; else; s[a] *= 1 + dl; p[a] = g[a] / s[a]; end; ds[a] = NaN; end; end
        @inbounds for a in 1:m; if isnan(ds[a]) && bold > 0; elseif ds[a] > 0; s[a] += ds[a]; p[a] = g[a] / s[a]; else; turned += ds[a] < -s[a]; ds[a] = max(ds[a], -shrink * s[a]); p[a] = (g[a] - p[a] * ds[a]) / s[a]; s[a] = g[a] / p[a]; end; end
        u_!(); BR.columns!(e_, V.B, p, nt); BR.columns!(D, B1, p, nt); r = maximum(j -> abs(pl.bc[j] - e_[j]) / (abs(pl.bc[j]) + D[j]), 1:n); off = maximum(a -> abs(u[a] / s[a] - 1), 1:m)
        show && (@printf("      %2d  past the limit %d, outside %d, s against u %.1e, balance %.1e, %d iterations\n", step, turned, count(<=(0), u), off, r, V.its[end]); flush(stdout))
        w_ = watch(step, s, p, off, r); (w_ === :now || w_ === true && off < 1 || off < 0.01 && r < dual) && return (; x, u, s, p, steps=step, ok=true)      # :now: at once, x may still be outside; go on from s, not from u (34 §34.12)
    end
    return (; x, u, s, p, steps=most, ok=false)
end
