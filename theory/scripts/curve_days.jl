# `curve` (curve.jl) with steps of its own for the few time steps that hold it up (34 §34.9): after a full step, if at most `few` of the time steps hold the share `most_of` of W = sum g d^2 / (1 + |d|), these and `wide` neighbours on either side
# are brought to their own centre, everything else held, by the same method on their coordinates alone (at most `inner` steps, until their W is below `rest` times that of all others). Here every solve is done on the whole system with a mask: only counts mean something, not seconds.
"conjugate gradients of `solve_even` (end: |share| W / |d|) on the coordinates of the mask alone"
function solve_masked(V, b, share, g, s, ds, mask; tol=V.tol)
    y = zeros(length(b)); R, z, q, Aq, h, nt = V.R, V.z, V.q, V.Aq, V.h, V.n; R .= b .* mask; q .= 0; rz = 0.0; gains = Float64[]
    while length(gains) < V.most
        BR.approx!(z, V, R); z .*= mask; new = BR.psum(j -> z[j] * R[j], nt, length(y)); new > 0 || break; q .= z .+ (rz == 0 ? 0.0 : new / rz) .* q; rz = new; BR.rows!(Aq, V.B, q, nt); al = rz / BR.psum(a -> h[a] * Aq[a]^2, nt, length(Aq)); isfinite(al) || break
        y .+= al .* q; ds .+= al .* Aq; push!(gains, al * rz); Aq .*= h; BR.columns!(z, V.B, Aq, nt); R .-= al .* z .* mask; length(gains) >= V.lag && length(gains) % V.lag == 0 || continue
        goal = max(tol^2, share^2 * BR.psum(a -> (r = abs(ds[a] / s[a]); g[a] * r^2 / (1 + r)), nt, length(s))^2 / BR.psum(a -> g[a] * (ds[a] / s[a])^2, nt, length(s))); sum(@view gains[end-V.lag+1:end]) < goal && break
    end
    return y, length(gains)
end
"tr: time step of every limit, tc: of every coordinate (orders of the plan). Returns as `curve`, and own: (number of time steps, steps taken) of every excursion"
function curve_days(V, g, x, s, p, tr, tc, T; tol, dual, most=60, even=-0.3, guard=0.25, few=0.03, most_of=0.6, wide=1, inner=12, rest=0.5, watch=(_...) -> nothing)
    pl = V.C.pl; nt = V.n; m, n = length(s), length(x); x, s, p = copy(x), copy(s), copy(p); u, e, dx, D, e_, ds = zeros(m), zeros(m), zeros(n), zeros(n), zeros(n), zeros(m); B1 = BR.absolute(V.B); u_!() = (BR.rows!(u, V.B, x, nt); u .+= pl.a0); u_!(); own = Tuple{Int,Int}[]; last_W = Inf
    W_(a) = (r = abs(ds[a] / s[a]); g[a] * r^2 / (1 + r)); bytime() = (w = zeros(T); for a in 1:m; w[tr[a]] += W_(a); end; w)
    move!(l, on) = @inbounds for a in 1:m; on(a) || continue; d = l * ds[a]; if d > 0; s[a] += d; p[a] = g[a] / s[a]; else; p[a] = (g[a] - p[a] * d) / s[a]; s[a] = g[a] / p[a]; end; end
    function direction!(mask); BR.columns!(e_, V.B, p, nt); rd = pl.bc .- e_; rp = u .- s; h = p ./ s; BR.matrix!(V, h); e .= (g .- s .* p) ./ s .- h .* rp; BR.columns!(dx, V.B, e, nt); copyto!(ds, rp); y = mask === nothing ? solve_even(V, dx .- rd, even, g, s, ds) : solve_masked(V, dx .- rd, even, g, s, ds, mask)[1]; BR.rows!(ds, V.B, y, nt); ds .+= rp; return y; end
    for step in 1:most
        y = direction!(nothing); w = bytime(); W = sum(w); l = step > 1 && W > last_W ? max(guard, last_W / W) : 1.0; last_W = W; x .+= l .* y; move!(l, a -> true); u_!()
        BR.columns!(e_, V.B, p, nt); BR.columns!(D, B1, p, nt); r = maximum(j -> abs(pl.bc[j] - e_[j]) / (abs(pl.bc[j]) + D[j]), 1:n); off = maximum(a -> abs(u[a] / s[a] - 1), 1:m); watch(step, s, p, off, r); off < 0.01 && r < dual && return (; x, u, p, steps=step, ok=true, own)
        o = sortperm(w; rev=true); k = findfirst(>=(most_of * W), cumsum(w[o])); W > 1 && k <= max(1, few * T) || continue; hard = falses(T); for t in @view o[1:k]; hard[max(1, t - wide):min(T, t + wide)] .= true; end; mask = Float64.(hard[tc]); touched = zeros(m); BR.rows!(touched, B1, mask, nt); near = touched .> 0; done = 0; last_w = Inf
        for i in 1:inner
            y = direction!(mask); ww = sum(a -> near[a] ? W_(a) : 0.0, 1:m); li = i > 1 && ww > last_w ? max(guard, last_w / ww) : 1.0; last_w = ww; x .+= li .* y; move!(li, a -> near[a]); u_!(); done = i; ww < max(rest * (W - sum(@view w[o[1:k]])), 0.1) && break
        end
        push!(own, (count(hard), done))
    end
    return (; x, u, p, steps=most, ok=false, own)
end
