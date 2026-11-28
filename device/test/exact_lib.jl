# Exactness checks of a device family on Julia arrays, shared by test_sblkg.jl and test_stx.jl: incremental
# = global cost (with the residual cache), reversibility of the curve (the same kinks at s(t), the shifted
# potential, inverse Jacobians, −t returns), linearity of the potential between the slope-jump points, the
# exact draw (both forms agree; the drawn t is the inverse CDF of an independent integration). Needs `D`
# (ESMDevice), `ncolumns` (helpers.jl) and Test.

const EL_BUDGET = 3e7                    # chains × sites × points × columns of the dense form in the draw check
const EV_BUDGET = 2e8                    # chains × sites × slope-jump points × columns evaluated by the draw check (above 4× for one site: not checked)
weyl(n, off) = [mod(0.5 + (off + k) * 0.6180339887498949, 1.0) for k in 1:n]

"The operation cost per chain of the loop state st (on a copy of S) and the largest |residual cache − global residual|."
function op_of(M, S, st)
    S1 = deepcopy(S)
    rc = D.unflat!(S1, st)
    r, parts = D.cost_parts(M, S1)
    return parts.op, maximum(abs.(r .- rc))
end

"log ∫₀ᴸ e^{−x s/L} ds (independent of the sampler's `logseg_d`)."
logint(L, x) = L <= 0 ? -Inf : abs(x) < 1e-8 ? log(L) - x / 2 : x > 0 ? log(L) + log(-expm1(-x)) - log(x) : log(L) - x + log(-expm1(x)) - log(-x)
lse(a, b) = (m = max(a, b); m == -Inf ? -Inf : m + log(exp(a - m) + exp(b - m)))

"""
Inverse-CDF check of one draw t on the potential V (β-scaled) at the sorted extended points q (the
first and the last segment stand for the rays, linear beyond the outer points): (|F(t) − target|,
distance of u1 outside the mass interval of the drawn piece). Inside a segment the fraction up to t
is u2; on the left ray the fraction from −∞ is 1 − u2 (the sampler's map t = q₂ − Exp/g), on the
right ray u2. An integration of its own (log masses of the pieces), not the sampler's.
"""
function cdf_check_rays(q, V, t, u1, u2)
    n = length(q)
    gl = (V[1] - V[2]) / (q[2] - q[1])                   # outward slopes of the rays
    gr = (V[n] - V[n-1]) / (q[n] - q[n-1])
    lm = Float64[-V[2] - log(gl)]                          # left ray (−∞, q₂]
    for j in 2:n-2
        push!(lm, q[j+1] > q[j] ? logint(q[j+1] - q[j], V[j+1] - V[j]) - V[j] : -Inf)
    end
    push!(lm, -V[n-1] - log(gr))                           # right ray [q_{n−1}, ∞)
    lz = foldl(lse, lm; init=-Inf)
    cum = Float64[0.0]; acc = -Inf
    for x in lm; acc = lse(acc, x); push!(cum, exp(acc - lz)); end
    if t <= q[2]
        Ft = exp(-V[2] - gl * (q[2] - t) - log(gl) - lz)
        return abs(Ft - (1 - u2) * cum[2]), max(-u1, u1 - cum[2], 0.0)
    elseif t >= q[n-1]
        Ft = cum[n-1] + exp(-V[n-1] - log(gr) - lz) * (1 - exp(-gr * (t - q[n-1])))
        return abs(Ft - (cum[n-1] + u2 * (1 - cum[n-1]))), max(cum[n-1] - u1, u1 - 1, 0.0)
    end
    j = clamp(searchsortedlast(q, t), 2, n - 2)
    while j > 2 && q[j+1] - q[j] == 0.0; j -= 1; end
    L, g = q[j+1] - q[j], q[j+1] > q[j] ? (V[j+1] - V[j]) / (q[j+1] - q[j]) : 0.0
    Fa, Fb = cum[j], cum[j+1]
    Ft = Fa + exp(logint(t - q[j], g * (t - q[j])) - V[j] - lz)
    return abs(Ft - (Fa + u2 * (Fb - Fa))), max(Fa - u1, u1 - Fb, 0.0)
end

"""
Inverse-CDF check of one draw t on the potential V (β-scaled, linear between the sorted extended points p:
the first and the last segment stand for the rays) restricted to the hard bounds [lo, hi]: a finite bound
is one of the points and cuts the line there, an infinite one leaves its ray. (|F(t) − target|, distance of
u1 outside the mass interval of the drawn piece), as `cdf_check_rays` and test_firstexit.jl's `cdf_check`.
"""
function cdf_check_bounded(p, V, lo, hi, t, u1, u2)
    isfinite(lo) && isfinite(hi) || (isinf(lo) && isinf(hi)) && return cdf_check_rays(p, V, t, u1, u2)
    n = length(p)
    # pieces (a, b, Va, Vb, ray): finite segments inside [lo, hi], and the ray on an unbounded side
    pcs = Tuple{Float64,Float64,Float64,Float64,Int}[]
    for i in 1:n-1
        a, b = p[i], p[i+1]
        if i == 1 && isinf(lo)
            push!(pcs, (a, b, V[1], V[2], -1))                 # left ray (−∞, p₂]
        elseif i == n - 1 && isinf(hi)
            push!(pcs, (a, b, V[n-1], V[n], 1))                # right ray [p_{n−1}, ∞)
        elseif a >= lo && b <= hi && i > 1 && i < n - 1
            push!(pcs, (a, b, V[i], V[i+1], 0))
        end
    end
    lm = Float64[]
    for (a, b, va, vb, ray) in pcs
        g = (vb - va) / (b - a)
        push!(lm, ray == -1 ? -vb - log(-g) : ray == 1 ? -va - log(g) : logint(b - a, vb - va) - va)
    end
    lz = foldl(lse, lm; init=-Inf)
    cum = Float64[0.0]; acc = -Inf
    for x in lm; acc = lse(acc, x); push!(cum, exp(acc - lz)); end
    j = findfirst(((a, b, va, vb, ray),) -> (ray == -1 && t <= b) || (ray == 1 && t >= a) || (ray == 0 && a <= t <= b && b > a), pcs)
    j === nothing && return (1.0, 1.0)
    a, b, va, vb, ray = pcs[j]
    g = (vb - va) / (b - a)
    Fa, Fb = cum[j], cum[j+1]
    if ray == -1
        Ft = exp(-vb + g * (b - t) - log(-g) - lz)
        return abs(Ft - (1 - u2) * Fb), max(-u1, u1 - Fb, 0.0)
    elseif ray == 1
        Ft = Fa + exp(-va - log(g) - lz) * (1 - exp(-g * (t - a)))
        return abs(Ft - (Fa + u2 * (Fb - Fa))), max(Fa - u1, u1 - Fb, 0.0)
    end
    Ft = Fa + exp(logint(t - a, g * (t - a)) - va - lz)
    return abs(Ft - (Fa + u2 * (Fb - Fa))), max(Fa - u1, u1 - Fb, 0.0)
end

"Device table of the sites (one round) of family f with the default static data (every unit column, dense form)."
dtab(f, tp, sites) = D.device_table(f, D.host_table(f, tp, [sites]), tp)
"The same in the slope-jump form without a cap (every entry kept): the draws of large sites at a small memory."
jtab(f, tp, rounds) = D.device_table(f, D.host_table(f, tp, rounds), tp; meta=merge(D.default_meta(f, tp), (jump=true, cap=0)))

"""
The exactness checks of the sites of the device table tab (one round) of family f; worst values into ws.
`inbounds`: the test points t (and the shifts of the reversibility check) are clipped into 0.6 (0.9) of the
hard bounds of each line (`linelim`): families whose curve lives only there (the follower charts of
`:stx`) are checked on their region.
"""
function check_exact!(ws, f, tab, S, st, M, cp, sp, k; tvals, draw::Bool, inbounds::Bool=false)
    vf = Val(f)
    K = D.nroots(vf)
    β = k.β
    C, B = size(st.θ, 1), size(tab.on, 1)
    wmax!(key, x) = (ws[key] = max(get(ws, key, 0.0), x))
    tb, aux = D.build(vf, st, cp, sp, tab, 1, k)
    op0, _ = op_of(M, S, st)
    lim = inbounds ? D.linelim(tb) : nothing
    clip(x, a) = lim === nothing ? x : clamp.(x, a .* lim.lo, a .* lim.hi)
    for b in 1:B, (j, tv) in enumerate(tvals)
        t = zeros(C, B, 1)
        t[:, b, 1] .= tv .* (1.0 .+ 0.1 .* (1:C))                       # a different t per chain
        t = clip(t, 0.6)
        V = D.eval_terms(tb, k, t)[1]
        st1 = D.commit_tb(vf, st, tab, 1, t, D.slot_changes(tb, k, t), aux, tb)
        op1, rd1 = op_of(M, S, st1)
        d = abs.(V[:, b, 1] ./ β .- (op1 .- op0))
        wmax!(:global, maximum(d)); wmax!(:globalop, maximum(d ./ abs.(op0)))
        @test all(d .<= 1e-12 .* abs.(op0) .+ 1e-9 .* abs.(op1 .- op0) .+ 1e-6)
        wmax!(:cache, rd1)
        @test rd1 <= 1e-6 * max(1.0, maximum(abs.(st.r)))
        isodd(j) || continue
        # reversibility: the line from s(t)
        tb1, aux1 = D.build(vf, st1, cp, sp, tab, 1, k)
        if tb.st.kk !== nothing
            same = tb.st.kk.on[:, b, :, :] == tb1.st.kk.on[:, b, :, :]
            ws[:kinkdiff] = get(ws, :kinkdiff, 0.0) + !same
            @test same
        end
        for ψ in (-1.0, 0.5)
            u = zeros(C, B, 1)
            u[:, b, 1] .= ψ == -1.0 ? .-t[:, b, 1] : 0.5 .* t[:, b, 1] .+ 0.01
            ψ == -1.0 || (u = clip(t .+ u, 0.9) .- t)
            V1 = D.eval_terms(tb1, k, u)[1]
            V2 = D.eval_terms(tb, k, t .+ u)[1]
            dd = abs.(V1[:, b, 1] .- (V2[:, b, 1] .- V[:, b, 1]))
            wmax!(:shift, maximum(dd ./ (1.0 .+ abs.(V[:, b, 1]) .+ abs.(V2[:, b, 1]))))
            @test all(dd .<= 1e-9 .* (1.0 .+ abs.(V[:, b, 1]) .+ abs.(V2[:, b, 1])))
        end
        lj = D.logjac(tb, t) .+ D.logjac(tb1, .-t)
        wmax!(:jac, maximum(abs.(lj)))
        @test maximum(abs.(lj)) <= 1e-9
        st2 = D.commit_tb(vf, st1, tab, 1, .-t, D.slot_changes(tb1, k, .-t), aux1, tb1)
        for fld in (:θ, :ω, :uc, :e, :u, :r)
            a, a0 = getfield(st2, fld), getfield(st, fld)
            dd = maximum(abs.(a .- a0); init=0.0) / max(1.0, maximum(abs.(a0); init=0.0))
            wmax!(:back, dd)
            @test dd <= 1e-11                  # round-off of U(L+1)(1+G) columns scattered twice (1.6e-12 seen at 76 nodes, L = 32)
        end
    end
    draw || return nothing
    # the exact draw: the slope-jump form (every entry kept) on the inverse CDF of an independent
    # integration of the potential, evaluated by `eval_terms` at the slope-jump points (in chunks of
    # points) and linear between them; the dense form against it where its evaluation fits EL_BUDGET
    ev1 = C * D.jump_size(tb, k; K=K)[1] * max(1, ncolumns(tb))       # evaluations per site
    ev1 > 4 * EV_BUDGET && (ws[:skip] = 1.0; return nothing)
    nd = min(B, max(1, floor(Int, EV_BUDGET / ev1)))
    nd < B && ((tab, B) = (D.site_rows(tab, 1:nd), nd); (tb, aux) = D.build(vf, st, cp, sp, tab, 1, k))
    pts, jmp, _, over, nz0, _ = D.jump_parts(tb, k; K=K)
    q = D.jump_points(pts, jmp, nz0, 0)[1]
    pe = D.extend(q)
    n = size(pe, 3)
    lim = inbounds ? D.linelim(tb) : nothing                         # the line's region: checks inside it only
    lo, hi = lim === nothing ? (fill(-Inf, C, B, 1), fill(Inf, C, B, 1)) : (lim.lo, lim.hi)
    nch = max(1, floor(Int, 2e7 / (C * B * max(1, ncolumns(tb)))))
    Vp = zeros(C, B, n); dev = 0.0
    for r in Iterators.partition(1:n, nch)
        Vp[:, :, r] .= D.eval_terms(tb, k, pe[:, :, r]; sec=false)[1]
    end
    for r in Iterators.partition(1:n-1, nch)
        pa, pb = pe[:, :, r], pe[:, :, r .+ 1]
        cm = D.eval_terms(tb, k, 0.5 .* (pa .+ pb); sec=false)[1]
        d = abs.(cm .- 0.5 .* (Vp[:, :, r] .+ Vp[:, :, r .+ 1])) .- 1e-9 .* (abs.(Vp[:, :, r]) .+ abs.(Vp[:, :, r .+ 1]))
        inR = (pa .>= lo) .& (pb .<= hi)
        dev = max(dev, maximum(ifelse.((pb .> pa) .& .!over .& inR, d, 0.0); init=0.0))     # not at sites held by the root guard
    end
    wmax!(:nonlin, dev)
    @test dev <= 1e-6
    np_, nc_ = D.dense_size(tb, k; K=K)
    dense = C * B * np_ * nc_ <= EL_BUDGET
    for j in 1:10
        U1 = j <= 8 ? reshape(weyl(C * B, 1000j), C, B, 1) : fill(j == 9 ? 1e-12 : 1 - 1e-12, C, B, 1)
        U2 = j <= 8 ? reshape(weyl(C * B, 5000j + 17), C, B, 1) : fill(0.5, C, B, 1)
        tj, overj, _, _ = D.sample_jump(tb, k, U1, U2; K=K, cap=0)
        ok = .!overj .& (tj .!= 0.0)
        j == 1 && (ws[:guard] = get(ws, :guard, 0.0) + count(overj); ws[:ndraw] = get(ws, :ndraw, 0.0) + C * B)
        if dense
            td = D.sample_dense(tb, k, U1, U2; K=K)
            okd = ok .& (td .!= 0.0)
            dt = maximum(abs.(td .- tj)[okd] ./ max.(1.0, abs.(tj[okd]), ifelse.(isfinite.(hi .- lo), hi .- lo, 0.0)[okd]); init=0.0)
            wmax!(:forms, dt)
            @test dt <= 1e-9
        end
        for I in findall(ok)
            c, b = I[1], I[2]
            e1, e2 = lim === nothing ? cdf_check_rays(pe[c, b, :], Vp[c, b, :], tj[I], U1[I], U2[I]) :
                     cdf_check_bounded(pe[c, b, :], Vp[c, b, :], lo[I], hi[I], tj[I], U1[I], U2[I])
            wmax!(:cdf, e1); wmax!(:u1, e2)
            @test e1 <= 1e-8 && e2 <= 1e-8
        end
    end
    ws[:dense] = dense
    ws[:drawsites] = B
    return nothing
end
