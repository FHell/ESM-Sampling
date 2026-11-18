# The first-exit region of the long storage moves (`:slong`, `:slongL`, `:slevel`, `:sxlong`,
# `:sxlongn`; docs/system/moves/storage.md), on Julia arrays (device testing order, step 1), then
# compiled (step 2). Deterministic, no statistics. A site holds its two end steps and the hard bounds
# R = [lo, hi] of its line (`linelim`); a site with a raised instant outside its box stays at t = 0.
#   1. incremental = global: at t in R (both ends, just inside them, the interior) the site's
#      potential βΔC(t) is β × the change of the global cost (`cost_parts`) of the committed state,
#      and the residual cache of the commit is the global residual (the interior balance slots do
#      not change); a negative control just outside R is reported;
#   2. reversibility of the line: at s(t) the bounds are R − t, the compensation's discrete choices
#      (active kinks) are the same, the potential is the shifted one, the Jacobians are inverse, and
#      −t returns to the start;
#   3. the restricted draw, dense and slope-jump form, with given uniforms: t in R, both forms agree,
#      and the drawn t is the inverse CDF of the line conditional on R (an independent analytic
#      integration of the potential between the sorted points): u1 lies in the mass interval of the
#      drawn segment and the mass fraction up to t inside it is u2; the potential is linear between
#      the points inside R;
#   4. identity: a site with a raised instant outside its box leaves the state unchanged and is
#      counted by the box guard (`run_rounds_g`, guard 3);
#   5. on R the potential equals that of the full-cycle site (every step of the cycle, the sites as
#      they were before the first-exit region: firstexit_ref.jl, test-only), and so do the Jacobians;
#   6. (DEVICE_REACTANT=1) Reactant (CPU backend) = arrays: `run_rounds_g` with given uniforms, the
#      loop state and the guard counts.
# States: the set-up's start (chain 1 heuristic, chains 2–3 perturbed) with a seasonal cycle of the
# states of charge (amplitude 0.45 in chain 1, 0.55 in chain 2) and chain 3's perturbation stretched
# threefold, so that instants leave the box in chains 2 and 3, "raw" (checks 4, 6); clamped
# into the box, "contact" (instants at 0 and 1: one-sided and zero-width bounds); squeezed into
# [0.02, 0.98], "interior" (checks 1–3, 5). Set-ups: 40 nodes ×
# 24 h (T = 365) and 40 × 6 h (T = 1460) (H=24,6); CASE=B (no losses: :slong, :slevel, :sxlong,
# :sxlongn), CASE=A (all terms: :slongL, :slevel).
# Run: cd device && nice -n 19 julia --project=. -t 4 test/test_firstexit.jl   (CASE=AB, H=24,6, NS sites per round)
include("setup40.jl")
include("helpers.jl")
using Test
using Reactant: to_rarray
Reactant.set_default_backend("cpu")
Base.include(D, joinpath(@__DIR__, "firstexit_ref.jl"))

const NS = parse(Int, get(ENV, "NS", "12"))
const DEV_RE = get(ENV, "DEVICE_REACTANT", "1") == "1"
weyl(n, off) = [mod(0.5 + (off + k) * 0.6180339887498949, 1.0) for k in 1:n]

"A device state with the states of charge mapped by f (the residual of the new state: `flat_state`)."
function with_e(M, S, f)
    S1 = deepcopy(S)
    S1.e .= f.(S1.e)
    return S1, D.flat_state(M, S1)
end

"The operation cost per chain of the loop state st (on a copy of S) and the largest |residual cache − global residual|."
function op_of(M, S, st)
    S1 = deepcopy(S)
    rc = D.unflat!(S1, st)
    r, parts = D.cost_parts(M, S1)
    return parts.op, maximum(abs.(r .- rc))
end

"The rows `rows` of a device table (every per-site field), as `rows_table` of test_comp.jl."
subrows(tab, rows) = (B = size(tab.on, 1);
    NamedTuple{keys(tab)}(Tuple(x isa AbstractArray && size(x, 1) == B ? copy(selectdim(x, 1, rows)) : x for x in values(tab))))

"log ∫₀ᴸ e^{−x s/L} ds (independent of the sampler's `logseg_d`)."
logint(L, x) = L <= 0 ? -Inf : abs(x) < 1e-8 ? log(L) - x / 2 : x > 0 ? log(L) + log(-expm1(-x)) - log(x) : log(L) - x + log(-expm1(x)) - log(-x)
"log(e^a + e^b)."
lse(a, b) = (m = max(a, b); m == -Inf ? -Inf : m + log(exp(a - m) + exp(b - m)))

"""
Inverse-CDF check of one draw t on the potential V (β-scaled, linear between the sorted points p,
restricted to [lo, hi]): (|F(t) − (F(pa) + u2 (F(pb) − F(pa)))|, distance of u1 outside [F(pa), F(pb)]).
"""
function cdf_check(p, V, lo, hi, t, u1, u2)
    keep = (p .>= lo) .& (p .<= hi)
    q, v = p[keep], V[keep]
    n = length(q)
    lm = [logint(q[i+1] - q[i], v[i+1] - v[i]) - v[i] for i in 1:n-1]
    lz = foldl(lse, lm; init=-Inf)
    cum = Float64[0.0]
    acc = -Inf
    for x in lm; acc = lse(acc, x); push!(cum, exp(acc - lz)); end
    # the segment of t (zero-length segments carry no mass: the one of positive length containing t)
    j = clamp(searchsortedlast(q, t), 1, n - 1)
    while j > 1 && q[j+1] - q[j] == 0.0; j -= 1; end
    L, g = q[j+1] - q[j], q[j+1] - q[j] > 0 ? (v[j+1] - v[j]) / (q[j+1] - q[j]) : 0.0
    Fa, Fb = cum[j], cum[j+1]
    Ft = Fa + exp(logint(t - q[j], g * (t - q[j])) - v[j] - lz)
    return abs(Ft - (Fa + u2 * (Fb - Fa))), max(Fa - u1, u1 - Fb, 0.0)
end

function firstexit_case(name; tracking_model::Bool, fams, H::Int)
    P, M, ix, S, ss = setup40(; C=3, losses=tracking_model, link_losses=tracking_model, levels=[(10, H), (40, H)])
    LM = ML.LocalModel(P, ss[1].ℓ)
    D.SX_SOURCE[] = D.sx_source(P, LM, ix)
    C = 3
    cls = zeros(C, M.T * M.N)
    for c in 1:C; cls[c, :] .= vec(permutedims(Float64.(S.dnet[c, :, :] .< 0))); end
    pl = D.plan(M, S, P.βv; families=fams, cls=cls, jump=:none)
    β, k = pl.k.β, pl.k
    # raw: a seasonal cycle of amplitude 0.45 (chain 1: inside the box), 0.55 (chain 2: the extremes
    # outside) on the start (states of charge 0.5 in chain 1, perturbed in chains 2, 3), and chain 3's
    # perturbation stretched threefold (many instants outside)
    Sraw = deepcopy(S)
    T, Us = size(S.e, 2), size(S.e, 3)
    cyc = [sin(2π * τ / T + s) for τ in 1:T, s in 1:Us]
    Sraw.e[1, :, :] .+= 0.45 .* cyc
    Sraw.e[2, :, :] .+= 0.55 .* cyc
    Sraw.e[3, :, :] .= 0.5 .+ 3.0 .* (Sraw.e[3, :, :] .- 0.5)
    straw = D.flat_state(M, Sraw)
    Sct, stct = with_e(M, Sraw, x -> clamp(x, 0.0, 1.0))
    Sin, stin = with_e(M, Sraw, x -> 0.02 + 0.96 * clamp(x, 0.0, 1.0))
    println("$name: T = $(M.T), families $(pl.fams); instants outside the box in the raw state: ",
            count((Sraw.e .< 0.0) .| (Sraw.e .> 1.0)), " of ", length(Sraw.e), "; at 0 or 1 in the clamped state: ", count((Sct.e .== 0.0) .| (Sct.e .== 1.0)))
    @testset "$name" begin
        for f in pl.fams
            K = D.nroots(Val(f))
            vf = Val(f)
            tab0 = pl.dev[f]
            rows = findall(tab0.on[:, 1] .> 0)[1:min(NS, end)]
            tab = subrows(tab0, rows)
            B = length(rows)
            sites = pl.sched[f][1][rows]
            ws = Dict{Symbol,Float64}()
            wmax!(key, x) = (ws[key] = max(get(ws, key, 0.0), x))
            nneg, nctl, nbox_ct = 0, 0, 0
            for (vname, Sv, st) in (("contact", Sct, stct), ("interior", Sin, stin))
                tb, aux = D.build(vf, st, pl.cp, pl.sp, tab, 1, k)
                lim = D.linelim(tb)
                @test lim !== nothing
                nbox_ct += count(lim.box)
                lo, hi = lim.lo, lim.hi
                @test all(lo .<= 0.0) && all(hi .>= 0.0)
                op0, rd0 = op_of(M, Sv, st)
                tbr = D.ref_tb(pl, f, sites, st)                         # the full-cycle site (5)
                for b in 1:B
                    # 1. incremental = global, 2. reversibility, 5. the full-cycle site, at t in R
                    for φ in (0.0, 1e-9, 0.3, 0.7, 1 - 1e-9, 1.0)
                        t = zeros(C, B, 1)
                        t[:, b, 1] .= lo[:, b, 1] .+ φ .* (hi[:, b, 1] .- lo[:, b, 1])
                        V = D.eval_terms(tb, k, t)[1]
                        dr = D.slot_changes(tb, k, t)
                        st1 = D.commit_tb(vf, st, tab, 1, t, dr, aux, tb)
                        op1, rd1 = op_of(M, Sv, st1)
                        sc = 1e-12 .* abs.(op0) .+ 1e-9 .* abs.(op1 .- op0)
                        wmax!(:global, maximum(abs.(V[:, b, 1] ./ β .- (op1 .- op0))))
                        wmax!(:globalop, maximum(abs.(V[:, b, 1] ./ β .- (op1 .- op0)) ./ abs.(op0)))
                        @test all(abs.(V[:, b, 1] ./ β .- (op1 .- op0)) .<= sc .+ 1e-6)
                        wmax!(:cache, rd1)
                        @test rd1 <= 1e-6 * max(1.0, maximum(abs.(st.r)))
                        Vr = D.eval_terms(tbr, k, t)[1]
                        wmax!(:fullcycle, maximum(abs.(Vr[:, b, 1] .- V[:, b, 1]) ./ (1.0 .+ abs.(V[:, b, 1]))))
                        # the full-cycle site sums 2T interior columns that cancel only to round-off
                        @test all(abs.(Vr[:, b, 1] .- V[:, b, 1]) .<= 1e-8 .* (1.0 .+ abs.(V[:, b, 1])))
                        wmax!(:fulljac, maximum(abs.(D.logjac(tbr, t) .- D.logjac(tb, t))))
                        @test maximum(abs.(D.logjac(tbr, t) .- D.logjac(tb, t))) <= 1e-9
                        (0.0 < φ < 1.0) || continue
                        # 2. the line from s(t)
                        tb1, aux1 = D.build(vf, st1, pl.cp, pl.sp, tab, 1, k)
                        l1 = D.linelim(tb1)
                        okb = (hi[:, b, 1] .> lo[:, b, 1])
                        wmax!(:bounds, maximum(abs.(l1.lo[:, b, 1] .- ifelse.(okb, lo[:, b, 1] .- t[:, b, 1], 0.0))))
                        wmax!(:bounds, maximum(abs.(l1.hi[:, b, 1] .- ifelse.(okb, hi[:, b, 1] .- t[:, b, 1], 0.0))))
                        @test all(abs.(l1.lo[:, b, 1] .- ifelse.(okb, lo[:, b, 1] .- t[:, b, 1], 0.0)) .<= 1e-12)
                        @test all(abs.(l1.hi[:, b, 1] .- ifelse.(okb, hi[:, b, 1] .- t[:, b, 1], 0.0)) .<= 1e-12)
                        @test !any(l1.box[:, b, 1])
                        if tb.st.kk !== nothing
                            @test tb.st.kk.on[:, b, :, :] == tb1.st.kk.on[:, b, :, :]
                        end
                        # the shifted potential: V1(u) = V(t + u) − V(t), at u = −t and at the middle of R − t
                        for ψ in (-1.0, 0.5)
                            u = zeros(C, B, 1)
                            u[:, b, 1] .= ψ == -1.0 ? .-t[:, b, 1] : l1.lo[:, b, 1] .+ ψ .* (l1.hi[:, b, 1] .- l1.lo[:, b, 1])
                            V1 = D.eval_terms(tb1, k, u)[1]
                            V2 = D.eval_terms(tb, k, t .+ u)[1]
                            d = abs.(V1[:, b, 1] .- (V2[:, b, 1] .- V[:, b, 1]))
                            wmax!(:shift, maximum(d ./ (1.0 .+ abs.(V[:, b, 1]) .+ abs.(V2[:, b, 1]))))
                            @test all(d .<= 1e-9 .* (1.0 .+ abs.(V[:, b, 1]) .+ abs.(V2[:, b, 1])))
                        end
                        # inverse Jacobians and the return
                        lj = D.logjac(tb, t) .+ D.logjac(tb1, .-t)
                        wmax!(:jac, maximum(abs.(lj)))
                        @test maximum(abs.(lj)) <= 1e-9
                        st2 = D.commit_tb(vf, st1, tab, 1, .-t, D.slot_changes(tb1, k, .-t), aux1, tb1)
                        for fld in (:θ, :ω, :uc, :e, :u, :r)
                            a, a0 = getfield(st2, fld), getfield(st, fld)
                            d = maximum(abs.(a .- a0); init=0.0) / max(1.0, maximum(abs.(a0); init=0.0))
                            wmax!(:back, d)
                            @test d <= 1e-12
                        end
                    end
                    # negative control: t just beyond the bounds (an instant leaves its box: the site potential misses it)
                    for (ψ, edge) in ((-0.05, lo), (0.05, hi))
                        t = zeros(C, B, 1)
                        w = max.(hi[:, b, 1] .- lo[:, b, 1], 1e-3)
                        t[:, b, 1] .= ifelse.(hi[:, b, 1] .> lo[:, b, 1], edge[:, b, 1] .+ ψ .* w, 0.0)
                        V = D.eval_terms(tb, k, t)[1]
                        st1 = D.commit_tb(vf, st, tab, 1, t, D.slot_changes(tb, k, t), aux, tb)
                        op1, _ = op_of(M, Sv, st1)
                        nctl += count(t[:, b, 1] .!= 0.0)
                        nneg += count(abs.(V[:, b, 1] ./ β .- (op1 .- op0)) .> 1e-9 .* abs.(op1 .- op0) .+ 1e-12 .* abs.(op0) .+ 1e-6)
                    end
                end
                # 3. the restricted draw: dense and slope-jump form, inverse CDF on R
                pts, over = D.dense_points(tb, k, zeros(C, B, 1); K=K)
                Vp = D.eval_terms(tb, k, pts; sec=false)[1]
                # linearity between the points inside R (midpoints)
                n = size(pts, 3)
                pa, pb = pts[:, :, 1:n-1], pts[:, :, 2:n]
                inR = (pa .>= lo) .& (pb .<= hi) .& (pb .> pa)
                cm = D.eval_terms(tb, k, 0.5 .* (pa .+ pb); sec=false)[1]
                dev = abs.(cm .- 0.5 .* (Vp[:, :, 1:n-1] .+ Vp[:, :, 2:n])) .- 1e-9 .* (abs.(Vp[:, :, 1:n-1]) .+ abs.(Vp[:, :, 2:n]))
                wmax!(:nonlin, maximum(ifelse.(inR, dev, 0.0); init=0.0))
                @test maximum(ifelse.(inR, dev, 0.0); init=0.0) <= 1e-6
                for j in 1:10                                            # 8 Weyl draws per site, then u1 = 1e-12 and 1 − 1e-12
                    U1 = j <= 8 ? reshape(weyl(C * B, 1000j), C, B, 1) : fill(j == 9 ? 1e-12 : 1 - 1e-12, C, B, 1)
                    U2 = j <= 8 ? reshape(weyl(C * B, 5000j + 17), C, B, 1) : fill(0.5, C, B, 1)
                    td = D.sample_dense(tb, k, U1, U2; K=K)
                    tj, overj, _, _ = D.sample_jump(tb, k, U1, U2; K=K, cap=0)
                    ok = .!over .& .!overj .& (hi .> lo)
                    @test all((td .>= lo) .& (td .<= hi)) && all((tj .>= lo) .& (tj .<= hi))
                    @test all(td[.!(hi .> lo)] .== 0.0)
                    dt = maximum(abs.(td .- tj)[ok] ./ max.(1.0, abs.(td[ok]), hi[ok] .- lo[ok]); init=0.0)
                    wmax!(:forms, dt)
                    @test dt <= 1e-9
                    for I in findall(ok)
                        c, b = I[1], I[2]
                        e1, e2 = cdf_check(pts[c, b, :], Vp[c, b, :], lo[I], hi[I], td[I], U1[I], U2[I])
                        wmax!(:cdf, e1); wmax!(:u1, e2)
                        @test e1 <= 1e-8 && e2 <= 1e-8
                    end
                end
            end
            @test nbox_ct == 0                                           # clamped and squeezed states are inside the box
            # 4. identity at the sites with an instant outside the box (the raw start): state unchanged, counted
            tbx, _ = D.build(vf, straw, pl.cp, pl.sp, tab0, 1, k)
            box = D.linelim(tbx).box
            nbox = count(box)
            if nbox > 0
                bx = findall(vec(any(box; dims=(1, 3))))
                tabx = subrows(tab0, bx)
                Ux = reshape(weyl(C * length(bx) * 3, 7), C, length(bx), 3)
                st2, tx, gx = D.do_round(vf, straw, pl.cp, pl.sp, k, tabx, 1, Ux)
                bxs = box[:, bx, :]
                @test all(tx[bxs] .== 0.0)
                @test gx[3] == bxs
                @test !any(gx[1] .& bxs)
                # the columns of a held site are unchanged in its chain (the other chains of these rows may move)
                hx = D.host_table(f, pl.tp, [pl.sched[f][1][bx]])
                cols = f in (:slong, :slongL) ? ((:e, :ce0), (:r, :cr), (:ω, :gc), (:uc, :gc)) : f == :slevel ? ((:e, :ce0),) :
                       ((:e, :ceA0), (:e, :ceB0), (:θ, :cθ), (:r, :cθ), (:ω, :gc), (:uc, :gc))
                nchk = 0
                for I in findall(bxs), (arr, fl) in cols
                    c, b = I[1], I[2]
                    js = filter(>(0), getfield(hx, fl)[b, :, 1])
                    @test getfield(st2, arr)[c, js] == getfield(straw, arr)[c, js]
                    nchk += length(js)
                end
                @test nchk > 0
            end
            # the counter of the loop: one round, every guard of the table's first round
            rt = D.device_table(pl, f, D.host_table(f, pl.tp, [pl.sched[f][1]]))
            Bt = size(rt.on, 1)
            U = NamedTuple{(f,)}((reshape(weyl(C * Bt * 3, 1), C, Bt, 3, 1),))
            stg, g = D.run_rounds_g(straw, D.guard_zeros(C, 1), pl.cp, pl.sp, k, NamedTuple{(f,)}((rt,)), 1, nothing, U, Val((f,)))
            @test vec(g[:, 1, 3]) == vec(sum(box; dims=(2, 3)))
            @printf("  %-8s %d sites/round: max |ΔC_site − ΔC_global| %.1e € (%.1e of the operation cost), |cache − r| %.1e MW, full-cycle site %.1e relative (Jacobian %.1e); bounds at s(t) %.1e, shifted potential %.1e, log J(t) + log J'(−t) %.1e, return %.1e; nonlinearity %.1e nats, dense − slope-jump %.1e, inverse CDF %.1e (u1 outside its segment %.1e); negative control: %d of %d off R differ; box guard at the raw start %d of %d sites (%d chains × %d)\n",
                    f, size(tab0.on, 1), get(ws, :global, 0.0), get(ws, :globalop, 0.0), get(ws, :cache, 0.0), get(ws, :fullcycle, 0.0), get(ws, :fulljac, 0.0),
                    get(ws, :bounds, 0.0), get(ws, :shift, 0.0), get(ws, :jac, 0.0), get(ws, :back, 0.0), get(ws, :nonlin, 0.0),
                    get(ws, :forms, 0.0), get(ws, :cdf, 0.0), get(ws, :u1, 0.0), nneg, nctl, nbox, C * size(tab0.on, 1), C, size(tab0.on, 1))
            @test nneg > 0
            flush(stdout)
            # 6. compiled = arrays (the first two rounds from the raw start, given uniforms, the guard counts)
            if DEV_RE
                rr = pl.sched[f][1:min(2, end)]
                tabs = NamedTuple{(f,)}((D.device_table(pl, f, D.host_table(f, pl.tp, rr)),))
                Bc, Rc = size(tabs[f].on)
                Uc = NamedTuple{(f,)}((reshape(weyl(C * Bc * 3 * Rc, 5), C, Bc, 3, Rc),))
                g0 = D.guard_zeros(C, 1)
                stJ, gJ = D.run_rounds_g(straw, g0, pl.cp, pl.sp, k, tabs, 1, nothing, Uc, Val((f,)))
                runU(st, g, cp, sp, k, tabs, U) = D.run_rounds_g(st, g, cp, sp, k, tabs, 1, nothing, U, Val((f,)))
                args = (to_rarray(straw), to_rarray(g0), to_rarray(pl.cp), to_rarray(pl.sp), to_rarray(pl.k), to_rarray(tabs), to_rarray(Uc))
                tc = @elapsed fc = Reactant.@compile runU(args...)
                o, gR = fc(args...)
                worst = 0.0
                for fld in (:θ, :ω, :uc, :e, :u, :r)
                    a, b = Array(getfield(o, fld)), getfield(stJ, fld)
                    worst = max(worst, maximum(abs.(a .- b)) / max(maximum(abs.(b)), 1.0))
                end
                @printf("  %-8s compiled (%d rounds × %d sites): compile %.0f s, max relative |reactant − julia| %.1e; guards arrays %s, compiled %s (root, cap, box)\n",
                        f, Rc, Bc, tc, worst, string(Int.(vec(sum(gJ; dims=(1, 2))))), string(Int.(vec(sum(Array(gR); dims=(1, 2))))))
                @test worst <= 1e-10
                @test Array(gR) == gJ
                flush(stdout)
            end
            GC.gc()
        end
    end
end

for h in parse.(Int, split(get(ENV, "H", "24,6"), ","))
    'B' in get(ENV, "CASE", "AB") && firstexit_case("B (no losses), 40 × $h h"; tracking_model=false, fams=(:slong, :slevel, :sxlong, :sxlongn), H=h)
    'A' in get(ENV, "CASE", "AB") && firstexit_case("A (all terms), 40 × $h h"; tracking_model=true, fams=(:slongL, :slevel), H=h)
end
