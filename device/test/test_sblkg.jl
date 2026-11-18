# The cell–class aggregate blocks on the partition tree (`:sblkg{L}u{U}`, `:sblkgL{L}u{U}`;
# docs/system/moves/storage.md, "Cell–class aggregates on the partition tree"), on Julia arrays (device
# testing order, step 1), then compiled (step 2). Deterministic, no statistics.
#   1. group tables: per storage class the groups form a binary tree (two groups are nested or
#      disjoint, every group splits into exactly two children, groups or single units), the top group
#      holds every unit of the class, the country groups partition the class's units of the countries
#      with two or more and equal the former country groups of two or more units (sblkg_ref.jl); bucket
#      widths (the smallest power of two at or above the size: padding below 2×); the site counts of
#      the thinning against the budget (per length Σ_U n_U·U ≈ ρ S n_blocks, every bucket at least one
#      site); the rounds of every family conflict-free (`check_conflicts`) with the site count and the
#      fixed shape (`thinned_shape`) in every draw; a plan's redraws: the plan's shapes, new,
#      reproducible, conflict-free, nothing dropped;
#   2. exactness of NS sites of every bucket: incremental = global (the site's βΔC(t) is β × the change
#      of the global operation cost of the committed state, at several t of both signs, the residual
#      cache the global residual), reversibility (at s(t) the same kinks, the shifted potential, inverse
#      Jacobians, −t returns), the exact draw (dense and slope-jump form agree; the drawn t is the
#      inverse CDF of an independent integration of the potential over the points and the two rays;
#      the potential is linear between the points), for the lengths of DRAW (the dense evaluation
#      grows as (U L)², so its sites are capped by an element budget);
#   3. regression: every former country group of two or more units, in the new family of its bucket,
#      gives the potential, the Jacobian and the draw (same block, profile and uniforms) of the former
#      site padded to the largest country (sblkg_ref.jl);
#   4. (DEVICE_REACTANT=1) compiled (Reactant CPU backend) = arrays: L = 2 of every bucket (and the
#      largest length of the largest bucket), two rounds, `run_rounds_g` with given uniforms, the loop
#      state and the guard counts.
# Set-ups (SETUPS, comma-separated): b24 (40 nodes × 24 h, no losses: `:sblkg…`, share-preserving
# with the Jacobian), a24 (40 × 24 h, all terms: `:sblkgL…`, the learned rule), b6 (40 × 6 h), n76 (76
# nodes × 24 h, no losses), n256 (256 nodes × 24 h, no losses; checks 1, 2 and 3 at L = 2, 4, 2 chains).
# The last three without the compile. Default b24,a24 (about 15 min on 4 threads; b6, n76, n256 add
# 8, 9 and 5 min). PARTS (comma-separated, default all): tables (1 without the plan), plan (the plan
# and its redraws), exact (2), former (3), compiled (4, with DEVICE_REACTANT=1, the default).
# Run: cd device && nice -n 19 julia --project=. -t 4 test/test_sblkg.jl   (SETUPS, PARTS, NS sites, DEVICE_REACTANT)
include("setup40.jl")
include("helpers.jl")
using Test
using Reactant: to_rarray
Reactant.set_default_backend("cpu")
Base.include(D, joinpath(@__DIR__, "sblkg_ref.jl"))

const NS = parse(Int, get(ENV, "NS", "4"))
const PARTS = split(get(ENV, "PARTS", "tables,exact,former,plan,compiled"), ",")      # the checks 1 (tables, plan), 2, 3, 4
const DEV_RE = get(ENV, "DEVICE_REACTANT", "1") == "1"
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

"Device table of the sites (one round) of family f with the default static data (every unit column, dense form)."
dtab(f, tp, sites) = D.device_table(f, D.host_table(f, tp, [sites]), tp)
"The same in the slope-jump form without a cap (every entry kept): the draws of large sites at a small memory."
jtab(f, tp, rounds) = D.device_table(f, D.host_table(f, tp, rounds), tp; meta=merge(D.default_meta(f, tp), (jump=true, cap=0)))

# ------------------------------------------------------------------------------------------------
# 1. group tables
# ------------------------------------------------------------------------------------------------

"The tree checks of the groups `gr` of problem P; returns the padding per bucket (Σ widths / Σ sizes)."
function check_tree(P, ix, gr)
    E = P.E
    sets = [Set(u) for u in gr.units]
    for si in unique(first.(ix.sidx))
        cu = Set(q for q in eachindex(ix.sidx) if ix.sidx[q][1] == si)
        gs = findall(==(si), gr.class)
        length(cu) >= 2 || (@test isempty(gs); continue)
        @test count(g -> sets[g] == cu, gs) == 1                               # the top group: every unit of the class
        @test all(g -> issubset(sets[g], cu) && length(sets[g]) >= 2, gs)
        for a in gs, b in gs                                                    # laminar: nested or disjoint
            a < b || continue
            @test isempty(intersect(sets[a], sets[b])) || issubset(sets[a], sets[b]) || issubset(sets[b], sets[a])
        end
        for g in gs                                                             # binary: two children (groups or single units)
            sub = [h for h in gs if h != g && issubset(sets[h], sets[g])]
            kids = [h for h in sub if !any(h2 -> h2 != h && issubset(sets[h], sets[h2]), sub)]
            rest = setdiff(sets[g], reduce(union, (sets[h] for h in kids); init=Set{Int}()))
            @test length(kids) + length(rest) == 2
            @test sum(length(sets[h]) for h in kids; init=0) + length(rest) == length(sets[g])
        end
        # the country groups partition the class's units of the countries with two or more
        ctry(q) = E.parts[2][E.stors[ix.sidx[q][1]].bus[ix.sidx[q][2]]]
        multi = Set(q for q in cu if count(p -> ctry(p) == ctry(q), cu) >= 2)
        cg = [g for g in gs if gr.level[g] == 3]
        @test sum(length(sets[g]) for g in cg; init=0) == length(multi)
        @test reduce(union, (sets[g] for g in cg); init=Set{Int}()) == multi
        @test all(g -> length(unique(ctry.(gr.units[g]))) == 1, cg)
    end
    # the former country groups of two or more units are the country-level groups
    old = Set(Set(g) for c in D.ref_country_groups(P, ix) for g in c if length(g) >= 2)
    @test old == Set(sets[g] for g in eachindex(sets) if gr.level[g] == 3)
    # bucket widths: the smallest power of two at or above the size
    @test all(g -> gr.bucket[g] == 2^ceil(Int, log2(length(gr.units[g]))) && length(gr.units[g]) <= gr.bucket[g] < 2 * length(gr.units[g]), eachindex(sets))
    @test all(g -> length(unique(gr.nodes[g])) == length(gr.units[g]), eachindex(sets))
    return Dict(U => sum(gr.bucket[g] for g in eachindex(sets) if gr.bucket[g] == U) / sum(length(gr.units[g]) for g in eachindex(sets) if gr.bucket[g] == U)
                for U in gr.buckets)
end

"""
The thinning and the rounds of the aggregate families of the lengths `Ls` on topology tp: site counts
against the budget, every draw conflict-free with the site count and the fixed shape. Returns a
summary line per length.
"""
function check_rounds(tp, M, Ls, lin; ndraw=3)
    gr = tp.ctx.groups
    ρ = tp.ctx.group_budget
    out = String[]
    short, nall = Ref(0), Ref(0)
    for L in Ls
        nb = D.min_blocks(tp.T, L)
        ns = [D.group_sites(gr, U, nb, ρ) for U in gr.buckets]
        slots = sum(ns .* gr.buckets)
        @test all(>=(1), ns)
        @test all(i -> ns[i] <= count(==(gr.buckets[i]), gr.bucket) * nb, eachindex(ns))
        # Σ_U n_U U = ρ S nb up to the rounding of each n_U (and the floor of one site)
        @test abs(slots - ρ * gr.nunits * nb) <= sum(max.(gr.buckets .÷ 2, gr.buckets .* (ns .== 1))) + 1
        rr = Int[]
        for (i, U) in enumerate(gr.buckets)
            f = D.blkgsym(L, U, lin)
            for d in 1:ndraw
                rs = D.family_rounds(Val(f), tp, M, D.tclasses(tp.T), MersenneTwister(100L + 10U + d))
                R, B = tp.ctx.gshape[(L, U)]
                @test length(rs) == R && all(r -> length(r) <= B, rs)
                ng = sum(length, rs)                                            # the draw places the family's sites (the greedy
                @test ns[i] - cld(ns[i], 100) <= ng <= ns[i]                    # packing may rarely miss one: a host choice)
                short[] += ns[i] - ng; nall[] += ns[i]
                @test all(s -> length(s[1]) <= U && D.size_bucket(length(s[1])) == U, (s for r in rs for s in r))
                ht = D.host_table(f, tp, rs)
                @test D.check_conflicts(f, ht)[1]
                d == 1 && push!(rr, R)
            end
        end
        push!(out, @sprintf("L=%d: sites %s (padded unit-blocks %.2f × S·n_blocks), rounds %s", L, string(ns), slots / (gr.nunits * nb), string(rr)))
    end
    push!(out, "sites missed by the packing in $ndraw draws per family: $(short[]) of $(nall[])")
    return out
end

# ------------------------------------------------------------------------------------------------
# 2., 3. exactness and the regression against the former sites
# ------------------------------------------------------------------------------------------------

"The exactness checks of the sites of the device table tab (one round) of family f; worst values into ws."
function check_exact!(ws, f, tab, S, st, M, cp, sp, k; tvals, draw::Bool)
    vf = Val(f)
    K = D.nroots(vf)
    β = k.β
    C, B = size(st.θ, 1), size(tab.on, 1)
    wmax!(key, x) = (ws[key] = max(get(ws, key, 0.0), x))
    tb, aux = D.build(vf, st, cp, sp, tab, 1, k)
    op0, _ = op_of(M, S, st)
    for b in 1:B, (j, tv) in enumerate(tvals)
        t = zeros(C, B, 1)
        t[:, b, 1] .= tv .* (1.0 .+ 0.1 .* (1:C))                       # a different t per chain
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
    nch = max(1, floor(Int, 2e7 / (C * B * max(1, ncolumns(tb)))))
    Vp = zeros(C, B, n); dev = 0.0
    for r in Iterators.partition(1:n, nch)
        Vp[:, :, r] .= D.eval_terms(tb, k, pe[:, :, r]; sec=false)[1]
    end
    for r in Iterators.partition(1:n-1, nch)
        pa, pb = pe[:, :, r], pe[:, :, r .+ 1]
        cm = D.eval_terms(tb, k, 0.5 .* (pa .+ pb); sec=false)[1]
        d = abs.(cm .- 0.5 .* (Vp[:, :, r] .+ Vp[:, :, r .+ 1])) .- 1e-9 .* (abs.(Vp[:, :, r]) .+ abs.(Vp[:, :, r .+ 1]))
        dev = max(dev, maximum(ifelse.((pb .> pa) .& .!over, d, 0.0); init=0.0))     # not at sites held by the root guard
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
            dt = maximum(abs.(td .- tj)[okd] ./ max.(1.0, abs.(tj[okd])); init=0.0)
            wmax!(:forms, dt)
            @test dt <= 1e-9
        end
        for I in findall(ok)
            c, b = I[1], I[2]
            e1, e2 = cdf_check_rays(pe[c, b, :], Vp[c, b, :], tj[I], U1[I], U2[I])
            wmax!(:cdf, e1); wmax!(:u1, e2)
            @test e1 <= 1e-8 && e2 <= 1e-8
        end
    end
    ws[:dense] = dense
    ws[:drawsites] = B
    return nothing
end

"""
The former country groups of two or more units in the new family of their bucket against the former
sites (padded to the largest country, `:refsblkg{L}`): potentials, Jacobians, draws with the same
uniforms, and the committed states.
"""
function check_regression!(ws, P, ix, tp, L, lin, st, cp, sp, k)
    wmax!(key, x) = (ws[key] = max(get(ws, key, 0.0), x))
    old = D.ref_country_groups(P, ix)
    D.REF_GROUPS[] = old
    T = tp.T
    C = size(st.θ, 1)
    gs = [g for c in old for g in c if length(g) >= 2]
    np = size(D.profiles(tp, L), 2)
    sites = [(g, 2 + mod(37 * i, T - L - 4), 1 + mod(i, np)) for (i, g) in enumerate(gs)]
    fref = D.refsym(L, lin)
    nsite = 0
    for U in unique(D.size_bucket.(length.(gs)))
        ss = [s for s in sites if D.size_bucket(length(s[1])) == U]
        f = D.blkgsym(L, U, lin)
        tn, to = jtab(f, tp, [ss]), jtab(fref, tp, [ss])
        @test size(to.s, 2) == D.ref_umax(old) && size(tn.s, 2) == U
        tbn, _ = D.build(Val(f), st, cp, sp, tn, 1, k)
        tbo, _ = D.build(Val(fref), st, cp, sp, to, 1, k)
        B = length(ss)
        for tv in (-0.2, -0.03, 0.01, 0.12, 0.35)
            t = fill(tv, C, B, 1) .* reshape(1.0 .+ 0.05 .* (1:B), 1, B, 1)
            Vn, Vo = D.eval_terms(tbn, k, t)[1], D.eval_terms(tbo, k, t)[1]
            wmax!(:reg_V, maximum(abs.(Vn .- Vo) ./ (1.0 .+ abs.(Vo))))
            @test all(abs.(Vn .- Vo) .<= 1e-9 .* (1.0 .+ abs.(Vo)))
            wmax!(:reg_jac, maximum(abs.(D.logjac(tbn, t) .- D.logjac(tbo, t))))
            @test maximum(abs.(D.logjac(tbn, t) .- D.logjac(tbo, t))) <= 1e-9
        end
        for j in 1:4
            u = reshape(weyl(C * B * 3, 300j), C, B, 3)
            stn, tn_, _ = D.do_round(Val(f), st, cp, sp, k, tn, 1, u)
            sto, to_, _ = D.do_round(Val(fref), st, cp, sp, k, to, 1, u)
            wmax!(:reg_t, maximum(abs.(tn_ .- to_) ./ max.(1.0, abs.(to_))))
            @test all(abs.(tn_ .- to_) .<= 1e-9 .* max.(1.0, abs.(to_)))
            for fld in (:ω, :uc, :e, :r)
                a, b = getfield(stn, fld), getfield(sto, fld)
                wmax!(:reg_state, maximum(abs.(a .- b); init=0.0) / max(1.0, maximum(abs.(b); init=0.0)))
                @test maximum(abs.(a .- b); init=0.0) <= 1e-9 * max(1.0, maximum(abs.(b); init=0.0))
            end
        end
        nsite += B
    end
    return nsite
end

# ------------------------------------------------------------------------------------------------
# the set-ups
# ------------------------------------------------------------------------------------------------

function sblkg_case(name; tracking_model::Bool, H::Int=24, data=nothing, nodes=40, C=3, Ls=D.BLOCK_LENGTHS, draw=(2, 8, 32),
                    exact_lengths=(2, 8, 32), compile::Bool=true)
    for L in D.BLOCK_LENGTHS                     # profiles: the plateau and two shapes with zero ends
        D.set_profiles!(L, hcat([vcat(0.0, rand(MersenneTwister(L + j), L - 1) .- 0.3, 0.0) for j in 1:2]...))
    end
    kw = data === nothing ? (;) : (; data=joinpath(@__DIR__, "..", "..", "data", "processed", data))
    P, M, ix, S, ss = setup40(; C=C, losses=tracking_model, link_losses=tracking_model, levels=[(10, H), (nodes, H)], kw...)
    lin = tracking_model
    gr = D.block_groups(P, ix)
    cls = zeros(C, M.T * M.N)
    for c in 1:C; cls[c, :] .= vec(permutedims(Float64.(S.dnet[c, :, :] .< 0))); end
    tp = D.topo(M; ctx=D.sched_ctx(; sources=(groups=gr,)))
    sp, cp, k, st = D.static_params(M), D.chain_params(M, S; cls=cls), D.consts(M, P.βv), D.flat_state(M, S)
    if lin                                        # learned response coefficients: random per unit
        rng = MersenneTwister(4)
        sp.β1 .= 0.1 .+ 0.8 .* rand(rng, length(sp.β1)); sp.β2 .= 0.1 .+ 0.8 .* rand(rng, length(sp.β2))
    end
    println("$name: T = $(M.T), N = $(M.N), S = $(gr.nunits) storage units, $(length(gr.units)) groups; buckets ", gr.buckets,
            " with ", [count(==(U), gr.bucket) for U in gr.buckets], " groups; levels (top, between countries, country, inside) ",
            [count(==(l), gr.level) for l in 1:4])
    @testset "$name" begin
        # 1. the group tables and the rounds
        if "tables" in PARTS
            waste = check_tree(P, ix, gr)
            println("  padding per bucket (Σ widths / Σ sizes): ", join([@sprintf("%d: %.2f", U, waste[U]) for U in gr.buckets], ", "))
            for line in check_rounds(tp, M, Ls, lin)
                println("  ", line)
            end
        end
        # 2. exactness: the first NS sites of round 1 of every bucket, at the lengths exact_lengths
        for L in exact_lengths, U in gr.buckets
            "exact" in PARTS || break
            f = D.blkgsym(L, U, lin)
            rs = D.family_rounds(Val(f), tp, M, D.tclasses(M.T), MersenneTwister(7L + U))
            sites = rs[1][1:min(NS, end)]
            tab = dtab(f, tp, sites)
            ws = Dict{Symbol,Float64}()
            t0 = time()
            check_exact!(ws, f, tab, S, st, M, cp, sp, k; tvals=(-0.25, -0.04, 0.015, 0.1, 0.3), draw=L in draw)
            @printf("  %-12s %d sites (U = %s): |ΔC_site − ΔC_global| ≤ %.1e € (%.1e of the operation cost; cache %.1e MW); at s(t): kinks differ %d, shifted potential %.1e, log J + log J' %.1e, return %.1e; %s (%.0f s)\n",
                    f, length(sites), string(length.(first.(sites))), get(ws, :global, 0.0), get(ws, :globalop, 0.0), get(ws, :cache, 0.0),
                    Int(get(ws, :kinkdiff, 0.0)), get(ws, :shift, 0.0), get(ws, :jac, 0.0), get(ws, :back, 0.0),
                    get(ws, :skip, 0.0) > 0 ? "draw not checked (one site above the evaluation budget)" : L in draw ? @sprintf("draw (%d sites): inverse CDF %.1e (u1 outside %.1e), nonlinearity %.1e, %s, guarded %d of %d",
                                         Int(ws[:drawsites]), get(ws, :cdf, 0.0), get(ws, :u1, 0.0), get(ws, :nonlin, 0.0),
                                         ws[:dense] > 0 ? @sprintf("dense − slope-jump %.1e", get(ws, :forms, 0.0)) : "dense form above the element budget",
                                         Int(get(ws, :guard, 0.0)), Int(get(ws, :ndraw, 0.0))) : "draw not checked at this length", time() - t0)
            flush(stdout)
        end
        # 3. the former country sites
        for L in exact_lengths
            "former" in PARTS || break
            ws = Dict{Symbol,Float64}()
            n = check_regression!(ws, P, ix, tp, L, lin, st, cp, sp, k)
            @printf("  former country sites, L = %d: %d sites (padded %d → their bucket): potential %.1e, log J %.1e, drawn t %.1e, state %.1e\n",
                    L, n, D.ref_umax(D.REF_GROUPS[]), get(ws, :reg_V, 0.0), get(ws, :reg_jac, 0.0), get(ws, :reg_t, 0.0), get(ws, :reg_state, 0.0))
        end
        # the plan and its redraws (two families: the smallest and the largest bucket)
        fams = (D.blkgsym(2, first(gr.buckets), lin), D.blkgsym(8, last(gr.buckets), lin))
        "plan" in PARTS && let
        pl = D.plan(M, S, P.βv; families=fams, cls=cls, sources=(groups=gr,), rng=MersenneTwister(11))
        mv = D.moves_per_sweep(pl)
        for f in pl.fams
            L, U, _ = D.blkinfo(f)
            n = D.group_sites(gr, U, D.min_blocks(M.T, L), pl.tp.ctx.group_budget)
            @test n - cld(n, 100) <= mv[f] <= n
            @test D.check_conflicts(f, pl.host[f])[1]
        end
        rd1, drop1, h1 = D.redraw_tables(pl, M, MersenneTwister(1))
        rd2, _, h2 = D.redraw_tables(pl, M, MersenneTwister(2))
        rd1b, _, _ = D.redraw_tables(pl, M, MersenneTwister(1))
        @test Set(keys(rd1)) == Set(pl.fams) && drop1 == 0
        for f in keys(rd1)
            @test all(size(getfield(rd1[f], x)) == size(getfield(pl.dev[f], x)) for x in keys(rd1[f]) if getfield(rd1[f], x) isa AbstractArray)
            @test D.check_conflicts(f, h1[f])[1] && D.check_conflicts(f, h2[f])[1]
            @test any(getfield(rd1[f], x) != getfield(rd2[f], x) for x in keys(rd1[f]))
            @test all(getfield(rd1[f], x) == getfield(rd1b[f], x) for x in keys(rd1[f]))
            @test abs(Int(sum(rd1[f].on)) - mv[f]) <= cld(mv[f], 100)
        end
        println("  plan ", pl.fams, ": moves per sweep ", mv, ", shapes ", [size(pl.host[f].on) for f in pl.fams], "; redraws: same shapes, dropped $drop1")
        end
        # 4. compiled = arrays
        if DEV_RE && compile && "compiled" in PARTS
            fc = vcat([D.blkgsym(2, U, lin) for U in gr.buckets], [D.blkgsym(last(D.BLOCK_LENGTHS), last(gr.buckets), lin)])
            for f in fc
                L, U, _ = D.blkinfo(f)
                rs = D.family_rounds(Val(f), tp, M, D.tclasses(M.T), MersenneTwister(5))
                rr = rs[1:min(2, end)]
                tabs = NamedTuple{(f,)}((jtab(f, tp, rr),))
                Bc, Rc = size(tabs[f].on)
                Uc = NamedTuple{(f,)}((reshape(weyl(C * Bc * 3 * Rc, 5), C, Bc, 3, Rc),))
                g0 = D.guard_zeros(C, 1)
                stJ, gJ = D.run_rounds_g(st, g0, cp, sp, k, tabs, 1, nothing, Uc, Val((f,)))
                runU(st, g, cp, sp, k, tabs, U) = D.run_rounds_g(st, g, cp, sp, k, tabs, 1, nothing, U, Val((f,)))
                args = (to_rarray(st), to_rarray(g0), to_rarray(cp), to_rarray(sp), to_rarray(k), to_rarray(tabs), to_rarray(Uc))
                tc = @elapsed fcmp = Reactant.@compile runU(args...)
                o, gR = fcmp(args...)
                worst = 0.0
                for fld in (:θ, :ω, :uc, :e, :u, :r)
                    a, b = Array(getfield(o, fld)), getfield(stJ, fld)
                    worst = max(worst, maximum(abs.(a .- b)) / max(maximum(abs.(b)), 1.0))
                end
                moved = count(stJ.e .!= st.e)
                @printf("  %-12s compiled (%d rounds × %d sites, U = %d): compile %.0f s, max relative |reactant − julia| %.1e (%d instants moved); guards arrays %s, compiled %s\n",
                        f, Rc, Bc, U, tc, worst, moved, string(Int.(vec(sum(gJ; dims=(1, 2))))), string(Int.(vec(sum(Array(gR); dims=(1, 2))))))
                @test worst <= 1e-10
                @test Array(gR) == gJ
                flush(stdout)
                GC.gc()
            end
        end
    end
    GC.gc()
    return nothing
end

const SETUPS = split(get(ENV, "SETUPS", "b24,a24"), ",")
"b24" in SETUPS && sblkg_case("B (no losses), 40 × 24 h"; tracking_model=false, H=24)
"b6" in SETUPS && sblkg_case("B (no losses), 40 × 6 h"; tracking_model=false, H=6, compile=false)
"a24" in SETUPS && sblkg_case("A (all terms), 40 × 24 h"; tracking_model=true, H=24)
"n76" in SETUPS && sblkg_case("B (no losses), 76 × 24 h"; tracking_model=false, H=24, data="model76.h5", nodes=76, compile=false)
"n256" in SETUPS && sblkg_case("B (no losses), 256 × 24 h"; tracking_model=false, H=24, data="model256.h5", nodes=256, C=2, Ls=(2, 4, 32),
                               draw=(2,), exact_lengths=(2, 4), compile=false)
