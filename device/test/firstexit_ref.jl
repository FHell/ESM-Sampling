# The full-cycle sites of the long storage moves as they were before the first-exit region (every
# step of the cycle a SoC column and a balance slot): reference potentials for the equivalence check
# of test_firstexit.jl (on R the two potentials agree). Test-only code, included into ESMDevice by
# that test (`Base.include(D, …)`); not a production path. Builders only (no commits).

function ref_slong_cols(tp::Topo, site)
    T = tp.T
    s, a, L = site
    n = tp.snode[s]
    G = gmax(tp)
    steps = slong_steps(T, a, L)
    raised(τ) = L == T || mod(τ - a - 1, T) < L
    gq, gcm, gc, gc1 = gencols(tp, n, steps[1], G)
    _, gcmb, gcb, gc1b = gencols(tp, n, steps[2], G)
    return (s=s, ce0=[colτ(T, τ, s) for τ in steps], ce1=[colτ(T, τ + 1, s) for τ in steps],
            wa=[Float64(raised(τ)) for τ in steps], wb=[Float64(raised(mod1(τ + 1, T))) for τ in steps],
            cr=[colτ(T, τ, n) for τ in steps], gq=vcat(gq, gq), gcm=vcat(gcm, gcmb), gc=vcat(gc, gcb), gc1=vcat(gc1, gc1b),
            cc=[colτ(T, steps[1], n), colτ(T, steps[2], n)])
end

function ref_slevel_cols(tp::Topo, site)
    T = tp.T
    s = site[1]
    n = tp.snode[s]
    return (s=s, ce0=[colτ(T, τ, s) for τ in 1:T], ce1=[colτ(T, τ + 1, s) for τ in 1:T], cr=[colτ(T, τ, n) for τ in 1:T])
end

function ref_build_slong(st, cp, sp, tab, r, k, ::Val{lin}, fam::Symbol) where {lin}
    on = m3(tab.on[:, r])
    s = tab.s[:, r]
    κs = g3(cp.ks, s) .* s3(sp.sh, s) ./ k.Δt
    okm = (on .> 0.0) .& (κs .>= k.κmin)
    z = 0.0 .* κs
    z4 = c4(z)
    m4 = c4(ifelse.(okm, 1.0, 0.0))
    T = size(tab.ce0, 2)
    wa, wb = M4(tab.wa[:, :, r]) .* m4, M4(tab.wb[:, :, r]) .* m4
    rep(x) = c4(x) .+ zeros(1, 1, 1, T)                          # a broadcast: a splat of T arguments takes minutes to trace
    soc = ssoc(z4, T; e0=G4(st.e, tab.ce0[:, :, r]), ae=wa, e10=G4(st.e, tab.ce1[:, :, r]), ae1=wb,
               k=rep(g3(cp.ks, s)), w=rep(g3(cp.ws, s)), h=rep(s3(sp.sh, s)), ηin=rep(s3(sp.sηin, s)), ηout=rep(s3(sp.sηout, s)),
               qt=rep(s3(sp.sqt, s)), mc=rep(s3(sp.smc, s)), slot=collect(1:T))
    r0 = G4(st.r, tab.cr[:, :, r])
    comp = c4(okm)
    κs4 = c4(κs)
    dg = ifelse.(comp, cat(κs4, .-κs4; dims=4), 0.0)          # +κs at step a, −κs at step b
    q = tab.gq[:, :, r]
    G = size(q, 2) ÷ 2
    gc, gcm, gc1 = tab.gc[:, :, r], tab.gcm[:, :, r], tab.gc1[:, :, r]
    gon = M4(tab.gon[:, :, r]) .> 0.0
    κ = G4(cp.κg, q)
    sl = slotmap(G, 2)
    if !lin
        ω = G4(st.ω, gc)
        v = gon .& (absd.(κ) .>= k.κmin)
        sq = (k=soc.k[:, :, :, 1:2], h=soc.h[:, :, :, 1:2], ηin=soc.ηin[:, :, :, 1:2], ηout=soc.ηout[:, :, :, 1:2], qt=soc.qt[:, :, :, 1:2],
              e0=soc.e0[:, :, :, 1:2], e10=soc.e10[:, :, :, 1:2])
        d = prorata4(κ, ω, v, r0[:, :, :, 1:2], dg, 2; qadj=soc_qadj4(k.Δt, sq.k, sq.h, sq.ηin, sq.ηout, sq.qt, sq.e0, sq.e10))
        kk = skinks(z4; Q=d.Q, g=ifelse.(d.act, dg, 0.0), P=d.P, e=d.e, nm=d.nm, on=ifelse.(d.act, 1.0, 0.0))
        x = ifelse.(d.act[:, :, :, sl] .& v, ω ./ ifelse.(d.act[:, :, :, sl], d.P[:, :, :, sl], 1.0), 0.0)
        gen = gen4(st, cp, sp, z4, q, gc, sl; ak=x, kid=sl)
    else
        β = βof4(cp, sp, q, G4(cp.cls, tab.cc[:, :, r])[:, :, :, sl])
        dgc = dg[:, :, :, sl]
        v = gon .& (absd.(κ) .>= k.κmin) .& (β .!= 0.0) .& (dgc .!= 0.0)
        x = ifelse.(v, β .* dgc ./ ifelse.(v, κ, 1.0), 0.0)
        kk = nothing
        gen = gen4(st, cp, sp, z4, q, gc, sl; a=x)
    end
    uj = [j for j in 1:2G if ucon(tab, j)]
    uc, ucq = nothing, nothing
    if !isempty(uj)
        ucq = ucflags(sp, q, uj, gon)
        xu = x[:, :, :, uj]; ku = sl[uj]
        # the commitment follows at the end steps: terms of the end step (y, u moving) and of the step before (u1 moving)
        sets = [(cy=gc[:, uj], y=xu, ky=ku, cu=gc[:, uj], u=xu .* ucq, ku=ku, cu1=gc1[:, uj], u1=nothing, ku1=nothing),
                (cy=gcm[:, uj], y=nothing, ky=nothing, cu=gcm[:, uj], u=nothing, ku=nothing, cu1=gc[:, uj], u1=xu .* ucq, ku1=ku)]
        uc = uc4s(st, cp, sp, z4, q[:, uj], ucq, sets, !lin)
    end
    tb = TermBatchS(z; gen=gen, uc=uc, soc=soc, kk=kk, r0=r0)
    return tb, (wa, x, ucq, uj, G, lin, m4)
end

function ref_build_slevel(st, cp, sp, tab, r, k)
    on = m3(tab.on[:, r])
    s = tab.s[:, r]
    κs = g3(cp.ks, s) .* s3(sp.sh, s) ./ k.Δt
    okm = (on .> 0.0) .& (κs .>= k.κmin)
    z = 0.0 .* κs
    z4 = c4(z)
    m4 = c4(ifelse.(okm, 1.0, 0.0))
    T = size(tab.ce0, 2)
    rep(x) = c4(x) .+ zeros(1, 1, 1, T)                          # a broadcast: a splat of T arguments takes minutes to trace
    w = m4 .+ zeros(1, 1, 1, T)                                  # every instant raised (0 on a masked site)
    soc = ssoc(z4, T; e0=G4(st.e, tab.ce0[:, :, r]), ae=w, e10=G4(st.e, tab.ce1[:, :, r]), ae1=w,
               k=rep(g3(cp.ks, s)), w=rep(g3(cp.ws, s)), h=rep(s3(sp.sh, s)), ηin=rep(s3(sp.sηin, s)), ηout=rep(s3(sp.sηout, s)),
               qt=rep(s3(sp.sqt, s)), mc=rep(s3(sp.smc, s)), slot=collect(1:T))
    tb = TermBatchS(z; soc=soc, r0=G4(st.r, tab.cr[:, :, r]))
    return tb, (w, m4)
end

function ref_sx_cols(fam::Symbol, tp::Topo, site)
    T = tp.T
    G = gmax(tp)
    long, same = SX_FAMILIES[fam]
    Ns, Dm = sx_ns(fam, tp), sparse_dm(tp)
    a, L, (sA, sB, nodes, d, gl) = site
    steps = long ? slong_steps(T, a, L) : [mod1(a, T), mod1(a + 1, T)]
    Tn = length(steps)
    raised(τ) = mod(τ - a - 1, T) < L
    dof = Dict(n => d[j] for (j, n) in enumerate(nodes))
    lnv, cfv, ddv = zeros(Int, 2Ns * Dm), zeros(Int, 2Ns * Dm), zeros(Ns * Dm)
    for (s, τ) in enumerate(steps[1:2]), (j, n) in enumerate(nodes)
        q = 0
        for e in tp.nodelines[n]
            far = tp.ebus0[e] == n ? tp.ebus1[e] : tp.ebus0[e]
            Δ = get(dof, n, 0.0) - get(dof, far, 0.0)
            Δ == 0.0 && continue
            q += 1
            q <= Dm || error("storage pair: more moving lines at node $n than $Dm")
            o = ((s - 1) * Ns + j - 1) * Dm + q
            lnv[o], cfv[o] = e, colτ(T, τ, far)
            s == 1 && (ddv[(j-1)*Dm+q] = Δ)
        end
    end
    gcs = [gencols(tp, n, τ, G) for τ in steps[1:2] for n in vcat(nodes, fill(0, Ns - length(nodes)))]
    nA, nB = tp.snode[sA], tp.snode[sB]
    # the build's float: the site lists mix host Float64 values with the build's literals (Float32 build:
    # Vector{AbstractFloat}, which Reactant cannot upload)
    padf(v) = vcat(FT.(v), zeros(FT, Ns - length(v)))
    return (sA=sA, sB=sB, cθ=vcat(padv([colτ(T, steps[1], n) for n in nodes], Ns), padv([colτ(T, steps[2], n) for n in nodes], Ns)),
            dv=padf(d), gv=padf(gl), ln=lnv, cf=cfv, dd=ddv,
            gq=reduce(vcat, [c[1] for c in gcs]), gcm=reduce(vcat, [c[2] for c in gcs]), gc=reduce(vcat, [c[3] for c in gcs]),
            gc1=reduce(vcat, [c[4] for c in gcs]),
            ceA0=[colτ(T, τ, sA) for τ in steps], ceA1=[colτ(T, τ + 1, sA) for τ in steps],
            ceB0=[colτ(T, τ, sB) for τ in steps], ceB1=[colτ(T, τ + 1, sB) for τ in steps],
            wa=[Float64(raised(τ)) for τ in steps], wb=[Float64(raised(mod1(τ + 1, T))) for τ in steps],
            crA=[colτ(T, τ, nA) for τ in steps], crB=[colτ(T, τ, nB) for τ in steps],
            criA=[colτ(T, τ, nA) for τ in steps[3:end]], criB=same ? Int[] : [colτ(T, τ, nB) for τ in steps[3:end]],
            cew=vcat([raised(τ) ? colτ(T, τ, sA) : 0 for τ in steps], [raised(τ) ? colτ(T, τ, sB) : 0 for τ in steps]))
end

function ref_build_sx(st, cp, sp, tab, r, k, ::Val{long}, ::Val{same}, fam::Symbol) where {long,same}
    on = m3(tab.on[:, r])
    sA, sB = tab.sA[:, r], tab.sB[:, r]
    EA = g3(cp.ks, sA) .* s3(sp.sh, sA)
    EB = g3(cp.ks, sB) .* s3(sp.sh, sB)
    κA = EA ./ k.Δt
    okm = (on .> 0.0) .& (κA .>= k.κmin) .& (EB ./ k.Δt .>= k.κmin)
    z = 0.0 .* κA
    z4 = c4(z)
    m4 = c4(ifelse.(okm, 1.0, 0.0))
    ρ = c4(ifelse.(okm, EA ./ ifelse.(okm, EB, 1.0), 0.0))
    Ns = size(tab.cθ, 2) ÷ 2
    Dm = size(tab.dd, 2) ÷ Ns
    Tn = size(tab.ceA0, 2)
    G = size(tab.gq, 2) ÷ (2Ns)
    c4A = c4(κA)
    cs = (-c4A .* m4, c4A .* m4)                              # nominal change per unit t at A: step a, step b
    # SoC terms of both units at every column step (end steps a, b first)
    wa, wb = M4(tab.wa[:, :, r]) .* m4, M4(tab.wb[:, :, r]) .* m4
    rep(x) = c4(x) .+ zeros(1, 1, 1, Tn)                         # a broadcast, not a splat of Tn arguments (trace time)
    par(f) = cat(rep(f(sA)), rep(f(sB)); dims=4)
    slA = vcat(1, Ns + 1, 2Ns .+ (1:Tn-2))
    slB = same ? slA : vcat(2, Ns + 2, 2Ns + Tn - 2 .+ (1:Tn-2))
    soc = ssoc(z4, 2Tn; e0=cat(G4(st.e, tab.ceA0[:, :, r]), G4(st.e, tab.ceB0[:, :, r]); dims=4), ae=cat(wa, .-ρ .* wa; dims=4),
               e10=cat(G4(st.e, tab.ceA1[:, :, r]), G4(st.e, tab.ceB1[:, :, r]); dims=4), ae1=cat(wb, .-ρ .* wb; dims=4),
               k=par(s -> g3(cp.ks, s)), w=par(s -> g3(cp.ws, s)), h=par(s -> s3(sp.sh, s)), ηin=par(s -> s3(sp.sηin, s)),
               ηout=par(s -> s3(sp.sηout, s)), qt=par(s -> s3(sp.sqt, s)), mc=par(s -> s3(sp.smc, s)), slot=vcat(slA, slB))
    cθ = tab.cθ[:, :, r]
    rint = Tn > 2 ? (same ? G4(st.r, tab.crA[:, 3:Tn, r]) : cat(G4(st.r, tab.crA[:, 3:Tn, r]), G4(st.r, tab.crB[:, 3:Tn, r]); dims=4)) : nothing
    rend = G4(st.r, cθ)
    r0 = rint === nothing ? rend : cat(rend, rint; dims=4)
    # flows: the ball template times the nominal change, at both end steps
    θ = G4(st.θ, cθ)
    dv = M4(tab.dv[:, :, r])
    d = cat(dv .* cs[1], dv .* cs[2]; dims=4)                  # (C, B, 1, 2Ns)
    ln = tab.ln[:, :, r]
    near = slotmap(Dm, 2Ns)
    bl = S4(sp.lb, ln)
    dd = M4(tab.dd[:, :, r])
    line = sline(z4; f0=bl .* (θ[:, :, :, near] .- G4(st.θ, tab.cf[:, :, r])), df=bl .* cat(dd .* cs[1], dd .* cs[2]; dims=4),
                 s=S4(sp.ls, ln), α=S4(sp.lα, ln), near=near, far=zeros(Int, 2Ns * Dm), wc=fill(0.5, 2Ns * Dm))
    # requirement changes per (step, slot): leak, and the expected losses at A's and B's nodes
    λA, λB = sx_lambda(sp, sA), sx_lambda(sp, sB)
    e1(j) = reshape(Float64.((1:Ns) .== j), 1, 1, 1, Ns)
    gl = M4(tab.gv[:, :, r]) .+ (same ? (λA .- λB) .* e1(1) : λA .* e1(1) .- λB .* e1(2))
    gm = cat(gl .* cs[1], gl .* cs[2]; dims=4)
    # their requirement shifts (`sx_qloss`) from the units' SoC terms at the end steps
    function qloss(u, sidx, lam)                               # unit u's column of end step sidx
        c = (u - 1) * Tn + sidx
        kk_, h_, ηi, ηo, qt, e0, e1_ = (soc.k[:, :, :, c:c], soc.h[:, :, :, c:c], soc.ηin[:, :, :, c:c], soc.ηout[:, :, :, c:c],
                                         soc.qt[:, :, :, c:c], soc.e0[:, :, :, c:c], soc.e10[:, :, :, c:c])
        return .-soc_j.(soc_d.(k.Δt, e0, e1_, h_, qt), kk_, ηi, ηo) .+ (1.0 .- lam) .* kk_ .* h_ .* (e1_ .- e0) ./ k.Δt
    end
    zq = 0.0 .* z4 .* zeros(1, 1, 1, Ns)
    qa = [same ? (qloss(1, s, λA) .+ qloss(2, s, λB)) .* e1(1) .+ zq : qloss(1, s, λA) .* e1(1) .+ qloss(2, s, λB) .* e1(2) .+ zq for s in 1:2]
    qadj = cat(qa...; dims=4)
    q = tab.gq[:, :, r]
    gc, gcm, gc1 = tab.gc[:, :, r], tab.gcm[:, :, r], tab.gc1[:, :, r]
    gon = M4(tab.gon[:, :, r]) .> 0.0
    κ = G4(cp.κg, q)
    sl = slotmap(G, 2Ns)
    ω = G4(st.ω, gc)
    v = gon .& (absd.(κ) .>= k.κmin)
    dq = prorata4(κ, ω, v, rend, gm, 2Ns; qadj=qadj)
    kk = skinks(z4; Q=dq.Q, g=ifelse.(dq.act, gm, 0.0), P=dq.P, e=dq.e, nm=dq.nm, on=ifelse.(dq.act, 1.0, 0.0))
    x = ifelse.(dq.act[:, :, :, sl] .& v, ω ./ ifelse.(dq.act[:, :, :, sl], dq.P[:, :, :, sl], 1.0), 0.0)
    gen = gen4(st, cp, sp, z4, q, gc, sl; ak=x, kid=sl)
    nG = Ns * G
    uj = [j for j in 1:2nG if ucon(tab, j)]
    uc, ucq = nothing, nothing
    if !isempty(uj)
        ucq = ucflags(sp, q, uj, gon)
        xu, ku = x[:, :, :, uj], sl[uj]
        if long                                                # the commitment follows at both end steps
            sets = [(cy=gc[:, uj], y=xu, ky=ku, cu=gc[:, uj], u=xu .* ucq, ku=ku, cu1=gc1[:, uj], u1=nothing, ku1=nothing),
                    (cy=gcm[:, uj], y=nothing, ky=nothing, cu=gcm[:, uj], u=nothing, ku=nothing, cu1=gc[:, uj], u1=xu .* ucq, ku1=ku)]
            uc = uc4s(st, cp, sp, z4, q[:, uj], ucq, sets, true)
        else                                                   # at τ only: the step τ−1 columns move y, the step τ ones u
            j1 = [j for j in uj if j <= nG]; j2 = [j for j in uj if j > nG]
            parts = Any[]
            if !isempty(j1)                                    # term of step τ−1: y moves (kink at τ−1), u_τ follows step τ's columns
                q1 = ucflags(sp, q, j1, gon)
                push!(parts, uc4s(st, cp, sp, z4, q[:, j1], q1,
                                  [(cy=gcm[:, j1 .+ nG], y=x[:, :, :, j1], ky=sl[j1], cu=gcm[:, j1 .+ nG], u=nothing, ku=nothing,
                                    cu1=gc[:, j1 .+ nG], u1=x[:, :, :, j1 .+ nG] .* q1, ku1=sl[j1 .+ nG])], true))
            end
            if !isempty(j2)                                    # term of step τ: y and u move (kink at τ)
                q2 = ucflags(sp, q, j2, gon)
                push!(parts, uc4s(st, cp, sp, z4, q[:, j2], q2,
                                  [(cy=gc[:, j2], y=x[:, :, :, j2], ky=sl[j2], cu=gc[:, j2], u=x[:, :, :, j2] .* q2, ku=sl[j2],
                                    cu1=gc1[:, j2], u1=nothing, ku1=nothing)], true))
            end
            uc = uc_concat(parts)
            uj = j2; ucq = isempty(j2) ? nothing : ucflags(sp, q, j2, gon)
            isempty(j2) && (uj = Int[])
        end
    end
    tb = TermBatchS(z; gen=gen, uc=uc, line=line, soc=soc, kk=kk, r0=r0)
    return tb, (wa, ρ, d, x, ucq, uj, G, Ns, Tn, same, m4)
end


"Host table of `sites` (one round) built with the reference columns `colsf` (as `host_table`)."
function ref_host_table(colsf, tp::Topo, sites)
    proto = colsf(tp, first(sites))
    B = length(sites)
    tab = Dict{Symbol,Array}()
    for (nm, v) in pairs(proto)
        tab[nm] = v isa Vector ? zeros(eltype(v), B, length(v), 1) : zeros(typeof(v), B, 1)
    end
    for (b, site) in enumerate(sites), (nm, v) in pairs(colsf(tp, site))
        v isa Vector ? (tab[nm][b, :, 1] .= v) : (tab[nm][b, 1] = v)
    end
    return merge(NamedTuple{Tuple(keys(proto))}(Tuple(tab[k] for k in keys(proto))), (on=ones(B, 1),))
end

"Reference term batch of family f for the sites of one round (the plan's static data)."
function ref_tb(pl, f::Symbol, sites, st=pl.st)
    long = f in (:slong, :slongL)
    colsf = long ? ref_slong_cols : f == :slevel ? ref_slevel_cols : (tp, s) -> ref_sx_cols(f, tp, s)
    dt = device_table(f, ref_host_table(colsf, pl.tp, sites), pl.tp; meta=pl.meta[f])
    f == :slong && return ref_build_slong(st, pl.cp, pl.sp, dt, 1, pl.k, Val(false), f)[1]
    f == :slongL && return ref_build_slong(st, pl.cp, pl.sp, dt, 1, pl.k, Val(true), f)[1]
    f == :slevel && return ref_build_slevel(st, pl.cp, pl.sp, dt, 1, pl.k)[1]
    lg, same = SX_FAMILIES[f]
    return ref_build_sx(st, pl.cp, pl.sp, dt, 1, pl.k, Val(lg), Val(same), f)[1]
end
