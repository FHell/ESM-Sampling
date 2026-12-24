# E57 (docs/barrier_test.md, "The score near the optimum"): noise of the score in use against the own-line score on the last states of H11 fixed40.
#   nice -n 19 julia --project=device -t 4 device/scripts/score_noise.jl check|run|law      (from the repository root; output results/barrier/e57/)
# The score in use is `cap_score` on plain arrays. The own line of a gas unit at one step is the utilization y of that step: the law is
# (k + κ0) exp(-β C(y)) dy with the device's node cost, vintages and walls; the own-line score is d/dk of the log of its normalizer (closed form).
using ESMSampling, ESMDevice, Printf, Statistics, Random, LinearAlgebra
const ML = ESMSampling
const D = ESMDevice
const HDF5 = ML.HDF5
BLAS.set_num_threads(1)
const RUNS = ["all" => "/p/tmp/hellmann/esm/runs/H11/H11-fixed40_all-2959942_2", "fast" => "/p/tmp/hellmann/esm/runs/H11/H11-fixed40_fast-2959942_1"]
const OUT = "results/barrier/e57"
const SCARCE, LOW = 0.3, 0.05

# ---- the states, by the package's loader (as replica_device_setup, without plan and programs) ----
function load_run(dir, io)
    cfg = ML.load_config(joinpath(dir, "config.toml"))
    cfg.cache_dir = joinpath(OUT, "cache"); cfg.cache_mirror = "/p/tmp/hellmann/esm/cache"
    P, sL, _ = ML.setup(cfg; rng=MersenneTwister(cfg.seed))
    P = ML.with_bias(P, false)
    snapfile = joinpath(dir, "snapshot.h5")
    snap = ML.read_replica_snapshot(snapfile, cfg, P)
    snap.co2 === P.E.co2[] || ML.set_co2_price!(P.E, snap.co2)
    slots = [s for sv in snap.sets for s in sv.reps]
    M, ix = D.pack(P, ML.nlevels(P) - 1)
    S = D.to_device(P, M, ix, slots)
    RP, RS = D.pack_ren(P, M, slots)
    r, parts = D.cost_parts(M, S)
    nch, Mr = length(snap.sets), length(snap.sets[1].reps)
    # cost against the run's own records
    worst = zeros(4)
    rec = HDF5.h5open(snapfile, "r") do f
        [(read(f["chains/$c/trace/op"]), read(f["chains/$c/trace/shed"])) for c in 1:nch]
    end
    n = size(rec[1][1], 2)
    HDF5.h5open(joinpath(dir, "out.h5"), "r") do f
        for c in 1:nch, j in 1:Mr
            b = (c - 1) * Mr + j
            oo, os = read(f["replicas/$c/op"])[j, n], read(f["replicas/$c/shed"])[j, n]
            worst[1] = max(worst[1], abs(parts.op[b] / oo - 1))
            worst[2] = max(worst[2], abs(parts.shed[b] - os) / max(os, 1.0))
            worst[3] = max(worst[3], abs(slots[b].parts.op / oo - 1))
            worst[4] = max(worst[4], abs(rec[c][1][j, n] / oo - 1))
        end
    end
    @printf(io, "%s: snapshot it %d, record %d; opex of chain 1 replica 1: device %.10g, loader state %.10g, record %.10g EUR/a\n",
            basename(dir), snap.it, n, parts.op[1], slots[1].parts.op, rec[1][1][1, n])
    @printf(io, "  largest relative difference over %d states: opex device vs out.h5 %.1e, shed %.1e, opex loader vs out.h5 %.1e, snapshot vs out.h5 %.1e\n",
            nch * Mr, worst...)
    max(worst[1], worst[3]) < 1e-6 && worst[2] < 1e-6 || error("loaded state does not give the recorded cost")
    gas = [q for (q, (g, i)) in enumerate(ix.gidx) if P.E.gens[g].carrier == "gas"]
    gnode = [P.E.gens[ix.gidx[q][1]].bus[ix.gidx[q][2]] for q in gas]
    allunique(gnode) || error("two gas units at a node")
    all(iszero, M.guc[gas]) || error("committable gas units: the line is not the utilization alone")
    ren = [(carrier=P.E.gens[g].carrier, node=P.E.gens[g].bus[i]) for (g, i) in D.ren_units(P)]
    KP = D.KParams(M)
    return (; P, M, ix, S, RP, RS, r, KP, gas, gnode, ren, nch, Mr, β=Float64(P.βv))
end

# ---- the line ----
phi(R, cs, cd) = R > 0 ? cs * R : -cd * R
"Parameters of the line of gas unit q (node n) at step t in row b."
function line(X, b, j, t)
    M = X.M; q = X.gas[j]; n = X.gnode[j]
    k = clamp(X.S.kg[b, q], M.glo[q], M.ghi[q]); A = M.gav[q]; mc, mc0, k0 = M.gmc[q], M.gmc0[q], M.gk0[q]     # k as the cost uses it
    z = X.r[b, t, n] + A * k * clamp(X.S.ω[b, t, q], 0.0, 1.0)
    hasv = k0 > 0 && mc0 != mc; oldfirst = mc0 <= mc; m = min(k0, k)
    plo = A * (oldfirst ? m : k - m); clo, chi = oldfirst ? (mc0, mc) : (mc, mc0)
    return (; k, A, z, mc, hasv, oldfirst, k0, plo, clo, chi, Δt=M.Δt, cv=M.c_viol, κ0=M.κ0, cs=M.c_shed, cd=M.c_dump, β=X.β)
end
"β times the node and unit cost of the step at utilization y in [0, 1]."
function Gint(l, y)
    p = l.A * l.k * y
    run = l.hasv ? l.clo * min(p, l.plo) + l.chi * max(p - l.plo, 0.0) : l.mc * p
    return l.β * l.Δt * (run + phi(l.z - p, l.cs, l.cd))
end
Gfull(l, y) = Gint(l, clamp(y, 0.0, 1.0)) + l.β * l.Δt * l.cv * (l.k + l.κ0) * abs(y - clamp(y, 0.0, 1.0))
"dC/dk / Δt = α y + γ on the segment around y."
function dk_coeffs(l, y)
    p = l.A * l.k * y
    mm = l.hasv ? (p <= l.plo ? l.clo : l.chi) : l.mc
    γ = l.hasv && !l.oldfirst && l.k0 < l.k && p > l.plo ? l.A * (l.clo - l.chi) : 0.0
    return l.A * (mm - (l.z - p > 0 ? l.cs : -l.cd)), γ
end
"breakpoints of [0, 1]"
function breaks(l)
    Y = [0.0, 1.0]
    for c in (l.z / (l.A * l.k), l.hasv ? l.plo / (l.A * l.k) : -1.0)
        0 < c < 1 && push!(Y, c)
    end
    return sort!(Y)
end
phi0(d) = d > 0 ? -expm1(-d) / d : 1.0
"∫0^1 u exp(-d u) du"
phi1(d) = d < 0.5 ? sum((-d)^n / (factorial(n) * (n + 2)) for n in 0:14) : (1 - exp(-d) * (1 + d)) / d^2
"own-line score d/dk log Z and the mean of the node's balance price (EUR/MWh: c_shed above, -c_dump below)"
function own(l)
    Y = breaks(l); G = map(y -> Gint(l, y), Y); g0 = minimum(G); a = l.β * l.Δt * l.cv; w = l.k + l.κ0
    Z = dZ = up = dn = 0.0
    for i in 1:length(Y)-1
        lo, hi = Y[i], Y[i+1]; L = hi - lo; L > 0 || continue
        d = abs(G[i+1] - G[i]); y0, σ, gm = G[i] <= G[i+1] ? (lo, 1, G[i]) : (hi, -1, G[i+1])
        e = exp(-(gm - g0)); m0 = e * L * phi0(d); m1 = e * L * (y0 * phi0(d) + σ * L * phi1(d))
        α, γ = dk_coeffs(l, (lo + hi) / 2)
        Z += w * m0; dZ += m0 - w * l.β * l.Δt * (α * m1 + γ * m0)
        l.z - l.A * l.k * (lo + hi) / 2 > 0 ? (up += w * m0) : (dn += w * m0)
    end
    for (y, g, i) in ((0.0, G[1], 1), (1.0, G[end], length(Y) - 1))          # the two walls, each integrated to infinity
        e = exp(-(g - g0)) / a; α, γ = dk_coeffs(l, (Y[i] + Y[i+1]) / 2)
        Z += e; dZ -= e * l.β * l.Δt * (α * y + γ)
        l.z - l.A * l.k * y > 0 ? (up += e) : (dn += e)
    end
    return dZ / Z, (l.cs * up - l.cd * dn) / Z
end

# ---- check: the score in use (cap_score) integrated over the line's law ----
function gauss(n)
    β = [i / sqrt(4i^2 - 1) for i in 1:n-1]; E = eigen(SymTridiagonal(zeros(n), β))
    return (E.values .+ 1) ./ 2, E.vectors[1, :] .^ 2                       # nodes and weights on [0, 1]
end
"quadrature points and log weights of the law on R"
function quadrature(l; n=80)
    u, wu = gauss(n); ys = Float64[]; lw = Float64[]
    Y = breaks(l)
    for i in 1:length(Y)-1
        lo, hi = Y[i], Y[i+1]; L = hi - lo; L > 0 || continue
        g1, g2 = Gint(l, lo), Gint(l, hi); d = abs(g2 - g1); umax = d > 45 ? 45 / d : 1.0
        for (x, w) in zip(u, wu)
            y = g1 <= g2 ? lo + L * umax * x : hi - L * umax * x
            push!(ys, y); push!(lw, log(w * L * umax) - Gint(l, y))
        end
    end
    ρ = l.β * l.Δt * l.cv * (l.k + l.κ0)
    for (x, w) in zip(u, wu), (end_, s) in ((0.0, -1), (1.0, 1))
        y = end_ + s * 45 * x / ρ
        push!(ys, y); push!(lw, log(w * 45 / ρ) - Gfull(l, y))
    end
    return ys, lw
end
"cap_score of the line states: one step, the unit's utilization replaced by ys."
function scores_on_line(X, b, j, t, ys)
    M = X.M; q = X.gas[j]; n = X.gnode[j]; C = length(ys); l = line(X, b, j, t)
    rows(A) = repeat(A[b:b, :], C, 1)
    step(A) = repeat(A[b:b, t:t, :], C, 1, 1)
    ω, uc, e, r = step(X.S.ω), step(X.S.uc), step(X.S.e), step(reshape(X.r, size(X.r, 1), M.T, M.N))
    ω[:, 1, q] .= ys
    r[:, 1, n] .= l.z .- l.A .* l.k .* clamp.(ys, 0.0, 1.0)
    sc = D.cap_score(X.KP, X.RP, ω, uc, e, rows(X.S.kg), rows(X.S.ks), rows(X.RS.kr), step(X.RS.A), r, Val(true); βv=X.β, βk=Float64(X.P.βk))
    return sc.sg[:, q], sc.sr
end
"the line's cost against cost_parts: largest |β ΔC difference| over a few points, relative to the largest |β ΔC|"
function check_cost(X, b, j, t)
    M, S = X.M, X.S; q = X.gas[j]; l = line(X, b, j, t)
    br = clamp(l.z / (l.A * l.k), 0.0, 1.0)
    ys = [S.ω[b, t, q], -1e-3, 0.0, br / 2, br, (br + 1) / 2, 1.0, 1.001]
    C = length(ys)
    c3(A) = repeat(A[b:b, :, :], C, 1, 1); c2(A) = repeat(A[b:b, :], C, 1); c1(a) = repeat(a[b:b], C)
    S2 = D.DeviceState(c3(S.θ), c3(S.ω), c3(S.uc), c3(S.e), c3(S.u), c2(S.kg), c2(S.ks), c3(S.dnet), c1(S.cren), c1(S.capren))
    S2.ω[:, t, q] .= ys
    op = D.cost_parts(M, S2)[2].op
    a = X.β .* (op .- op[1]); g = [Gfull(l, y) for y in ys]; g .-= g[1]
    return maximum(abs.(a .- g)) / max(maximum(abs.(g)), 1.0)
end
function inbox(X, b, j)
    q = X.gas[j]; k = X.S.kg[b, q]
    return X.M.ginv[q] && X.M.glo[q] < k < X.M.ghi[q]
end

function check(io)
    rng = MersenneTwister(57)
    for (name, dir) in RUNS
        X = load_run(dir, io)
        nrow, ng, T = X.nch * X.Mr, length(X.gas), X.M.T
        all_lines = [(b, j, t) for b in 1:nrow, j in 1:ng, t in 1:T if inbox(X, b, j)]
        capu = [X.β * X.M.gcap[X.gas[j]] for j in 1:ng]
        big = [l for l in all_lines if abs(own(line(X, l...))[1]) > 1e-2 * capu[l[2]]]
        top = big[partialsortperm([own(line(X, l...))[1] / capu[l[2]] for l in big], 1:10; rev=true)]
        lines = vcat(rand(rng, all_lines, 25), rand(rng, big, 15), top)   # 50 per run: any line, lines with a score, the 10 largest
        eg = er = ec = 0.0; nren = 0; largest = 0.0
        for (b, j, t) in lines
            l = line(X, b, j, t); sown, price = own(l); ys, lw = quadrature(l)
            p = exp.(lw .- maximum(lw)); p ./= sum(p)
            sg, sr = scores_on_line(X, b, j, t, ys)
            eg = max(eg, abs(dot(p, sg) - sown) / max(abs(sown), 1e-3 * capu[j]))
            largest = max(largest, sown / capu[j])
            for (u, rn) in enumerate(X.ren)
                rn.node == X.gnode[j] || continue
                k = X.RS.kr[b, u]; X.RP.lo[u] < k < X.RP.hi[u] || continue
                A = X.RS.A[b, t, u]
                so = -X.β * X.M.Δt * A * (X.RP.mc[u] - price)
                er = max(er, abs(dot(p, sr[:, u]) - so) / max(abs(so), 1e-3 * X.β * X.RP.cap[u])); nren += 1
            end
            ec = max(ec, check_cost(X, b, j, t))
        end
        @printf(io, "  %d lines (%d of %d with a step score above 0.01 capital costs; largest tested %.3g): gas, largest relative error %.1e; wind and solar (%d unit-lines) %.1e; line cost against cost_parts %.1e\n",
                length(lines), length(big), length(all_lines), largest, eg, nren, er, ec)
        println(io, "  identity ", max(eg, er) <= 1e-8 ? "holds to 1e-8" : "FAILS at 1e-8")
    end
end

# ---- run ----
"noise of one state: variance between the replicas of a chain, pooled over the chains. v is (Mr, nch, units)."
pooled(v) = sqrt.(vec(mean(var(v; dims=1); dims=2)))
q9(x) = isempty(x) ? NaN : quantile(x, 0.9)
med(x) = isempty(x) ? NaN : median(x)
function table(io, label, use, ownv, ids, lists)
    Mr, nch, U = size(use)
    mu, mo = vec(mean(use; dims=(1, 2))), vec(mean(ownv; dims=(1, 2)))
    su, so = pooled(use), pooled(ownv)
    se = pooled(use .- ownv) ./ sqrt(Mr * nch)
    agree = abs.(mu .- mo) .<= 3 .* se
    ratio = su ./ so
    @printf(io, "  %s (%d units)\n", label, U)
    println(io, "    group        n | mean use  mean own | noise use med / 90% | noise own med / 90% | median ratio | means within 3 se")
    for (g, sel) in (("scarce >=0.3", mo .>= SCARCE), ("0.05 - 0.3", LOW .<= mo .< SCARCE), ("< 0.05", mo .< LOW), ("all", trues(U)))
        i = findall(sel)
        isempty(i) && (@printf(io, "    %-12s %3d |\n", g, 0); continue)
        @printf(io, "    %-12s %3d | %8.4f  %8.4f | %8.4f / %8.4f | %8.5f / %8.5f | %12.1f | %3.0f %%\n", g, length(i),
                med(mu[i]), med(mo[i]), med(su[i]), q9(su[i]), med(so[i]), q9(so[i]), med(ratio[i]), 100 * mean(agree[i]))
    end
    z = (mu .- mo) ./ se
    @printf(io, "    (mean use - mean own)/se: median %.2f, median |.| %.2f, largest |.| %.1f; units with own noise 0: %d\n",
            median(z), median(abs.(z)), maximum(abs, z), count(iszero, so))
    if lists
        sc = sort(findall(mo .>= SCARCE); by=i -> -mo[i])
        println(io, "    scarce units: node, k GW (mean over chains), mean use, mean own, noise use, noise own, ratio, (use-own)/se")
        for i in sc
            @printf(io, "      %3d  %7.3f  %8.3f  %8.3f  %8.4f  %8.4f  %7.1f  %6.2f\n", ids[i].node, ids[i].k / 1e3, mu[i], mo[i], su[i], so[i], ratio[i], z[i])
        end
        isempty(sc) && println(io, "      none")
    end
end

function run(io)
    for (name, dir) in RUNS
        X = load_run(dir, io)
        nrow, ng, T, nr = X.nch * X.Mr, length(X.gas), X.M.T, length(X.ren)
        sc = D.cap_score(X.KP, X.RP, X.S.ω, X.S.uc, X.S.e, X.S.kg, X.S.ks, X.RS.kr, X.RS.A, reshape(X.r, nrow, T, X.M.N), Val(true); βv=X.β, βk=Float64(X.P.βk))
        sown = zeros(nrow, ng); price = zeros(nrow, T, ng); jac = zeros(nrow, ng)
        Threads.@threads for j in 1:ng
            for b in 1:nrow, t in 1:T
                l = line(X, b, j, t); s, pr = own(l); sown[b, j] += s; price[b, t, j] = pr
            end
        end
        # gas units: in units of the unit's annual capital cost
        gsel = [j for j in 1:ng if all(inbox(X, b, j) for b in 1:nrow)]
        cube(v) = reshape(v, X.Mr, X.nch, size(v, 2))
        use = cube(reduce(hcat, [sc.sg[:, X.gas[j]] ./ (X.β * X.M.gcap[X.gas[j]]) for j in gsel]))
        ov = cube(reduce(hcat, [sown[:, j] ./ (X.β * X.M.gcap[X.gas[j]]) for j in gsel]))
        ids = [(node=X.gnode[j], k=mean(X.S.kg[:, X.gas[j]])) for j in gsel]
        capex = [X.M.gcap[q] for q in X.gas]
        @printf(io, "  gas units %d, left out (not investable or at a bound in some state) %d; annual capital cost %.0f to %.0f EUR/MW\n",
                ng, ng - length(gsel), extrema(capex)...)
        jm = [T * X.M.κ0 / (i.k * (i.k + X.M.κ0)) / (X.β * X.M.gcap[X.gas[j]]) for (j, i) in zip(gsel, ids)]
        @printf(io, "  Jacobian (k+1 for k) part of both scores, |T κ0/(k(k+κ0))|: median %.1e, largest %.1e capital costs\n", median(jm), maximum(jm))
        table(io, "gas", use, ov, ids, true)
        out = setdiff(1:ng, gsel); q = X.gas[out]
        below = [count(X.S.kg[:, i] .<= X.M.glo[i]) for i in q]; above = [count(X.S.kg[:, i] .>= X.M.ghi[i]) for i in q]
        oc = [mean(sown[:, j]) / (X.β * X.M.gcap[X.gas[j]]) for j in out]
        @printf(io, "    left out: states of %d at or below the lower bound, median %.0f (units with all states there %d); at or above the upper %d units; not investable %d\n",
                nrow, med(below), count(==(nrow), below), count(>(0), above), count(!, X.M.ginv[q]))
        @printf(io, "    left out, own-line score at the clamped capacity: scarce >=0.3 %d, 0.05 - 0.3 %d, < 0.05 %d units\n",
                count(>=(SCARCE), oc), count(x -> LOW <= x < SCARCE, oc), count(<(LOW), oc))
        # wind and solar: the price of the node's balance averaged over the gas line
        for (label, pick) in (("wind", c -> occursin("wind", c)), ("solar", c -> occursin("solar", c)))
            units = [u for u in 1:nr if pick(X.ren[u].carrier)]
            at = [u for u in units if X.ren[u].node in X.gnode]
            sel = [u for u in at if all(X.RP.lo[u] < X.RS.kr[b, u] < X.RP.hi[u] for b in 1:nrow)]
            isempty(sel) && (println(io, "  $label: no unit"); continue)
            U1 = zeros(nrow, length(sel)); O1 = similar(U1)
            for (i, u) in enumerate(sel)
                j = findfirst(==(X.ren[u].node), X.gnode); c = X.β * X.RP.cap[u]
                for b in 1:nrow
                    U1[b, i] = sc.sr[b, u] / c
                    O1[b, i] = -X.β * X.M.Δt * sum(X.RS.A[b, t, u] * (X.RP.mc[u] - price[b, t, j]) for t in 1:T) / c
                end
            end
            @printf(io, "  %s: %d units (%s), without gas unit at the node %d (left out), at a bound %d (left out); annual capital cost %.0f to %.0f EUR/MW\n",
                    label, length(units), join(unique(X.ren[u].carrier for u in units), ", "), length(units) - length(at), length(at) - length(sel),
                    extrema(X.RP.cap[sel])...)
            table(io, label, cube(U1), cube(O1), [(node=X.ren[u].node, k=mean(X.RS.kr[:, u])) for u in sel], true)
        end
    end
end

# ---- law: is every unit where the law of its line puts it? The quantile of its utilization is uniform at the target ----
function quantile_on(l, y)
    Y = breaks(l); G = map(y -> Gint(l, y), Y); g0 = minimum(G); a = l.β * l.Δt * l.cv; w = l.k + l.κ0; Z = below = 0.0
    e = exp(-(G[1] - g0)) / a; Z += e; below += y < 0 ? e * exp(a * w * y) : e
    for i in 1:length(Y)-1
        lo, hi = Y[i], Y[i+1]; L = hi - lo; L > 0 || continue
        d = G[i+1] - G[i]; m(x) = (dx = d * x; w * L * x * exp(-(min(G[i], G[i] + dx) - g0)) * phi0(abs(dx)))
        Z += m(1.0); below += m(clamp((y - lo) / L, 0.0, 1.0))
    end
    e = exp(-(G[end] - g0)) / a; Z += e; y > 1 && (below -= e * expm1(-a * w * (y - 1)))
    return below / Z
end
function law(io)
    for (name, dir) in RUNS
        X = load_run(dir, io); nrow, ng, T = X.nch * X.Mr, length(X.gas), X.M.T
        F = zeros(nrow, ng, T); s = similar(F)
        Threads.@threads for j in 1:ng
            for b in 1:nrow, t in 1:T
                l = line(X, b, j, t); F[b, j, t] = quantile_on(l, X.S.ω[b, t, X.gas[j]]); s[b, j, t] = own(l)[1] / (X.β * X.M.gcap[X.gas[j]])
            end
        end
        hist(v) = join((@sprintf("%5.1f", 100 * count(x -> (q - 1) / 10 <= x < q / 10 || (q == 10 && x >= 1), v) / length(v)) for q in 1:10), " ")
        tails(v) = @sprintf("below 1e-3 %.2f %%, above 1 - 1e-3 %.2f %%", 100 * mean(v .< 1e-3), 100 * mean(v .> 1 - 1e-3))
        println(io, "  quantile of the utilization on its line, per cent of the lines in ten equal bins (10 each at the target; tails 0.10 %)")
        sel = [inbox(X, b, j) for b in 1:nrow, j in 1:ng, t in 1:T]
        println(io, "    all lines, k within its bounds     n $(count(sel)): ", hist(F[sel]), " | ", tails(F[sel]))
        for (lo, hi) in ((-Inf, 1e-4), (1e-4, 1e-2), (1e-2, Inf))
            i = sel .& (lo .<= s .< hi); println(io, "    step score $lo to $hi capital costs, n $(count(i)): ", hist(F[i]), " | ", tails(F[i]))
        end
        for n in (2, 11, 21, 26, 34)
            j = findfirst(==(n), X.gnode); i = [(b, t) for b in 1:nrow, t in 1:T if s[b, j, t] > 1e-3]; isempty(i) && continue
            v = [F[b, j, t] for (b, t) in i]; println(io, "    node $n, steps with a score above 1e-3, n $(length(v)): ", hist(v), " | ", tails(v))
        end
    end
end

struct Tee <: IO; a::IO; b::IO; end
Base.write(t::Tee, x::UInt8) = (write(t.a, x); write(t.b, x))
Base.unsafe_write(t::Tee, p::Ptr{UInt8}, n::UInt) = (unsafe_write(t.a, p, n); unsafe_write(t.b, p, n))
mode = isempty(ARGS) ? "" : ARGS[1]
mode in ("check", "run", "law") || error("usage: score_noise.jl check|run|law")
mkpath(joinpath(OUT, "cache"))
open(joinpath(OUT, Dict("check" => "check.txt", "run" => "report.txt", "law" => "law.txt")[mode]), "w") do f
    io = Tee(stdout, f)
    mode == "check" ? check(io) : mode == "run" ? run(io) : law(io)
end
