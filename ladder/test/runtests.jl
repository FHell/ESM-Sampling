# Exactness checks of the move ladder:  julia --project=. ladder/test/runtests.jl
include(joinpath(@__DIR__, "..", "src", "MoveLadder.jl"))
using .MoveLadder
using Test, Random, Statistics, LinearAlgebra, Printf
const M = MoveLadder

# ---- helpers ----
function mixed_state(name, n, variant; arm, sweeps=60, seed=3, beta=nothing)
    r = M.make_rung(name, n, variant)
    a, b = M.far_starts(r)
    st = M.State(0.5 .* (a.x .+ b.x), 0.5 .* (a.p .+ b.p), 0.5 .* (a.e .+ b.e), 0.5 .* (a.f .+ b.f))
    sm = M.Sampler(r, arm)
    rng = Xoshiro(seed)
    for _ in 1:sweeps
        M.sweep!(rng, sm, st, beta === nothing ? r.beta : beta)
    end
    return r, st, sm
end

function fd_logdet(F, x; h=1e-6)
    y = F(x)
    J = zeros(length(y), length(x))
    for k in eachindex(x)
        xp = copy(x); xm = copy(x)
        xp[k] += h; xm[k] -= h
        J[:, k] = (F(xp) .- F(xm)) ./ (2h)
    end
    return logabsdet(J)[1]
end

same(a, b; tol=1e-9) = maximum(abs, a.x .- b.x; init=0.0) < tol && maximum(abs, a.p .- b.p; init=0.0) < tol &&
                       maximum(abs, a.e .- b.e; init=0.0) < tol && maximum(abs, a.f .- b.f; init=0.0) < tol

# ---- the three tilt moves as maps x -> x(E) on a state copy; nothing if infeasible ----
function apply_cell(s, st, ord, i1, i2, E)
    ws = M.Workspace(4 * length(ord) + 8)
    out = copy(st)
    M.prep_cell!(ws, s, out, ord, i1, i2, 1) || error("frozen half")
    J = M.eval_cell_logJ(ws, E)
    J == -Inf && return nothing
    M.commit_cell!(ws, s, out, 1)
    return out, J
end
function apply_twin(s, st, q, o, w, E)
    ws = M.Workspace(8 * w * 8)
    out = copy(st)
    g1, g2 = M.prep_twin!(ws, s, out, q, o, w)
    J, _ = M.eval_twin_parts(ws, g1, g2, w, E)
    J == -Inf && return nothing
    M.commit_twin!(ws, s, out, q, w)
    return out, J
end
function apply_nested(s, st, a, m, b, E)
    ws = M.Workspace(8 * M.nunits(s) + 8)
    tr = M.Tree(s.N)
    out = copy(st)
    M.prep_nested!(ws, tr, s, out, 1, a, m, b)
    J, _ = M.eval_nested_parts(ws, tr, E)
    J == -Inf && return nothing
    M.commit_nested!(ws, tr, s, out, 1, m, E)
    return out, J
end
function move_range(kind, s, st, args)
    if kind == :cell
        ws = M.Workspace(4 * length(args[1]) + 8)
        M.prep_cell!(ws, s, st, args[1], args[2], args[3], 1)
        return M.cell_range(ws)
    elseif kind == :twin
        ws = M.Workspace(8 * args[3] * 8)
        g1, g2 = M.prep_twin!(ws, s, st, args...)
        return M.twin_range(ws, g1, g2)
    else
        return M.prep_nested!(M.Workspace(8 * M.nunits(s) + 8), M.Tree(s.N), s, st, 1, args...)
    end
end

@testset "conservation and boxes under every arm" begin
    for (name, n, v, arms) in (("R0", 32, "box", ["smoother", "addwin", "tilt", "rpair"]), ("R0", 16, "free", ["tilt"]),
                               ("R1", 32, "b300", ["smoother", "addwin", "tilt"]), ("R2", 32, "slack", ["smoother", "addwin", "tilt", "rtime", "rtimed", "rslong", "rgas"]),
                               ("R3", 32, "binding", ["addwin", "tilt", "traj16", "traj32", "traj16+tilt", "rtime", "rtimed", "rtime32", "traj64"]),
                               ("R4", 32, "slack", ["smoother", "addwin", "tilt", "nested"]),
                               ("R4", 32, "binding", ["smoother", "addwin", "tilt", "nested"]),
                               ("R4", 32, "comb", ["smoother", "addwin", "tilt", "nested"]))
        for arm in arms
            r, st, _ = mixed_state(name, n, v; arm, sweeps=200)
            @test M.violation(r.sys, st) < 1e-10
        end
    end
end

@testset "shift solve on stiff groups" begin
    rng = Xoshiro(41)
    ws = M.Workspace(2000)
    worst = 0.0
    for trial in 1:20_000
        m = rand(rng, (2, 3, 8, 16, 128))
        M.reset!(ws)
        for i in 1:m
            u = rand(rng) < 0.5 ? rand(rng) : exp(-30 * rand(rng))       # many slots next to a bound
            rand(rng) < 0.5 && (u = 1 - u)
            M.add_slot!(ws, clamp(u, 1e-13, 1 - 1e-13), 0.0, 1.0, 0.0, i)
        end
        g = M.close_group!(ws, 1)
        L, U = M.group_box(ws, g)
        target = L + (U - L) * (rand(rng) < 0.5 ? rand(rng) : ws.gS[g] / m + 0.05 * (rand(rng) - 0.5))
        L < target < U || continue
        J = M.tilt!(ws, g, target - ws.gS[g])
        J == -Inf && continue
        x = ws.xn[1:ws.n]
        worst = max(worst, abs(sum(x) - target), -minimum(x), maximum(x) - 1)
    end
    @test worst < 1e-10
end

@testset "conservation over a long run at large beta" begin
    r, st, _ = mixed_state("R1", 64, "b300"; arm="tilt", sweeps=20_000)
    @test M.violation(r.sys, st) < 1e-9
end

# cases for the map checks: (label, sys, state, kind, args, E fraction)
function map_cases()
    cases = []
    r, st, _ = mixed_state("R1", 16, "b10"; arm="smoother", sweeps=5, beta=2.0)
    o = collect(1:16)
    push!(cases, ("flat cell R1", r.sys, st, :cell, (o, 1:4, 5:8), 0.3))
    push!(cases, ("flat cell R1 wide", r.sys, st, :cell, (o, 1:8, 9:16), -0.4))
    r, st, _ = mixed_state("R4", 8, "slack"; arm="nested", sweeps=20, beta=1.0)
    push!(cases, ("flat scell chain", r.sys, st, :cell, (collect(1:16), 1:8, 9:16), 0.05))
    for (v, F) in (("slack", 0.2), ("binding", 0.6))
        r, st, _ = mixed_state("R4", 8, v; arm="nested", sweeps=20, beta=1.0)
        push!(cases, ("nested $v 1..8", r.sys, st, :nested, (1, 4, 8), F))
        push!(cases, ("nested $v 3..6", r.sys, st, :nested, (3, 4, 6), -F))
        push!(cases, ("nested $v clipped 5..8", r.sys, st, :nested, (5, 5, 8), F))
    end
    r, st, _ = mixed_state("R4", 16, "comb"; arm="nested", sweeps=20, beta=1.0)
    push!(cases, ("flat scell comb", r.sys, st, :cell, (M.Sampler(r, "tilt").ord, 1:16, 17:32), 0.05))
    push!(cases, ("nested comb 1..8", r.sys, st, :nested, (1, 4, 8), 0.3))
    push!(cases, ("nested comb 3..6", r.sys, st, :nested, (3, 4, 6), -0.3))
    push!(cases, ("nested comb clipped 5..8", r.sys, st, :nested, (5, 5, 8), 0.3))
    for (name, v) in (("R2", "slack"), ("R3", "binding"))
        r, st, _ = mixed_state(name, 16, v; arm="tilt", sweeps=20, beta=1.0)
        push!(cases, ("twin $name w=8", r.sys, st, :twin, (1, 13, 8), 0.2))
        push!(cases, ("twin $name w=16", r.sys, st, :twin, (1, 3, 16), -0.2))
        name == "R3" && push!(cases, ("twin R3 battery w=4", r.sys, st, :twin, (2, 5, 4), 0.3))
    end
    return cases
end

applyk(kind, s, st, args, E) = kind == :cell ? apply_cell(s, st, args..., E) :
                               kind == :twin ? apply_twin(s, st, args..., E) : apply_nested(s, st, args..., E)

@testset "inverse, composition, ranges" begin
    for (label, s, st, kind, args, frac) in map_cases()
        lo, hi = move_range(kind, s, st, args)
        @test lo < 0 < hi
        # largest E toward frac that is feasible (SoC / line checks are the move's own)
        E = frac * (frac > 0 ? hi : -lo)
        while applyk(kind, s, st, args, E) === nothing
            E /= 2
        end
        a, Ja = applyk(kind, s, st, args, E)
        @test !same(a, st; tol=1e-6 * abs(E))
        @test M.violation(s, a) <= max(M.violation(s, st), 1e-10)
        b, Jb = applyk(kind, s, a, args, -E)
        @test same(b, st)
        @test abs(Ja + Jb) < 1e-8
        c, Jc = applyk(kind, s, a, args, -0.6E)
        d, Jd = applyk(kind, s, st, args, 0.4E)
        @test same(c, d)
        @test abs(Ja + Jc - Jd) < 1e-8
        # the range is the same set seen from the moved state
        lo2, hi2 = move_range(kind, s, a, args)
        @test isapprox(lo2, lo - E; atol=1e-8) && isapprox(hi2, hi - E; atol=1e-8)
    end
end

@testset "log-Jacobian against finite differences" begin
    for (label, s, st, kind, args, frac) in map_cases()
        lo, hi = move_range(kind, s, st, args)
        E = 0.5 * frac * (frac > 0 ? hi : -lo)
        ws = M.Workspace(8 * max(M.nunits(s) * s.T, 64) + 8)
        if kind == :cell
            ord, i1, i2 = args
            us = [ord[i] for i in [i1; i2]]
            F = x -> begin
                q = copy(st)
                q.x[us, 1] .= x
                M.prep_cell!(ws, s, q, ord, i1, i2, 1)
                M.eval_cell_logJ(ws, E)
                copy(ws.xn[1:ws.n])
            end
            x = st.x[us, 1]
            M.prep_cell!(ws, s, st, ord, i1, i2, 1)
            J = M.eval_cell_logJ(ws, E)
        elseif kind == :twin
            q, o, w = args
            us = s.node_units[s.snode[q]]
            ts = [mod1(o + i, s.T) for i in 1:w]
            nj = [st.p[q, t] + sum(st.x[us, t]) for t in ts]
            free = us[1:end-1]
            x = vcat([st.p[q, t] for t in ts], vec([st.x[u, t] for u in free, t in ts]))
            tr = M.Tree(1)
            F = y -> begin
                z = copy(st)
                k = w
                for (i, t) in enumerate(ts)
                    z.p[q, t] = y[i]
                    for u in free
                        z.x[u, t] = y[k+=1]
                    end
                    z.x[us[end], t] = nj[i] - y[i] - sum(z.x[free, t])
                end
                g1, g2 = M.prep_twin!(ws, s, z, q, o, w)
                M.eval_twin_parts(ws, g1, g2, w, E)
                @assert all(!=(0), ws.pos_slot[1:w])
                v = [ws.xn[ws.pos_slot[i]] for i in 1:w]
                for i in 1:w
                    g = ws.pos_group[i]
                    for j in ws.g1[g]:ws.g2[g]
                        ws.id[j] != us[end] && push!(v, ws.xn[j])
                    end
                end
                v
            end
            g1, g2 = M.prep_twin!(ws, s, st, q, o, w)
            J, _ = M.eval_twin_parts(ws, g1, g2, w, E)
            frozen = count(t -> any(u -> st.x[u, t] <= s.ulo[u, t] || st.x[u, t] >= s.uhi[u, t], us), ts)
            @test frozen == 0
        else
            a, m, b = args
            us = vcat(s.node_units[a:b]..., (s.teeth > 0 ? s.node_units[s.teeth+a:s.teeth+b] : Vector{Int}[])...)
            x = st.x[us, 1]
            tr = M.Tree(s.N)
            inj(z, l) = sum(z.x[s.node_units[l], 1]) - s.load[l, 1] +
                        (s.teeth > 0 ? sum(z.x[s.node_units[s.teeth+l], 1]) - s.load[s.teeth+l, 1] : 0.0)
            F = y -> begin
                z = copy(st)
                z.x[us, 1] .= y
                if s.teeth > 0
                    for l in a:b
                        z.f[s.teeth-1+l, 1] = s.load[s.teeth+l, 1] - sum(z.x[s.node_units[s.teeth+l], 1])
                    end
                end
                acc = a > 1 ? st.f[a-1, 1] : 0.0
                for l in a:m
                    acc += inj(z, l)
                    z.f[l, 1] = acc
                end
                acc = b < M.ntrunk(s) ? st.f[b, 1] : 0.0
                for l in b:-1:m+2
                    acc -= inj(z, l)
                    z.f[l-1, 1] = acc
                end
                M.prep_nested!(ws, tr, s, z, 1, a, m, b)
                M.eval_nested_parts(ws, tr, E)
                w = copy(z)
                M.commit_nested!(ws, tr, s, w, 1, m, E)
                w.x[us, 1]
            end
            M.prep_nested!(ws, tr, s, st, 1, a, m, b)
            J, _ = M.eval_nested_parts(ws, tr, E)
        end
        Jfd = fd_logdet(F, x)
        ok = isapprox(J, Jfd; atol=2e-5)
        ok || @printf("Jacobian %s: analytic %.8f fd %.8f\n", label, J, Jfd)
        @test J != -Inf && ok
    end
end

@testset "frozen slots" begin
    r, st, sm = mixed_state("R1", 16, "b10"; arm="smoother", sweeps=5)
    st.x[2, 1] += st.x[1, 1]; st.x[1, 1] = 0.0      # unit 1 on its bound (sum unchanged)
    st.x[2, 1] = min(st.x[2, 1], 1.0)
    ws = M.Workspace(100); rng = Xoshiro(5)
    before = sum(st.x)
    for _ in 1:200
        M.move_cell!(rng, ws, r.sys, st, collect(1:16), 1:8, 9:16, 1, 3.0)
    end
    @test st.x[1, 1] == 0.0
    @test isapprox(sum(st.x), before; atol=1e-10)
    # twin: a follower on its bound does not move
    r, st, sm = mixed_state("R2", 16, "slack"; arm="tilt", sweeps=5)
    st.x[1, 3] += st.x[4, 3]; st.x[4, 3] = 0.0
    for k in 1:200
        M.move_twin!(rng, sm.ws, r.sys, st, 1, mod(k, 16), 8, 3.0)
    end
    @test st.x[4, 3] == 0.0
    # nested: a line on its limit holds its flow
    r, st, _ = mixed_state("R4", 8, "slack"; arm="nested", sweeps=20)
    s = r.sys
    Fv = copy(s.lcap); Fv[2] = abs(st.f[2, 1])
    s2 = M.System(s.N, s.T, s.unode, s.ulo, s.uhi, s.ucost, s.load; lfrom=s.lfrom, lto=s.lto, lcap=Fv)
    f2 = st.f[2, 1]; tr = M.Tree(8)
    for _ in 1:200
        M.move_nested!(rng, sm.ws, tr, s2, st, 1, 1, 4, 8, 3.0)
    end
    @test st.f[2, 1] == f2
    @test M.violation(s2, st) < 1e-10
end

@testset "trajectory draw against enumeration" begin
    for (name, T, v, q) in (("R2", 4, "slack", 1), ("R3", 4, "binding", 1), ("R3", 4, "binding", 2))
        r, st, sm = mixed_state(name, T, v; arm="tilt", sweeps=30, beta=2.0)
        s = r.sys; β = 2.0; K = 4; h = 0.07
        tw = M.TrajWork(K, T); ws = M.Workspace(200); rng = Xoshiro(11)
        cut = 2; tw.J .= [1, 3, 2, 4]
        M.traj_forward!(tw, ws, s, st, q, cut, h, β)
        paths = [[1; collect(c)] for c in vec(collect(Iterators.product(ntuple(_ -> 1:K, T - 1)...)))]
        logw = [M.traj_path_logw(tw, p, T) for p in paths]
        base = findfirst(p -> p == tw.J, paths)
        @test base !== nothing && isfinite(logw[base])
        nfeas = 0; err = 0.0; disagree = 0
        states = Dict{Int,M.State}()
        for (i, p) in enumerate(paths)
            z = copy(st)
            tw.path .= p
            Jsum = M.traj_commit!(tw, ws, s, z, q, h)
            feas = M.violation(s, z) < 1e-9 && isfinite(Jsum)
            disagree += feas != isfinite(logw[i])
            if feas && isfinite(logw[i])
                nfeas += 1
                err = max(err, abs((logw[i] - logw[base]) - (-β * (M.cost(s, z) - M.cost(s, st)) + Jsum)))
                states[i] = z
            end
        end
        @test disagree == 0
        @test nfeas > 5
        @test err < 1e-8
        # normaliser of the filter = sum over the paths
        mx = maximum(logw)
        @test isapprox(M.traj_logZ(tw, T), mx + log(sum(exp.(logw .- mx))); atol=1e-9)
        # backward sampling frequencies
        prob = exp.(logw .- mx); prob ./= sum(prob)
        n = 200_000; cnt = zeros(length(paths)); index = Dict(p => i for (i, p) in enumerate(paths))
        for _ in 1:n
            M.traj_backward!(rng, tw, T)
            cnt[index[tw.path]] += 1
        end
        z = [(cnt[i] / n - prob[i]) / sqrt(prob[i] * (1 - prob[i]) / n) for i in eachindex(paths) if prob[i] * n > 20]
        @test maximum(abs, z) < 4.5
        @test sum(cnt[prob.==0]) == 0
        # the pools are the same seen from any member: weights from a moved state equal up to a constant
        i = argmax([k == base ? -Inf : prob[k] for k in eachindex(prob)])
        z1 = states[i]
        J0 = copy(tw.J)
        tw.J .= paths[i]
        M.traj_forward!(tw, ws, s, z1, q, cut, h, β)
        logw2 = [M.traj_path_logw(tw, p, T) for p in paths]
        both = findall(isfinite, logw)
        @test findall(isfinite, logw2) == both
        d = logw2[both] .- logw[both]
        @test maximum(d) - minimum(d) < 1e-8
    end
end

# ---- small cases against exact answers ----

"Self-normalised estimate from uniform proposals in the independent coordinates (balance and cycle solved)."
function reference(s, β, f, nsample; seed=17)
    rng = Xoshiro(seed)
    st = M.State(s)
    nu, T, ns = M.nunits(s), s.T, M.nstore(s)
    slack = argmax([s.uhi[u, 1] - s.ulo[u, 1] for u in 1:nu])
    k = length(f(st))
    nb = 50
    S = zeros(nb, k); W = zeros(nb)
    v = zeros(k)
    lo = minimum(s.ucost) < 0 ? 0.0 : 0.0
    for i in 1:nsample
        ok = true
        for q in 1:ns
            acc = 0.0
            for t in 1:T-1
                st.p[q, t] = s.splo[q] + (s.sphi[q] - s.splo[q]) * rand(rng)
                acc += st.p[q, t]
            end
            st.p[q, T] = sum(s.inflow[q, :]) - acc
            ok &= s.splo[q] <= st.p[q, T] <= s.sphi[q]
            e = s.Emax[q] * rand(rng)
            for t in 1:T
                st.e[q, t] = e
                ok &= 0 <= e <= s.Emax[q]
                e += s.inflow[q, t] - st.p[q, t]
            end
        end
        ok || continue
        for t in 1:T
            rest = sum(@view s.load[:, t])
            for q in 1:ns
                rest -= st.p[q, t]
            end
            for u in 1:nu
                u == slack && continue
                st.x[u, t] = s.ulo[u, t] + (s.uhi[u, t] - s.ulo[u, t]) * rand(rng)
                rest -= st.x[u, t]
            end
            st.x[slack, t] = rest
            ok &= s.ulo[slack, t] <= rest <= s.uhi[slack, t]
            ok || break
        end
        ok || continue
        if M.nlines(s) > 0
            M.chain_flows!(s, st, 1)
            all(l -> abs(st.f[l, 1]) <= s.lcap[l], 1:M.nlines(s)) || continue
        end
        w = exp(-β * M.cost(s, st))
        b = mod1(i, nb)
        W[b] += w
        v .= f(st)
        @views S[b, :] .+= w .* v
    end
    est = vec(sum(S; dims=1)) ./ sum(W)
    se = [sqrt(sum((S[b, j] - est[j] * W[b])^2 for b in 1:nb) * nb / (nb - 1)) / sum(W) for j in 1:k]
    return est, se
end

"MCMC estimate with batch-means standard error."
function mcmc(s, β, f, st0, arm, nsweep; seed=23)
    r = M.Rung(s, s.T == 1 && s.N == 1 ? "R1" : s.T == 1 ? "R4" : "R2", "test", 0, β, String[])
    sm = M.Sampler(r, arm)
    st = copy(st0); rng = Xoshiro(seed)
    for _ in 1:200
        M.sweep!(rng, sm, st, β)
    end
    nb = 50; len = nsweep ÷ nb; k = length(f(st))
    B = zeros(nb, k)
    for b in 1:nb, _ in 1:len
        M.sweep!(rng, sm, st, β)
        @views B[b, :] .+= f(st)
    end
    B ./= len
    return vec(mean(B; dims=1)), vec(std(B; dims=1)) ./ sqrt(nb)
end

function compare(label, est, se, ref, rse)
    z = (est .- ref) ./ sqrt.(se .^ 2 .+ rse .^ 2)
    @printf("  %-28s max |z| %.2f  (max MC+ref error %.2g)\n", label, maximum(abs, z), maximum(sqrt.(se .^ 2 .+ rse .^ 2)))
    @test maximum(abs, z) < 4.0
end

@testset "R0 flat simplex: Dirichlet moments" begin
    m = 8
    r = M.make_rung("R0", m, "free")
    s = r.sys
    S = s.load[1, 1]
    f(st) = [sum(st.x[1:4, 1]), sum(st.x[1:4, 1])^2, st.x[1, 1]^2, st.x[1, 1] * st.x[6, 1]]
    # Dirichlet(1,...,1) scaled by S
    exact = [S / 2, S^2 / 4 + S^2 / (4 * (m + 1)), 2S^2 / (m * (m + 1)), S^2 / (m * (m + 1))]
    a, _ = M.far_starts(r)
    for arm in ("smoother", "tilt", "addwin")
        est, se = mcmc(s, 0.0, f, a, arm, 200_000)
        compare("R0 $arm", est, se, exact, zero(exact))
    end
end

# tiny systems for the reference comparisons
tiny_r1() = M.System(1, 1, fill(1, 4), zeros(4, 1), ones(4, 1), [0.0, 0.3, 0.7, 1.0], fill(1.7, 1, 1))
function tiny_store(; Emax, psym=true, inflow=0.0)
    load = [1.1, 1.3, 0.9, 0.7]
    M.System(1, 4, fill(1, 3), zeros(3, 4), repeat([0.7, 0.6, 0.6], 1, 4), [1.0, 2.0, 3.0], reshape(load, 1, 4);
             snode=[1], splo=[psym ? -0.4 : 0.0], sphi=[0.4], Emax=[Emax], inflow=fill(inflow, 1, 4))
end
function tiny_two()
    load = [1.1, 1.3, 0.7]
    M.System(1, 3, fill(1, 2), zeros(2, 3), repeat([1.0, 1.0], 1, 3), [1.0, 2.0], reshape(load, 1, 3);
             snode=[1, 1], splo=[0.0, -0.3], sphi=[0.5, 0.3], Emax=[0.35, 0.3], inflow=[0.3 0.2 0.1; 0 0 0])
end
function tiny_comb()
    nu = 8
    M.System(4, 1, [1, 1, 2, 2, 3, 3, 4, 4], zeros(nu, 1), fill(2.0, nu, 1), [0.1, 0.5, 0.9, 1.0, 0.2, 0.6, 0.0, 0.8],
             ones(4, 1); teeth=2, lfrom=[1, 1, 2], lto=[2, 3, 4], lcap=[50.0, 0.25, 0.25])
end
function tiny_chain(F)
    nu = 8
    M.System(4, 1, [1, 1, 2, 2, 3, 3, 4, 4], zeros(nu, 1), fill(2.0, nu, 1), [0.1, 0.5, 0.9, 1.0, 0.2, 0.6, 0.0, 0.8],
             ones(4, 1); lfrom=[1, 2, 3], lto=[2, 3, 4], lcap=fill(F, 3))
end

function start_of(s)
    a, _ = M.lp_solve(s, (x, p, f) -> 0.0 * x[1, 1]; margin=0.05)
    return a
end

@testset "R1 tiny against importance sampling" begin
    s = tiny_r1()
    f(st) = [st.x[1, 1] + st.x[2, 1], (st.x[1, 1] + st.x[2, 1])^2, M.cost(s, st), st.x[4, 1]^2]
    ref, rse = reference(s, 3.0, f, 20_000_000)
    for arm in ("smoother", "tilt", "addwin")
        est, se = mcmc(s, 3.0, f, start_of(s), arm, 200_000)
        compare("R1 $arm", est, se, ref, rse)
    end
end

@testset "R2 tiny against importance sampling" begin
    s = tiny_store(; Emax=4.0)
    f(st) = [st.p[1, 1] + st.p[1, 2], (st.p[1, 1] + st.p[1, 2])^2, M.cost(s, st), st.x[3, 2]^2, st.e[1, 1]^2]
    ref, rse = reference(s, 2.0, f, 30_000_000)
    for arm in ("smoother", "tilt", "addwin", "traj16", "traj16+tilt", "rtime", "rtimed", "traj64")
        est, se = mcmc(s, 2.0, f, start_of(s), arm, 100_000)
        compare("R2 $arm", est, se, ref, rse)
    end
end

@testset "R3 tiny (binding energy box, two stores) against importance sampling" begin
    for (label, s) in (("hydro", tiny_store(; Emax=0.35, psym=false, inflow=0.2)), ("two stores", tiny_two()))
        q = M.nstore(s)
        f(st) = [st.p[1, 1], (st.p[1, 1] + st.p[1, 2])^2, M.cost(s, st), st.e[q, 1], st.e[q, 1]^2, st.p[q, 2]^2]
        ref, rse = reference(s, 2.0, f, 30_000_000)
        for arm in ("smoother", "tilt", "addwin", "traj16", "traj16+tilt", "rtime", "rtimed", "traj64")
            est, se = mcmc(s, 2.0, f, start_of(s), arm, 100_000)
            compare("R3 $label $arm", est, se, ref, rse)
        end
    end
end

@testset "restricted followers (R3r controls) against importance sampling" begin
    # three generators, shed and dump as the last two units, one store with a binding box
    load = [1.1, 1.3, 0.9, 0.7]
    s = M.System(1, 4, fill(1, 4), vcat(zeros(3, 4), fill(-0.5, 1, 4)), repeat([0.9, 0.9, 0.9, 0.5], 1, 4), [1.0, 2.0, 3.0, -0.5],
                 reshape(load, 1, 4); snode=[1], splo=[0.0], sphi=[0.5], Emax=[0.35], inflow=fill(0.2, 1, 4))
    f(st) = [st.p[1, 1], (st.p[1, 1] + st.p[1, 2])^2, M.cost(s, st), st.x[1, 1]^2, st.x[3, 2], st.e[1, 1]]
    ref, rse = reference(s, 2.0, f, 40_000_000)
    for arm in ("smoother+rslong", "smoother+rgas")
        est, se = mcmc(s, 2.0, f, start_of(s), arm, 100_000)
        compare("R3r controls $arm", est, se, ref, rse)
    end
end

@testset "R4 tiny chain against importance sampling" begin
    for (label, s, F) in (("slack", tiny_chain(50.0), 1), ("binding", tiny_chain(0.25), 1), ("comb", tiny_comb(), 1))
        f(st) = [st.f[2, 1], st.f[2, 1]^2, st.f[1, 1], st.f[1, 1]^2, M.cost(s, st), st.x[1, 1]^2, st.x[7, 1]]
        ref, rse = reference(s, 2.0, f, 40_000_000)
        for arm in ("smoother", "tilt", "nested", "addwin")
            est, se = mcmc(s, 2.0, f, start_of(s), arm, 200_000)
            compare("R4 $label $arm", est, se, ref, rse)
        end
    end
end

@testset "segment tree against naive" begin
    rng = Xoshiro(1)
    for T in (1, 2, 3, 7, 16, 365)
        e = rand(rng, T)
        tr = M.SegTree(T)
        M.seg_build!(tr, e)
        for _ in 1:500
            a, b = rand(rng, 1:T), rand(rng, 1:T)
            inside(a, b) = a == b ? Int[] : [mod1(a + j, T) for j in 1:mod(b - a, T)]
            T == 1 && continue
            a == b && continue
            v = 0.1 * randn(rng)
            mn, mx = M.cyc_minmax(tr, a, b)
            I = inside(a, b)
            @test mn ≈ minimum(e[I]) && mx ≈ maximum(e[I])
            M.cyc_add!(tr, a, b, v)
            e[I] .+= v
        end
        @test all(t -> M.seg_minmax(tr, t, t)[1] ≈ e[t], 1:T)
    end
end

function apply_rtime(s, st, q, t1, t2, E)
    ws = M.Workspace(64)
    out = copy(st)
    ws.pos_step[1] = t1
    ws.pos_step[2] = t2
    g1, g2 = M.gather_twin!(ws, s, out, q, 2)
    J, _ = M.eval_twin_parts(ws, g1, g2, 2, E)
    J == -Inf && return nothing
    D = M.commit_pairsteps!(ws, out, q)
    t = t1
    while t != t2
        t = mod1(t + 1, s.T)
        out.e[q, t] -= D
    end
    return out, J
end

@testset "random pair in time: composition, constraints, log-Jacobian" begin
    for (name, variant) in (("R2", "slack"), ("R3", "binding"))
        r, st, _ = mixed_state(name, 16, variant; arm="tilt+rtime", sweeps=30)
        s = r.sys
        for q in 1:M.nstore(s), (t1, t2) in ((2, 9), (14, 3), (5, 6))
            ws = M.Workspace(64)
            ws.pos_step[1] = t1
            ws.pos_step[2] = t2
            g1, g2 = M.gather_twin!(ws, s, st, q, 2)
            (g1 != 0 && g2 != 0) || continue
            lo, hi = M.twin_range(ws, g1, g2)
            hi - lo > 1e-6 || continue
            E1, E2 = 0.11 * hi, 0.07 * lo
            a1, J1 = apply_rtime(s, st, q, t1, t2, E1)
            @test M.violation(s, a1) < 1e-9 || any(x -> x < 0 || x > s.Emax[q], a1.e[q, :])
            a2, J2 = apply_rtime(s, a1, q, t1, t2, E2)
            a12, J12 = apply_rtime(s, st, q, t1, t2, E1 + E2)
            @test same(a2, a12)
            @test isapprox(J1 + J2, J12; atol=1e-8)
            back, Jb = apply_rtime(s, a1, q, t1, t2, -E1)
            @test same(back, st)
            @test isapprox(J1, -Jb; atol=1e-8)
            # Jacobian: free coordinates are, at each of the two steps, the release and all but one unit (the last follows)
            us = s.node_units[s.snode[q]]
            free = us[1:end-1]
            last = us[end]
            x0 = vcat([st.p[q, t1]], st.x[free, t1], [st.p[q, t2]], st.x[free, t2])
            function F(v)
                z = copy(st)
                k = 0
                for t in (t1, t2)
                    tot = st.p[q, t] + sum(st.x[us, t])
                    z.p[q, t] = v[k+=1]
                    for u in free
                        z.x[u, t] = v[k+=1]
                    end
                    z.x[last, t] = tot - z.p[q, t] - sum(z.x[free, t])
                end
                o, _ = apply_rtime(s, z, q, t1, t2, E1)
                return vcat([o.p[q, t1]], o.x[free, t1], [o.p[q, t2]], o.x[free, t2])
            end
            @test isapprox(fd_logdet(F, x0; h=1e-7), J1; atol=1e-4)
        end
    end
end

# ---- R5: meshed grid ----

function grid_state(s; arm="smoother+gcell", sweeps=40, seed=3, β=5.0, kw...)
    r = M.GridRung(s, "R5", "test", s.N, β, ["a", "b", "cost"])
    a, b = M.far_starts(r)
    st = M.GridState(0.5 .* (a.x .+ b.x), 0.5 .* (a.th .+ b.th), 0.5 .* (a.f .+ b.f))
    sm = M.Sampler(r, arm; kw...)
    rng = Xoshiro(seed)
    for _ in 1:sweeps
        M.sweep!(rng, sm, st, β)
    end
    return r, st, sm
end

gsame(a, b; tol=1e-8) = maximum(abs, a.x .- b.x) < tol && maximum(abs, a.th .- b.th) < tol && maximum(abs, a.f .- b.f) < tol

function apply_grid(s, st, op, E)
    ws = M.Workspace(4s.N + 64)
    w = M.GridWork(s.N)
    out = copy(st)
    M.prep_grid!(ws, s, out, op) || error("frozen half")
    J, _ = M.eval_grid_J(ws, w, s, op, E)
    J == -Inf && return nothing
    M.commit_grid!(ws, w, s, out, op)
    return out, J
end

@testset "R5 moves: constraints, composition, log-Jacobian" begin
    s0 = M.GridSys(4)
    s = M.with_F(s0, M.cap_for(s0, 0.2))
    for arm in ("smoother", "smoother+gcell", "smoother+gcellg", "smoother+gprice", "smoother+gadd")
        _, st, _ = grid_state(s; arm, sweeps=300, gfrac=10.0)
        @test M.violation(s, st) < 1e-8
    end
    _, st, _ = grid_state(s0; arm="smoother+gcell", sweeps=30, gfrac=10.0)
    nchecked = 0
    nleak = 0
    cases = []
    # local operators with leak, a global one, and one with held lines
    for (h, w, r0, c0, halo, glob, nheld) in ((2, 2, 1, 1, 1, false, 0), (2, 1, 2, 2, 1, false, 0), (4, 4, 1, 1, 2, true, 0),
                                              (2, 2, 1, 1, 1, false, 2), (4, 4, 1, 1, 2, true, 2), (2, 2, 3, 3, 1, false, 0))
        A, B, rect = M.halves(4, h, w, r0, c0)
        op = M.cell_op(s0, A, B, rect, halo, glob, Int[])
        if nheld > 0
            held = op.lines[[2, length(op.lines) - 1]]
            op = M.cell_op(s0, A, B, rect, halo, glob, held)
        end
        (isempty(op.A) || isempty(op.B)) && continue
        ws = M.Workspace(200)
        M.prep_grid!(ws, s0, st, op) || continue
        E1, E2 = 0.02, -0.013
        r1 = apply_grid(s0, st, op, E1)
        r1 === nothing && continue
        a1, J1 = r1
        @test M.violation(s0, a1) < 1e-9
        for l in op.held
            @test abs(a1.f[l] - st.f[l]) < 1e-9
        end
        a2, J2 = apply_grid(s0, a1, op, E2)
        a12, J12 = apply_grid(s0, st, op, E1 + E2)
        @test gsame(a2, a12)
        @test isapprox(J1 + J2, J12; atol=1e-8)
        back, Jb = apply_grid(s0, a1, op, -E1)
        @test gsame(back, st)
        @test isapprox(J1, -Jb; atol=1e-8)
        # Jacobian: independent coordinates are the potentials of all nodes but node 1 and the first unit of every node,
        # plus the first unit of node 1 (the last node's total closes the balance: node 1's total follows from theta)
        # (potentials relative to node 1: the constant of th is a gauge)
        x0 = vcat(st.th[2:end] .- st.th[1], st.x[1:2:end])
        function F(v)
            z = copy(st)
            z.th[2:end] .= v[1:s0.N-1] .+ st.th[1]
            for n in 1:s0.N
                inj = sum(s0.b[l] * (z.th[n] - z.th[k]) for (k, l) in s0.adj[n])
                z.x[2n-1] = v[s0.N-1+n]
                z.x[2n] = inj + s0.load - z.x[2n-1]
            end
            for l in eachindex(s0.b)
                z.f[l] = s0.b[l] * (z.th[s0.lfrom[l]] - z.th[s0.lto[l]])
            end
            o, _ = apply_grid(s0, z, op, E1)
            return vcat(o.th[2:end] .- o.th[1], o.x[1:2:end])
        end
        # the coordinates (theta, first units) carry a constant Jacobian against (first units, second units but one):
        # the Laplacian is fixed, so log|det| of the map is the same in both
        @test isapprox(fd_logdet(F, x0; h=1e-6), J1; atol=1e-4)
        nchecked += 1
        nleak += !op.global_
    end
    @test nchecked >= 4
    @test nleak >= 2
end

"Uniform proposals of the unit outputs on the balance surface, potentials from the balance, line limits by rejection."
function grid_reference(s, β, f, nsample; seed=17)
    rng = Xoshiro(seed)
    N = s.N
    Lr = Matrix(s.lap)[2:end, 2:end]
    Li = inv(Lr)
    nb = 50
    st = M.GridState(zeros(2N), zeros(N), zeros(length(s.b)))
    k = length(f(st))
    S = zeros(nb, k); W = zeros(nb); inj = zeros(N)
    for i in 1:nsample
        rest = N * s.load
        for u in 1:2N-1
            st.x[u] = s.hi * rand(rng)
            rest -= st.x[u]
        end
        0 <= rest <= s.hi || continue
        st.x[2N] = rest
        for n in 1:N
            inj[n] = st.x[2n-1] + st.x[2n] - s.load
        end
        mul!(view(st.th, 2:N), Li, view(inj, 2:N))
        ok = true
        for l in eachindex(s.b)
            st.f[l] = s.b[l] * (st.th[s.lfrom[l]] - st.th[s.lto[l]])
            ok &= abs(st.f[l]) <= s.F
        end
        ok || continue
        w = exp(-β * M.cost(s, st))
        b = mod1(i, nb)
        W[b] += w
        @views S[b, :] .+= w .* f(st)
    end
    est = vec(sum(S; dims=1)) ./ sum(W)
    se = [sqrt(sum((S[b, j] - est[j] * W[b])^2 for b in 1:nb) * nb / (nb - 1)) / sum(W) for j in 1:k]
    return est, se
end

function grid_mcmc(s, β, f, arm, nsweep; seed=23, kw...)
    r = M.GridRung(s, "R5", "test", s.N, β, ["a", "b", "cost"])
    a, _ = M.far_starts(r)
    sm = M.Sampler(r, arm; kw...)
    st = copy(a); rng = Xoshiro(seed)
    for _ in 1:500
        M.sweep!(rng, sm, st, β)
    end
    nb = 50; len = nsweep ÷ nb; k = length(f(st))
    B = zeros(nb, k)
    for b in 1:nb, _ in 1:len
        M.sweep!(rng, sm, st, β)
        @views B[b, :] .+= f(st)
    end
    B ./= len
    return vec(mean(B; dims=1)), vec(std(B; dims=1)) ./ sqrt(nb)
end

@testset "R5 tiny grids against independent samplers" begin
    f(st) = [st.x[1] + st.x[2], (st.x[1] + st.x[2])^2, st.f[1], st.f[1]^2, st.f[2]^2, st.x[3]^2]
    s2 = M.GridSys(2; hi=1.0)
    for F in (Inf, 0.15)
        s = M.with_F(s2, F)
        ref, rse = grid_reference(s, 2.0, f, 20_000_000)
        for arm in ("smoother", "smoother+gcell", "smoother+gprice", "smoother+gadd")
            est, se = grid_mcmc(s, 2.0, f, arm, 200_000)
            compare("R5 2x2 F=$F $arm", est, se, ref, rse)
        end
    end
    # 4x4: local (leaking) operators against the smoother alone
    s4 = M.GridSys(4)
    s = M.with_F(s4, M.cap_for(s4, 0.2))
    g(st) = [sum(st.x[1:8]), sum(st.x[1:8])^2, st.f[5]^2, st.x[3]^2, M.cost(s, st)]
    ref, rse = grid_mcmc(s, 2.0, g, "smoother", 400_000; seed=5)
    for arm in ("smoother+gcell", "smoother+gprice", "smoother+gadd")
        est, se = grid_mcmc(s, 2.0, g, arm, 100_000; gfrac=10.0)
        compare("R5 4x4 local $arm", est, se, ref, rse)
    end
end
