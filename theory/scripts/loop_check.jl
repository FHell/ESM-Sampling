# Test of a prediction of theory/03_certificate.md: loop flows (x MW over one DC link and back over another and the AC lines, no gas
# unit moves, every nodal residual unchanged) are what makes the export contrast over the AC lines slow in the exchange arms of
# move_ladder.md §13. Kernels of device/src unchanged; the loop draw is built from `linefn!` and `pl_invcdf` of gpair.jl.
#
#   nice -n 19 julia --project=device -t 2 theory/scripts/loop_check.jl CONFIG ARM STATE MINUTES MAXSWEEPS OUTDIR
#   nice -n 19 julia --project=device -t 1 theory/scripts/loop_check.jl lags DIR...
#   ARM = check: no run; 400 random draws of O and P each against the integral of exp(-beta F), kinks and F recomputed independently
#
# ARM as in gcomb_check.jl (G<n>, C, L, N<n>, M<n>, after `upair`) and
#   O   every loop once per step: the difference of two templates of one gas node (they do not depend on the node), i.e. directions
#       that the exchange arms also reach, but only together with gas; the same conditional target as those arms
#   P   every link once per step, returned over the first templates of its ends (also the links the templates do not use: more
#       coordinates move than in the arms of §13, so this is another conditional target)
# LOOP_FULL=1 (environment): the fast families and :slevel before `upair` in every sweep (arm FG of campaign H31 is then G<N>); output
# directory with the suffix _full.
# The draw is a heat bath on the part of the line where every link of the loop is within its capacity; a state outside stays.
# There the links deliver what the angles carry, so no residual moves and F is the line overload alone.
include(joinpath(@__DIR__, "..", "..", "device", "scripts", "gcomb_check.jl"))
const OBS4 = ("Khyd", "exph", "expnet", "gashx", "op")

"Directions (angles, line flows, link utilizations) as the two extra columns ca (the direction) and cb (zero) of a template table."
function loop_templates(G, GN, kind)
    D = NTuple{3,Vector{Float64}}[]
    if kind == 'O'
        for n in GN.nodes, (i, a) in enumerate(G.cols[n]), b in G.cols[n][i+1:end]
            d = (G.Dθ[:, a] .- G.Dθ[:, b], G.Df[:, a] .- G.Df[:, b], G.Du[:, a] .- G.Du[:, b])
            any(x -> maximum(abs.(x[2] .- d[2]); init=0.0) < 1e-6 && maximum(abs.(x[3] .- d[3])) < 1e-9, D) || push!(D, d)
        end
    else
        for k in eachindex(G.cap)
            G.cap[k] > 0 || continue
            a, b = G.cols[G.lbus0[k]][1], G.cols[G.lbus1[k]][1]            # the link ships from a to b; b returns it to a
            u = G.Du[:, b] .- G.Du[:, a]; u[k] += 1 / G.cap[k]
            f = G.Df[:, b] .- G.Df[:, a]; f[abs.(f) .< 1e-9] .= 0.0
            maximum(abs.(u)) < 1e-12 && continue                           # a link that the first templates use themselves
            push!(D, (G.Dθ[:, b] .- G.Dθ[:, a], f, u))
        end
    end
    K = length(D); z(x) = zeros(size(x, 1), 1)
    return DV.GridTemplates(hcat((d[1] for d in D)..., z(G.Dθ)), hcat((d[2] for d in D)..., z(G.Df)), hcat((d[3] for d in D)..., z(G.Du)),
                            [[k] for k in 1:K], G.bus0, G.bus1, G.lb, G.ls, G.cap, G.lbus0, G.lbus1, G.ψU, G.ψd, G.ψs0)
end

loop_sweep!(θ, u, M, O, β, rngs, cvdt) = loop_sweep!(θ, u, M, O, β, rngs, cvdt, nothing)
function loop_sweep!(θ, u, M, O, β, rngs, cvdt, log)
    C, T = size(θ, 1), size(θ, 2); K = size(O.Df, 2) - 1
    dc = zeros(C); moved = zeros(C); held = zeros(Int, C)
    Threads.@threads for c in 1:C
        L, U = length(O.ls), length(O.cap); W = DV.LineFn(L, U, length(O.ψU) + 1); nb = 2((length(O.ψU) + 1) * L + U) + 4
        ts, F, lw = zeros(nb), zeros(nb), zeros(nb); rng = rngs[c]
        for τ in 1:T, k in 1:K
            DV.linefn!(W, O, θ, u, c, τ, k, K + 1, cvdt); v = rand(rng)
            lo, hi = -Inf, Inf
            for (l, d) in W.links
                x, y = (-1 - W.u0[l]) / d, (1 - W.u0[l]) / d; lo = max(lo, min(x, y)); hi = min(hi, max(x, y))
            end
            (lo <= 0 <= hi && isfinite(hi - lo) && hi - lo > 1e-9) || (held[c] += 1; continue)
            n = 1; ts[1] = lo; F[1] = W(lo)
            for i in 1:W.n
                lo < W.x[i] < hi && (n += 1; ts[n] = W.x[i]; F[n] = W.v[i])
            end
            n += 1; ts[n] = hi; F[n] = W(hi)
            t = DV.pl_invcdf(ts, F, n, 0.0, 0.0, β, v, lw)
            log === nothing || push!(log[c], (τ, k, lo, hi, t, v, copy(W.f0), copy(W.u0)))
            dc[c] += W(t) - W(0.0); moved[c] += abs(t)
            @views θ[c, τ, :] .+= t .* O.Dθ[:, k]; @views u[c, τ, :] .+= t .* O.Du[:, k]
        end
    end
    return dc, sum(moved) / (C * T * K), sum(held) / (C * T * K)
end

"Largest difference between the drawn quantile v and the CDF at t from quadrature (kinks computed here from the limits, F by direct evaluation, exact integral of the pieces)."
function loop_quantiles(V, G_, S)
    cvdt = V.M.c_viol * V.M.Δt; β = V.P.βv
    for kind in "OP"
        O = loop_templates(G_.G, G_.GN, kind); K = size(O.Df, 2) - 1; log = [Any[] for _ in 1:V.C]
        loop_sweep!(copy(S.θ), copy(S.u), V.M, O, β, [MersenneTwister(c) for c in 1:V.C], cvdt, log); all_ = reduce(vcat, log); rng = MersenneTwister(1); worst = 0.0; lin = 0.0; W = DV.LineFn(length(O.ls), length(O.cap), length(O.ψU) + 1)
        for (τ, k, lo, hi, t, v, f0, u0) in (all_[rand(rng, eachindex(all_))] for _ in 1:400)
            W.f0 .= f0; W.u0 .= u0; W.ca = k; W.cb = K + 1; F(x) = sum(DV.line_cost(O, W, x, cvdt)); x = [lo, hi, t]                       # all kinks from the limits themselves
            for e in eachindex(O.ls), h in O.ψU, sg in (-1, 1); O.Df[e, k] != 0 && push!(x, (sg * h * O.ls[e] - f0[e]) / O.Df[e, k]); end
            O.ψs0 != 0 && for e in eachindex(O.ls); O.Df[e, k] != 0 && push!(x, -f0[e] / O.Df[e, k]); end
            x = sort!(filter(z -> lo <= z <= hi, x)); f = F.(x); f .-= minimum(f)
            lin = max(lin, maximum(abs(β * (F((x[i] + x[i+1]) / 2) - (F(x[i]) + F(x[i+1])) / 2)) for i in 1:length(x)-1))      # no kink missed
            seg = [(d = abs(β * (f[i+1] - f[i])); (x[i+1] - x[i]) * exp(-β * min(f[i], f[i+1])) * (d < 1e-8 ? 1.0 : -expm1(-d) / d)) for i in 1:length(x)-1]
            worst = max(worst, abs(sum(seg[i] for i in eachindex(seg) if x[i+1] <= t; init=0.0) / sum(seg) - v))
        end
        println("check $kind: $K loops, $(length(all_)) draws made, 400 checked, largest |quantile − CDF| = ", @sprintf("%.2e", worst), "; largest deviation of beta F from linear between the kinks ", @sprintf("%.2e", lin))
    end
end

"(C, 2): the half-year contrast of the export of the nodes φ > 0 over lines and links (TWh) and the gas contrast between the two sides."
function net_export(V, S, sc)
    M = V.M; T = M.T; h = T ÷ 2; x = copy(sc[:, end])
    for k in eachindex(M.kcap)
        a, b = V.φ[V.P.E.sys.link_bus0[k]] > 0, V.φ[V.P.E.sys.link_bus1[k]] > 0; a == b && continue
        for t in 1:T, c in 1:V.C
            x[c] += (a ? 1 : -1) * (t <= h ? 1 : -1) * M.kcap[k] * clamp(S.u[c, t, k], -1.0, 1.0) * M.Δt / 1e6
        end
    end
    return x
end

function loop_run(V, G_, arm, S, minutes, maxsw, out; seed)
    T, C, N = V.M.T, V.C, V.M.N; G, GN = G_.G, G_.GN; terms = split(arm, "+")
    ea, ek = collect(zip(G.bus0, G.bus1)), collect(zip(G.lbus0, G.lbus1)); levels = V.P.E.parts[1:end-1]
    m = DV.gas_merges(N, ea, ek, levels); law = DV.near_law(GN, m); βv = V.P.βv; cvdt = V.M.c_viol * V.M.Δt
    tree(d0, halo) = halo === nothing ? DV.gas_tree(G, V.P.E.sys, levels; merges=m) : DV.gas_tree(G, V.P.E.sys, levels; d0, halo, merges=m)
    trees = Dict{Char,Any}(t[1] => t[1] == 'C' ? tree(0, nothing) : t[1] == 'L' ? tree(3, 1) : tree(0, 1) for t in terms if t[1] in "CLNM")
    loops = Dict(t[1] => loop_templates(G, GN, t[1]) for t in terms if t[1] in "OP"); touched = haskey(trees, 'N') || haskey(trees, 'M') ? ones(Int, length(m)) : nothing
    rows = Matrix{Float64}[]; secs = Dict{String,Float64}(); info = Dict{String,Any}()
    function record!()
        _, parts = DV.cost_parts(V.M, S); _, K, sc = observe_upair(V, S, parts); col(n) = sc[:, findfirst(==(n), SCNAMES)]
        push!(rows, hcat(sys(K, V, "hydro"), sc[:, end], net_export(V, S, sc), col("gas_halves_x_country_TWh"), col("op")))
    end
    full = get(ENV, "LOOP_FULL", "0") == "1"; pl = full ? V.pl((DV.FAMILIES_FAST..., :slevel)) : nothing
    record!(); t0 = time(); sw = 0
    while sw < maxsw && time() - t0 < 60minutes
        sw += 1
        if full                                        # as in gcomb_check.jl
            st, _ = DV.run_sweeps_g(flat_of(V, S), DV.guard_zeros(C, length(pl.fams)), pl.cp, pl.sp, pl.k, pl.dev, 1, sweep_rngs(seed, sw, 0, 1)[1], Val(pl.fams))
            DV.unflat!(S, st)
        end
        r0, p0 = DV.cost_parts(V.M, S); r = copy(r0)
        dc = copy(DV.upair_sweep!(S.e, S.ω, r, V.M, V.ks, V.kg, V.units, βv, sweep_rngs(seed, sw, 1, N); ndraw=T).dcost)
        for term in terms
            t1 = time(); k = term[1]; n = length(term) > 1 ? parse(Int, term[2:end]) : 0
            if k in "OP"
                d, mv, held = loop_sweep!(S.θ, S.u, V.M, loops[k], βv, sweep_rngs(seed, sw, 7, C), cvdt); dc .+= d
                info["loops $k"] = size(loops[k].Df, 2) - 1; info["mean |x| per loop draw, MW ($k)"] = round(mv; digits=1); info["held share ($k)"] = round(held; digits=4)
            elseif k == 'G'
                dc .+= DV.gpair_sweep!(S.θ, S.u, S.ω, r, V.M, G, GN, βv, sweep_rngs(seed, sw, 3, C); ndraw=n).dcost
            elseif k in "CL"
                dc .+= DV.gcell_sweep!(S.θ, S.u, S.ω, r, V.M, G, GN, trees[k], βv, sweep_rngs(seed, sw, 4, C)).dcost
            elseif k == 'M'
                dc .+= DV.gnear_local_sweep!(S.θ, S.u, S.ω, r, V.M, G, GN, law, trees[k], βv, sweep_rngs(seed, sw, 5, C); ndraw=n, touched)[1].dcost
            else
                dc .+= DV.gnear_sweep!(S.θ, S.u, S.ω, r, V.M, G, GN, law, βv, sweep_rngs(seed, sw, 5, C); ndraw=n, touched)[1].dcost
            end
            sw > 1 && (secs[String(term)] = get(secs, String(term), 0.0) + time() - t1)
        end
        rn, pn = DV.cost_parts(V.M, S); drift = maximum(abs.(rn .- r)); mism = maximum(abs.((pn.op .- p0.op) .- dc))
        drift < 1e-2 || error("sweep $sw: residuals drifted by $drift MW"); mism < 1e-8 * maximum(abs.(p0.op)) + 1 || error("sweep $sw: cost off by $mism EUR")
        info["worst residual drift, MW"] = max(get(info, "worst residual drift, MW", 0.0), drift); info["worst cost mismatch, EUR"] = max(get(info, "worst cost mismatch, EUR", 0.0), mism)
        record!()
        if sw % 100 == 0 || sw == maxsw
            open(io -> (println(io, "sweep,chain,", join(OBS4, ",")); for (s, x) in enumerate(rows), c in 1:C; println(io, s - 1, ",", c, ",", join((@sprintf("%.10g", v) for v in x[c, :]), ",")); end),
                 joinpath(out, "history.csv"), "w")
            println("$arm sweep $sw, $(round((time() - t0) / 60; digits=1)) min; ", join(("$k $v" for (k, v) in sort(collect(info); by=first)), "; ")); flush(stdout)
        end
    end
    println("$arm done, $sw sweeps; seconds per sweep: ", join(("$k $(round(v / max(sw - 1, 1); digits=3))" for (k, v) in secs), ", "))
end

"τ_100 of every observable as `lagtable`; the variance of each chain pooled over the runs given."
function loop_lags(dirs; skip=100)
    read1(d) = (l = readlines(joinpath(d, "history.csv")); X = [parse.(Float64, split(s, ",")) for s in l[2:end]]; C = Int(maximum(x[2] for x in X)); n = length(X) ÷ C;
                [X[(s-1)*C+c][2+o] for s in 1:n, c in 1:C, o in 1:length(OBS4)])
    A = Dict(basename(rstrip(d, '/')) => read1(d) for d in dirs); C = size(first(values(A)), 2)
    for (o, name) in enumerate(OBS4)
        mv = [(v = reduce(vcat, [X[skip+1:end, c, o] for X in values(A)]); (mean(v), var(v))) for c in 1:C]
        println("$name: pooled sd per chain ", join((@sprintf("%.3g", sqrt(x[2])) for x in mv), " "))
        for k in sort(collect(keys(A)))
            X = A[k]; ρ = [(x = X[skip+1:end, c, o]; n = length(x); [1 - sum(abs2, x[1+l:n] .- x[1:n-l]) / (n - l) / 2mv[c][2] for l in 1:100]) for c in 1:C]; m = mean(ρ); τ = [1 + 2sum(r) for r in ρ]
            @printf("  %-22s %5d sweeps  rho(10) %5.2f rho(30) %5.2f rho(100) %5.2f  tau_100 %6.1f +- %-5.1f sd in the run %.3g\n", k, size(X, 1) - 1, m[10], m[30], m[100], mean(τ), std(τ) / 2,
                    mean(std(X[skip+1:end, c, o]) for c in 1:C))
        end
    end
end

if ARGS[1] == "lags"
    loop_lags(ARGS[2:end])
else
    cfgfile, arm, start, minutes, maxsw, root = ARGS[1], ARGS[2], ARGS[3], parse(Float64, ARGS[4]), parse(Int, ARGS[5]), ARGS[6]
    cfg = ML.load_config(cfgfile); cfg.cache_dir = get(ENV, "UPAIR_CACHE", "results/upair/cache"); cfg.cache_mirror = ""
    V = start == "ctrl" ? upair_setup("ctrl") : upair_setup("far"; cfg)
    start == "ctrl" || (read_opmix_snapshot!(start, V.S) === nothing && error("no state $start"))
    out = joinpath(root, "n$(V.M.N)_$arm" * (get(ENV, "LOOP_FULL", "0") == "1" ? "_full" : "")); arm == "check" || mkpath(out)
    arm == "check" ? loop_quantiles(V, gpair_setup(V), V.S) : loop_run(V, gpair_setup(V), arm, deepcopy(V.S), minutes, maxsw, out; seed=parse(Int, get(ENV, "GCOMB_SEED", string(cfg.seed))))
end
