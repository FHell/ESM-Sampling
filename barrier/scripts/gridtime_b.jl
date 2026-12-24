# E51, grid and time together (theory/NEXT_EXPERIMENTS.md, X1) at the present density (b = 0): the meshed grid with a store at every fourth node.
# Per round: T random pairs of steps for every store (src/pairs.jl), with arm "PG" also N gas exchanges per step between two random nodes of the
# whole grid, then the shift of every store's level path and one pass along the computed directions. All of them are exact for pi.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/gridtime_b.jl [CONFIG.toml] SPEC ARM K ROUNDS SEED [burn=1000] [limit=SECONDS per start] [dir=DIR] [dirs=tree|local] [reach=99|r1|r0.5] [check]
# SPEC: gt:16x64:4 (seasonal stores, 0.1 T hours), gt:16x64:4:short (6 steps) or grid:16 (one step, no stores); SEED: of the grid and of the chains. ARM: P or PG. K: one number, or several
# with commas, taken in turn from round to round.
# dirs=local: directions of single steps and of one chain over the year per store node, followers within `reach` hops (src/local.jl); the name gets L<reach>.
# CONFIG (campaigns, hpc/run.sh): the directory of its `out` is DIR, its `stop_file` ends the run with exit code 75; without it DIR = /p/tmp/hellmann/esm/runs/E51x.
# Output: DIR/<name>.jls as stage_b.jl (for growth_b.jl, batch_tau.jl); DIR/snapshot_<name>.<A|B>.states.f32: every 10th state after the burn-in, Float32, n
# numbers per state in the polytope's order. A stopped run continues from DIR/snapshot_<name>.<A|B>.part.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, SparseArrays, Random, LinearAlgebra, TOML
const BR = Barrier
BLAS.set_num_threads(1)
Base.include(Main, joinpath(@__DIR__, "systems.jl"))
save(f, d) = (serialize(f * ".tmp", d); mv(f * ".tmp", f; force=true))

"One unit more leaves node i, one less node j: changes of the angles and of the lines' distances per unit at every node (against the reference node)."
struct GasPairs
    N::Int; T::Int
    X::Matrix{Float64}; W::Matrix{Float64}                # line limits x N, angles x N: the same at every step
    line::Matrix{Int}; th::Matrix{Int}; g::Matrix{Int}; glo::Matrix{Int}; ghi::Matrix{Int}; dump::Matrix{Int}      # positions, one column per step
    price::Float64                                        # beta (gas + dump) per MW and step
end
function GasPairs(sys, pl)
    A = sys.P.A; T = sys.T; nt(k) = reshape(findall(==(k), sys.kind), :, T); N = size(nt(:dump), 1); ref = cld(N, 2)
    g = reshape([a.i[1] for a in sys.q[:gas]], N, T); nlev = sum(length, sys.stores; init=0); per = (size(A, 2) - nlev) ÷ T
    th = [nlev + (t - 1) * per + n for n in 1:N-1, t in 1:T]; dump, line = nt(:dump), nt(:line); ip, il = invperm(pl.S.perm), invperm(pl.lperm)
    K = Matrix(A[dump[:, 1], th[:, 1]]); L = Matrix(A[line[:, 1], th[:, 1]]); keep = setdiff(1:N, ref)        # dump = own - outflow(angles)
    all(A[dump[:, t], th[:, t]] == A[dump[:, 1], th[:, 1]] && A[line[:, t], th[:, t]] == A[line[:, 1], th[:, 1]] for t in 1:T) || error("the grid differs between steps")
    W = zeros(N - 1, N); F = lu(K[keep, :]); for (q, n) in enumerate(keep); e = zeros(N - 1); e[q] = -1; W[:, n] = F \ e; end
    return GasPairs(N, T, L * W, W, il[line], ip[th], ip[g], il[nt(:gas_lo)], il[nt(:gas_hi)], il[dump], pl.P.beta * BR.HOURS * (BR.PRICE.gas + BR.PRICE.dump))
end
function inside(rng, z, lo, hi)
    for _ in 1:100; h = BR.trunc_exp(1 - rand(rng), -z, lo, hi); lo < h < hi && return h; end
    return lo
end
"Heat bath of pi along one exchange at step t: gas (gi, gj) or dump takes it at either end. Returns the size of the move, MW."
function gpair!(C, Z::GasPairs, t, i, j, gi, gj, rng)
    u, X = C.u, Z.X; up = dn = 0.0                        # largest and smallest relative change per unit
    @inbounds for q in axes(X, 1)
        d = X[q, i] - X[q, j]; r = ifelse(abs(d) > 1e-12, d / u[Z.line[q, t]], 0.0); up = ifelse(r > up, r, up); dn = ifelse(r < dn, r, dn)
    end
    # the two ends, each as its pair of changes per unit (dump: one of them twice)
    e1, e2 = gi ? (1 / u[Z.glo[i, t]], -1 / u[Z.ghi[i, t]]) : (-1 / u[Z.dump[i, t]], -1 / u[Z.dump[i, t]])
    e3, e4 = gj ? (-1 / u[Z.glo[j, t]], 1 / u[Z.ghi[j, t]]) : (1 / u[Z.dump[j, t]], 1 / u[Z.dump[j, t]])
    lo, hi = -1 / max(up, e1, e2, e3, e4), -1 / min(dn, e1, e2, e3, e4); add(a, d) = (u[a] = max(u[a] + d, BR.TINY)); z = Z.price * (gi - gj); lo < hi || return 0.0
    h = inside(rng, z, lo, hi); lo < h < hi || return 0.0
    @inbounds for q in axes(X, 1); d = X[q, i] - X[q, j]; abs(d) > 1e-12 && add(Z.line[q, t], h * d); end
    @inbounds for q in axes(Z.W, 1); C.x[Z.th[q, t]] += h * (Z.W[q, i] - Z.W[q, j]); end
    if gi; C.x[Z.g[i, t]] += h; add(Z.glo[i, t], h); add(Z.ghi[i, t], -h); else add(Z.dump[i, t], -h); end
    if gj; C.x[Z.g[j, t]] -= h; add(Z.glo[j, t], -h); add(Z.ghi[j, t], h); else add(Z.dump[j, t], h); end
    return h
end
"N exchanges at every step; steps run in parallel, the result does not depend on the number of threads."
function gpairs!(C, Z::GasPairs)
    BR.run_chunks(min(C.ntask, Z.T), Z.T) do t, _
        rng = BR.keyed(C.seed, C.round, 1 << 28, t)
        for _ in 1:Z.N; i = rand(rng, 1:Z.N); j = rand(rng, 1:Z.N-1); j += j >= i; gpair!(C, Z, t, i, j, rand(rng, Bool), rand(rng, Bool), rng); end
    end
end

"More to look at than the system's own observables: half-year contrast of single stores, and stores next to each other one up, the other down."
function more!(sys)
    ns = length(sys.stores); T = sys.T; ns > 1 || return
    lev(q, w) = BR.Aff(copy(sys.stores[q]), w ./ sys.scale[sys.stores[q][1]], 0.0); half = [t <= T ÷ 2 ? 2 / T : -2 / T for t in 1:T]
    for q in unique(round.(Int, range(1, ns; length=min(ns, 4)))); push!(sys.obs, "contrast of store $q" => lev(q, half)); end
    for q in unique(round.(Int, range(1, ns - 1; length=min(ns - 1, 4)))); push!(sys.obs, "store $q up $(q+1) down" => lev(q, fill(1 / T, T)) - lev(q + 1, fill(1 / T, T))); end
end
function check(sys, pl, x0, PM, GP)
    C = BR.Chain(pl, x0; k=2.0, seed=5, shifts=BR.level_shifts(sys)); v = similar(C.u); P = sys.P; ip = invperm(pl.S.perm); rng = Xoshiro(4); worst = 0.0
    for r in 1:200; C.round += 1; BR.pairs!(C, PM); gpairs!(C, GP); end
    BR.slack!(v, pl, C.x); println("check: 200 rounds of pairs keep the distances to $(maximum(abs, v .- C.u)) MW; smallest distance $(minimum(v)); moved up to $(maximum(abs, C.x .- x0[pl.S.perm]))")
    for _ in 1:2000                                       # the exchange: slope of the cost, and nothing moves but lines and the two ends
        t, i = rand(rng, 1:GP.T), rand(rng, 1:GP.N); j = mod1(i + rand(rng, 1:GP.N-1), GP.N); gi, gj = rand(rng, Bool), rand(rng, Bool); x = copy(C.x); u = copy(C.u)
        h = gpair!(C, GP, t, i, j, gi, gj, rng); abs(h) < 1 && continue
        worst = max(worst, abs(dot(pl.bc, C.x .- x) / h - GP.price * (gi - gj)) / GP.price); allowed = Set(vcat(GP.line[:, t], [M[n, t] for M in (GP.glo, GP.ghi, GP.dump) for n in (i, j)]))
        d = BR.slack!(v, pl, C.x) .- BR.slack!(similar(v), pl, x); all(a in allowed || abs(d[a]) < 1e-6 for a in eachindex(d)) || error("an exchange moves another limit")
    end
    println("check: slope of the cost of an exchange off by $worst (relative)")
    worst = 0.0
    for S in sys.lines, _ in 1:50                         # pairs in time: the direction touches the store's own limits only, as pairs.jl assumes
        ch = BR.draw_pair(rng, S); d = P.A * BR.pair_direction(size(P.A, 2), S, ch...); own = Set(S.lim); worst = max(worst, maximum(abs(d[a]) for a in eachindex(d) if !(a in own)))
    end
    println("check: pairs in time move limits outside their store and node by $worst")
end
function chain(sys, dirs, pl, R, x0, PM, GP; ks, n, seed, burn, limit, file, states, stop)
    C = BR.Chain(dirs, x0; k=ks[1], seed, shifts=BR.level_shifts(sys)); X = zeros(Float32, length(R.names) + 2, n); row = zeros(length(R.names) + 2); done = 0; tm = zeros(5); from = 0; loc = C.loc !== nothing
    if isfile(file); s = deserialize(file); done = size(s.X, 2); C.x .= s.x; C.u .= s.u; C.round = s.round; C.pass = 1; X[:, 1:done] .= s.X; tm .= s.tm; from = done; println("continues after round $done"); end
    kept(i) = max(0, (i - burn) ÷ 10); nc = length(C.x); open(f -> truncate(f, 4nc * kept(done)), states, isfile(states) ? "r+" : "w")
    note() = save(file, (; X=X[:, 1:done], x=C.x, u=C.u, round=C.round, tm)); t0 = ts = time(); C.time .= 0; loc && (C.loc.time .= 0); halt = false; ip = pl.S.perm; y = zeros(Float32, nc)
    while done < n && !halt && time() - t0 < limit
        length(ks) > 1 && (C.p = ks[mod1(done + 1, length(ks))]; C.k .= C.p; C.q .= C.p)      # b = 0; the round number alone sets k: exact
        PM === nothing || (tm[1] += @elapsed BR.pairs!(C, PM)); GP === nothing || (tm[2] += @elapsed gpairs!(C, GP)); BR.step!(C, 1); done += 1
        BR.record!(row, R, C); X[:, done] .= row
        done > burn && (done - burn) % 10 == 0 && (y[ip] .= C.x; open(f -> write(f, y), states, "a"))
        if done % 20 == 0; halt = stop != "" && isfile(stop); time() - ts > 300 && (tm[3:5] .+= C.time; C.time .= 0; note(); ts = time(); println("round $done"); flush(stdout)); end
    end
    tm[3:5] .+= C.time; note(); nr = max(done - from, 1); c = loc ? BR.local_counts(C) : (chains=(draws=0, evals=0.0, terms=0.0), steps=(draws=sum(w.draws for w in C.work), evals=sum(w.evals for w in C.work) / max(1, sum(w.draws for w in C.work)), terms=float(sum(w.terms for w in C.work))))
    return (; X=X[:, 1:done], tm=tm ./ done, C, halt, tl=loc ? C.loc.time ./ nr : zeros(6), evals=(c.steps.evals, c.chains.evals), terms=(c.steps.terms / nr, c.chains.terms / nr))
end
function main(args)
    a = filter(z -> !occursin("=", z), args); o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); cfg = endswith(a[1], ".toml") ? TOML.parsefile(popfirst!(a)) : Dict()
    spec, arm, ks, n, seed = a[1], a[2], parse.(Float64, split(a[3], ",")), parse(Int, a[4]), parse(Int, a[5]); k = length(ks) == 1 ? ks[1] : a[3]; arm in ("P", "PG") || error("arm $arm"); burn = parse(Int, get(o, "burn", "1000"))
    reach = BR.parse_reach(get(o, "reach", "99")); loc = (q = get(o, "dirs", "tree"); q in ("tree", "local") || error("dirs=$q"); q == "local"); arm_ = loc ? "$(arm)L$reach" : arm
    dir = haskey(cfg, "out") ? dirname(cfg["out"]) : String(get(o, "dir", "/p/tmp/hellmann/esm/runs/E51x")); mkpath(dir); stop = get(cfg, "stop_file", ""); limit = parse(Float64, get(o, "limit", "Inf"))
    sys = make(spec, seed); more!(sys); name = "$(sys.name)$(sys.T == 1 ? "" : endswith(spec, "short") ? "short" : "season")_zero$(arm_)_kappa$(k)_np1_s$seed"
    base = joinpath(dir, "snapshot_$name")                # hpc/run.sh leaves files of this name out of the archive
    ref = isfile(base * ".ref") ? deserialize(base * ".ref") : (t = @elapsed r = BR.references(sys); println("programs: $(round(t)) s"); save(base * ".ref", r); r)
    P = BR.weigh(sys, "zero"); dirs = loc ? BR.LocalPlan(sys, P; reach) : BR.Plan(P; order=sys.order); pl = loc ? dirs.pl : dirs; R = BR.Record(sys, pl, ref); PM = isempty(sys.lines) ? nothing : BR.PairMoves(pl, sys.lines); GP = arm == "PG" ? GasPairs(sys, pl) : nothing
    if "check" in a; check(sys, pl, ref.starts[1], PM, GasPairs(sys, pl)); flush(stdout); end
    println("$name: n $(length(pl.bc)), m $(length(pl.a0)), $(Threads.nthreads()) threads"); flush(stdout)
    rs = map(1:2) do s
        r = chain(sys, dirs, pl, R, ref.starts[s], PM, GP; ks, n, seed=100seed + s, burn, limit, file="$base.$("AB"[s]).part", states="$base.$("AB"[s]).states.f32", stop)
        r.halt && (println("stopped by $stop"); exit(75)); r
    end
    op = loc ? dirs.ops : BR.op_counts(pl.S); c = (n=length(pl.bc), m=length(pl.a0), height=loc ? op.height : BR.height(pl.S), nnzL=loc ? 0 : op.nnzL, factor=loc ? op.step_factor + op.chain_factor : op.factor, directions=loc ? op.step_directions + op.answers : op.directions + sum(diff(pl.offd)) * length(pl.Av) / length(pl.a0),
        touched=loc ? op.step_touched + op.chain_touched : pl.offd[end], terms=sum(rs[1].terms), evals=rs[1].evals[1],  s_gamma=rs[1].tm[3], s_factor=rs[1].tm[4], s_pass=rs[1].tm[5])
    save(joinpath(dir, name * ".jls"), (; system=replace(name, r"_zero.*" => ""), weights="zero$arm_", kappa=k, np=1, seed, names=R.names, nobs=length(sys.obs) + 1, X=[r.X for r in rs], cost=c, drift=maximum(r.C.drift for r in rs), shift=true,
        kept=sum(r.C.kept for r in rs), lost=sum(r.C.lost for r in rs), pass_s=[sum(r.tm) for r in rs], T=sys.T, tm=[r.tm for r in rs], tl=[r.tl for r in rs], terms=[r.terms for r in rs], evals=[r.evals for r in rs], ops=loc ? op : nothing))
    @printf("%s: %d + %d rounds; ms per round: pairs in time %.2f, gas exchanges %.2f, shifts+Gamma %.2f, factor %.2f, levels %.2f\n", name, size(rs[1].X, 2), size(rs[2].X, 2), (1e3 .* rs[1].tm)...)
    @printf("operations per round, millions: factor %.3g, directions %.3g, limits x evaluations %.3g", c.factor / 1e6, c.directions / 1e6, c.terms / 1e6)
    loc && @printf(" (steps: %.3g, %.3g, %.3g x %.1f; chains: %.3g, %.3g, %.3g x %.1f)\nms per round: steps' factors %.2f, steps %.2f, answers %.2f, chains' factors %.2f, chains %.2f, followers %.2f", op.step_factor / 1e6, op.step_directions / 1e6, op.step_touched / 1e6, rs[1].evals[1],
        op.chain_factor / 1e6, op.answers / 1e6, op.chain_touched / 1e6, rs[1].evals[2], (1e3 .* rs[1].tl)...); println()
end
main(ARGS)
