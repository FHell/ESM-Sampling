# E55 (docs/barrier_test.md, "The worst ratio"; theory/NEXT_EXPERIMENTS.md X2): C(V), the largest Var f / D(f) over the linear f = g.x of a space V,
# on the kept states of H33 (grids, k = 4) and H35 (real grids, form that can burn, reach 99). Density exp(-beta c.x) on u = A x + a0 >= 0.
# D(f) = E g'G^-1 g, G = sum a a'/u^2  +  sum_stores E Var(f | shift of the store's level path)  +  sum_stores T E_pair E Var(f | line of the pair).
#   nice -n 19 julia --project=. -t 4 barrier/scripts/worst_ratio.jl check
#   nice -n 19 julia --project=. -t 4 barrier/scripts/worst_ratio.jl run CASE... [n1=STATES of the first term per start, all] [draws=pairs per store and state] [limit=800]
#   nice -n 19 julia --project=. -t 1 barrier/scripts/worst_ratio.jl report
# CASE: NxT:season|short:SEED (grids) or n40|n76|n256:SEED (real), with :A or :B for one start only. Sums per case and start go to
# results/barrier/e55/CASE.<start>.jls (an existing file is kept); `report` reads them all.
# V: mean level of the stores of each quarter (real: each carrier) in each eighth of the horizon, gas minus dump per quarter and eighth, gas, dump,
# cost. Two more columns (mean level of all stores, its half-year contrast) are only looked at. Quarters: grids by position; real grids the cells of
# the balanced cuts bcut2, bcut3 (nodes in none of them are in no quarter). A distance below the rounding of the Float32 states is raised to it.
# The function is found on one start and its ratio read off on the other ("A>B": found on A). Errors: over the grids (seeds) and by a jackknife over
# five blocks of the states. The first term takes distances of at least FLOOR. Dependent functions: eigenvalues of the correlation matrix of the
# functions (both starts) below 1e-10 of the largest are dropped; functions of zero variance are left out.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl")); const BR = Barrier
using LinearAlgebra, SparseArrays, Statistics, Printf, Random, Serialization
include(joinpath(@__DIR__, "systems.jl")); BLAS.set_num_threads(1)
const OUT = normpath(joinpath(@__DIR__, "..", "..", "results", "barrier", "e55"))
const DATA = "/p/projects/coen/esm/campaigns/H35/data"; const RUNS = "/p/tmp/hellmann/esm/runs"
const NB = 5; const NV = 67; const NC = 69
const FLOOR = 0.03            # MW: smallest distance in G (first term); below about this the factorisation drops pivots (see `check`)

# ---- systems and functions ----
struct Case
    sys::BR.System; P::BR.Polytope; W::SparseMatrixCSC{Float64,Int}; names::Vector{String}; states::Function
end
eighth(t, T) = cld(8t, T)
"columns from lists of (coordinate, coefficient)"
function columns(n, cols)
    I = Int[]; J = Int[]; V = Float64[]
    for (j, c) in enumerate(cols), (i, v) in c; push!(I, i); push!(J, j); push!(V, v); end
    return sparse(I, J, V, n, length(cols))
end
addaff!(c, a::BR.Aff, f) = for q in eachindex(a.i); push!(c, (a.i[q], f * a.v[q])); end
function functions(sys, P, groups, gname, gas, dump, gq, dq)
    T = sys.T; ng = length(groups); cols = [Tuple{Int,Float64}[] for _ in 1:NC]; names = String[]
    for (g, S) in enumerate(groups), e in 1:8
        ts = [t for t in 1:T if eighth(t, T) == e]
        for s in S, t in ts; push!(cols[8(g-1)+e], (sys.stores[s][t], 1 / (length(S) * length(ts)))); end
        push!(names, "L $(gname[g]) e$e")
    end
    for q in 1:4, e in 1:8
        c = cols[8ng+8(q-1)+e]
        for t in 1:T
            eighth(t, T) == e || continue
            for i in gq[q]; addaff!(c, gas(t, i), 1.0); end
            for i in dq[q]; addaff!(c, dump(t, i), -1.0); end
        end
        push!(names, "G-D q$q e$e")
    end
    return cols, names
end
function totals!(cols, names, sys, P, gasall, dumpall)
    for a in gasall; addaff!(cols[65], a, 1.0); end
    for a in dumpall; addaff!(cols[66], a, 1.0); end
    for i in eachindex(P.c); P.c[i] != 0 && push!(cols[67], (i, P.c[i])); end
    T = sys.T; ns = length(sys.stores)
    for s in 1:ns, t in 1:T
        push!(cols[68], (sys.stores[s][t], 1 / (ns * T))); push!(cols[69], (sys.stores[s][t], (t <= T ÷ 2 ? 2 : -2) / (ns * T)))
    end
    append!(names, ["gas", "dump", "cost", "mean level", "half-year contrast"])
end
function grid_case(N, T, type, seed)
    sys = make("gt:$(N)x$(T):4$(type == "short" ? ":short" : "")", seed); P = BR.weigh(sys, "zero"); G = BR.grid_data(N; seed)
    quarter(n) = 1 + (G.pos[n][2] > G.L / 2) + 2 * (G.pos[n][1] > G.L / 2)
    groups = [[s for (s, S) in enumerate(sys.lines) if quarter(S.node) == q] for q in 1:4]; qn = [[n for n in 1:N if quarter(n) == q] for q in 1:4]
    length(sys.q[:gas]) == N * T == length(sys.q[:dump]) || error("gas and dump per node and step expected")
    cols, names = functions(sys, P, groups, ["q$q" for q in 1:4], (t, n) -> sys.q[:gas][(t-1)*N+n], (t, n) -> sys.q[:dump][(t-1)*N+n], qn, qn)
    totals!(cols, names, sys, P, sys.q[:gas], sys.q[:dump])
    pat = Regex("^snapshot_B4_N$(N)_T$(T)$(type)_zeroP(L99)?_kappa4\\.0_np1_s$seed\\.([AB])\\.states\\.f32\$")      # H33: chains by tree; H35: chains with followers anywhere
    files = [(joinpath(RUNS, h, d, f), match(pat, f)[2]) for h in ("H33", "H35") for d in readdir(joinpath(RUNS, h)) if isdir(joinpath(RUNS, h, d)) for f in readdir(joinpath(RUNS, h, d)) if occursin(pat, f)]
    states(s) = (c = [f for (f, q) in files if q == s]; isempty(c) ? error("no states $s of $N x $T $type, seed $seed") : first(c))      # H33 before H35
    return Case(sys, P, columns(size(P.A, 2), cols), names, states)
end
function real_case(size_, seed)
    d = deserialize(joinpath(DATA, "$(size_)_t24.jls")); R = BR.real_system(d; burn=true); sys = R.sys; P = BR.weigh(sys, "zero"); T = sys.T; N = d.N
    carriers = ["hydro", "PHS", "battery", "H2"]; groups = [findall(q -> d.scar[q] == c, R.stores) for c in carriers]; all(!isempty, groups) || error("a carrier without stores")
    cells = [d.cuts[9][1], d.cuts[9][2], d.cuts[10][1], d.cuts[10][2]]; units = findall(g -> d.ucar[g] == "gas", R.units); nu = length(R.units)
    gq = [[i for i in units if d.unode[R.units[i]] in cells[q]] for q in 1:4]
    gas(t, i) = sys.q[:unit][(t-1)*nu+i]; dump(t, n) = sys.q[:dump][(t-1)*N+n]
    cols, names = functions(sys, P, groups, carriers, gas, dump, gq, cells)
    totals!(cols, names, sys, P, [gas(t, i) for t in 1:T for i in units], sys.q[:dump])
    println("$size_: nodes in the four quarters $(length.(cells)), of $N")
    function states(s)
        pat = "snapshot_C_$(s)_k4_np1_s$(seed)L99_$(size_)_t24.states.f32"
        return only(filter(isfile, [joinpath(RUNS, "H35", q, pat) for q in readdir(joinpath(RUNS, "H35")) if startswith(q, "H35-$(size_)_t24-")]))
    end
    return Case(sys, P, columns(size(P.A, 2), cols), names, states)
end
function load(key)
    p = split(key, ":")
    startswith(p[1], "n") && return real_case(String(p[1]), parse(Int, p[2]))
    N, T = parse.(Int, split(p[1], "x")); return grid_case(N, T, String(p[2]), parse(Int, p[3]))
end

# ---- the three terms ----
"distances of the columns of X (limits x states), raised to the rounding of Float32; returns U and the number raised"
function distances(P, X)
    U = P.A * X .+ P.a0; R = (abs.(P.A) * abs.(X) .+ abs.(P.a0)) .* 2.0^-24 .+ 1e-6; k = count(U .< R); U .= max.(U, R); return U, k
end
"variance of the density exp(-s t) on [lo, hi]"
function linevar(lo, hi, s)
    L = hi - lo; L > 0 || return 0.0; z = abs(s) * L
    isfinite(L) || return 1 / s^2
    z < 0.1 && return L^2 * (1 / 12 - z^2 / 240 + z^4 / 6048)
    return L^2 * (1 / z^2 - exp(-z) / expm1(-z)^2)
end
"Y (functions x positions) <- Y L^-T, column by column: then Y Y' = g'M^-1 g"
function forward!(Y, S, Lx)
    nv = size(Y, 1)
    @inbounds for j in 1:size(Y, 2)
        d = 1 / Lx[S.Lp[j]]; @simd for i in 1:nv; Y[i, j] *= d; end
        for p in S.Lp[j]+1:S.Lp[j+1]-1
            r = S.Li[p]; l = Lx[p]; @simd ivdep for i in 1:nv; Y[i, r] -= l * Y[i, j]; end
        end
    end
    return Y
end
"W'G^-1 W of the state with distances u (order of the polytope) by the tree; returns it and the pivots lost"
function first_term!(C, Y, Wp, u; floor=FLOOR)
    pl = C.pl; C.u .= max.(view(u, pl.lperm), floor); C.r .= sqrt.(C.q) ./ C.u; lost = BR.factor!(C); Y .= Wp; forward!(Y, pl.S, C.Lx)
    return BLAS.syrk('U', 'N', 1.0, Y), lost
end
"interval and slope of a pair (the rules of BR.pair!), u in the order of the polytope"
function pair_interval(u, S::BR.StoreLines, c, s, l, c1, g1, c2, g2)
    T = length(S.lev); a, z = s == 1 ? T : s - 1, mod1(s + l - 1, T); hi, lo, slope = Inf, -Inf, 0.0
    f1 = c1 ? 1 / S.ein : S.eout; f2 = -(c2 ? 1 / S.ein : S.eout)
    @inbounds begin
        for (t, f, by, g) in ((a, f1, c1, g1), (z, f2, c2, g2))
            k = by ? 3 : 5; d = by ? f : -f
            lo, hi = BR.narrow(lo, hi, u[S.lim[k, t]], d); lo, hi = BR.narrow(lo, hi, u[S.lim[k+1, t]], -d)
            by && (slope += c[S.ch[t]] * f)
            if g
                lo, hi = BR.narrow(lo, hi, u[S.lim[7, t]], f); lo, hi = BR.narrow(lo, hi, u[S.lim[8, t]], -f); slope += c[S.gas[t]] * f
            else
                lo, hi = BR.narrow(lo, hi, u[S.lim[9, t]], -f)
            end
        end
        for t0 in s:s+l-1
            t = t0 > T ? t0 - T : t0
            lo = max(lo, -u[S.lim[1, t]]); hi = min(hi, u[S.lim[2, t]]); slope += c[S.lev[t]]
        end
    end
    return lo, hi, slope
end
"sums of the rows of Wt (functions x coordinates) over the levels of one store, cyclic: column t+1 is the sum of the first t steps of 1..2T"
function prefix(Wt, lev)
    T = length(lev); Q = zeros(size(Wt, 1), 2T + 1)
    for t in 1:2T; @views Q[:, t+1] .= Q[:, t] .+ Wt[:, lev[mod1(t, T)]]; end
    return Q
end
"g.d of a pair for every function, into v"
function pair_g!(v, Wt, Q, S, s, l, c1, g1, c2, g2)
    T = length(S.lev); @views v .= Q[:, s+l] .- Q[:, s]
    for (t, h, by, g) in ((mod1(s - 1, T), 1.0, c1, g1), (mod1(s + l - 1, T), -1.0, c2, g2))
        f = by ? h / S.ein : h * S.eout
        by && isempty(S.dump) && (@views v .+= f .* Wt[:, S.ch[t]]); g && (@views v .+= f .* Wt[:, S.gas[t]])
    end
    return v
end
struct Shifts; i::Vector{Vector{Int}}; d::Vector{Vector{Float64}}; s::Vector{Float64}; g::Matrix{Float64}; end
function Shifts(sys, P, W)
    ws = BR.level_shifts(sys); ds = [sparse(P.A * w) for w in ws]
    return Shifts([d.nzind for d in ds], [d.nzval for d in ds], [dot(P.c, w) * P.beta for w in ws], reduce(hcat, [Vector(W' * w) for w in ws]))
end
function shift_var(u, Z::Shifts, s)
    lo, hi = -Inf, Inf
    for (i, d) in zip(Z.i[s], Z.d[s]); lo, hi = BR.narrow(lo, hi, u[i], d); end
    return linevar(lo, hi, Z.s[s])
end

"the sums of one start: per block of states (last index)"
function sums(K::Case, C0, file; n1=0, draws=0)
    sys, P, W = K.sys, K.P, K.W; n = size(P.A, 2); raw = reinterpret(Float32, read(file)); length(raw) % n == 0 || error("$file does not fit n = $n")
    X = Float64.(reshape(raw, n, :)); ns = size(X, 2); nst = length(sys.lines); T = sys.T; U, raised = distances(P, X)
    block = [min(NB, 1 + (i - 1) * NB ÷ ns) for i in 1:ns]
    F = Matrix(W' * X); cn = zeros(NB); cs = zeros(NC, NB); cq = zeros(NC, NC, NB)
    for b in 1:NB; Fb = F[:, block.==b]; cn[b] = size(Fb, 2); cs[:, b] = sum(Fb; dims=2); cq[:, :, b] = Fb * Fb'; end
    lk = ReentrantLock(); nt = Threads.nthreads()
    # shift and pairs
    Z = Shifts(sys, P, W); Wt = Matrix(W'); Q = [prefix(Wt, S.lev) for S in sys.lines]; draws = draws > 0 ? draws : clamp(cld(1_000_000, ns * nst), 64, 2000); h = draws ÷ 2
    sv = zeros(nst, NB); pp = zeros(NC, NC, 2, NB); c = P.beta .* P.c
    tp = @elapsed Threads.@threads :dynamic for i in 1:ns
        u = view(U, :, i); v = zeros(NC); B = [zeros(NC, 256) for _ in 1:2]; fill_ = [0, 0]; acc = [zeros(NC, NC) for _ in 1:2]
        flush_!(k) = (fill_[k] > 0 && BLAS.syrk!('U', 'N', 1.0, view(B[k], :, 1:fill_[k]), 1.0, acc[k]); fill_[k] = 0)
        var_ = [shift_var(u, Z, s) for s in 1:nst]
        for (s, S) in enumerate(sys.lines), k in 1:2
            rng = BR.keyed(Int(hash((basename(file), k)) % UInt32), i, 1, s)
            for _ in 1:h
                ch = BR.draw_pair(rng, S); lo, hi, slope = pair_interval(u, S, c, ch...); var = linevar(lo, hi, slope); var > 0 || continue
                pair_g!(v, Wt, Q[s], S, ch...); j = (fill_[k] += 1); @views B[k][:, j] .= sqrt(T * var / h) .* v; j == 256 && flush_!(k)
            end
        end
        foreach(flush_!, 1:2)
        lock(lk) do; b = block[i]; @views sv[:, b] .+= var_; for k in 1:2; @views pp[:, :, k, b] .+= acc[k]; end; end
    end
    # first term
    n1 = n1 > 0 ? min(n1, ns) : ns; ids = unique(round.(Int, range(1, ns; length=n1))); m1 = zeros(NC, NC, NB); n1b = zeros(NB); lost = Ref(0)
    Wp = Matrix(W')[:, C0[1].pl.S.perm]; pool = Channel{Int}(length(C0)); foreach(q -> put!(pool, q), eachindex(C0)); Ys = [similar(Wp) for _ in C0]
    t1 = @elapsed Threads.@threads :dynamic for i in ids
        q = take!(pool); M, l = first_term!(C0[q], Ys[q], Wp, view(U, :, i)); put!(pool, q)
        lock(lk) do; b = block[i]; @views m1[:, :, b] .+= Symmetric(M, :U); n1b[b] += 1; lost[] += l; end
    end
    for b in 1:NB, k in 1:2; pp[:, :, k, b] = Matrix(Symmetric(pp[:, :, k, b], :U)); end
    return (; cn, cs, cq, sv, pp, m1, n1b, shiftg=Z.g, draws, gram=Matrix(W' * W), names=K.names, n, nstates=ns, lost=lost[], raised=raised / length(U),
            s1=t1 * min(nt, length(ids)) / length(ids), sp=tp * min(nt, ns) / ns)
end
function chains(K::Case)
    pl = BR.Plan(K.P; order=K.sys.order); n = size(K.P.A, 2)
    raw = reinterpret(Float32, read(K.states("A"))); X = Float64.(reshape(raw, n, :)); x0 = vec(mean(X; dims=2))
    o = BR.op_counts(pl.S); @printf("  n %d, m %d, stores %d; factorisation %.3g operations, nnz(L) %.3g\n", n, size(K.P.A, 1), length(K.sys.lines), o.factor, o.nnzL)
    return [BR.Chain(pl, x0; k=4.0, ntask=1) for _ in 1:Threads.nthreads()]
end
function run_(cases, n1, draws, limit)
    mkpath(OUT); t0 = time()
    for case in cases
        p = split(case, ":"); starts = p[end] in ("A", "B") ? [String(pop!(p))] : ["A", "B"]; key = join(p, ":")
        todo = [s for s in starts if !isfile(joinpath(OUT, "$key.$s.jls"))]; isempty(todo) && continue
        time() - t0 > limit && (println("time limit: not started: $case"); continue)
        tb = @elapsed (K = load(key); C = chains(K))
        @printf("%s: built in %.0f s\n", key, tb)
        for s in todo
            t = @elapsed r = sums(K, C, K.states(s); n1, draws)
            serialize(joinpath(OUT, "$key.$s.jls"), r)
            @printf("  start %s: %d states, first term on %d, %d draws per store and state; seconds per state and thread: first term %.3g, shift+pairs %.3g; %.0f s; pivots lost %d; distances raised %.2g of all\n",
                    s, r.nstates, Int(sum(r.n1b)), r.draws, r.s1, r.sp, t, r.lost, r.raised); flush(stdout)
        end
        GC.gc()
    end
end

# ---- report ----
const VARIANTS = ("full", "half draws", "no pairs", "no shift", "first only")
"Cov and the D of every variant from the blocks in `keep`, of one or both starts"
function matrices(Rs, keep)
    n = sum(sum(r.cn[keep]) for r in Rs); s = sum(sum(r.cs[:, keep]; dims=2) for r in Rs); q = sum(sum(r.cq[:, :, keep]; dims=3) for r in Rs)[:, :, 1]
    C = q ./ n .- (s ./ n) * (s ./ n)'
    A = sum(sum(r.m1[:, :, keep]; dims=3) for r in Rs)[:, :, 1] ./ sum(sum(r.n1b[keep]) for r in Rs)
    g = Rs[1].shiftg; S = g * Diagonal(vec(sum(sum(r.sv[:, keep]; dims=2) for r in Rs)) ./ n) * g'
    P1 = sum(sum(r.pp[:, :, 1, keep]; dims=3) for r in Rs)[:, :, 1] ./ n; P2 = sum(sum(r.pp[:, :, 2, keep]; dims=3) for r in Rs)[:, :, 1] ./ n; Pm = (P1 .+ P2) ./ 2
    return Symmetric(C), Dict("full" => Symmetric(A .+ S .+ Pm), "half draws" => Symmetric(A .+ S .+ P1), "no pairs" => Symmetric(A .+ S), "no shift" => Symmetric(A .+ Pm), "first only" => Symmetric(A))
end
quad(M, v) = dot(v, M, v)
"basis of the functions used (scaled by sd; dependent directions dropped), their number, and the eigenvalues at the cut (relative)"
function basis(gram, C, cols)
    use = [j for j in cols if gram[j, j] > 0 && C[j, j] > 0]; sd = sqrt.(C[diagind(C)[use]])
    E = eigen(Symmetric(C[use, use] ./ (sd * sd'))); rel = E.values ./ E.values[end]; keep = rel .> 1e-10
    Q = zeros(NC, count(keep)); Q[use, :] = E.vectors[:, keep] ./ sd
    return Q, length(use), (minimum(rel[keep]), maximum(abs, rel[.!keep]; init=0.0))
end
"the worst function of (C, D) on the basis Q"
function worst(C, D, Q)
    L = cholesky(Symmetric(Q' * D * Q)).L; E = eigen(Symmetric(L \ (Q' * C * Q) / L')); v = Q * (L' \ E.vectors[:, end])
    return v ./ sqrt(quad(C, v)), E.values[end]
end
function analyse(R, cols; variants=VARIANTS)
    C, Ds = matrices(collect(R), 1:NB); Q, nfun, cut = basis(R[1].gram, C, cols)
    out = map(variants) do var
        cross(keep) = (M = [matrices([r], keep) for r in R]; [(v = worst(M[a][1], M[a][2][var], Q)[1]; b = 3 - a; quad(M[b][1], v) / quad(M[b][2][var], v)) for a in 1:2])
        ab = cross(1:NB); jk = [mean(cross(setdiff(1:NB, b))) for b in 1:NB]; v, mx = worst(C, Ds[var], Q)
        var => (; ab=ab[1], ba=ab[2], mean=mean(ab), se=sqrt((NB - 1) / NB * sum(abs2, jk .- mean(jk))), max=mx, v)
    end
    return Dict(out), C, Ds, nfun, size(Q, 2), cut
end
function describe(a, C, names, seed)
    v = a.v; sd = sqrt.(max.(diag(C), 0)); beta = v .* sd; used = findall(!=(0), beta[1:NV]); share(r) = sum(abs2, beta[r]) / sum(abs2, beta[1:NV])
    top = sort(used; by=j -> -abs(beta[j]))[1:min(8, end)]; corr(j) = sd[j] > 0 ? dot(C[j, :], v) / sd[j] : NaN
    @printf("  worst function, grid/seed %d (unit variance; coefficient x sd of its function; share of squared coefficients: levels %.2f, gas-dump %.2f, totals %.2f)\n", seed, share(1:32), share(33:64), share(65:67))
    println("    largest: ", join((@sprintf("%s %+.2f (corr %+.2f)", names[j], beta[j], corr(j)) for j in top), "; "))
    @printf("    correlation with gas %+.2f, dump %+.2f, cost %+.2f, mean level %+.2f, half-year contrast %+.2f\n", corr(65), corr(66), corr(67), corr(68), corr(69))
    println("    coefficients by eighth e1..e8:")
    for g in 0:7
        println("      ", rpad(join(split(names[8g+1])[1:end-1], " "), 10), join((@sprintf("%6.2f", beta[8g+e]) for e in 1:8)))
    end
end
function report()
    files = filter(f -> endswith(f, ".jls"), readdir(OUT)); found = Dict{String,Dict{Int,Dict{String,String}}}()
    for f in files
        m = match(r"^(.*):(\d+)\.([AB])\.jls$", f); m === nothing && continue
        get!(get!(found, String(m[1]), Dict()), parse(Int, m[2]), Dict())[String(m[3])] = joinpath(OUT, f)
    end
    order = ["16x64:season", "64x64:season", "256x64:season", "16x1024:season", "16x4096:season", "64x256:season", "16x64:short", "64x64:short", "256x64:short", "16x1024:short", "16x4096:short", "64x256:short", "n40", "n76", "n256"]
    total = Dict{Tuple{String,String},NTuple{3,Float64}}()
    for key in [k for k in order if haskey(found, k)]
        seeds = [s for s in sort!(collect(keys(found[key]))) if length(found[key][s]) == 2]; isempty(seeds) && continue
        real = startswith(key, "n"); left = vcat(1:16, 33:NV); res = []
        for s in seeds
            R = (deserialize(found[key][s]["A"]), deserialize(found[key][s]["B"])); a, C, Ds, nfun, rank, cut = analyse(R, 1:NV)
            same = real ? nothing : analyse(R, left; variants=("full",))[1]["full"]
            push!(res, (; s, R, a, C, D=Ds["full"], Ds, nfun, rank, cut, same))
        end
        r = res[1].R
        println("\n== $key: n $(r[1].n); $(join(("seed $(q.s): $(q.nfun) functions (rank $(q.rank), correlation eigenvalues at the cut $(@sprintf("%.0e | %.0e", q.cut...))), states $(q.R[1].nstates)/$(q.R[2].nstates), first term $(Int(sum(q.R[1].n1b)))/$(Int(sum(q.R[2].n1b)))" for q in res), "; "))")
        println("  C(V)         seed    A>B    B>A   mean  ±blocks  biased | mean (biased max) of: half draws | no pairs | no shift | first only", real ? "" : " | functions of 16 nodes")
        for q in res
            a = q.a; f = a["full"]
            @printf("  %17d %6.2f %6.2f %6.2f %8.2f %7.2f |%s", q.s, f.ab, f.ba, f.mean, f.se, f.max, join((@sprintf(" %7.2f (%7.2f)", a[v].mean, a[v].max) for v in VARIANTS[2:end]), " |"))
            q.same === nothing || @printf(" | %6.2f (%6.2f)", q.same.mean, q.same.max); println()
        end
        stat(get_, se_) = (x = [get_(q) for q in res]; e = [se_(q) for q in res]; (mean(x), length(x) > 1 ? std(x) / sqrt(length(x)) : 0.0, sqrt(sum(abs2, e)) / length(e)))
        for (tag, get_, se_) in vcat([(v, q -> q.a[v].mean, q -> q.a[v].se) for v in VARIANTS], [("max", q -> q.a["full"].max, q -> 0.0)],
                                      real ? [] : [("same", q -> q.same.mean, q -> q.same.se)])
            total[(key, tag)] = stat(get_, se_)
        end
        t = total[(key, "full")]
        @printf("  mean over %d: C %.2f ± %.2f (over grids/seeds) ± %.2f (blocks); biased %.2f; half draws %.2f, no pairs %.2f, no shift %.2f, first only %.2f\n", length(res), t..., total[(key, "max")][1],
                total[(key, "half draws")][1], total[(key, "no pairs")][1], total[(key, "no shift")][1], total[(key, "first only")][1])
        nm = r[1].names
        println("  named Var/D (biased none; by seed): ", join(("$(nm[j]) " * join((@sprintf("%.2f", q.C[j, j] / q.D[j, j]) for q in res), "/") for j in (67, 65, 66, 68, 69)), ", "))
        println("  shares of D (first, shift, pairs), seed $(res[1].s): ", join(map((67, 68, 69)) do j
            Ds = res[1].Ds; t = Ds["full"][j, j]; @sprintf("%s %.4f %.4f %.4f", nm[j], Ds["first only"][j, j] / t, (Ds["no pairs"][j, j] - Ds["first only"][j, j]) / t, (t - Ds["no pairs"][j, j]) / t)
        end, ", "))
        describe(res[1].a["full"], res[1].C, nm, res[1].s)
        for q in res[2:end]
            beta = q.a["full"].v .* sqrt.(max.(diag(q.C), 0)); top = sort(1:NV; by=j -> -abs(beta[j]))[1:5]
            println("    seed $(q.s): levels $(round(sum(abs2, beta[1:32]) / sum(abs2, beta[1:NV]); digits=2)) of the squared coefficients; ", join((@sprintf("%s %+.2f", q.R[1].names[j], beta[j]) for j in top), "; "))
        end
    end
    println("\nGrowth of C(V) (mean over grids of the mean of both directions; error: the larger of grid and block error, propagated); rule: <= 1.5 and C <= 20 supports, >= 3 refutes, else undecided")
    pairs_ = vcat([("$a:$t", "$b:$t") for t in ("season", "short") for (a, b) in (("16x64", "256x64"), ("16x64", "16x1024"), ("16x64", "16x4096"), ("16x1024", "16x4096"), ("16x64", "64x256"))], [("n40", "n76")])
    for (a, b) in pairs_, tag in ("full", "same", "max")
        haskey(total, (a, tag)) && haskey(total, (b, tag)) || continue
        x, y = total[(a, tag)], total[(b, tag)]; g = y[1] / x[1]; e = g * hypot(max(x[2], x[3]) / x[1], max(y[2], y[3]) / y[1])
        verdict = tag == "max" ? "" : g >= 3 ? "REFUTES" : g <= 1.5 && max(x[1], y[1]) <= 20 ? "supports" : "undecided"
        @printf("  %-15s -> %-15s %-28s C %6.2f -> %6.2f   growth %5.2f ± %.2f  %s\n", a, b, tag == "full" ? "(all functions)" : tag == "same" ? "(functions of 16 nodes)" : "(biased maximum)", x[1], y[1], g, e, verdict)
    end
end

# ---- checks ----
function check()
    println("(b) line variance against quadrature (relative difference)")
    for (lo, hi, s) in ((0.0, 1.0, 0.0), (-2.0, 3.0, 1e-9), (-1.0, 1.0, 0.049), (-1.0, 1.0, -0.0501), (0.0, 1.0, 5.0), (-3.0, 7.0, -4.0), (0.0, 1.0, 50.0), (0.0, 1.0, 2000.0))
        N = 2_000_000; dt = (hi - lo) / N; a = s >= 0 ? lo : hi; z = m1 = m2 = 0.0
        for i in 1:N; y = lo + (i - 0.5) * dt - a; w = exp(-s * y); z += w; m1 += w * y; m2 += w * y^2; end
        q = m2 / z - (m1 / z)^2; @printf("    [%g, %g], slope %g: formula %.10g, quadrature %.10g, %.1e\n", lo, hi, s, linevar(lo, hi, s), q, abs(linevar(lo, hi, s) / q - 1))
    end
    println("(c) a box, u uniform on [0, 1]: first term E 1/(1/u^2 + 1/(1-u)^2), variance 1/12")
    P = BR.Polytope(sparse(reshape([1.0, -1.0], 2, 1)), [0.0, 1.0], [0.0], [0.0, 0.0], 1.0); C = BR.Chain(BR.Plan(P), [0.5]; k=4.0, ntask=1)
    rng = Xoshiro(1); N = 1_000_000; Y = zeros(1, 1); Wp = ones(1, 1); s = 0.0; m2 = 0.0
    for i in 1:N; u = rand(rng); M, _ = first_term!(C, Y, Wp, [u, 1 - u]; floor=0.0); s += M[1]; m2 += (u - 0.5)^2; end
    q = mean(1 / (1 / u^2 + 1 / (1 - u)^2) for u in ((i - 0.5) / N for i in 1:N))
    @printf("    code %.6f, quadrature %.6f; variance of the states %.6f, line variance %.6f, 1/12 = %.6f; C = Var/D = %.3f (first term), %.3f with the line\n", s / N, q, m2 / N, linevar(0.0, 1.0, 0.0), 1 / 12, m2 / s, m2 / N / (s / N + linevar(0.0, 1.0, 0.0)))
    println("(a) W'G^-1 W by the tree against a dense solve, smallest systems (largest difference relative to sqrt of the diagonals)")
    for key in ("16x64:season:1", "16x64:short:1")
        K = load(key); n = size(K.P.A, 2); Cs = chains(K); C = Cs[1]; raw = reinterpret(Float32, read(K.states("A"))); X = Float64.(reshape(raw, n, :)); U, _ = distances(K.P, X)
        Wd = Matrix(K.W); Wp = Matrix(K.W')[:, C.pl.S.perm]; Y = similar(Wp)
        for i in (1, size(X, 2) ÷ 2, size(X, 2))
            M, lost = first_term!(C, Y, Wp, U[:, i]); M = Matrix(Symmetric(M, :U))
            G = Matrix(K.P.A' * Diagonal(1 ./ U[:, i] .^ 2) * K.P.A); d = 1 ./ sqrt.(diag(G)); F = cholesky(Symmetric(d .* G .* d')); H = F.U' \ (d .* Wd); E = H'H
            sc = sqrt.(max.(diag(E), 0)); sc[sc.==0] .= 1; @printf("    %s state %d: %.2e; pivots lost %d; smallest distance %.3g MW\n", key, i, maximum(abs.(M .- E) ./ (sc * sc')), lost, minimum(U[:, i]))
        end
    end
    println("    states with lost pivots (16x64:season:1), tree against dense:")
    let K = load("16x64:season:1"), n = size(K.P.A, 2), C = chains(K)[1], X = Float64.(reshape(reinterpret(Float32, read(K.states("A"))), n, :)), U = distances(K.P, X)[1]
        Wd = Matrix(K.W); Wp = Matrix(K.W')[:, C.pl.S.perm]; Y = similar(Wp); found = 0
        for i in 1:size(X, 2)
            M, lost = first_term!(C, Y, Wp, U[:, i]); lost > 0 || continue; M = Matrix(Symmetric(M, :U))
            G = Matrix(K.P.A' * Diagonal(1 ./ U[:, i] .^ 2) * K.P.A); d = 1 ./ sqrt.(diag(G)); F = cholesky(Symmetric(d .* G .* d'); check=false)
            issuccess(F) || (println("      state $i: dense Cholesky fails"); continue)
            H = F.U' \ (d .* Wd); E = H'H; sc = sqrt.(max.(diag(E), 0)); sc[sc.==0] .= 1; R = abs.(M .- E) ./ (sc * sc')
            @printf("      state %d: pivots lost %d, largest difference %.2e; diagonal tree/dense from %.6f to %.6f\n", i, lost, maximum(R), extrema([M[j, j] / E[j, j] for j in 1:NV if E[j, j] > 0])...)
            (found += 1) == 4 && break
        end
        found == 0 && println("      none of $(size(X, 2)) states loses a pivot with distances of at least FLOOR = $FLOOR MW (the differences above are FLOOR against exact)")
    end
    println("(d) interval, slope and g.d of random pairs against the direction pair_direction (dense)")
    for key in ("16x64:season:1", "16x64:short:1", "n40:1")
        K = load(key); n = size(K.P.A, 2); raw = reinterpret(Float32, read(K.states("A"))); X = Float64.(reshape(raw, n, :)); U, _ = distances(K.P, X[:, [1, end]])
        rng = Xoshiro(9); c = K.P.beta .* K.P.c; Wt = Matrix(K.W'); worst_ = zeros(4); kinds = 0
        for q in 1:600
            st = rand(rng, 1:length(K.sys.lines)); S = K.sys.lines[st]; u = U[:, 1+q%2]; ch = BR.draw_pair(rng, S); lo, hi, sl = pair_interval(u, S, c, ch...)
            w = BR.pair_direction(n, S, ch...); d = K.P.A * w; lo2, hi2 = -Inf, Inf
            for a in eachindex(d); abs(d[a]) > 1e-12 && ((lo2, hi2) = BR.narrow(lo2, hi2, u[a], d[a])); end
            sc = max(1.0, abs(lo), abs(hi)); v = zeros(NC); pair_g!(v, Wt, prefix(Wt, S.lev), S, ch...); g2 = K.W' * w
            worst_ .= max.(worst_, (abs(lo - lo2) / sc, abs(hi - hi2) / sc, abs(sl - dot(c, w)) / max(1e-3, abs(sl)), maximum(abs, v .- g2) / max(1e-12, maximum(abs, g2))))
            kinds += hi > lo
        end
        @printf("    %s: 600 pairs (%d with a line of positive length): largest difference lo %.1e, hi %.1e, slope %.1e, g.d %.1e\n", key, kinds, worst_...)
        Z = Shifts(K.sys, K.P, K.W); println("      limits a level shift touches, per store: ", extrema(length.(Z.i)), " (T = $(K.sys.T), expected 2T); coefficients ", extrema(abs, reduce(vcat, Z.d)))
    end
end

function main(args)
    a = filter(z -> !occursin("=", z), args); o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); g(k, v) = parse(Int, get(o, k, v))
    a[1] == "check" ? check() : a[1] == "report" ? report() : a[1] == "run" ? run_(a[2:end], g("n1", "0"), g("draws", "0"), g("limit", "800")) : error("check, run or report")
end
main(ARGS)
