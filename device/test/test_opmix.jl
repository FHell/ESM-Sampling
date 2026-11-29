# Deterministic checks of the operation-mixing instrument (ledger E34, docs/mixing_ladder.md;
# device/scripts/opmix_device.jl, opmix_lib.jl, scripts/mixing/scale_lib.jl). A check of the
# instrument, not a statistical test of the sampler: seeded synthetic series with known answers,
# exact identities of the bases and the starts.
#
#   cd device && nice -n 19 julia --project=. -t 4 test/test_opmix.jl
#
# A  the time basis (any T) equals `haar_basis` on the path, orthonormal; the fast coefficients;
#    the FFT lag sums; τ_int and 1 − ρ₁ of seeded AR(1) series within 7 % (τ = 3, 19) and 0.01;
#    an unresolved random walk; a common slow trend on four chains flagged drifting (unresolved) and
#    the same noise without it not; the meeting rule on synthetic pairs (a decaying offset meets near
#    λ ln(D/s), a constant offset of 3 sd never, equal starts at once); the log-log fit.
# A2 the gap readout (`gap_blocks`, `gap_summary`, `write_gaps`: summary_gaps.csv): a seeded pair
#    with offset D e^{−t/λ} on AR(1) noise gives λ within 20 %, a constant offset no decay, equal
#    starts the noise level (gap/s < 1 in every block) and no decay; the class aggregation, the
#    pooled rows and the CSV of a synthetic record.
# B  (needs data/processed/model.h5) 40 nodes daily, weather year 2013, heuristic capacities: a 12 h
#    rung has the daily rung's capacities and its net load's daily means equal the daily rung's (one
#    physical year at every resolution); the field bases are the
#    model's own (`vspecs` of the storage fields), their level labels; the starts: chains of one
#    start equal, the two starts mirror images in the seasonal storage, states of charge inside
#    [0.05, 0.95], no box penalty, the nodal residual of both starts equal to that of the base with
#    the starts' states of charge (the redispatch is carried by the flows); the observables: Parseval per field (class powers ×
#    counts = ‖X‖²), the subsample equal to the direct two-way transform; the record written and
#    read back (whole and in part).
# C  (OPMIX_DRIVER=1; two fresh processes, minutes) the driver on plain arrays with the fast
#    families: a run stopped by the stop file at its first boundary (exit 75, snapshot) and resumed
#    to its end (3 sweeps), the record continuous over the two attempts, the summaries written.
using Test, Random, Statistics, LinearAlgebra
include(joinpath(@__DIR__, "..", "scripts", "opmix_lib.jl"))
include(joinpath(@__DIR__, "..", "scripts", "score_gap.jl"))      # `unit_scores`, the check of the score coefficients

ar1(rng, φ, C, n) = (X = zeros(C, n); for c in 1:C
                         x = randn(rng)
                         for i in 1:n; x = φ * x + sqrt(1 - φ^2) * randn(rng); X[c, i] = x; end
                     end; X)

@testset "A estimators" begin
    for T in (1, 2, 3, 7, 8, 13, 365)
        H = PathHaar(T)
        U = path_matrix(H)
        Ur, _, _ = ML.haar_basis([ones(Int, T), collect(1:T)])
        @test U ≈ Matrix(Ur) atol = 1e-14
        @test U' * U ≈ I atol = 1e-12
        X = randn(MersenneTwister(T), T, 3)
        @test time_coefs(H, X) ≈ U' * X atol = 1e-12
        T >= 2 && @test count(==(0), H.depth) == 1
    end
    y = randn(MersenneTwister(3), 1000)
    @test lagsums(y) ≈ [sum(y[1:end-t] .* y[1+t:end]) for t in 0:999] rtol = 1e-10
    for φ in (0.5, 0.9)
        X = ar1(MersenneTwister(11), φ, 4, 200_000)
        ρ, _ = pooled_acf(X)
        τ, _, closed = tau_int(ρ)
        @test closed
        @test abs(τ / ((1 + φ) / (1 - φ)) - 1) < 0.07
        @test abs((1 - ρ[2]) - (1 - φ)) < 0.01
    end
    rw = cumsum(randn(MersenneTwister(5), 4, 5000); dims=2)                 # a random walk: never resolved
    @test series_stats(rw).unresolved
    # drift: four chains with the same slow trend (the starts equal in this coordinate, so they meet at
    # once) plus AR(1) noise: the window closes and the segment is long, but the trend must block
    # "resolved"; the same noise without the trend must not
    Z0 = ar1(MersenneTwister(31), 0.5, 4, 20_000)
    trend = [0.3 * (1 - i / 20_000) for i in 1:20_000]
    sd_ = series_stats(Z0 .+ trend')
    @test sd_.met && sd_.closed && sd_.drifting && sd_.unresolved
    s0_ = series_stats(Z0)
    @test s0_.met && s0_.closed && !s0_.drifting && !s0_.unresolved
    # meeting: offsets ±D/2 e^{−t/λ} on AR(1) noise (τ = 3, sd 1): the means differ by D e^{−t/λ}
    λ, D, n = 300.0, 40.0, 6000
    Z = ar1(MersenneTwister(21), 0.5, 4, n)
    off = [D / 2 * exp(-t / λ) for t in 1:n]
    X = vcat(Z[1:2, :] .+ off', Z[3:4, :] .- off')
    m, met = meeting(X)
    @test met
    @test abs(m - λ * log(D / 1.0)) < 0.25 * λ * log(D)                     # ≈ λ ln(D/s), s ≈ 1
    Xc = vcat(Z[1:2, :] .+ 1.5, Z[3:4, :] .- 1.5)                           # 3 sd apart for good
    @test !meeting(Xc)[2]
    m0, met0 = meeting(Z)
    @test met0 && m0 == 1
    st = series_stats(X)
    @test st.met && !st.unresolved && abs(st.tau / 3 - 1) < 0.3
    f = loglog_fit([1.0, 2, 4, 8], [3.0, 12, 48, 192])
    @test f.slope ≈ 2 atol = 1e-12
    @test f.se < 1e-10
end

@testset "A2 gap readout" begin
    # the gap between the starts in 10 blocks and its e-folding: a tier-B-like series (2000 records,
    # one every 20 sweeps), offsets ±D/2 e^{−t/λ} (D = 40 sd, λ = 12 000 sweeps) on AR(1) noise
    # (τ = 3 records, sd 1) must give λ within 20 %; a constant offset (3 sd) no decay; equal starts
    # the noise level (gap/s < 1 in every block) and no decay
    n, lag, λs, D = 2000, 20, 12_000.0, 40.0
    sw = lag .* (1:n)
    off = [D / 2 * exp(-s / λs) for s in sw]
    decs = [(Zk = ar1(MersenneTwister(40 + k), 0.5, 4, n); vcat(Zk[1:2, :] .+ off', Zk[3:4, :] .- off')) for k in 1:3]
    for X in decs
        g = gap_blocks(X, sw)
        @test abs(g.efold / λs - 1) < 0.2
        @test g.ratio[1] > 10 && g.ratio[end] > 1                           # still apart at the end
        @test g.centre ≈ [mean(sw[(b-1)*n÷10+1:b*n÷10]) for b in 1:10]
        @test abs(g.last_first / exp(-(g.centre[end] - g.centre[1]) / λs) - 1) < 0.25
    end
    Z = ar1(MersenneTwister(51), 0.5, 4, n)
    gc = gap_blocks(vcat(Z[1:2, :] .+ 1.5, Z[3:4, :] .- 1.5), sw)               # constant offset: no decay
    @test isnan(gc.efold) && all(gc.ratio .> 1) && abs(gc.last_first - 1) < 0.2
    ge = gap_blocks(Z, sw)                                                    # equal starts: noise level
    @test all(ge.ratio .< 1) && isnan(ge.efold)
    # a class: the three decaying coefficients, the constant one and an equal one
    Xs = vcat(decs, [vcat(Z[1:2, :] .+ 1.5, Z[3:4, :] .- 1.5), Z])
    gs = gap_summary(Xs; sweeps=sw)
    @test gs.n == 5 && gs.n_notmet == 4 && gs.over == "unmet" && gs.n_efold == 3
    @test abs(gs.efold_med / λs - 1) < 0.2
    @test gs.rmax[1] == maximum(gap_blocks(X, sw).ratio[1] for X in Xs[1:4])
    g0 = gap_summary([Z, ar1(MersenneTwister(52), 0.5, 4, n)]; sweeps=sw)    # every coefficient met
    @test g0.n_notmet == 0 && g0.over == "all" && all(g0.rmax .< 1) && isnan(g0.efold_med) && isnan(g0.last_first)
    # summary_gaps.csv of a synthetic record: one class of the five coefficients, one scalar
    meta = Dict{String,Any}("fields" => ["f"], "class_field" => [1], "class_tdepth" => [0], "class_hours" => [4380.0],
                            "class_slevel" => ["net"], "class_offB" => [0], "class_nB" => [5], "scalar_names" => ["op"])
    R = (; meta, bsweep=collect(sw), coefB=permutedims(cat(Xs...; dims=3), (3, 1, 2)), sweep=collect(sw),
         scalars=reshape(decs[1], 1, 4, n))
    p = joinpath(mktempdir(), "summary_gaps.csv")
    gi = write_gaps(R, p)
    rows = [split(l, ",") for l in readlines(p)]
    @test length(rows) == 4 && length(rows[1]) == 11 + 20
    h = Dict(k => i for (i, k) in enumerate(rows[1]))
    @test rows[2][h["kind"]] == "class" && rows[2][h["n_notmet"]] == "4" && rows[2][h["n_efold"]] == "3"
    @test abs(parse(Float64, rows[2][h["efold_med"]]) / λs - 1) < 0.2
    @test rows[3][h["kind"]] == "pooled" && rows[3][h["slevel"]] == "net" && rows[3][h["tdepth"]] == "-1..2" &&
          rows[3][h["n_notmet"]:end] == rows[2][h["n_notmet"]:end]                # the one seasonal net class
    @test rows[4][h["kind"]] == "scalar" && rows[4][h["field"]] == "op" && abs(parse(Float64, rows[4][h["efold_med"]]) / λs - 1) < 0.2
    @test gi["block_sweeps_tierB"] ≈ gs.centre
end


@testset "A3 per-unit score table (synthetic)" begin
    n, C = 400, 4
    rng = MersenneTwister(21)
    t = 1:n
    X = zeros(3, C, n)
    for c in 1:C
        isA = c <= C ÷ 2
        X[1, c, :] = 0.05 .* randn(rng, n)                                             # net: the starts agree
        X[2, c, :] = (isA ? 0.3 : 0.0) .+ 0.05 .* randn(rng, n)                        # c0: a persistent difference of 0.3
        X[3, c, :] = (isA ? exp.(-t ./ 50) : 0.0 .* t) .+ 0.05 .* randn(rng, n)        # n0: a gap relaxing with e-folding 50
    end
    meta = Dict{String,Any}("score_knames" => ["k_a"], "score_field" => [1, 1, 1], "score_level" => ["net", "c0", "n0"], "score_nodes" => [4, 4, 2])
    R = (; meta, sweep=collect(1:n), score=X)
    path = joinpath(mktempdir(), "summary_scores.csv")
    out = write_scores(R, path)
    lines = readlines(path)
    hdr = split(lines[1], ",")
    rows = [Dict(zip(hdr, split(l, ","))) for l in lines[2:end]]
    cl = Dict(r["level"] => r for r in rows if r["kind"] == "class")
    @test Set(keys(cl)) == Set(["net", "c0", "n0"])
    @test cl["net"]["below_tol"] == "true" && cl["net"]["below_3se"] == "true" && parse(Float64, cl["net"]["max_absD"]) < 0.1
    @test cl["c0"]["below_tol"] == "false" && cl["c0"]["below_3se"] == "false" && cl["c0"]["tol_sweep"] == "-1"
    @test isapprox(parse(Float64, cl["c0"]["D"]), 0.3; atol=0.02) && parse(Float64, cl["c0"]["se"]) < 0.01 && parse(Float64, cl["c0"]["max_z"]) > 20
    @test 100 <= parse(Int, cl["n0"]["tol_sweep"]) <= 200                                # the gap < 0.1 from sweep ~ 140 on
    @test count(r -> r["kind"] == "coef", rows) == 2 && !any(r -> r["kind"] == "coef" && r["level"] == "n0", rows)   # coefficients one by one: net and country only
    @test out["k_a/c0"]["below_tol"] == false && out["k_a/net"]["below_tol"] == true
    # the standard error from the sampling noise: iid noise sd 0.05, m = 360 records per chain, 2 chains per start: se = 0.05 sqrt(2/(2·360))
    @test isapprox(parse(Float64, cl["net"]["se"]), 0.05 * sqrt(2 / (2 * 360)); rtol=0.3)
    # a record without scores writes nothing
    @test write_scores((; meta=Dict{String,Any}(), sweep=collect(1:n), score=nothing), joinpath(mktempdir(), "x.csv")) === nothing
end

const MODEL = joinpath(@__DIR__, "..", "..", "data", "processed", "model.h5")
if isfile(MODEL)
    @testset "B starts and observables (40 nodes daily)" begin
        cd(joinpath(@__DIR__, "..", ".."))
        cfg = ML.load_config("configs/chains40.toml"); cfg.verbose = false
        cfg.cache_dir = mktempdir()
        cfg.weather_year = 2013
        pr = opmix_problem(cfg, "heuristic")
        P, s0 = pr.P, pr.s0
        # the T ladder shares the physical year: a 12 h rung's daily means are the daily rung's
        # weather, its capacities the daily rung's
        cfg12 = deepcopy(cfg); cfg12.levels = [(10, 24), (40, 24), (40, 12)]
        pr12 = opmix_problem(cfg12, "heuristic")
        M24, ix24 = DV.pack(P, ML.nlevels(P) - 1); S24 = DV.to_device(P, M24, ix24, [s0])
        M12, ix12 = DV.pack(pr12.P, ML.nlevels(pr12.P) - 1); S12 = DV.to_device(pr12.P, M12, ix12, [pr12.s0])
        @test S12.kg == S24.kg && S12.ks == S24.ks
        dm12 = (S12.dnet[:, 1:2:end, :] .+ S12.dnet[:, 2:2:end, :]) ./ 2
        @test maximum(abs, dm12 .- S24.dnet) < 1e-9 * maximum(abs, S24.dnet)
        L = ML.nlevels(P) - 1
        C = 4
        M, ix = DV.pack(P, L)
        chains = [s0 for _ in 1:C]
        S = DV.to_device(P, M, ix, chains)
        S0 = deepcopy(S)
        st = make_starts!(S, P, M, ix; hmin=cfg.storage_long_hours)
        r1, p1 = DV.cost_parts(M, S)
        S0.e .= S.e                                                         # the base with the starts' storage only
        r0, _ = DV.cost_parts(M, S0)
        for X in (S.θ, S.ω, S.e)
            @test X[1, :, :] == X[2, :, :] && X[3, :, :] == X[4, :, :]
            @test X[1, :, :] != X[3, :, :]
        end
        long = [q for q in axes(S.e, 3) if M.sh[q] >= 24]
        @test S.e[1, :, long] .- 0.5 ≈ -(S.e[3, :, long] .- 0.5) atol = 1e-12
        @test all(0.05 - 1e-12 .<= S.e[:, :, long] .<= 0.95 + 1e-12)
        @test all(p1.penalty .== 0)
        @test maximum(abs, r1 .- r0) < 1e-6 * maximum(abs, r0)              # the flows carry the redispatch (the storage change is not compensated)
        @test st["redispatch_MW_mean"] > 0
        # bases: the model's own field bases, labels
        O = ObsSpec(P, M, ix, chains; seed=cfg.seed)
        E = P.E
        for (si, stg) in enumerate(E.stors)
            F = O.F[findfirst(f -> f.name == "stored_" * stg.carrier, O.F)]
            @test Matrix(F.U) ≈ Matrix(E.vspecs[stg.fe].B.U) atol = 1e-14
            @test count(==("net"), F.slevel) == 1
            @test F.snodes[findfirst(==("net"), F.slevel)] == length(F.support)
        end
        # observables: Parseval per field and chain, the subsample against the direct transform
        sc, pw, cA, cB, cS = observe(O, S, M, zeros(C))
        rr, _ = DV.cost_parts(M, S)
        kgc, _ = DV.capacities(M, S.kg, M.glo, M.ghi, M.gkfix, M.ginv, M.gcap)
        ksc, _ = DV.capacities(M, S.ks, M.slo, M.shi, M.skfix, M.sinv, M.scap)
        fx = DV.tmulT(DV.tmul(S.θ, M.Dl) .* reshape(M.lb, 1, 1, :), M.Dl)
        Ut = path_matrix(O.H)
        for (fi, F) in enumerate(O.F), c in (1, 3)
            X = field_values(F, S, M, c, rr, kgc, ksc, fx)
            Cd = Ut' * X * Matrix(F.U)
            js = findall(k -> k.field == fi, O.cls)
            @test sum(Float64(pw[j, c]) * O.cls[j].count for j in js) ≈ sum(abs2, X) rtol = 1e-5
            for j in js, (i, (it, is)) in enumerate(O.cls[j].pairs)
                @test cB[O.cls[j].offB+i, c] ≈ Float32(Cd[it, is]) rtol = 1e-5 atol = 1e-6 * max(1.0, maximum(abs, Cd))
            end
        end
        @test sc[1, :] ≈ p1.op
        # the per-unit score coefficients: the unit scores of score_gap.jl (`unit_scores`: cap_score at the state) in drift units
        # r s/f (r = β_k/β_v) projected on the field's Haar basis; orthonormal bases, the net coefficient the sum over √S
        sU, fU = unit_scores(O, S, M)
        rk = O.βk / O.βv
        @test O.nS == sum(length(sb.nodes) for sb in O.SB) && size(cS) == (O.nS, C)
        for sb in O.SB
            @test sb.U' * sb.U ≈ Matrix(1.0I, length(sb.nodes), length(sb.nodes)) atol = 1e-12
            @test count(==("net"), sb.labels) == 1 && all(i -> isfinite(fU[1, sb.field, sb.nodes[i]]), eachindex(sb.nodes))
            for c in 1:C
                x = [fU[c, sb.field, n] != 0 ? rk * sU[c, sb.field, n] / fU[c, sb.field, n] : 0.0 for n in sb.nodes]
                @test cS[sb.off+1:sb.off+length(sb.nodes), c] ≈ Float32.(sb.U' * x) rtol = 1e-5 atol = 1e-5 * max(1.0, maximum(abs, x))
                jn = findfirst(==("net"), sb.labels)
                @test cS[sb.off+jn, c] ≈ sum(x) / sqrt(length(sb.nodes)) rtol = 1e-4 atol = 1e-5
            end
        end
        @printf("  scores: %d coefficients in %d fields, largest |coefficient| %.3g drift units\n", O.nS, length(O.SB), maximum(abs, cS))
        # record round trip
        dir = mktempdir()
        write_meta(joinpath(dir, "meta.h5"), O, M, Dict("test" => 1))
        B = RecBuf()
        for i in 1:3
            push!(B.sweep, i); push!(B.scal, sc .+ i); push!(B.pw, pw); push!(B.cA, cA); push!(B.sc, cS); push!(B.dt, 0.1); push!(B.ns, 1)
            push!(B.bsweep, i); push!(B.cB, cB)
        end
        @test flush_segment!(dir, 1, B)
        @test isempty(B.sweep)
        R = read_record(dir)
        @test R.sweep == [1, 2, 3] && size(R.coefB) == (O.nB, C, 3)
        @test R.scalars[:, :, 2] == sc .+ 2
        @test size(R.score) == (O.nS, C, 3) && R.score[:, :, 2] == cS && R.meta["score_level"] == [l for sb in O.SB for l in sb.labels]
        @test R.meta["score_knames"] == [sb.name for sb in O.SB] && R.meta["score_support"] == [length(sb.nodes) for sb in O.SB]
        @test R.meta["class_count"] == [k.count for k in O.cls]
        # a record made before the scores (no `score` dataset, no `score_*` meta) is read and analysed as before
        O0 = ObsSpec(O.F, O.H, O.cls, O.nA, O.nB, O.scalar_names, O.KP, O.RP, O.RS, O.um, O.physical, O.βv, O.βk, NamedTuple[], 0)
        dir0 = mktempdir()
        write_meta(joinpath(dir0, "meta.h5"), O0, M, Dict("test" => 1))
        B0 = RecBuf()
        for i in 1:12
            push!(B0.sweep, i); push!(B0.scal, sc .+ 0.01i); push!(B0.pw, pw); push!(B0.cA, cA); push!(B0.dt, 0.1); push!(B0.ns, 1)
            push!(B0.bsweep, i); push!(B0.cB, cB .+ Float32(0.01i))
        end
        @test flush_segment!(dir0, 1, B0)
        R0 = read_record(dir0)
        @test R0.score === nothing && !haskey(R0.meta, "score_field")
        @test write_scores(R0, joinpath(dir0, "summary_scores.csv")) === nothing && !isfile(joinpath(dir0, "summary_scores.csv"))
        an0 = analyze_run(dir0; out=dir0)
        @test isfile(joinpath(dir0, "summary_scales.csv")) && !isfile(joinpath(dir0, "summary_scores.csv")) && isempty(an0["scores"])
        # and the record with scores gives the table (12 records)
        B1 = RecBuf()
        for i in 1:12
            push!(B1.sweep, i); push!(B1.scal, sc .+ 0.01i); push!(B1.pw, pw); push!(B1.cA, cA); push!(B1.sc, cS .+ Float32(0.001i)); push!(B1.dt, 0.1); push!(B1.ns, 1)
            push!(B1.bsweep, i); push!(B1.cB, cB .+ Float32(0.01i))
        end
        dir1 = mktempdir()
        write_meta(joinpath(dir1, "meta.h5"), O, M, Dict("test" => 1)); @test flush_segment!(dir1, 1, B1)
        an1 = analyze_run(dir1; out=dir1)
        @test isfile(joinpath(dir1, "summary_scores.csv")) && !isempty(an1["scores"])
        R2 = read_record(dir; parts=("bsweep", "coefB"))                    # a partial read (the gap readout's)
        @test R2.coefA === nothing && R2.power === nothing && isempty(R2.sweep) && R2.coefB == R.coefB && R2.bsweep == R.bsweep
    end
else
    @info "test_opmix.jl B skipped: no $MODEL"
end

if get(ENV, "OPMIX_DRIVER", "0") == "1" && isfile(MODEL)
    @testset "C driver on arrays: stop, resume" begin
        root = abspath(joinpath(@__DIR__, "..", ".."))
        dir = mktempdir()
        cfgp = joinpath(dir, "t.toml")
        write(cfgp, """
            out = "$(dir)/out.h5"
            data = "$(root)/data/processed/model.h5"
            basis = "haar"
            measure = "physical"
            levels = [[10, 24], [40, 24]]
            init = "heuristic"
            use_bias = false
            weather_year = 2013
            nchains = 4
            device_backend = "cpu"
            checkpoint = "$(dir)/snapshot.h5"
            stop_file = "$(dir)/STOP"
            cache_dir = "$(dir)/cache"
            """)
        jl = Base.julia_cmd()
        script = joinpath(root, "device", "scripts", "opmix_device.jl")
        env = ("COMPILE" => "0", "FAMILIES" => "fast", "B_EVERY" => "1")
        touch(joinpath(dir, "STOP"))
        p1 = Base.run(ignorestatus(setenv(`$jl --project=$(joinpath(root, "device")) $script $cfgp heuristic 3`, merge(copy(ENV), Dict(env...)); dir=root)))
        @test p1.exitcode == 75
        @test isfile(joinpath(dir, "snapshot.h5")) && !isfile(joinpath(dir, "STOP"))
        p2 = Base.run(ignorestatus(setenv(`$jl --project=$(joinpath(root, "device")) $script $cfgp heuristic 3`, merge(copy(ENV), Dict(env...)); dir=root)))
        @test p2.exitcode == 0
        R = read_record(joinpath(dir, "opmix"))
        @test R.sweep == [1, 2, 3]
        @test length(segfiles(joinpath(dir, "opmix"))) == 2
        @test isfile(joinpath(dir, "summary_opmix.toml")) && isfile(joinpath(dir, "summary_scales.csv")) &&
              isfile(joinpath(dir, "summary_gaps.csv"))
        s = ML.TOML.parsefile(joinpath(dir, "summary_opmix.toml"))
        @test s["restarts"] == 1 && s["sweeps"] == 3
    end
end
