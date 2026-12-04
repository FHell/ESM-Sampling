# Deterministic checks of the estimators of the end-to-end criterion on the replica sampler
# (scripts/replicas/criterion_lib.jl, criterion.jl; campaign H21, docs/system/testing.md): synthetic
# trajectories with a known answer, no model and no random numbers beyond a seeded generator.
#   julia --project=. test/test_replica_criterion.jl      (standalone; not part of runtests.jl)
using Test, Random, Statistics, Printf, LinearAlgebra
import ESMSampling
const ML = ESMSampling
include(joinpath(@__DIR__, "..", "scripts", "replicas", "criterion.jl"))      # includes criterion_lib.jl

"Chains × records: noise (sd σ, AR(1) with coefficient ρ) around base + amp·exp(−t/τ) + offset, one row per chain."
function relax(amps; n=400, τ=30.0, base=1.0, σ=0.05, seed=1, offsets=zeros(length(amps)), ρ=0.0)
    rng = MersenneTwister(seed)
    X = zeros(length(amps), n)
    for (c, a) in enumerate(amps)
        e = 0.0
        for t in 1:n
            e = ρ * e + sqrt(1 - ρ^2) * σ * randn(rng)
            X[c, t] = base + a * exp(-t / τ) + offsets[c] + e
        end
    end
    return X
end

@testset "start order" begin
    @test start_order(["low", "high", "low", "high"]) == ([1, 3, 2, 4], 2)
    @test start_order(["high", "low"]) == ([2, 1], 1)
    @test_throws ErrorException start_order(["low", "low", "high"])
end

@testset "meeting step and production means of a series" begin
    starts = ["low", "high", "low", "high"]
    wall = 100.0 .+ 2.0 .* (1:400)
    # the gap 1.5 e^{-t/30} falls below κ s = 2 × 0.05 at t = 30 ln 15 ≈ 81 records
    X = relax([-0.5, 1.0, -0.5, 1.0])
    r = series_meeting(X, starts, 10, wall; nwarm=200)
    @test r.met && 65 <= r.meet_rec <= 125     # the gap 1.5 e^{-t/30} falls below κ s = 0.1 at t = 81 && r.meet_step == 10 * r.meet_rec
    @test r.meet_wall ≈ wall[r.meet_rec] - wall[1]
    @test r.met_prod && r.z <= 1 && abs(r.mean - 1) < 0.05
    # a persistent offset of the high chains is not met and not within the spread in production
    Xo = relax([0.0, 0.0, 0.0, 0.0]; offsets=[0.0, 0.5, 0.0, 0.5])
    ro = series_meeting(Xo, starts, 10, wall; nwarm=200)
    @test !ro.met && ro.meet_step == -1 && isnan(ro.meet_wall) && !ro.met_prod && ro.z > 3
    # the same start for all: met at once
    re = series_meeting(relax([0.0, 0.0, 0.0, 0.0]), starts, 10, wall; nwarm=0)
    @test re.met && re.meet_rec <= 11 && re.z < 1
    # zero spread: equal constants meet (z = 0), different constants do not (z = Inf)
    @test series_meeting(fill(2.0, 4, 100), starts, 1, 1.0:100.0).z == 0
    @test series_meeting(vcat(fill(1.0, 2, 100), fill(2.0, 2, 100))[[1, 3, 2, 4], :], starts, 1, 1.0:100.0).z == Inf
    # slowly wandering chains (AR(1), ρ = 0.97, sd 0.05) from the same law: z ≤ 1 and met (the rule compares block means
    # with the stationary sd, not the within-block spread)
    Xw = relax([0.0, 0.0, 0.0, 0.0]; n=450, ρ=0.97, seed=11)
    rw = series_meeting(Xw, starts, 10, 100.0 .+ (1:450); nwarm=150)
    @test rw.z <= 1 ? rw.met : !rw.met
    @test rw.met && rw.meet_rec <= 100
    # the chain order does not matter: shuffling the chains and their labels together gives the same answer
    perm = [3, 1, 4, 2]
    rp = series_meeting(X[perm, :], starts[perm], 10, wall; nwarm=200)
    @test rp.meet_rec == r.meet_rec && rp.z ≈ r.z
end

@testset "coarse contrasts: a regional mode hidden by the carrier total" begin
    # 4 nodes in two countries (1,2 | 3,4): partitions top cell, countries, nodes
    parts = [ones(Int, 4), [1, 1, 2, 2], [1, 2, 3, 4]]
    B = field_bases(parts, [[1, 2, 3, 4]], nothing)[1]
    @test size(B.U) == (4, 4) && isapprox(B.U' * B.U, Matrix(1.0I, 4, 4); atol=1e-12)
    @test count(==("net"), B.labels) == 1 && count(l -> space_kind(l) == "country", B.labels) == 1 && count(l -> space_kind(l) == "node", B.labels) == 2
    @test space_kind("net") == "net" && space_kind("c0") == "country" && space_kind("n1") == "node"
    n, nch = 300, 4
    starts = ["low", "high", "low", "high"]
    wall = collect(1.0:n)
    rng = MersenneTwister(7)
    # total capacity the same in all chains (the carrier total meets at once), the country contrast
    # (country 1 against country 2) offset by ±1 in low and high chains for the whole run
    K = [zeros(4, n) for _ in 1:nch]
    for c in 1:nch, t in 1:n
        base = 10.0 .+ 0.1 .* randn(rng, 4)
        sgn = starts[c] == "low" ? 1.0 : -1.0
        K[c][:, t] = base .+ sgn .* [1.0, 1.0, -1.0, -1.0]
    end
    rows, totals = contrast_levels(K, [4], [B], starts, 10, wall; nwarm=100)
    byl = Dict(r.level => r for r in rows)
    @test totals[1] ≈ 40.0 atol = 0.5
    @test byl["net"].n_notmet == 0 && byl["net"].meet_max >= 0                      # the total meets
    cl = only(filter(r -> r.kind == "country", rows))
    @test cl.n_notmet == cl.ncoef && cl.meet_max == -1 && cl.z_max > 3 && cl.gap_rel > 0.03   # the country mode does not
    nl = filter(r -> r.kind == "node", rows)
    @test all(r.n_notmet == 0 for r in nl)                                            # the node contrasts meet
    # the carrier-total series (sum over the nodes) meets although the regional mode does not
    X = reduce(vcat, [reshape(vec(sum(K[c]; dims=1)), 1, :) for c in 1:nch])
    @test series_meeting(X, starts, 10, wall; nwarm=100).met_prod
    # a field whose node count does not match its basis is an error
    @test_throws ErrorException contrast_levels([zeros(5, n) for _ in 1:nch], [5], [B], starts, 10, wall)
end

@testset "country totals reproduce the net and country coefficients (runs without knodes)" begin
    parts = [ones(Int, 4), [1, 1, 2, 2], [1, 2, 3, 4]]
    B = field_bases(parts, [[1, 2, 3, 4]], nothing)[1]
    rng = MersenneTwister(3)
    K = 5.0 .+ randn(rng, 4, 50)
    Q = vcat(sum(K[1:2, :]; dims=1), sum(K[3:4, :]; dims=1), ones(1, 50))          # k_x_A, k_x_B, another quantity
    Kp = country_pseudo_k(Q, ["k_x_A", "k_x_B", "other"], ["x"], [[1, 2, 3, 4]], ["A", "A", "B", "B"])
    @test size(Kp) == (4, 50)
    Cr, Cp = B.U' * K, B.U' * Kp
    for j in eachindex(B.labels)
        space_kind(B.labels[j]) == "node" || @test Cr[j, :] ≈ Cp[j, :]
    end
    @test_throws ErrorException country_pseudo_k(Q, ["k_x_A", "k_y_B", "other"], ["x"], [[1, 2, 3, 4]], ["A", "A", "B", "B"])
    # a field with a partial support: the countries without support nodes carry no coefficient weight
    B2 = field_bases(parts, [[1, 3, 4]], nothing)[1]
    Kp2 = country_pseudo_k(Q, ["k_x_A", "k_x_B", "other"], ["x"], [[1, 3, 4]], ["A", "A", "B", "B"])
    @test size(Kp2) == (3, 50) && Kp2[1, :] ≈ Q[1, :]
end

@testset "lag statistics and cost" begin
    gap = [0.5 0.6 0.4 0.9; -0.2 -0.1 -0.3 -0.2]
    dt = [1.0, 2.0, 3.0, 4.0]
    pstep = [10, 20, 30, 40]
    ls = lag_stats(gap, dt, pstep, 15)                    # production probes: steps 20, 30, 40
    @test ls.nprobes == 3 && ls.gap_mean ≈ [(0.6 + 0.4 + 0.9) / 3, (-0.1 - 0.3 - 0.2) / 3] && ls.dtilde_mean ≈ 3.0
    @test ls.gap_se[1] ≈ std([0.6, 0.4, 0.9]) / sqrt(3)
    @test isnan(lag_stats(gap, dt, pstep, 100).dtilde_mean)
    wall = 1000.0 .+ 5.0 .* (0:9)                         # 10 records every 10 steps: 0.5 s per step
    @test wall_per_step(wall, 10, 4) ≈ 0.5
    @test isnan(wall_per_step(wall, 10, 9))
    prof = Dict("operation" => 2.0, "repair" => 0.5, "score" => 0.1, "langevin" => 0.01, "weather" => 0.02, "rebuild" => 0.01, "probe" => 0.01,
                "host" => 0.4, "weather_host" => 0.1, "download" => 0.2, "gate" => 0.05, "redraw_wait" => 0.3, "compile_operation" => 100.0, "compile_score" => 5.0)
    c = cost_parts(prof)
    @test c.device_s ≈ 2.65 && c.host_s ≈ 0.75 && c.step_s ≈ 3.4 && c.host_share ≈ 0.75 / 3.4 && c.compile_s ≈ 105 && c.redraw_wait_s == 0.3
end

@testset "ladder exponents" begin
    mk(N, T, v) = (; N=N, T=T, family="m", key1=v)
    rows = [mk(40, 365, 40.0^1.5), mk(76, 365, 76.0^1.5), mk(256, 365, 256.0^1.5), mk(40, 1460, 7.0)]
    f = ladder_fits(rows, :key1)
    fN = only(filter(x -> x.axis == "N" && x.fixed == "T=365", f))
    @test fN.n == 3 && isapprox(fN.slope, 1.5; atol=1e-12)
    # two rungs in T at N = 40: reported (n = 2) but no exponent
    fT = only(filter(x -> x.axis == "T" && x.fixed == "N=40", f))
    @test fT.n == 2 && isnan(fT.slope)
    # non-positive values (not met: −1, or Inf cost) are left out and counted
    rows2 = [mk(40, 365, 100.0), mk(76, 365, -1.0), mk(256, 365, 400.0)]
    f2 = only(filter(x -> x.axis == "N", ladder_fits(rows2, :key1)))
    @test f2.n == 2 && isnan(f2.slope)
end

@testset "records of a run: reader and criterion (synthetic out.h5)" begin
    dir = mktempdir()
    txt = read(joinpath(@__DIR__, "..", "hpc", "configs", "device_smoke.toml"), String)
    txt = replace(txt, r"mlda_warmup = \d+" => "mlda_warmup = 400", r"nsamples = \d+" => "nsamples = 400")
    write(joinpath(dir, "config.toml"), txt)
    cfg = ML.load_config(joinpath(dir, "config.toml"))
    spc = cfg.device_sweeps
    nrec = (cfg.mlda_warmup + cfg.nsamples) ÷ spc
    carriers = ["onwind", "solar"]
    X = relax([-0.5, 1.0, -0.5, 1.0]; n=nrec, τ=15.0, σ=0.02)
    starts = ["low", "high", "low", "high"]
    ML.HDF5.h5open(joinpath(dir, "out.h5"), "w") do f
        f["replicas/carriers"] = carriers
        f["replicas/record_every"] = spc
        for c in 1:4
            f["chains/$c/start"] = starts[c]
            f["replicas/$c/ktot"] = vcat(X[c:c, :], 2 .* X[c:c, :])
            f["replicas/$c/inner"] = fill(Float64(c), 1, nrec)
            f["replicas/$c/time"] = vcat(collect(1.0:nrec)', fill(0.1, 1, nrec))
            f["replicas/$c/eta_w"] = ones(2, nrec)
            f["replicas/$c/probe/gap"] = fill(0.3, 2, 4)
            f["replicas/$c/probe/dtilde"] = fill(0.7, 1, 4)
            f["replicas/$c/probe/it"] = [Float64[402, 406, 590, 610]'; ones(1, 4); zeros(1, 4)]
        end
    end
    R = read_run(dir)
    @test R.spc == spc && length(R.chains) == 4 && R.chains[1].knodes === nothing && R.chains[2].start == "high"
    X1 = criterion_run(R)
    @test length(X1["carriers"]) == 2 && X1["carriers"][1].met && X1["carriers"][2].met
    @test isempty(X1["contrasts"]) && length(X1["lag"]) == 8
    @test all(r.gap_mean ≈ 0.3 for r in X1["lag"])
    @test X1["cost"].N == cfg.levels[end][1] && X1["cost"].T == 8760 ÷ cfg.levels[end][2] && X1["cost"].rows == cfg.nchains * (cfg.replicas + 1)
    @test X1["cost"].meet_step_carriers > 0 && X1["cost"].wall_per_step_s ≈ 1 / spc
    write_run(dir, "r1", X1)
    @test all(isfile(joinpath(dir, "r1", f)) for f in ("carriers.csv", "contrasts.csv", "lag.csv", "cost.csv", "criterion.toml"))
    rows, fits = ladder(dir, ["r1"], [X1], [R])
    @test isfile(joinpath(dir, "ladder.csv")) && isfile(joinpath(dir, "ladder_fits.csv")) && length(rows) == 1
    # the production window: the full length gives the same results, a shorter one those of the hand-truncated record
    cmp(A, B) = all(a == b || (a isa Real && b isa Real && isnan(a) && isnan(b)) for (a, b) in zip(A, B))
    X2 = criterion_run(window_run(R, cfg.nsamples))
    @test cmp(X2["carriers"], X1["carriers"]) && X2["lag"] == X1["lag"] && X2["cost"].steps == X1["cost"].steps
    Xo = criterion_run(window_run(R, 10 * cfg.nsamples))
    @test cmp(Xo["carriers"], X1["carriers"]) && Xo["lag"] == X1["lag"]
    W = 200                                                         # production steps kept: 200 of 400
    keep = (cfg.mlda_warmup + W) ÷ spc
    dir2 = mktempdir()
    write(joinpath(dir2, "config.toml"), replace(txt, r"nsamples = \d+" => "nsamples = $W"))
    ML.HDF5.h5open(joinpath(dir2, "out.h5"), "w") do f
        f["replicas/carriers"] = carriers
        f["replicas/record_every"] = spc
        for c in 1:4
            f["chains/$c/start"] = starts[c]
            f["replicas/$c/ktot"] = vcat(X[c:c, 1:keep], 2 .* X[c:c, 1:keep])
            f["replicas/$c/inner"] = fill(Float64(c), 1, keep)
            f["replicas/$c/time"] = vcat(collect(1.0:keep)', fill(0.1, 1, keep))
            f["replicas/$c/eta_w"] = ones(2, keep)
            f["replicas/$c/probe/gap"] = fill(0.3, 2, 3)
            f["replicas/$c/probe/dtilde"] = fill(0.7, 1, 3)
            f["replicas/$c/probe/it"] = [Float64[402, 406, 590]'; ones(1, 3); zeros(1, 3)]
        end
    end
    Rt = read_run(dir2)
    Xt = criterion_run(Rt)
    Xw = criterion_run(window_run(R, W))
    @test cmp(Xw["carriers"], Xt["carriers"]) && Xw["lag"] == Xt["lag"]
    @test Xw["cost"].steps == Xt["cost"].steps == cfg.mlda_warmup + W && Xw["cost"].wall_per_step_s == Xt["cost"].wall_per_step_s
    @test Xw["cost"].inner_prod == Xt["cost"].inner_prod && all(r.nprobes == 3 for r in Xw["lag"]) && all(r.nprobes == 4 for r in X1["lag"])
    @test cmp(Xw["carriers"], X1["carriers"]) == false              # the window does change the analysis
end
