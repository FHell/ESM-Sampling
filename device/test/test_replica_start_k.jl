# Capacity-only planted starts of the device replica driver (`k:` entries of `replica_start_from`,
# docs/system/sampler.md §11.1) on plain Julia arrays:
#   A. the entry syntax "[<group>=]k:<snapshot>#<chain>";
#   B. a chain planted from chain c of a snapshot holds that chain's k bitwise; its weather is that of a normal
#      start with the same streams (not the snapshot's), its dispatch that of `init_replicas` from the set-up
#      state with that k; fresh adaptation and gates; the groups name the start kinds; the number of replicas
#      and the seed may differ from the snapshot's;
#   C. refused: another node number (76: another finest space level), vectors of another length, a level of fewer modes, a basis that does not give the recorded
#      node capacities, a chain that is not there;
#   D. a short run at another time level (40 × 6 h from the 40 × 24 h snapshot): the node capacities of the
#      initialisation are those of the snapshot chain.
#   julia --project=device -t 4 device/test/test_replica_start_k.jl
using ESMDevice, ESMSampling, Random, Test, Printf
const ML = ESMSampling
const D = ESMDevice

const ROOT = joinpath(@__DIR__, "..", "..")
const OUTD = joinpath(ROOT, "results", "test_replica_start_k")
const FAMS = (:gen0, :soc)
mkpath(OUTD)
function testcfg(name)
    cfg = ML.load_config(joinpath(ROOT, "hpc", "configs", "device_smoke.toml"))
    cfg.data = joinpath(ROOT, "data", "processed", "model.h5")
    cfg.out = joinpath(OUTD, name, "out.h5"); mkpath(dirname(cfg.out))
    cfg.checkpoint = ""; cfg.stop_file = ""; cfg.verbose = false
    cfg.mlda_warmup, cfg.nsamples, cfg.device_sweeps = 4, 4, 2
    return cfg
end
rel(a, b) = maximum(abs.(a .- b) ./ max.(1.0, abs.(b)); init=0.0)
function setup_problem(cfg)
    P, sL, _ = ML.setup(cfg; rng=MersenneTwister(cfg.seed))
    P = ML.with_bias(P, false)
    return P, ML.evaluate!(P, sL)
end

# ---------------------------------------------------------------- A. syntax
@testset "entry syntax" begin
    s = ML.parse_start_spec("NL=k:/a/b/snapshot.h5#3")
    @test s.konly && s.group == "NL" && s.path == "/a/b/snapshot.h5" && s.chain == 3
    s = ML.parse_start_spec("k:rel/s.h5#1")
    @test s.konly && s.group == "planted" && s.path == "rel/s.h5"
    s = ML.parse_start_spec("NL=/a/k:b/s.h5#1")
    @test !s.konly && s.path == "/a/k:b/s.h5"
    withenv("ESM_TEST_SCR" => "/scr") do
        @test ML.parse_start_spec("S1=k:\${ESM_TEST_SCR}/s.h5#2").path == "/scr/s.h5"
    end
    @test_throws ErrorException ML.parse_start_spec("k:/a/s.h5")
end

# ---------------------------------------------------------------- the source snapshot: 40 × 24 h, stopped at step 4
src = testcfg("source")
src.checkpoint = joinpath(dirname(src.out), "snapshot.h5"); src.stop_file = joinpath(dirname(src.out), "STOP")
rm(src.checkpoint; force=true); rm(src.stop_file; force=true)
r0 = D.run_replicas_device(src; families=FAMS, compile=false, hook=(phase, it) -> it == 4 && touch(src.stop_file))
@test r0.exitcode == ML.EXIT_CHECKPOINTED
const SNAP = src.checkpoint
sn = ML.read_replica_snapshot(SNAP, src, r0.P)
const SRC = [2, 1, 2]                               # chain c of the planted run ← chain SRC[c] of the snapshot
@test sn.sets[1].reps[1].k != sn.sets[2].reps[1].k

function kcfg(name; nch=3, replicas=3)
    c = testcfg(name)
    c.nchains = nch; c.replicas = replicas
    c.stream_seed = 7
    c.replica_init_sweeps = 0
    c.replica_start_from = ["B=k:$(SNAP)#2", "A=k:$(SNAP)#1"]
    return c
end

# ---------------------------------------------------------------- B. the planted chains
@testset "k the source's; weather and dispatch those of a new chain with this k and these streams" begin
    cfg = kcfg("plant")
    RD = D.replica_device_setup(cfg; families=FAMS, compile=false)
    P, ctl = RD.P, RD.ctl
    @test RD.kinds == ["B", "A", "B"] && RD.snap === nothing
    normal = kcfg("normal"); empty!(normal.replica_start_from)
    RD0 = D.replica_device_setup(normal; families=FAMS, compile=false)       # a normal start, the same streams
    P1, sL = setup_problem(cfg)
    for c in 1:RD.nch
        R, sv = RD.sets[c], sn.sets[SRC[c]]
        k = sv.reps[1].k
        @test all(R.reps[j].k == k for j in 1:RD.Mr)
        s0 = copy(sL); s0.k .= k; s0 = ML.evaluate!(P1, s0)
        LM = ML.LocalModel(P1, s0.ℓ; cell_power=cfg.cell_level_power, xr_partner=cfg.xloc_partner_hops, xr_ball=cfg.xloc_ball_hops)
        wr = [MersenneTwister(ML.restart_seed(cfg, 0, 1000c + j)) for j in 1:RD.Mr]
        ref = ML.init_replicas(nothing, P1, ML.replica_kernels(P1, s0, cfg, RD.Mr, LM), LM, s0, wr, ML.ReplicaCtl(cfg, P1), 0)
        for j in 1:RD.Mr
            a, b, n = R.reps[j], ref.reps[j], RD0.sets[c].reps[j]
            @test a.m == n.m && a.z0 == n.z0 && a.ws == n.ws            # the fresh weather of a normal start
            @test a.m == b.m && a.z0 == b.z0 && a.ws == b.ws && a.v == b.v
            @test a.z0 != sv.reps[min(j, end)].z0                         # not the snapshot's
            @test a.v != sv.reps[min(j, end)].v
        end
        @test R.Γ == ref.Γ && R.ηw == ML.step_eta(ctl.ε, R.Γ)
        @test R.ε == ctl.ε && R.inner == ctl.inner && R.miss == 0 && all(==(0), R.stall) && all(isnan, R.gprev) && !any(R.shrunk)
        @test all(==(10^9), R.since) && all(R.active) && !any(R.window)
    end
    D.replica_download!(RD)                        # the device rows hold them
    for c in 1:RD.nch, j in 1:RD.Mr
        @test rel(RD.sets[c].reps[j].k, sn.sets[SRC[c]].reps[1].k) < 1e-12
    end
    other = kcfg("otherseed"; nch=1); other.seed = 2                         # a full-state start refuses this
    RD2 = D.replica_device_setup(other; families=FAMS, compile=false)
    @test RD2.sets[1].reps[1].k == sn.sets[2].reps[1].k
end

# ---------------------------------------------------------------- C. refusals
@testset "other nodes, space level, basis or chain are refused" begin
    P = r0.P
    c76 = testcfg("nodes76"); c76.data = joinpath(ROOT, "data", "processed", "model76.h5"); c76.levels = [(10, 24), (76, 24)]
    P76, _ = setup_problem(c76)
    @test_throws "finest space level 40" ML.read_snapshot_capacities(SNAP, c76, P76)
    short = joinpath(OUTD, "source", "short.h5")                  # other nodes or k fields: vectors of another length
    cp(SNAP, short; force=true)
    ML.HDF5.h5open(short, "r+") do f
        for j in 1:read(f["chains/1/replicas"])
            k = read(f["chains/1/replica/$j/k"])
            ML.HDF5.delete_object(f, "chains/1/replica/$j/k"); f["chains/1/replica/$j/k"] = k[1:end-1]
        end
    end
    @test_throws "different nodes" ML.read_snapshot_capacities(short, testcfg("short"), P)
    c20 = testcfg("level20"); c20.levels = [(10, 24), (20, 24)]
    @test_throws "finest space level 40" ML.read_snapshot_capacities(SNAP, c20, P)
    tampered = joinpath(OUTD, "source", "tampered.h5")
    cp(SNAP, tampered; force=true)
    ML.HDF5.h5open(tampered, "r+") do f
        A = read(f["chains/1/trace/knodes"]); A[1, end] += 10.0
        ML.HDF5.delete_object(f, "chains/1/trace/knodes"); f["chains/1/trace/knodes"] = A
    end
    cfg = testcfg("basis")
    @test_throws "k basis does not give" ML.read_snapshot_capacities(tampered, cfg, P)
    cfg = kcfg("chain"); cfg.replica_start_from = ["k:$(SNAP)#9"]
    @test_throws "chains, not 9" D.replica_device_setup(cfg; families=FAMS, compile=false)
    cfg = testcfg("cpu"); cfg.replica_start_from = ["k:$(SNAP)#1"]
    @test_throws ErrorException ML.run_replicas(cfg)
end

# ---------------------------------------------------------------- D. a short run at another time level
@testset "40 × 6 h from the 40 × 24 h snapshot" begin
    cfg = kcfg("run6h"; nch=2, replicas=2)
    cfg.levels = [(10, 24), (40, 24), (40, 6)]
    cfg.replica_init_sweeps = 2
    cfg.checkpoint = joinpath(dirname(cfg.out), "snapshot.h5"); cfg.stop_file = joinpath(dirname(cfg.out), "STOP")
    rm(cfg.checkpoint; force=true); rm(cfg.stop_file; force=true)
    P6, _ = setup_problem(cfg)
    s0 = Ref{Any}(nothing)                       # at step 2 the file still holds the snapshot of step 0
    hook(phase, it) = it == 2 && (s0[] = ML.read_replica_snapshot(cfg.checkpoint, cfg, P6))
    r = D.run_replicas_device(cfg; families=FAMS, compile=false, hook=hook)
    @test r.exitcode == 0
    @test s0[] !== nothing && s0[].it == 0 && s0[].kinds == ["B", "A"]
    for c in 1:2
        src_k = sn.sets[SRC[c]].reps[1].k
        a = s0[].sets[c].reps[1]
        @test a.ℓ == 2 && length(a.v) > length(sn.sets[SRC[c]].reps[1].v)
        @test rel(a.k, src_k) < 1e-12
        kn6 = reduce(vcat, ML.knodes(P6, 2, src_k)); kn24 = reduce(vcat, ML.knodes(r0.P, 1, src_k))
        @test kn6 == kn24                            # the k vector means the same node capacities at both levels
    end
    ML.HDF5.h5open(cfg.out) do f
        @test [read(f["chains/$c/start"]) for c in 1:2] == ["B", "A"]
        @test size(read(f["replicas/1/ktot"]), 2) == (cfg.mlda_warmup + cfg.nsamples) ÷ cfg.device_sweeps
        @test read(f["run/resumed_at_sweep"]) == -1
    end
end
