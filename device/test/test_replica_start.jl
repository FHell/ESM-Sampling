# Planted starts of the device replica driver (`replica_start_from`, docs/system/sampler.md §11.1,
# device.md §6.2) on plain Julia arrays (docs/system/testing.md, device order, step 1):
#   A. the entry syntax "[<group>=]<snapshot>#<chain>" and its errors; `stream_seed` = 0 gives the former
#      streams (restart_seed bitwise), a stream seed moves only the streams;
#   B. a chain planted from chain c of a snapshot holds bitwise that chain's replicas (k, dispatch v, weather
#      m, z0, innovations) on the host, and after the upload the device holds them (the download equal to
#      round-off); the adaptation state is that of a new chain (ε, sweeps per step, guard state, gates),
#      Γ = capex_stiffness at the planted state, the weather streams those of this run (stream_seed);
#      entries cycle over the chains, a chain planted twice gets its own copies;
#   C. a planted run is a start: step counter 0 (the snapshot written after the initialisation holds the
#      planted states, the records cover the full warm-up and production, `run/resumed_at_sweep` = −1), the
#      start kinds are the groups; once its own snapshot exists the run resumes from that (not re-planted);
#   D. a snapshot of another seed (another weather model) is refused.
#   julia --project=device -t 4 device/test/test_replica_start.jl
using ESMDevice, ESMSampling, Random, Test, Printf
const ML = ESMSampling
const D = ESMDevice

const ROOT = joinpath(@__DIR__, "..", "..")
const OUTD = joinpath(ROOT, "results", "test_replica_start")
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
samestate(a, b) = a.ℓ == b.ℓ && a.k == b.k && a.v == b.v && a.m == b.m && a.z0 == b.z0 && a.ws == b.ws

# ---------------------------------------------------------------- A. syntax, stream seed
@testset "entry syntax; stream_seed" begin
    s = ML.parse_start_spec("NL=/a/b/snapshot.h5#3")
    @test s.group == "NL" && s.path == "/a/b/snapshot.h5" && s.chain == 3
    s = ML.parse_start_spec("rel/x#y/snapshot.h5#1")
    @test s.group == "planted" && s.path == "rel/x#y/snapshot.h5" && s.chain == 1
    withenv("ESM_TEST_SCR" => "/scr") do
        @test ML.parse_start_spec("DE=\${ESM_TEST_SCR}/runs/s.h5#2").path == "/scr/runs/s.h5"
    end
    @test_throws ErrorException ML.parse_start_spec("/a/snapshot.h5")
    @test_throws ErrorException ML.parse_start_spec("/a/snapshot.h5#0")
    @test_throws ErrorException ML.parse_start_spec("\${ESM_TEST_UNSET_VAR_X}/s.h5#1")
    c = testcfg("syntax"); c.seed = 5
    @test ML.restart_seed(c, 2, 7) == 5 + 7000 + 2 * 1_000_003            # stream_seed = 0: the former streams
    c.stream_seed = 11
    @test ML.restart_seed(c, 2, 7) == 11 + 7000 + 2 * 1_000_003
    @test D.device_rng_seed(c, 0)[1] == 11
end

# ---------------------------------------------------------------- the source snapshot: a short run stopped at step 4
src = testcfg("source")
src.checkpoint = joinpath(dirname(src.out), "snapshot.h5"); src.stop_file = joinpath(dirname(src.out), "STOP")
rm(src.checkpoint; force=true); rm(src.stop_file; force=true)
r0 = D.run_replicas_device(src; families=FAMS, compile=false, hook=(phase, it) -> it == 4 && touch(src.stop_file))
@test r0.exitcode == ML.EXIT_CHECKPOINTED
const SNAP = src.checkpoint
sn = ML.read_replica_snapshot(SNAP, src, r0.P)
@test sn.it == 4

function plantcfg(name; nch=3)
    c = testcfg(name)
    c.nchains = nch
    c.stream_seed = 7
    c.replica_init_sweeps = 0                       # the device state right after the upload is the planted one
    c.replica_start_from = ["B=$(SNAP)#2", "A=$(SNAP)#1"]
    return c
end
const SRC = [2, 1, 2]                               # chain c of the planted run ← chain SRC[c] of the snapshot

# ---------------------------------------------------------------- B. the planted states, host and device
@testset "planted chain = the snapshot chain (bitwise); fresh adaptation; this run's streams" begin
    cfg = plantcfg("plant")
    RD = D.replica_device_setup(cfg; families=FAMS, compile=false)
    P, ctl = RD.P, RD.ctl
    @test RD.kinds == ["B", "A", "B"] && RD.snap === nothing && RD.restarts == 0
    for c in 1:RD.nch
        R, sv = RD.sets[c], sn.sets[SRC[c]]
        @test all(samestate(R.reps[j], sv.reps[j]) for j in 1:RD.Mr)
        @test R.ε == ctl.ε && R.inner == ctl.inner && R.miss == 0 && all(==(0), R.stall) && all(isnan, R.gprev) && !any(R.shrunk)
        @test all(==(10^9), R.since) && all(R.active) && !any(R.window)
        Kr = ML.knodes(P, R.reps[1].ℓ, R.reps[1].k)
        @test R.Γ == ML.capex_stiffness(P, Kr, ML.capacity_scores(P, R.reps[1])[2], ML.interior_nodes(P, Kr), ctl.κs)
        @test R.ηw == ML.step_eta(ctl.ε, R.Γ)
        for j in 1:RD.Mr                            # the weather streams of this run (stream_seed 7), not the snapshot's
            @test rand(copy(R.wrngs[j]), UInt64) == rand(MersenneTwister(ML.restart_seed(cfg, 0, 1000c + j)), UInt64)
        end
    end
    @test all(RD.sets[1].reps[j] !== RD.sets[3].reps[j] for j in 1:RD.Mr)      # own copies of the twice-planted chain
    @test sn.sets[2].since != fill(10^9, RD.Mr)                                    # (the source chain's gates were not fresh)
    # the device rows hold the planted states: download and compare
    D.replica_download!(RD)
    dk, dv = 0.0, 0.0
    for c in 1:RD.nch, j in 1:RD.Mr
        a, b = RD.sets[c].reps[j], sn.sets[SRC[c]].reps[j]
        dk = max(dk, rel(a.k, b.k)); dv = max(dv, rel(a.v, b.v))
        @test a.m == b.m && a.z0 == b.z0 && a.ws == b.ws
    end
    @printf("  device state after the upload against the snapshot: k %.1e, v %.1e (relative)\n", dk, dv)
    @test dk < 1e-12 && dv < 1e-10
end

# ---------------------------------------------------------------- C. a start, not a resume; then its own resume
@testset "a planted run is a start (step 0, full warm-up); its own snapshot resumes" begin
    cfg = plantcfg("run")
    cfg.checkpoint = joinpath(dirname(cfg.out), "snapshot.h5"); cfg.stop_file = joinpath(dirname(cfg.out), "STOP")
    rm(cfg.checkpoint; force=true); rm(cfg.stop_file; force=true)
    s0 = Ref{Any}(nothing)                       # the hook runs before a write: at step 2 the file still holds the snapshot of step 0
    hook(phase, it) = (it == 2 && (s0[] = ML.read_replica_snapshot(cfg.checkpoint, cfg, r0.P)); it == 4 && touch(cfg.stop_file))
    r1 = D.run_replicas_device(cfg; families=FAMS, compile=false, hook=hook)
    @test r1.exitcode == ML.EXIT_CHECKPOINTED
    @test s0[] !== nothing && s0[].it == 0 && s0[].kinds == ["B", "A", "B"]
    for c in 1:cfg.nchains, j in 1:cfg.replicas                     # the snapshot of the initialisation = the planted states
        a, b = s0[].sets[c].reps[j], sn.sets[SRC[c]].reps[j]
        @test a.m == b.m && a.z0 == b.z0 && a.ws == b.ws && rel(a.k, b.k) < 1e-12 && rel(a.v, b.v) < 1e-10
    end
    r2 = D.run_replicas_device(cfg; families=FAMS, compile=false)    # the run's own snapshot exists: resume, not re-planted
    @test r2.exitcode == 0 && r2.restarts == 1
    ML.HDF5.h5open(cfg.out) do f
        @test [read(f["chains/$c/start"]) for c in 1:cfg.nchains] == ["B", "A", "B"]
        @test size(read(f["replicas/1/ktot"]), 2) == (cfg.mlda_warmup + cfg.nsamples) ÷ cfg.device_sweeps
        @test read(f["run/resumed_at_sweep"]) == 4
    end
    c3 = plantcfg("run_plain")                                        # without a stop: a start from step 0
    r3 = D.run_replicas_device(c3; families=FAMS, compile=false)
    @test r3.exitcode == 0
    ML.HDF5.h5open(c3.out) do f
        @test read(f["run/resumed_at_sweep"]) == -1 && read(f["run/restarts"]) == 0
        @test size(read(f["replicas/2/ktot"]), 2) == (c3.mlda_warmup + c3.nsamples) ÷ c3.device_sweeps
    end
end

# ---------------------------------------------------------------- D. another seed is refused
@testset "a snapshot of another seed (weather model) is refused" begin
    cfg = plantcfg("seed"); cfg.seed = 2
    @test_throws ErrorException D.replica_device_setup(cfg; families=FAMS, compile=false)
    cfg = plantcfg("chain"); cfg.replica_start_from = ["$(SNAP)#9"]
    @test_throws ErrorException D.replica_device_setup(cfg; families=FAMS, compile=false)
    cfg = testcfg("cpu"); cfg.replica_start_from = ["$(SNAP)#1"]
    @test_throws ErrorException ML.run_replicas(cfg)
end
