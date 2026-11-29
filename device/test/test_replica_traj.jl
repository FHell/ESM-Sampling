# The trajectory family `:traj` in the replica driver (device_sampler = "replicas"; device/src/replica_run.jl, traj.jl;
# docs/system/moves/storage.md, "Trajectory move"; docs/system/device.md §6.2). Deterministic, no statistics.
#   A. Off by default: `Config.storage_traj` is false; with families that do not include :traj the keys `storage_traj_k`
#      and `storage_traj_steps` change nothing (the plan's tables and 3 driver steps on arrays bitwise equal).
#      With REPTRAJ_ALL=1 also `families = :all` (the drivers' default): the plan's family list without the key has no
#      :traj, with it the same list plus :traj after :slevel (two set-ups of every family on arrays: about an hour on 4 cores).
#   B. On, arrays: the driver's steps with :traj (its keys reach the plan: the pool size and the ladder of the site table)
#      with the operation sweep as one program and in groups of 1 and 2 families: bitwise equal after 3 steps (every step
#      runs the operation sweeps, the repair pass of the fast families, the Langevin step with the dispatch following,
#      the weather upload; the probe from step 3); the move changes the storage state against the same run without it.
#   C. (ESM_DEVICE_COMPILE=1, Reactant CPU backend) compiled = arrays: the operation sweep of the driver's rows after the
#      array steps with given uniforms (`udim`: :traj's own count), state to round-off and guard counts equal; the
#      grouped operation programs = the single program, same seed (round-off); a short compiled run of the driver with
#      :traj and a grouped sweep: exit 0, finite capacities, the residual drift small.
# Set-up: hpc/configs/device_smoke.toml (40 nodes × 24 h, 2 chains × 2 replicas + a probe slot: 6 rows), the families
# FAMS (below), pool size REPTRAJ_K (default 16).
#   cd /p/projects/coen/esm/ESM-Sampling && nice -n 19 julia --project=device -t 4 device/test/test_replica_traj.jl   (A, B: ~20 min)
#   ESM_DEVICE_COMPILE=1 … (with C: ~10 min more on the CPU backend)
using ESMDevice, ESMSampling, Random, Test, Printf, Reactant
const ML = ESMSampling
const D = ESMDevice
const ROOT = joinpath(@__DIR__, "..", "..")
const COMPILE = get(ENV, "ESM_DEVICE_COMPILE", "") == "1"
const TK = parse(Int, get(ENV, "REPTRAJ_K", "16"))
const BASE = (:gen0, :pair0, :soc, :slevel)
const FAMS = (BASE..., :traj)
function tcfg(name; groups=0, traj=false, k=TK, steps=[1 / 32, 1 / 8, 1 / 2])
    cfg = ML.load_config(joinpath(ROOT, "hpc", "configs", "device_smoke.toml"))
    cfg.data = joinpath(ROOT, "data", "processed", "model.h5")
    cfg.out = joinpath(ROOT, "results", "test_replica_traj", name, "out.h5"); mkpath(dirname(cfg.out))
    cfg.checkpoint = ""; cfg.stop_file = ""; cfg.verbose = false
    cfg.mlda_warmup, cfg.nsamples, cfg.device_sweeps = 4, 4, 1
    cfg.replica_probe_every = 3
    cfg.device_group_families = groups
    cfg.storage_traj, cfg.storage_traj_k, cfg.storage_traj_steps = traj, k, steps
    return cfg
end
hostst(st) = map(f -> Array(getfield(st, f)), fieldnames(D.FlatState))
same(a, b) = all(x == y for (x, y) in zip(hostst(a), hostst(b)))
tabhash(pl) = [(f, k, hash(getfield(pl.dev[f], k))) for f in pl.fams for k in keys(pl.dev[f]) if getfield(pl.dev[f], k) isa AbstractArray]
function steps!(RD, n=3)
    for it in 1:n
        D.replica_device_step!(RD, it)
    end
    return RD
end
sameruns(a, b) = same(a.dev[:st], b.dev[:st]) && Array(a.dev[:gc]) == Array(b.dev[:gc]) && Array(a.dev[:kg]) == Array(b.dev[:kg]) &&
                 Array(a.dev[:ks]) == Array(b.dev[:ks]) &&
                 all(a.sets[c].reps[j].k == b.sets[c].reps[j].k && a.sets[c].reps[j].v == b.sets[c].reps[j].v
                     for c in eachindex(a.sets) for j in eachindex(a.sets[c].reps))

@testset "A. off by default" begin
    @test ML.Config().storage_traj == false
    R0 = D.replica_device_setup(tcfg("off0"), families=BASE, compile=false)
    R1 = D.replica_device_setup(tcfg("off1"; k=8, steps=[0.25]), families=BASE, compile=false)
    @test :traj ∉ R0.dev[:pl].fams && R0.dev[:pl].fams == R1.dev[:pl].fams
    @test tabhash(R0.dev[:pl]) == tabhash(R1.dev[:pl])
    steps!(R0); steps!(R1)
    @test sameruns(R0, R1)
    if get(ENV, "REPTRAJ_ALL", "0") == "1"
        t = @elapsed begin
            Ra = D.replica_device_setup(tcfg("alloff"), families=:all, compile=false)
            Rb = D.replica_device_setup(tcfg("allon"; traj=true), families=:all, compile=false)
        end
        fa, fb = Ra.dev[:pl].fams, Rb.dev[:pl].fams
        @printf("  families = :all: %d families off, %d on (%.0f s)\n", length(fa), length(fb), t)
        @test :traj ∉ fa && :traj in fb
        @test collect(fb) == let v = collect(fa); insert!(v, findfirst(==(:slevel), v) + 1, :traj); end
        @test tabhash(Ra.dev[:pl]) == filter(x -> x[1] !== :traj, tabhash(Rb.dev[:pl]))
    end
end

RA = steps!(D.replica_device_setup(tcfg("on0"; traj=true), families=FAMS, compile=false))
@testset "B. on, arrays: grouped = single program, bitwise" begin
    pl = RA.dev[:pl]
    @test :traj in pl.fams
    tab = pl.dev[:traj]
    @test size(tab.kk, 2) == TK && size(tab.hl, 2) == 3 && Set(vec(tab.hl)) ⊆ Set([0.0, 1 / 32, 1 / 8, 1 / 2]) && 1 / 32 in tab.hl
    @test pl.tp.ctx.traj_k == TK && pl.tp.ctx.traj_steps == (1 / 32, 1 / 8, 1 / 2)
    @printf("  :traj: %d sites in %d rounds, K = %d; families %s\n", Int(sum(tab.on)), size(tab.on, 2), TK, join(pl.fams, ", "))
    for g in (1, 2)
        Rg = steps!(D.replica_device_setup(tcfg("on$g"; traj=true, groups=g), families=FAMS, compile=false))
        @test length(Rg.dev[:sw].groups) == (g == 1 ? length(pl.fams) : cld(length(pl.fams), 2))
        @test sameruns(RA, Rg)
        @printf("  groups of %d: %d programs, bitwise equal\n", g, length(Rg.dev[:sw].groups))
    end
    Rn = steps!(D.replica_device_setup(tcfg("onbase"), families=BASE, compile=false))
    de = maximum(abs.(Array(RA.dev[:st].e) .- Array(Rn.dev[:st].e)))
    @printf("  the storage state with :traj against without: max |Δe| = %.3g MWh\n", de)
    @test de > 0
    @test all(isfinite, Array(RA.dev[:st].e)) && all(isfinite, Array(RA.dev[:kg]))
end

if COMPILE
    Reactant.set_default_backend(get(ENV, "REACTANT_BACKEND", "cpu"))
    maxrel(a::D.FlatState, b::D.FlatState) = maximum(maximum(abs.(Array(getfield(a, f)) .- Array(getfield(b, f)))) /
                                                     max(maximum(abs.(Array(getfield(b, f))); init=0.0), 1.0) for f in fieldnames(D.FlatState))
    @testset "C. compiled = arrays (given uniforms), grouped = single, the driver compiled" begin
        dev = RA.dev
        C = RA.nch * RA.Mp
        fams = dev[:pl].fams
        rng = MersenneTwister(77)
        U = NamedTuple{keys(dev[:tabs])}(Tuple(rand(rng, C, size(t.on, 1), D.udim(f, t), size(t.on, 2)) for (f, t) in pairs(dev[:tabs])))
        op(st, g, cp, sp, k, tabs, U) = D.run_rounds_g(st, g, cp, sp, k, tabs, 1, nothing, U, Val(fams))
        args = (dev[:st], D.guard_zeros(C, length(fams)), dev[:cp], dev[:sp], dev[:kk], dev[:tabs], U)
        oa = op(deepcopy(args)...)
        ra = map(Reactant.to_rarray, deepcopy(args))
        tc = @elapsed f = D.ftcompile(() -> @compile op(ra...))
        oc = f(ra...)
        d = maxrel(oc[1], oa[1])
        @printf("  operation sweep with given uniforms: compile %.0f s, max relative |compiled − arrays| %.2e, guards %s / %s\n", tc, d,
                string(Int.(vec(sum(Array(oc[2]); dims=(1, 2))))), string(Int.(vec(sum(oa[2]; dims=(1, 2))))))
        @test d <= 1e-9
        @test Array(oc[2]) == oa[2]
        @test maxrel(oa[1], dev[:st]) > 0
        # grouped against single, compiled, same seed
        Rr = Reactant.to_rarray
        P = RA.P
        nsd = Reactant.ConcreteRNumber(2)
        seed = UInt64[11, 3]
        fresh() = (Rr(deepcopy(dev[:st])), Rr(D.guard_zeros(C, length(fams))), Reactant.ReactantRNG(Rr(copy(seed))))
        cpd, spd, kd, tabsd = Rr(dev[:cp]), Rr(dev[:sp]), Rr(dev[:kk]), Rr(dev[:tabs])
        kw = (; rr=P.βk / P.βv, βk=P.βk, βv=P.βv, clip=RA.ctl.clip, clip_sd=RA.ctl.clip_sd, κmin=RA.ctl.κmin, box=RA.ctl.box)
        function prog(groups)
            st, g, r = fresh()
            progs, t = D.replica_programs(Val(fams), RA.dims, Val(P.E.measure == :physical), Val(RA.ctl.comp), kw,
                                          (; sw=(st, g, cpd, spd, kd, tabsd, nsd, r)); compile=true, groups=groups)
            st, g, r = fresh()
            o = progs.sw(st, g, cpd, spd, kd, tabsd, nsd, r)
            return (D.FlatState(map(Array, (o[1].θ, o[1].ω, o[1].uc, o[1].e, o[1].u, o[1].r))...), Array(o[2]), t["operation"], length(progs.sw.groups))
        end
        a = prog([1:length(fams)])
        b = prog(D.sweep_groups(fams, 2))
        dg = maxrel(a[1], b[1])
        @printf("  grouped (%d programs, %.0f s) against single (%.0f s), 2 sweeps: max relative difference %.2e\n", b[4], b[3], a[3], dg)
        @test dg <= 1e-8
        @test a[2] == b[2]
        # a short compiled run of the driver with :traj and a grouped sweep
        cr = tcfg("run"; traj=true, groups=2)
        cr.mlda_warmup, cr.nsamples = 8, 4
        res = D.run_replicas_device(cr; families=FAMS, compile=true, sync=false)
        @test res.exitcode == 0
        @test :traj in res.RD.dev[:pl].fams
        @test all(all(isfinite, s.k) && all(isfinite, s.v) for R in res.sets for s in R.reps)
        ML.HDF5.h5open(cr.out) do fh
            @test read(fh["device_profile/operation_programs"]) == cld(length(res.RD.dev[:pl].fams), 2)
            @test maximum(read(fh["replicas/1/residual_drift"])) < 1e-6
        end
        println("  the compiled driver with :traj: exit 0")
    end
else
    println("ESM_DEVICE_COMPILE is not 1: the compiled half is skipped")
end
