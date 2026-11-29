# The replica driver with the operation sweep split into several compiled programs
# (device/src/groups.jl, `cfg.device_group_families`; docs/system/device.md §4.1, §6.2).
#   A. Arrays: the driver's steps with groups of 1 and 2 families equal the single program BITWISE
#      (the state of every row, the shared capacities, the guard counter, the replicas' k and v), after
#      the initial sweeps and 3 steps (every step runs the operation sweeps, the Langevin step, the
#      weather upload; the probe starts at step 3).
#   B. Compiled (ESM_DEVICE_COMPILE=1, Reactant CPU backend): the operation programs of the driver
#      (`replica_programs` with `groups`) from the same input, grouped against single, same seed
#      (round-off); then a short compiled run of the driver with a grouped sweep (device probes, repair
#      pass) against the same run with the single program: finite, exit 0, the replicas' k equal to
#      round-off (chains that diverge over several steps because round-off flipped a discrete choice are
#      equally valid samples: reported, not asserted beyond 1e-6), the profile with the programs.
#   julia --project=device -t 4 device/test/test_replica_groups.jl          (A on arrays: ~20 min on 4 cores; GROUPS_ARRAYS=0 skips it)
#   ESM_DEVICE_COMPILE=1 GROUPS_ARRAYS=0 GROUPS_DRIVER=0 …                 (B, the operation programs only; GROUPS_DRIVER=0 skips the two compiled driver runs)
using ESMDevice, ESMSampling, Random, Test, Printf, Reactant
const ML = ESMSampling
const D = ESMDevice
const ROOT = joinpath(@__DIR__, "..", "..")
const COMPILE = get(ENV, "ESM_DEVICE_COMPILE", "") == "1"
const FAMS = (:gen0, :pair0, :soc, :link, :theta)          # five families: groups of 1, 2, 5
function gcfg(name, groups)
    cfg = ML.load_config(joinpath(ROOT, "hpc", "configs", "device_smoke.toml"))
    cfg.data = joinpath(ROOT, "data", "processed", "model.h5")
    cfg.out = joinpath(ROOT, "results", "test_replica_groups", name, "out.h5"); mkpath(dirname(cfg.out))
    cfg.checkpoint = ""; cfg.stop_file = ""; cfg.verbose = false
    cfg.mlda_warmup, cfg.nsamples, cfg.device_sweeps = 4, 4, 1
    cfg.replica_probe_every = 3
    cfg.device_group_families = groups
    return cfg
end
hostst(st) = map(f -> Array(getfield(st, f)), fieldnames(D.FlatState))
same(a, b) = all(x == y for (x, y) in zip(hostst(a), hostst(b)))

get(ENV, "GROUPS_ARRAYS", "1") == "0" || @testset "arrays: grouped replica steps = single program, bitwise" begin
    setup(g) = D.replica_device_setup(gcfg("arrays$g", g), families=FAMS, compile=false)
    R0 = setup(0)
    @test R0.dev[:sw] isa D.SweepPrograms && length(R0.dev[:sw].groups) == 1
    for it in 1:3; D.replica_device_step!(R0, it); end
    for g in (1, 2)
        Rg = setup(g)
        @test length(Rg.dev[:sw].groups) == (g == 1 ? length(Rg.dev[:pl].fams) : cld(length(Rg.dev[:pl].fams), 2))
        for it in 1:3; D.replica_device_step!(Rg, it); end
        @test same(R0.dev[:st], Rg.dev[:st])
        @test Array(R0.dev[:gc]) == Array(Rg.dev[:gc])
        @test Array(R0.dev[:kg]) == Array(Rg.dev[:kg]) && Array(R0.dev[:ks]) == Array(Rg.dev[:ks])
        @test all(R0.sets[c].reps[j].k == Rg.sets[c].reps[j].k && R0.sets[c].reps[j].v == Rg.sets[c].reps[j].v
                  for c in eachindex(R0.sets) for j in eachindex(R0.sets[c].reps))
        @test Rg.dev[:sw].calls > 0 && Rg.dev[:sw].launch_s >= 0
        @printf("  groups of %d: %d programs, bitwise equal\n", g, length(Rg.dev[:sw].groups))
    end
end

if COMPILE
    Reactant.set_default_backend(get(ENV, "REACTANT_BACKEND", "cpu"))
    @testset "compiled: grouped operation programs of the driver = single program" begin
        RD = D.replica_device_setup(gcfg("prog", 0), families=FAMS, compile=false)
        for it in 1:3; D.replica_device_step!(RD, it); end
        dev, P = RD.dev, RD.P
        C, nch = RD.nch * RD.Mp, RD.nch
        fams = dev[:pl].fams
        Rr = Reactant.to_rarray
        nsd = Reactant.ConcreteRNumber(2)
        seed = UInt64[11, 3]
        fresh() = (Rr(deepcopy(dev[:st])), Rr(D.guard_zeros(C, length(fams))), Reactant.ReactantRNG(Rr(copy(seed))))
        cpd, spd, kd, tabsd = Rr(dev[:cp]), Rr(dev[:sp]), Rr(dev[:kk]), Rr(dev[:tabs])
        kw = (; rr=P.βk / P.βv, βk=P.βk, βv=P.βv, clip=RD.ctl.clip, clip_sd=RD.ctl.clip_sd, κmin=RD.ctl.κmin, box=RD.ctl.box)
        dims, ph, comp = RD.dims, Val(P.E.measure == :physical), Val(RD.ctl.comp)
        function prog(groups)
            st, g, rng = fresh()
            progs, tc = D.replica_programs(Val(fams), dims, ph, comp, kw, (; sw=(st, g, cpd, spd, kd, tabsd, nsd, rng)); compile=true, groups=groups)
            st, g, rng = fresh()
            o = progs.sw(st, g, cpd, spd, kd, tabsd, nsd, rng)
            return (D.FlatState(map(Array, (o[1].θ, o[1].ω, o[1].uc, o[1].e, o[1].u, o[1].r))...), Array(o[2]), tc["operation"], length(progs.sw.groups))
        end
        a = prog([1:length(fams)])
        b = prog(D.sweep_groups(fams, 2))
        @printf("  compile: single %.0f s; %d programs %.0f s\n", a[3], b[4], b[3])
        for f in fieldnames(D.FlatState)
            x, y = getfield(a[1], f), getfield(b[1], f)
            sc = max(maximum(abs.(y); init=0.0), 1.0)
            d = maximum(abs.(x .- y); init=0.0)
            @printf("  %-2s max |single − grouped| = %.2e\n", f, d)
            @test d <= 1e-8 * sc
        end
        @test a[2] == b[2]
    end
    get(ENV, "GROUPS_DRIVER", "1") == "0" || @testset "the replica driver compiled with a grouped sweep" begin
        res = Dict()
        for (nm, g) in (("single", 0), ("grouped", 2))
            cr = gcfg("run_$nm", g)
            cr.mlda_warmup, cr.nsamples = 8, 4
            res[nm] = D.run_replicas_device(cr; families=FAMS, compile=true, sync=false)
            @test res[nm].exitcode == 0
            @test all(all(isfinite, s.k) && all(isfinite, s.v) for R in res[nm].sets for s in R.reps)
            ML.HDF5.h5open(cr.out) do f
                if g > 0
                    @test read(f["device_profile/operation_programs"]) == cld(length(res[nm].RD.dev[:pl].fams), 2)
                    @test read(f["device_profile/operation_launch"]) >= 0
                end
                @test maximum(read(f["replicas/1/residual_drift"])) < 1e-6
            end
        end
        d = maximum(maximum(abs.(a.k .- b.k) ./ max.(1.0, abs.(b.k))) for (Ra, Rb) in zip(res["grouped"].sets, res["single"].sets)
                    for (a, b) in zip(Ra.reps, Rb.reps))
        @printf("  replicas' k, grouped against single compiled run: max relative difference %.2e\n", d)
        @test d < 1e-6
    end
else
    println("ESM_DEVICE_COMPILE is not 1: the compiled half is skipped")
end
