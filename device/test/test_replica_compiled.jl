# The device programs of the replica driver compiled by Reactant against the same code on plain
# Julia arrays (docs/system/testing.md, device order, step 2): the operation sweep (with given
# uniforms, `run_rounds`), the score accumulation, the Langevin step with the dispatch following
# (with given normals, `lgv_pass`; the probe slots frozen), the row-wise weather upload
# (`weather_rows`), the row copy of a probe start (`copy_rows`) and the residual rebuild
# (`rebuild_flat`), on the inputs of a replica run after a few array steps; the Float32 build's
# contractions compiled at HIGHEST precision (no TF32); then a short compiled run of the driver
# itself (and of its Float32 build with ESM_DEVICE_F32=1).
#
# Compiles only with ESM_DEVICE_COMPILE=1 (several minutes; CPU backend unless REACTANT_BACKEND
# is set); without it, the array side alone runs as a check of the inputs:
#   ESM_DEVICE_COMPILE=1 nice -n 19 julia --project=device -t 8 device/test/test_replica_compiled.jl
# ESM_OP_GROUP (families per compiled operation program; with more than 12 families or when set the operation check compiles
# the groups of `plan_groups` one after another, as the drivers do, each from the previous group's state).
# ESM_DEVICE_FAMILIES (comma-separated) sets the operation families (default: the plain ones; `all`:
# `families = :all`, every device family of the replica driver). The operation check compares, per
# family, the state and the guard counts (`run_rounds_g`: sites held at t = 0 by the root guard, the
# slope-jump cap and the box guard) exactly. The array side against the CPU is test_replica_driver.jl.
using ESMDevice, ESMSampling, Random, Test, Printf, Reactant
const ML = ESMSampling
const D = ESMDevice

const ROOT = joinpath(@__DIR__, "..", "..")
const COMPILE = get(ENV, "ESM_DEVICE_COMPILE", "") == "1"
const FAMENV = get(ENV, "ESM_DEVICE_FAMILIES", "gen0,gen,uc,pair0,pair,soc,link,theta3,theta5,theta")
const FAMS = FAMENV == "all" ? :all : Tuple(Symbol.(split(FAMENV, ",")))
function compcfg(name)
    cfg = ML.load_config(joinpath(ROOT, "hpc", "configs", "device_smoke.toml"))
    cfg.data = joinpath(ROOT, "data", "processed", "model.h5")
    cfg.out = joinpath(ROOT, "results", "test_replica_compiled", name, "out.h5"); mkpath(dirname(cfg.out))
    cfg.checkpoint = ""; cfg.stop_file = ""; cfg.verbose = false
    cfg.mlda_warmup, cfg.nsamples, cfg.device_sweeps = 4, 4, 1
    return cfg
end
cfg = compcfg("programs")

# The host sources of the drawn sites (sparse atoms, cell–class groups, storage pairs) are those of
# the replica set-up (`host_sources`, in its plan); the dense angle families have no direction source here.

# ---------------------------------------------------------------- inputs: a replica run on arrays after 3 steps
RD = D.replica_device_setup(cfg; families=FAMS, compile=false)
for it in 1:3
    D.replica_device_step!(RD, it)
end
dev, P = RD.dev, RD.P
C, nch = RD.nch * RD.Mp, RD.nch
fv = Val(dev[:pl].fams)                                   # the families with sites (all of the plan with FAMS = :all)
println("operation families ($(length(dev[:pl].fams))): ", join(dev[:pl].fams, ", "))
dims, ph, comp = RD.dims, Val(P.E.measure == :physical), Val(RD.ctl.comp)
@assert RD.Mp == RD.Mr + 1 && typeof(dims).parameters[1][8] == 1                            # with a probe slot per chain (frozen in lgv_pass)
kw = (; rr=P.βk / P.βv, βk=P.βk, clip=RD.ctl.clip, clip_sd=RD.ctl.clip_sd, κmin=RD.ctl.κmin, box=RD.ctl.box)
rng = MersenneTwister(77)
U = NamedTuple{keys(dev[:tabs])}(Tuple(rand(rng, C, size(t.on, 1), D.udim(f, t), size(t.on, 2)) for (f, t) in pairs(dev[:tabs])))   # udim: 3, or :traj's own
ξ = (randn(rng, nch, size(dev[:kg], 2)), randn(rng, nch, size(dev[:ks], 2)), randn(rng, nch, size(dev[:RS].kr, 2)))
W = zeros(C)
W[[D.slotrow(RD, c, 1) for c in 1:nch]] .= 1.0                       # one active replica per chain, the probe slot 0
for (c, R) in enumerate(RD.sets)                                      # new weather for the first replica of every chain
    ML.replica_weather!(R, 1, P, RD.LM, RD.F, RD.ctlw, 4)
end
rows = [D.slotrow(RD, c, 1) for c in 1:nch]
D0, c0, A = D.weather_arrays(P, RD.M, [RD.sets[c].reps[1] for c in 1:nch])
pos, chg = ones(Int, C), zeros(C)
pos[rows] .= 1:nch; chg[rows] .= 1.0
src = collect(1:C); src[[D.slotrow(RD, c, RD.Mp) for c in 1:nch]] .= [D.slotrow(RD, c, 2) for c in 1:nch]   # replica 2 into the probe slot

# The operation sweep family by family in one program, the state after every family returned (a copy:
# a traced loop rebinds the arrays it carries, so a later family's loop would overwrite an uncopied
# one): a difference is then localised to the family whose loop first differs, with inputs that agree
# to round-off, instead of showing up as the sum over a long sweep. With every family's guard counts
# (`run_rounds_g`, a fresh copy of the zero counter g0 per family), which must agree exactly.
const OPFAMS = typeof(fv).parameters[1]
cp_state(st) = D.FlatState((copy(getfield(st, k)) for k in fieldnames(D.FlatState))...)
function op(st, g0, cp, sp, k, tabs, U)
    outs, gs = Any[], Any[]
    for f in OPFAMS
        st, g = D.run_rounds_g(st, copy(g0), cp, sp, k, tabs, 1, nothing, U, Val((f,)))
        push!(outs, cp_state(st)); push!(gs, copy(g))
    end
    return Tuple(outs), Tuple(gs)
end
sa(st, kg, ks, RS, KP, RP, acc, wt) = D.score_acc(st, kg, ks, RS, KP, RP, acc, wt, dims, ph; βv=P.βv, βk=P.βk)
lg(st, kg, ks, RS, dn, cr, cap, KP, RP, LP, acc, W, ξg, ξs, ξr, wsh, rg, sg) =
    D.lgv_pass(st, kg, ks, RS, dn, cr, cap, KP, RP, LP, acc, W, ξg, ξs, ξr, wsh, rg, sg, dims; kw...)
wu(st, kg, ks, RS, dn, cr, KP, RP, D0, c0, A, pos, chg, wsh) = D.weather_rows(st, kg, ks, RS, dn, cr, KP, RP, D0, c0, A, pos, chg, wsh, dims, comp)
pc(st, cp, kg, ks, RS, dn, cr, cap, src) = D.copy_rows(st, cp, kg, ks, RS, dn, cr, cap, src)
rb(st, kg, ks, dn, cr, cap, M) = D.rebuild_flat(st, kg, ks, dn, cr, cap, M, D.rebuild_dims(C, RD.M, RD.ix))
acc1 = sa(dev[:st], dev[:kg], dev[:ks], dev[:RS], dev[:KP], dev[:RP], dev[:acc0], 1.0)
args = (; op=(dev[:st], D.guard_zeros(C, 1), dev[:cp], dev[:sp], dev[:kk], dev[:tabs], U),
        sa=(dev[:st], dev[:kg], dev[:ks], dev[:RS], dev[:KP], dev[:RP], dev[:acc0], 1.0),
        lg=(dev[:st], dev[:kg], dev[:ks], dev[:RS], dev[:dn], dev[:cr], dev[:cap], dev[:KP], dev[:RP], dev[:LP], acc1, W, ξ..., dev[:wsh],
            dev[:rg], dev[:sg]),
        wu=(dev[:st], dev[:kg], dev[:ks], dev[:RS], dev[:dn], dev[:cr], dev[:KP], dev[:RP], D0, c0, A, pos, chg, dev[:wsh]),
        pc=(dev[:st], dev[:cp], dev[:kg], dev[:ks], dev[:RS], dev[:dn], dev[:cr], dev[:cap], src),
        rb=(dev[:st], dev[:kg], dev[:ks], dev[:dn], dev[:cr], dev[:cap], RD.M))
fns = (; op, sa, lg, wu, pc, rb)
outs = NamedTuple{keys(args)}(Tuple(fns[k](deepcopy(args[k])...) for k in keys(args)))
println("array side: ", join(keys(outs), ", "), " ran")
# the probe slots are frozen by the Langevin step (arrays): k, utilizations, residual and net load kept
let o = outs.lg, p = [D.slotrow(RD, c, RD.Mp) for c in 1:nch]
    @test o[2][p, :] == dev[:kg][p, :] && o[1].ω[p, :] == dev[:st].ω[p, :] && o[1].r[p, :] == dev[:st].r[p, :] && o[6][p, :, :] == dev[:dn][p, :, :]
    @test o[2][rows, :] != dev[:kg][rows, :]
end

"Largest relative difference of two outputs (arrays and structs of arrays)."
function maxrel(a, b)
    a isa AbstractArray && return maximum(abs.(Array(a) .- Array(b)) ./ max.(1.0, abs.(Array(b))); init=0.0)
    a isa Number && return abs(a - b) / max(1.0, abs(b))
    a isa Union{Tuple,NamedTuple} && return maximum(maxrel(x, y) for (x, y) in zip(values(a), values(b)); init=0.0)
    return maximum(maxrel(getfield(a, f), getfield(b, f)) for f in fieldnames(typeof(a)); init=0.0)
end
"Compile program k by Reactant and compare it with the arrays; returns (compile seconds, max relative difference)."
function compile_check(k)
    a = map(Reactant.to_rarray, deepcopy(args[k]))
    tc = @elapsed f = D.ftcompile(() -> @compile fns[k](a...))
    o = f(a...)
    d = maxrel(o, outs[k])
    @printf("  %s: compile %.0f s, max relative |compiled − arrays| %.2e\n", k, tc, d)
    geq = true
    if k == :op                                       # per family: the state after each family's rounds, its guard counts
        for (i, f) in enumerate(OPFAMS)
            di = maxrel(o[1][i], outs[k][1][i])
            gc_, ga = Array(o[2][i]), outs[k][2][i]
            geq &= gc_ == ga
            @printf("    after %-8s %.2e; guards (root, cap, box) arrays %s, compiled %s%s\n", f, di, string(Int.(vec(sum(ga; dims=(1, 2))))),
                    string(Int.(vec(sum(gc_; dims=(1, 2))))), di > 1e-9 ? "  <- first beyond 1e-9" : gc_ != ga ? "  <- guard counts differ" : "")
            di > 1e-9 && (where_differs(o[1][i], outs[k][1][i]); break)
        end
    elseif d > 1e-9 && o isa D.FlatState
        where_differs(o, outs[k])
    end
    return tc, d, geq
end
"""
The operation sweep compiled as the drivers do: one program per group of families (`plan_groups`, the automatic grouping
under the compiler's name limit; with every family one program of 60 families needs over 60 GB of host memory and a trace
past 10 000 functions of one name), each from the state the previous group returned, the state after every family
compared with the arrays' and the guard counts exactly. Returns (compile seconds, worst relative difference, guards equal).
"""
function compile_check_op_grouped()
    groups = D.plan_groups(OPFAMS, parse(Int, get(ENV, "ESM_OP_GROUP", "-1")))     # ESM_OP_GROUP: the families per program (default automatic)
    println("  op: ", length(groups), " programs of ", join(length.(groups), "+"), " families")
    a = map(Reactant.to_rarray, deepcopy(args.op))
    st_in, rest = a[1], a[2:end]
    tc, worst, geq = 0.0, 0.0, true
    for r in groups
        sub = Tuple(OPFAMS[r])
        opg(st, g0, cp, sp, k, tabs, U) = begin
            outs, gs = Any[], Any[]
            for f in sub
                st, g = D.run_rounds_g(st, copy(g0), cp, sp, k, tabs, 1, nothing, U, Val((f,)))
                push!(outs, cp_state(st)); push!(gs, copy(g))
            end
            return Tuple(outs), Tuple(gs)
        end
        t0 = time()
        fc = D.ftcompile(() -> @compile opg(st_in, rest...))
        tc += time() - t0
        o = fc(st_in, rest...)
        for (i, f) in enumerate(sub)
            di = maxrel(o[1][i], outs.op[1][r[i]])
            gc_, ga = Array(o[2][i]), outs.op[2][r[i]]
            geq &= gc_ == ga
            worst = max(worst, di)
            @printf("    after %-10s %.2e%s\n", f, di, gc_ != ga ? "  <- guard counts differ" : "")
        end
        st_in = o[1][end]
    end
    return tc, worst, geq
end

"Where two states differ: entries beyond 1e-9 per field, rows, first columns."
function where_differs(o, y0)
    for fld in fieldnames(typeof(o))
        x, y = Array(getfield(o, fld)), getfield(y0, fld)
        bad = findall(abs.(x .- y) ./ max.(1.0, abs.(y)) .> 1e-9)
        isempty(bad) && continue
        println("      $fld: $(length(bad)) of $(length(y)) entries, rows $(sort(unique(first.(Tuple.(bad))))), columns ",
                sort(unique(last.(Tuple.(bad))))[1:min(end, 12)])
    end
end
"dot_general precisions in the HLO of a Float32 one-hot contraction (`tmul`) traced through `ftcompile` and without it."
function f32_precisions()
    F = D.F32
    x, y = Reactant.to_rarray(rand(Float32, 4, 3, 5)), Reactant.to_rarray(rand(Float32, 5, 2))
    pr(s) = unique(m.captures[1] for m in eachmatch(r"precision = \[(\w+), \w+\]", s))
    return pr(string(F.ftcompile(() -> @code_hlo F.tmul(x, y)))), pr(string(@code_hlo F.tmul(x, y)))
end

if COMPILE
    Reactant.set_default_backend(get(ENV, "REACTANT_BACKEND", "cpu"))
    @testset "replica programs compiled by Reactant = arrays" begin
        for k in keys(args)
            tc, d, geq = k == :op && (length(OPFAMS) > 12 || get(ENV, "ESM_OP_GROUP", "") != "") ? compile_check_op_grouped() : compile_check(k)
            # op chains every family's rounds in one program: round-off grows along the chain (with
            # every family, 5.6e-12 after gen0 to 2.0e-9 at the end, guards equal), so it gets the
            # replica driver's 1e-8; each family alone from the same input is gated to round-off by
            # test_reactant_fams.jl (CLAUDE.md: round-off is not a defect)
            @test d < (k == :op ? 1e-8 : 1e-9)
            @test geq                                     # the guard counts of every family (op) agree exactly
        end
    end
    @testset "Float32 build: contractions at HIGHEST precision" begin
        p, p0 = f32_precisions()
        println("  dot_general precision: ftcompile $p, default $p0")
        @test p == ["HIGHEST"] && p0 == ["DEFAULT"]
    end
    "A run with device probes: step 3 has a candidate (test_replica_driver.jl B); they end and adapt in the warmup."
    function probecfg(name)
        c = compcfg(name)
        c.replica_probe_every = 3
        c.mlda_warmup, c.nsamples = 8, 4
        return c
    end
    @testset "the replica driver compiled: a short run (device probes, sync = false)" begin
        cr = probecfg("run")
        res = D.run_replicas_device(cr; families=FAMS, compile=true, sync=false)
        @test res.exitcode == 0
        @test all(all(isfinite, s.k) && all(isfinite, s.v) for R in res.sets for s in R.reps)
        ML.HDF5.h5open(cr.out) do f
            dr = read(f["replicas/1/residual_drift"])
            @printf("  residual drift per checkpoint: max %.2e MW\n", maximum(dr))
            @test maximum(dr) < 1e-6
            pit = read(f["replicas/1/probe/it"])
            println("  probes (step, replica, adapted): ", [Int.(pit[:, j]) for j in axes(pit, 2)])
            @test size(pit, 2) >= 1 && any(pit[3, :] .== 1)
            # the guard counts per host checkpoint (device/guard_*, replicas/<c>/guard_*)
            gf, gr, gcp = read(f["device/guard_families"]), read(f["device/guard_root"]), read(f["device/guard_cap"])
            gbx = read(f["device/guard_box"])
            nck = (cr.mlda_warmup + cr.nsamples) ÷ cr.device_sweeps
            @test gf == collect(string.(res.RD.dev[:pl].fams))       # (fams is a tuple with the default families)
            @test size(gr) == (length(gf), res.RD.nch, nck) && size(gcp) == size(gr) && size(gbx) == size(gr)
            @test size(read(f["replicas/1/guard_cap"])) == (length(gf), nck) && size(read(f["replicas/1/guard_box"])) == (length(gf), nck)
            @test read(f["device/guard_row_sweeps"]) == sum(read(f["replicas/1/row_sweeps"])) * res.RD.nch * res.RD.Mp   # the sweeps per step adapt
            println("  guards (root, cap, box) per family: ", join(("$x $(Int(sum(gr[i, :, :])))/$(Int(sum(gcp[i, :, :])))/$(Int(sum(gbx[i, :, :])))" for (i, x) in enumerate(gf)), ", "))
        end
        LPh = D.lgv_params(res.P, res.RD.M, res.RD.ix; κs=res.RD.ctl.κs, ηw=[R.ηw for R in res.sets])
        @test Array(res.RD.dev[:LP].ηg) == LPh.ηg                # the adapted steps uploaded
        # the repair pass compiled and run (`rp`: run_sweeps of the plan's fast families, the kernels of
        # the `op` check above, with Reactant's RNG instead of given uniforms)
        @printf("  repair pass: compile %.0f s, %.2f s in the run\n", get(res.RD.tc, "repair", NaN), res.RD.tim["repair"])
        @test res.RD.ctl.repair_rounds > 0 && res.RD.dev[:rp] !== nothing && haskey(res.RD.tc, "repair") && res.RD.tim["repair"] > 0
    end
    if get(ENV, "ESM_DEVICE_F32", "") == "1"
        @testset "the replica driver compiled, Float32 build: a short run" begin
            cr = probecfg("run32")
            res = D.F32.run_replicas_device(cr; families=FAMS, compile=true)
            @test res.exitcode == 0
            @test all(all(isfinite, s.k) && all(isfinite, s.v) for R in res.sets for s in R.reps)
            ML.HDF5.h5open(cr.out) do f
                dr = read(f["replicas/1/residual_drift"])
                @printf("  Float32 residual drift per checkpoint (rebuilt at each): %s MW\n", string(round.(vec(maximum(dr; dims=1)); sigdigits=2)))
                @test all(isfinite, dr)
            end
        end
    end
else
    println("ESM_DEVICE_COMPILE is not 1: the compiled half is skipped")
end
