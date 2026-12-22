# The replica–Langevin sampler with the batch on the device (docs/system/sampler.md §11,
# docs/system/device.md §5.2, §6.2): the driver of src/replicas.jl (`run_replicas`) with the
# operation, the capacity scores, the Langevin step with the dispatch following and the weather
# upload of all `nchains` × M replicas as device programs. Device rows: per chain its M replicas
# and, with probes (`replica_probe_every > 0`), one probe slot, contiguous (C = nchains · M_p,
# M_p = M + 1; the capacities shared within a chain).
#
# One step, as `replica_step!` of the CPU driver:
#   1. weather, on the host, per replica from its own stream (`replica_weather!` of src/replicas.jl
#      without its compensation: the schedule, the window and FFBS, the gate reset at a burst); the
#      moved replicas' load and availability are uploaded (their rows only) and the device sets
#      their net load, shifts the residual and re-initialises the dispatch compensated
#      (`weather_rows`);
#   2. the operation sweeps of every row (`run_sweeps_g`, with the guard counter): the largest
#      sweeps per step of the chains (`R.inner`, adapted per chain on the host); the scores of the
#      last sweep (`score_acc`), downloaded;
#   3. on the host: the gate of every replica on its relaxation indicator (`update_gate!`), the
#      in-flight windows of the probe, the drift weights with the tilt (`drift_weights`);
#   4. the Langevin step of the shared capacities on the weighted replica scores and the dispatch
#      following in every replica (`lgv_pass_rng`; per-chain steps η_w = ε/Γ, the clip in noise
#      units); the probe slots are frozen; then the repair pass: `replica_repair_rounds` sweeps of
#      the plan's fast families on every row (`rp`; also after a weather upload; device.md §6.2);
#   5. every `replica_probe_every` steps, per chain, a lag probe on the device: the candidate
#      replica is copied into the chain's probe slot (`copy_rows`), which then runs the device's
#      operation sweeps at frozen (k, x) with weight 0 in the drift; after `replica_probe_len`
#      sweeps its equilibrated score gives the gap, and in the warmup the step adaptation
#      (`adapt_step!`).
# A host checkpoint every `device_sweeps` steps: the residual cache rebuilt (`rebuild_flat`), the
# download, the replicas' `State`s, the monitored quantities and the replica records (with the
# guard counts of the interval per chain), and the snapshot boundary (`write_replica_snapshot`, the
# CPU driver's layout). `compile = false` runs the
# same driver on plain Julia arrays.

"Columns of the device unit blocks for every node of every k field: (block 1 dispatchable | 2 storage | 3 renewable, column)."
function unit_map(P::ML.Problem, ix::DeviceIndex)
    E = P.E
    cols = [fill((0, 0), length(sp.lo)) for sp in E.kspecs]
    for (q, (g, i)) in enumerate(ix.gidx)
        E.gens[g].kf > 0 && (cols[E.gens[g].kf][i] = (1, q))
    end
    for (q, (s, i)) in enumerate(ix.sidx)
        E.stors[s].kf > 0 && (cols[E.stors[s].kf][i] = (2, q))
    end
    for (q, (g, i)) in enumerate(ren_units(P))
        cols[E.gens[g].kf][i] = (3, q)
    end
    return cols
end

"Per-k-field node vectors of row c of the device blocks (A1, A2, A3) (`capacity_scores` layout; 0 for units without a column)."
fields_of(um, A1, A2, A3, c) = [[b == 0 ? 0.0 : (b == 1 ? A1 : b == 2 ? A2 : A3)[c, q] for (b, q) in col] for col in um]

"Capex force β_k ∂K per k field at the raw node capacities `Kraw` (the `fk` of `capacity_scores`)."
host_forces(P::ML.Problem, Kraw) = [P.βk .* ML.f_capex(P.E, f) .* (1 .+ P.E.γk .* sign.(Kraw[f] .- clamp.(Kraw[f], sp.lo, sp.hi)))
                                    for (f, sp) in enumerate(P.E.kspecs)]

"""
    copy_rows(st, cp, kg, ks, RS, dnet, cren, capren, src) -> (st, cp, kg, ks, RS, dnet, cren, capren)

Every per-row device array of the replica batch with row b taken from row src[b] (src (C,), the
identity except at the rows written): one gather per array, exact. Starts a probe (the candidate
replica into the chain's probe slot).
"""
function copy_rows(st::FlatState, cp::ChainParams, kg, ks, RS, dnet, cren, capren, src)
    g2(X) = X[src, :]
    g3(X) = X[src, :, :]
    return (FlatState(g2(st.θ), g2(st.ω), g2(st.uc), g2(st.e), g2(st.u), g2(st.r)),
            ChainParams(g2(cp.κg), g2(cp.wg), g2(cp.plo), g2(cp.yk), g2(cp.ks), g2(cp.ws), g2(cp.cls)),
            g2(kg), g2(ks), RenState(g2(RS.kr), g3(RS.A)), g3(dnet), cren[src], capren[src])
end

"""
    weather_rows(st, kg, ks, RS, dnet, cren, KP, RP, D0, cren0, A, pos, chg, wsh, Val(dims), Val(comp))

`weather_update` with the weather of the moved replicas only: D0 (B, T, N), cren0 (B,), A (B, T, U_r)
of up to B uploaded rows, `pos` (C,) the uploaded row of every device row (any row where chg = 0),
chg (C,) 0/1. The rows are gathered on the device (bitwise the full upload of the same rows).
"""
weather_rows(st, kg, ks, RS, dnet, cren, KP, RP, D0, cren0, A, pos, chg, wsh, dv::Val, cv::Val) =
    weather_update(st, kg, ks, RS, dnet, cren, KP, RP, D0[pos, :, :], cren0[pos], A[pos, :, :], chg, wsh, dv, cv)

"""
Device programs of the replica driver: Reactant-compiled (`compile = true`, under `ftcompile`) or
the plain functions on Arrays. `args` holds the arguments of every program to compile (`pc`, the
row copy, only with probe slots). Returns (programs as a NamedTuple sw, sa, lg, wu, pc; compile
seconds). `sw` is the operation sweep with the guard counter: (st, g) → (st, g) (`run_sweeps_g`); with
`groups` (`plan_groups`) it is a `SweepPrograms`: one compiled program per group of families, called one
after another for every sweep (groups.jl; the same results).
"""
function replica_programs(fv::Val, dims::Val, ph::Val, comp::Val, kw, args; compile::Bool, rfv=nothing, groups=nothing)
    sw(st, g, cp, sp, k, tabs, ns, rng) = run_sweeps_g(st, g, cp, sp, k, tabs, ns, rng, fv)
    sa(st, kg, ks, RS, KP, RP, acc, wt) = score_acc(st, kg, ks, RS, KP, RP, acc, wt, dims, ph; βv=kw.βv, βk=kw.βk)
    lg(st, kg, ks, RS, dn, cr, cap, KP, RP, LP, acc, W, rng, wsh, rg, sg) =
        lgv_pass_rng(st, kg, ks, RS, dn, cr, cap, KP, RP, LP, acc, W, rng, wsh, rg, sg, dims;
                     rr=kw.rr, βk=kw.βk, clip=kw.clip, κmin=kw.κmin, box=kw.box, clip_sd=get(kw, :clip_sd, 0.0),
                     pair=get(kw, :pair, nothing))
    wu(st, kg, ks, RS, dn, cr, KP, RP, D0, c0, A, pos, chg, wsh) = weather_rows(st, kg, ks, RS, dn, cr, KP, RP, D0, c0, A, pos, chg, wsh,
                                                                                dims, comp)
    pc(st, cp, kg, ks, RS, dn, cr, cap, src) = copy_rows(st, cp, kg, ks, RS, dn, cr, cap, src)
    rp(st, cp, sp, k, tabs, ns, rng) = run_sweeps(st, cp, sp, k, tabs, ns, rng, rfv)     # the repair pass (fast families)
    swp = groups === nothing ? nothing :
          sweep_programs(first(typeof(fv).parameters), groups, compile ? args.sw : nothing; compile=compile)
    swf = swp === nothing ? sw : swp
    fns = rfv === nothing ? (; sw=swf, sa, lg, wu, pc, rp=nothing) : (; sw=swf, sa, lg, wu, pc, rp)
    tc = Dict{String,HostFloat}()
    swp === nothing || !compile || (tc["operation"] = compile_seconds(swp))
    compile || return fns, tc
    lab = (sw="operation", sa="score", lg="langevin", wu="weather", pc="copy", rp="repair")
    out = Dict{Symbol,Any}()
    for k in keys(fns)
        (haskey(args, k) && fns[k] !== nothing) || continue
        k === :sw && swp !== nothing && (out[k] = swp; continue)
        tc[lab[k]] = @elapsed out[k] = ftcompile(() -> @compile fns[k](args[k]...))
    end
    return NamedTuple{keys(fns)}(Tuple(get(out, k, nothing) for k in keys(fns))), tc
end

"""
Weather rows uploaded per call of the weather program: the most replicas the schedule can move
in one step (bursts only: per chain the largest number of replicas bursting at the same step;
continuous mode or a continuous angle: all). With `replica_window_hold` the replicas drift off the staggered schedule: a step with
more bursts than this takes more than one upload call (`Iterators.partition`, `replica_device_weather!`).
"""
function weather_chunk(ctl, nch::Int, Mr::Int)
    (ctl.θ > 0 || ctl.burst_every == 0) && return nch * Mr
    return nch * maximum(count(j -> ML.weather_schedule(ctl, it, j)[2], 1:Mr) for it in 1:ctl.burst_every)
end

"A running probe of one chain (its probe slot on the device); host values in `HostFloat` (Float64 also in the F32 build)."
mutable struct DeviceProbe
    j::Int                                   # the probed replica
    it::Int                                  # step of the copy
    hist::Vector{Vector{Vector{HostFloat}}}  # the replica's in-flight window at the copy (r ŝ_k per step)
    mask::Any                                # interior nodes at the frozen k
    fk::Vector{HostFloat}                    # β_k ∂K, interior means at the frozen k
    op::HostFloat; shed::HostFloat           # opex and shed of the replica at the copy
    sc::Vector{Vector{Vector{HostFloat}}}    # r ŝ_k of the probe slot after each step since the copy
end

"Steps of a device probe (`replica_probe_len` sweeps) and of its equilibrated tail (`replica_probe_tail`), in steps of `inner` sweeps."
probe_steps(ctl, inner::Int=ctl.inner) = (cld(ctl.probe_len, inner), cld(ctl.probe_tail, inner))

"Operation sweeps per step of the device rows: the largest of the chains' (`R.inner`)."
device_inner(RD) = maximum(R.inner for R in RD.sets)

"Families of the repair pass: the plan's families among `FAMILIES_FAST` (one time step per site, cheap)."
repair_families(fams) = Tuple(f for f in fams if f in FAMILIES_FAST)

"""
    replica_device_repair!(RD)

The repair pass of the dispatch following on the device (docs/system/device.md §6.2): when it is on
(`replica_repair_rounds` > 0 and the plan has fast families), `replica_repair_rounds` sweeps of the
plan's fast families on every row (`run_sweeps`; the operation stream; no guard counts). It changes
only the dispatch. Called after the Langevin step with the following and after a weather upload.
"""
function replica_device_repair!(RD)
    dev = RD.dev
    dev[:rp] === nothing && return nothing
    RD.tim["repair"] += @elapsed (dev[:st] = dev[:rp](dev[:st], dev[:cp], dev[:sp], dev[:kk], dev[:tabs], dev[:nrep], dev[:drng]);
                                  RD.sync && sync!(dev[:st].r))
    RD.fresh = false
    return nothing
end

"State of a device replica run (host and device sides)."
mutable struct ReplicaDevice
    cfg::Any; P::Any; info::Any; ctl::Any; ctlw::Any; LM::Any; F::Any; kref::Any
    M::Any; ix::Any; um::Any; dims::Any
    nch::Int; Mr::Int; Mp::Int                # chains, replicas per chain, device rows per chain (replicas + probe slot)
    sets::Any; kinds::Any; restarts::Int; snap::Any
    dev::Dict{Symbol,Any}          # device arrays and programs
    Sh::Any                        # host DeviceState buffer of the downloads
    wsh::Matrix{Float64}           # load shares of every device row (host; uploaded when changed)
    wb::Int                        # rows per weather upload
    probes::Vector{Any}            # per chain: the running DeviceProbe or nothing
    due::Vector{Bool}              # per chain: a probe is due (started when the slot is free)
    fresh::Bool                    # the host States equal the device state (after a full download)
    sync::Bool                     # synchronize after every program (per-part timings)
    compile::Bool
    tim::Dict{String,HostFloat}
    tc::Dict{String,HostFloat}
    isw::Int                       # operation sweeps per row since the last host checkpoint (the guard records' row-sweeps)
end

"Device row of slot j of chain c (replicas 1 … M, the probe slot M + 1)."
slotrow(RD::ReplicaDevice, c::Int, j::Int) = (c - 1) * RD.Mp + j

"""
    replica_device_setup(cfg; families, budget, jump, compile=true, sync=true) -> ReplicaDevice

`setup`, the chains and their replicas (`init_replicas` without its operation sweeps: the
replicas' fresh weather draws and the compensated initialisation, as the CPU driver), or with
`replica_start_from` the planted replicas of snapshot chains (`ML.planted_sets`: a start with fresh
adaptation, docs/system/sampler.md §11.1), or the replicas of the snapshot `checkpoint` (a resume); the device model and plan (`jump`, `backend =
device_backend` as `device_setup`), the device arrays in the module's float type (`ftconv`) and
the programs (compiled, or plain on Arrays), then `replica_init_sweeps` operation sweeps of a new
run on the device. The probe slot of every chain starts as a copy of its replica 1 (idle until
its first probe). The random streams are those of `run_replicas` for the replicas' weather; the
operation sweeps (also those of the probes) and the Langevin noise use two device streams
(`device_rng_seed`). `sync = false`: no synchronization after every program (the host's work
overlaps the device's; the per-part timings then lump the device time into the parts that
download).
"""
function replica_device_setup(cfg::ML.Config; families=FAMILIES_FAST, budget=DENSE_BUDGET[], jump=:auto, compile::Bool=true,
                              sync::Bool=true)
    P, sL, info = ML.setup(cfg; rng=MersenneTwister(cfg.seed))
    cfg.use_bias && ML.logmsg(cfg, "device_sampler = replicas: the learned bias is not used (use_bias ignored)")
    P = ML.with_bias(P, false)
    sL = ML.evaluate!(P, sL)
    L = ML.nlevels(P) - 1
    snap = ML.read_replica_snapshot(cfg.checkpoint, cfg, P)
    rr = snap === nothing ? 0 : snap.restarts + 1
    snap === nothing || snap.co2 === P.E.co2[] || ML.set_co2_price!(P.E, snap.co2)
    nch, Mr = cfg.nchains, cfg.replicas
    LM = ML.LocalModel(P, L; cell_power=cfg.cell_level_power, xr_partner=cfg.xloc_partner_hops, xr_ball=cfg.xloc_ball_hops)
    F = ML.VarFactors(P.W)
    kref = ML.knodes(P, sL.ℓ, sL.k)
    ctl = ML.ReplicaCtl(cfg, P)
    cfg.tilt_functional == "resload_mean" && (ctl.Φ = ML.TiltFunctional(P, kref; rng=MersenneTwister(cfg.seed + 5151), n=cfg.tilt_samples))
    ctlw = deepcopy(ctl); ctlw.comp = false                 # the host weather step; the device compensates
    kinds = [cfg.chain_starts[mod1(c, length(cfg.chain_starts))] for c in 1:nch]
    wrngs = [[MersenneTwister(ML.restart_seed(cfg, rr, 1000c + j)) for j in 1:Mr] for c in 1:nch]
    sets = ML.ReplicaSet[]
    if snap === nothing && !isempty(cfg.replica_start_from)      # planted starts: a new run from snapshot states (sampler.md §11.1)
        sets, kinds = ML.planted_sets(cfg, P, ctl, L, wrngs; sL, LM)
        ML.logmsg(cfg, "planted starts (replica_start_from): " * join(("chain $c ← $(cfg.replica_start_from[mod1(c, length(cfg.replica_start_from))])" for c in 1:nch), "; "))
    elseif snap === nothing
        for c in 1:nch
            s0 = ML.chain_start(MersenneTwister(ML.restart_seed(cfg, rr, 7c)), P, sL, kinds[c], false)
            Ks = ML.replica_kernels(P, s0, cfg, Mr, LM)
            push!(sets, ML.init_replicas(nothing, P, Ks, LM, s0, wrngs[c], ctl, 0))
        end
    else
        length(snap.sets) == nch || error("snapshot $(cfg.checkpoint) has $(length(snap.sets)) chains, nchains = $nch")
        kinds = snap.kinds
        for c in 1:nch
            sv = snap.sets[c]
            length(sv.reps) == Mr || error("snapshot $(cfg.checkpoint): $(length(sv.reps)) replicas, replicas = $Mr")
            push!(sets, ML.restore_set(sv, wrngs[c]))
        end
    end
    # device rows: per chain its replicas, then (with probes) its probe slot, a copy of replica 1 until the first probe
    np = ctl.probe_every > 0 ? 1 : 0
    Mp = Mr + np
    C = nch * Mp
    slots = [s for R in sets for s in (np > 0 ? vcat(R.reps, R.reps[1:1]) : R.reps)]
    # ---- device model, plan, arrays, programs
    M, ix = pack(P, L)
    S = to_device(P, M, ix, slots)
    wsh = load_shares(P, slots)
    ci = cell_info(P, LM, ix)
    src = host_sources(P, LM, ix; chains=C)                             # host sources of the drawn sites (sources.jl)
    fams = families === :all ? device_families(M, ci; dshapes=false, groups=src.groups, traj=cfg.storage_traj) : families    # no host adaptation: no learned dispatch shapes
    pl = plan(M, S, P.βv; cls=proxy_class(S.dnet, wsh), families=fams, cells=ci, budget=budget, jump=jump,
              backend=cfg.device_backend, rng=MersenneTwister(ML.restart_seed(cfg, rr) + 303), sources=src, tables=host_tables(nothing),
              slong_moves=cfg.storage_long_moves, slong_hours=cfg.storage_long_hours, group_budget=cfg.storage_group_budget,
              sparse_pack=resolve_sparse_pack(cfg.sparse_pack, M.N), traj_k=cfg.storage_traj_k, traj_steps=cfg.storage_traj_steps)
    Ug, Us, Ul = length(ix.gidx), length(ix.sidx), length(M.kcap)
    nr = length(ren_units(P))
    dims = Val((C, M.T, M.N, Ug, Us, Ul, Mp, np))
    RP, RS = pack_ren(P, M, slots)
    LPh = lgv_params(P, M, ix; κs=ctl.κs, ηw=[R.ηw for R in sets])
    rg, sgp = lgv_groups(P, ix)
    compile && Reactant.set_default_backend(cfg.device_backend)
    R = compile ? (x -> Reactant.to_rarray(ftconv(x))) : (x -> ftconv(deepcopy(x)))     # the module's float type (F32: Float32)
    rngd(seed) = compile ? Reactant.ReactantRNG(R(seed)) : MersenneTwister(collect(reinterpret(UInt32, seed)))
    dev = Dict{Symbol,Any}()
    dev[:st], dev[:cp], dev[:sp], dev[:kk], dev[:tabs] = R(pl.st), R(pl.cp), R(pl.sp), R(pl.k), R(pl.dev)
    dev[:kg], dev[:ks], dev[:RS] = R(S.kg), R(S.ks), R(RS)
    dev[:dn], dev[:cr], dev[:cap] = R(S.dnet), R(S.cren), R(S.capren)
    dev[:KP], dev[:RP], dev[:LP] = R(KParams(M)), R(RP), R(LPh)
    dev[:rg], dev[:sg] = map(R, rg), map(R, sgp)
    dev[:wsh] = R(wsh)
    dev[:pl], dev[:up], dev[:srng] = pl, R, MersenneTwister(ML.restart_seed(cfg, rr) + 202)   # site redraws (sources.jl)
    dev[:gz] = () -> R(guard_zeros(C, length(pl.fams)))                # guard counter of the operation sweeps, reset at every checkpoint
    dev[:gc] = dev[:gz]()
    dev[:drng] = rngd(device_rng_seed(cfg, rr))                         # operation sweeps
    dev[:lrng] = rngd(device_rng_seed(cfg, rr) .+ UInt64[0, 1])        # Langevin noise
    dev[:R] = R
    num(x) = compile ? Reactant.ConcreteRNumber(ftconv(x)) : ftconv(x)
    dev[:num] = num
    dev[:one] = num(1)
    dev[:acc0] = R(ScoreAcc(C, Ug, Us, nr))     # zeros, uploaded once (score_acc does not change its input)
    dev[:wt] = num(1.0)                          # the scores of the last sweep only
    dev[:nclip] = zeros(nch)
    dev[:npc] = Any[]                            # the pair step's clipped-drift counts of the steps since the host checkpoint (device arrays, summed there)
    wb = weather_chunk(ctl, nch, Mr)
    D0h, c0h, Ah = weather_arrays(P, M, slots[1:wb])
    kw = ftconv((; rr=P.βk / P.βv, P.βk, P.βv, clip=ctl.clip, clip_sd=ctl.clip_sd, κmin=ctl.κmin, box=ctl.box))   # scalars of the programs (F32: Float32)
    ctl.pair_eta > 0 &&            # the pair-exchange step after the Langevin step (pairstep.jl); off: the plain step, bitwise
        (kw = merge(kw, (; pair=(; ηp=ftconv(ctl.pair_eta), clip_sd=ftconv(ctl.pair_clip), plans=pair_plans(P, ix)))))
    W0 = R(fill(1.0 / Mr, C))
    args = (; sw=(dev[:st], dev[:gc], dev[:cp], dev[:sp], dev[:kk], dev[:tabs], dev[:one], dev[:drng]),
            sa=(dev[:st], dev[:kg], dev[:ks], dev[:RS], dev[:KP], dev[:RP], dev[:acc0], dev[:wt]),
            lg=(dev[:st], dev[:kg], dev[:ks], dev[:RS], dev[:dn], dev[:cr], dev[:cap], dev[:KP], dev[:RP], dev[:LP], dev[:acc0], W0,
                dev[:lrng], dev[:wsh], dev[:rg], dev[:sg]),
            wu=(dev[:st], dev[:kg], dev[:ks], dev[:RS], dev[:dn], dev[:cr], dev[:KP], dev[:RP], R(D0h), R(c0h), R(Ah), R(ones(Int, C)),
                R(zeros(C)), dev[:wsh]))
    np > 0 && (args = merge(args, (; pc=(dev[:st], dev[:cp], dev[:kg], dev[:ks], dev[:RS], dev[:dn], dev[:cr], dev[:cap], R(collect(1:C))))))
    rfams = repair_families(pl.fams)                                    # the repair pass: sweeps of the plan's fast families
    dev[:nrep] = num(ctl.repair_rounds)
    rfv = (ctl.repair_rounds > 0 && !isempty(rfams)) ? Val(rfams) : nothing
    rfv === nothing || (args = merge(args, (; rp=(dev[:st], dev[:cp], dev[:sp], dev[:kk], dev[:tabs], dev[:nrep], dev[:drng]))))
    progs, tc = replica_programs(Val(pl.fams), dims, Val(P.E.measure == :physical), Val(ctl.comp), kw, args; compile=compile, rfv,
                                 groups=plan_groups(pl.fams, cfg.device_group_families, pl, M))
    dev[:sw], dev[:sa], dev[:lg], dev[:wu], dev[:pc], dev[:rp] = progs.sw, progs.sa, progs.lg, progs.wu, progs.pc, progs.rp
    dev[:rb], tcr = rebuild_program(M, rebuild_dims(C, M, ix), R, (dev[:st], dev[:kg], dev[:ks], dev[:dn], dev[:cr], dev[:cap]);
                                    compile=compile)
    compile && (tc["rebuild"] = tcr)
    ML.logmsg(cfg, @sprintf("device (%s): replica sampler, %d chains × %d replicas%s%s", compile ? cfg.device_backend : "arrays", nch, Mr,
                            np > 0 ? " + 1 probe slot" : "",
                            isempty(tc) ? "" : "; compiled: " * join((@sprintf("%s %.0f s", k, v) for (k, v) in tc), ", ")))
    RD = ReplicaDevice(cfg, P, info, ctl, ctlw, LM, F, kref, M, ix, unit_map(P, ix), dims, nch, Mr, Mp, sets, kinds, rr, snap,
                       dev, deepcopy(S), copy(wsh), wb, Any[nothing for _ in 1:nch], falses(nch), true, sync, compile,
                       Dict(k => 0.0 for k in ("weather_host", "weather", "operation", "score", "gate", "langevin", "repair", "probe",
                                               "download", "rebuild", "host", "redraw", "redraw_wait")), tc, 0)
    if snap === nothing && cfg.replica_init_sweeps > 0         # the dispatch of the fresh weather at fixed k
        dev[:st], dev[:gc] = dev[:sw](dev[:st], dev[:gc], dev[:cp], dev[:sp], dev[:kk], dev[:tabs], num(cfg.replica_init_sweeps), dev[:drng])
        dev[:gc] = dev[:gz]()                                  # the guard counts cover the steps of the run
        RD.fresh = false
    end
    return RD
end

host(x) = x isa AbstractArray ? Array(x) : x
sync!(x) = (x isa Reactant.ConcreteRArray && Reactant.synchronize(x); x)

"""
The guard counter of the replica batch since the last call (row, family, guard: root guard, cap), as
host floats; the device counter is reset (`guard_zeros`).
"""
function replica_guards!(RD::ReplicaDevice)
    G = HostFloat.(host(RD.dev[:gc]))
    RD.dev[:gc] = RD.dev[:gz]()
    return G
end

"""
The guard records of a replica run (`rtr[c]["guard_root"]`, `"guard_cap"`, `"guard_box"`: per chain
and host checkpoint a vector over the families) as three arrays family × chain × checkpoint
(`write_guards`); chains with fewer records (a resume from a snapshot without them) are padded with
zeros at the start.
"""
function replica_guard_arrays(rtr, nf::Int)
    n = maximum((length(get(d, "guard_root", ())) for d in rtr); init=0)
    root, cap, box = zeros(HostFloat, nf, length(rtr), n), zeros(HostFloat, nf, length(rtr), n), zeros(HostFloat, nf, length(rtr), n)
    for (c, d) in enumerate(rtr)
        for (key, A) in (("guard_root", root), ("guard_cap", cap), ("guard_box", box))
            v = get(d, key, Vector{Vector{HostFloat}}())
            o = n - length(v)
            for (j, x) in enumerate(v)
                length(x) == nf && (A[:, c, o+j] .= x)
            end
        end
    end
    return root, cap, box
end

"Download the device state and write every replica's capacities and operation into its host `State` (the probe slots stay on the device)."
function replica_download!(RD::ReplicaDevice)
    dev, P = RD.dev, RD.P
    unflat!(RD.Sh, dev[:st])
    RD.Sh.kg .= host(dev[:kg]); RD.Sh.ks .= host(dev[:ks])
    krh = host(dev[:RS].kr)
    for c in 1:RD.nch, j in 1:RD.Mr
        b = slotrow(RD, c, j)
        R = RD.sets[c]
        ren_to_host!(P, krh, b, R.reps[j])
        R.reps[j] = to_host!(P, RD.M, RD.ix, RD.Sh, b, R.reps[j])
    end
    RD.fresh = true
    return RD
end

"""
Rebuild the residual cache on the device from the node arrays (`rebuild_flat`, at a host
checkpoint); returns the drift max |r_cache − r_rebuilt| of every device row before the rebuild.
"""
function replica_rebuild!(RD::ReplicaDevice)
    dev = RD.dev
    dev[:st], dr, _, _ = dev[:rb](dev[:st], dev[:kg], dev[:ks], dev[:dn], dev[:cr], dev[:cap])
    return HostFloat.(host(dr))
end

"""
    replica_take_npclip!(RD) -> (nch,) Int

The clipped pair-exchange drifts (`langevin_pair_eta` > 0) of every chain, summed over the steps since the last
call (the host checkpoint's interval), and the list reset; zeros when the pair step is off.
"""
function replica_take_npclip!(RD::ReplicaDevice)
    l = RD.dev[:npc]
    n = zeros(Int, RD.nch)
    for a in l
        n .+= round.(Int, host(a))
    end
    empty!(l)
    return n
end

"""
    replica_device_step!(RD, it) -> per-chain step records

One step of every chain's replicas (module comment): `replica_device_weather!`,
`replica_device_operation!`, `replica_device_capacity!`. Returns, per chain, the step's record in
the form of `replica_step!` (`wts`, `Φs`, `moved`, `rs`, `fk`, `sks`, `Kraw`, `tw`, and `probe` when
a probe ended; `nclip` is filled at the host checkpoints, from `dev[:nclip]`).
"""
function replica_device_step!(RD::ReplicaDevice, it::Int)
    moved, tw = replica_device_weather!(RD, it)
    acc = replica_device_operation!(RD)
    return replica_device_capacity!(RD, it, acc, moved, tw)
end

"""
Step part 1: the replicas' weather steps on the host (`replica_weather!` without compensation)
and the upload of the moved replicas. The host `State`s then hold the new weather with the
operation before the compensation (which the device does): they are stale (`RD.fresh = false`)
until the next `replica_download!`. Returns (moved per chain, seconds).
"""
function replica_device_weather!(RD::ReplicaDevice, it::Int)
    P, tim = RD.P, RD.tim
    nch, Mr = RD.nch, RD.Mr
    th = time()
    moved = [falses(Mr) for _ in 1:nch]
    for c in 1:nch, j in 1:Mr
        moved[c][j] = ML.replica_weather!(RD.sets[c], j, P, RD.LM, RD.F, RD.ctlw, it)
    end
    tim["weather_host"] += time() - th
    tw = time() - th
    cj = [(c, j) for c in 1:nch for j in 1:Mr if moved[c][j]]
    if !isempty(cj)
        RD.fresh = false
        tim["weather"] += @elapsed for part in Iterators.partition(cj, RD.wb)
            replica_weather_upload!(RD, part)
        end
        replica_device_repair!(RD)
    end
    return moved, tw
end

"Upload the weather of the replicas `cj` ((chain, replica) pairs, at most `RD.wb`) and apply it on the device (`weather_rows`)."
function replica_weather_upload!(RD::ReplicaDevice, cj)
    P, dev = RD.P, RD.dev
    R = dev[:R]
    C, B, n = RD.nch * RD.Mp, RD.wb, length(cj)
    ss = [RD.sets[c].reps[j] for (c, j) in cj]
    D0, c0, A = weather_arrays(P, RD.M, ss)
    padr(X) = (Y = zeros(eltype(X), B, size(X)[2:end]...); selectdim(Y, 1, 1:n) .= X; Y)
    rows = [slotrow(RD, c, j) for (c, j) in cj]
    pos, chg = ones(Int, C), zeros(C)
    pos[rows] .= 1:n
    chg[rows] .= 1.0
    RD.wsh[rows, :] .= load_shares(P, ss)
    dev[:wsh] = R(RD.wsh)
    dev[:st], dev[:RS], dev[:dn], dev[:cr], dev[:cp] = dev[:wu](dev[:st], dev[:kg], dev[:ks], dev[:RS], dev[:dn], dev[:cr], dev[:KP], dev[:RP],
                                                               R(padr(D0)), R(padr(c0)), R(padr(A)), R(pos), R(chg), dev[:wsh])
    RD.sync && sync!(dev[:st].r)
    return nothing
end

"Step part 2: `device_inner` operation sweeps of every row and the scores after the last. Returns the scores."
function replica_device_operation!(RD::ReplicaDevice)
    dev, tim = RD.dev, RD.tim
    inner = device_inner(RD)
    for _ in 1:inner
        tim["operation"] += @elapsed ((dev[:st], dev[:gc]) = dev[:sw](dev[:st], dev[:gc], dev[:cp], dev[:sp], dev[:kk], dev[:tabs], dev[:one], dev[:drng]);
                                      RD.sync && sync!(dev[:st].r))
    end
    tim["score"] += @elapsed (acc = dev[:sa](dev[:st], dev[:kg], dev[:ks], dev[:RS], dev[:KP], dev[:RP], dev[:acc0], dev[:wt]);
                              RD.sync && sync!(acc.sg))
    RD.isw += inner
    RD.fresh = false
    return acc
end

"""
Step part 3: the gates, probe windows and drift weights on the host (src/replicas.jl), the
Langevin step with the dispatch following on the device (the probe slots frozen, weight 0), the
device probes and the step adaptation (`replica_device_probes!`).
"""
function replica_device_capacity!(RD::ReplicaDevice, it::Int, acc, moved, tw)
    P, ctl, dev, tim = RD.P, RD.ctl, RD.dev, RD.tim
    nch, Mr, C = RD.nch, RD.Mr, RD.nch * RD.Mp
    rr = P.βk / P.βv
    # gates, probe windows, weights
    th = time()
    A1, A2, A3 = host(acc.sg), host(acc.ss), host(acc.sr)
    kg, ks, kr = host(dev[:kg]), host(dev[:ks]), host(dev[:RS].kr)
    W = zeros(C)
    recs = Any[]
    for c in 1:nch
        R = RD.sets[c]
        b1 = slotrow(RD, c, 1)
        Kraw = fields_of(RD.um, kg, ks, kr, b1)
        mask = ML.interior_nodes(P, Kraw)
        fk = host_forces(P, Kraw)
        fkm = ML.masked_means(fk, mask)
        sks = [fields_of(RD.um, A1, A2, A3, b1 + j - 1) for j in 1:Mr]
        for j in 1:Mr
            ML.update_gate!(R, j, ML.masked_means([rr .* x for x in sks[j]], mask) ./ fkm, ctl)
            if R.active[j]
                push!(R.hist[j], [rr .* x for x in sks[j]])
                length(R.hist[j]) > ctl.probe_win && popfirst!(R.hist[j])
            end
        end
        pb = RD.probes[c]                        # the probe slot's scores of this step (frozen k and x)
        pb === nothing || push!(pb.sc, [rr .* x for x in fields_of(RD.um, A1, A2, A3, slotrow(RD, c, RD.Mp))])
        Φs = ctl.Φ === nothing ? zeros(Mr) : [ctl.Φ(P, s.xs[end]) for s in R.reps]
        wts = ML.drift_weights(ctl, Φs, R.active)
        W[b1:b1+Mr-1] .= wts                     # the probe slot: weight 0
        sk̄ = [sum(wts[j] .* sks[j][f] for j in 1:Mr) for f in eachindex(Kraw)]
        push!(recs, (; it, sks, wts, Φs, moved=moved[c], Kraw, rs=ML.masked_means([rr .* x for x in sk̄], mask), fk=ML.masked_means(fk, mask),
                     tw, nclip=0))
    end
    tim["gate"] += time() - th
    # Langevin step and the dispatch following
    tim["langevin"] += @elapsed begin
        out = dev[:lg](dev[:st], dev[:kg], dev[:ks], dev[:RS], dev[:dn], dev[:cr], dev[:cap], dev[:KP], dev[:RP], dev[:LP], acc, dev[:R](W),
                       dev[:lrng], dev[:wsh], dev[:rg], dev[:sg])
        dev[:st], dev[:kg], dev[:ks], dev[:cp], dev[:RS], dev[:dn], dev[:cr], dev[:cap], diag = out
        RD.sync && sync!(dev[:kg])
    end
    dev[:nclip] = diag.nclip                     # read at the host checkpoint (no wait for the step here)
    haskey(diag, :npclip) && push!(dev[:npc], diag.npclip)     # pair step on: kept per step, summed at the checkpoint (no wait here)
    RD.fresh = false
    replica_device_repair!(RD)                   # the repair pass of the following
    RD.Mp > RD.Mr && (tim["probe"] += @elapsed replica_device_probes!(RD, it, recs))
    return recs
end

"""
    replica_device_probes!(RD, it, recs)

The lag probes on the device, after the Langevin step of step `it` (as `lag_probe` of the CPU
driver, which probes after the step): every `replica_probe_every` steps a probe is due per chain;
when the chain's probe slot is free, its candidate (`probe_candidate`; none: the probe is
skipped, as on the CPU) is copied into the slot (`copy_rows`) with its in-flight window, its
interior nodes and β_k∂K at the frozen k and its cost. The slot then runs the device's operation
sweeps at frozen (k, x), weight 0 in the drift. After `probe_steps` steps the probe ends: the
equilibrated score is the mean of the slot's scores over the tail steps, gap = ⟨r ŝ_in − r ŝ_eq⟩/
⟨β_k∂K⟩ on the interior nodes (`lag_probe`'s formula), the record goes into `recs[c].probe` (step
of the copy, replica, adapted), and in the warmup (`it ≤ mlda_warmup` at the end) `adapt_step!`
adapts the chain's steps, which are uploaded.
"""
function replica_device_probes!(RD::ReplicaDevice, it::Int, recs)
    P, ctl, dev = RD.P, RD.ctl, RD.dev
    nch, C = RD.nch, RD.nch * RD.Mp
    n, nt = probe_steps(ctl, device_inner(RD))
    nt = min(nt, n)
    it % ctl.probe_every == 0 && (RD.due .= true)
    done = [c for c in 1:nch if RD.probes[c] !== nothing && length(RD.probes[c].sc) >= n]
    cand = Pair{Int,Int}[]
    for c in 1:nch
        (RD.due[c] && (RD.probes[c] === nothing || c in done)) || continue      # busy: stays due
        RD.due[c] = false
        j = ML.probe_candidate(RD.sets[c], ctl)
        ML.probe_missed!(RD.sets[c], ctl, j !== nothing, ctl.adapt && it <= RD.cfg.mlda_warmup) &&
            ML.logmsg(RD.cfg, "  step $it chain $c: $(ctl.probe_miss_max) probe opportunities without a candidate: dispatch lag, inner -> $(RD.sets[c].inner)")
        j === nothing || push!(cand, c => j)
    end
    (isempty(done) && isempty(cand)) && return nothing
    _, _, opd, shd = dev[:rb](dev[:st], dev[:kg], dev[:ks], dev[:dn], dev[:cr], dev[:cap])     # costs only (the state is kept)
    op, shed = HostFloat.(host(opd)), HostFloat.(host(shd))
    adapted = false
    for c in done
        pb, R = RD.probes[c], RD.sets[c]
        p = slotrow(RD, c, RD.Mp)
        eq = sum(pb.sc[end-nt+1:end]) ./ nt
        inflight = sum(pb.hist) ./ length(pb.hist)
        rs_eq, rs_in = ML.masked_means(eq, pb.mask), ML.masked_means(inflight, pb.mask)
        na = nt ÷ 2                              # tail settled per field: its halves' means within gap_hi
        settled = na < 1 ? fill(true, length(pb.fk)) :
                  [abs(a - b) / f <= ctl.gap_hi for (a, b, f) in zip(ML.masked_means(sum(pb.sc[end-nt+1:end-nt+na]) ./ na, pb.mask),
                                                                    ML.masked_means(sum(pb.sc[end-nt+na+1:end]) ./ (nt - na), pb.mask), pb.fk)]
        pr = (; gap=(rs_in .- rs_eq) ./ pb.fk, rs_eq, rs_in, fk=pb.fk, op_in=pb.op, op_eq=op[p], shed_in=pb.shed, shed_eq=shed[p],
              dtilde=ML.dispatch_relaxation(P, R.reps[1].ℓ, pb.op, op[p]), settled)
        Kraw = recs[c].Kraw
        Γ = ML.capex_stiffness(P, Kraw, host_forces(P, Kraw), ML.interior_nodes(P, Kraw), ctl.κs)
        η0 = copy(R.ηw)
        ad = ctl.adapt && it <= RD.cfg.mlda_warmup && ML.adapt_step!(R, pr, ctl; Γ)
        adapted |= ad
        recs[c] = merge(recs[c], (; probe=ML.probe_record(pb.it, pb.j, pr, η0, R, ad)))
        RD.probes[c] = nothing
    end
    adapted && (dev[:LP] = dev[:R](lgv_params(P, RD.M, RD.ix; κs=ctl.κs, ηw=[R.ηw for R in RD.sets])))
    isempty(cand) && return nothing
    kg, ks, kr = host(dev[:kg]), host(dev[:ks]), host(dev[:RS].kr)
    src = collect(1:C)
    for (c, j) in cand
        R = RD.sets[c]
        b, p = slotrow(RD, c, j), slotrow(RD, c, RD.Mp)
        src[p] = b
        Kraw = fields_of(RD.um, kg, ks, kr, b)
        mask = ML.interior_nodes(P, Kraw)
        RD.probes[c] = DeviceProbe(j, it, copy(R.hist[j]), mask, ML.masked_means(host_forces(P, Kraw), mask), op[b], shed[b],
                                   Vector{Vector{HostFloat}}[])
        RD.wsh[p, :] .= RD.wsh[b, :]
    end
    R = dev[:R]
    dev[:st], dev[:cp], dev[:kg], dev[:ks], dev[:RS], dev[:dn], dev[:cr], dev[:cap] =
        dev[:pc](dev[:st], dev[:cp], dev[:kg], dev[:ks], dev[:RS], dev[:dn], dev[:cr], dev[:cap], R(src))
    dev[:wsh] = R(RD.wsh)
    return nothing
end

"""
    run_replicas_device(cfg; families, budget, compile=true, sync=true) -> results

The replica–Langevin driver on the device (`device_sampler = "replicas"`): `replica_device_setup`,
then `mlda_warmup + nsamples` steps of `replica_device_step!` (both multiples of `device_sweeps`),
a host checkpoint every `device_sweeps` steps (the residual cache rebuilt on the device and its
drift recorded; monitored quantities: the replica mean, as `run_replicas`; the replica records;
the snapshot boundary). Outputs: `chains_report` over the chains, `write_replica_outputs`,
`write_replica_summary` and the device timings. Snapshots and resume in the CPU driver's layout
(`write_replica_snapshot`); exit code 75 after a stop.
"""
function run_replicas_device(cfg::ML.Config; families=FAMILIES_FAST, budget=DENSE_BUDGET[], compile::Bool=true, hook=nothing,
                             sync::Bool=true)
    t0 = time()
    nwarm, nprod, spc = cfg.mlda_warmup, cfg.nsamples, cfg.device_sweeps
    (nwarm % spc == 0 && nprod % spc == 0) || error("device replica run: mlda_warmup and nsamples must be multiples of device_sweeps ($spc)")
    Ck = ML.Checkpointer(cfg; hook=hook)
    RD = replica_device_setup(cfg; families, budget, compile, sync)
    P, sets, ctl = RD.P, RD.sets, RD.ctl
    Ck.restarts = RD.restarts
    snap = RD.snap
    snap === nothing || ML.logmsg(cfg, "resuming from snapshot $(cfg.checkpoint) (restart $(RD.restarts)): $(snap.where_)")
    it0 = snap === nothing ? 0 : snap.it
    it0 % spc == 0 || error("snapshot $(cfg.checkpoint) at step $it0: not a host checkpoint of device_sweeps = $spc")
    nch = RD.nch
    traces = snap === nothing ? [Vector{Vector{HostFloat}}() for _ in 1:nch] : snap.traces
    rtr = snap === nothing ? [Dict{String,Vector{Vector{HostFloat}}}() for _ in 1:nch] : snap.rtraces
    ptr = snap === nothing ? [Dict{String,Vector{Vector{HostFloat}}}() for _ in 1:nch] : snap.ptraces
    names = ML.monitor_names(P)
    # a snapshot holds the host States: downloaded first if the device moved since (never stale)
    snapdata = () -> (RD.fresh || replica_download!(RD);
                      (; states=[s for R in sets for s in R.reps], sets, kinds=RD.kinds, traces, rtraces=rtr, ptraces=ptr))
    try
        if it0 == 0
            replica_download!(RD)
            ML.boundary!(Ck, cfg, P, :replicas, 0, snapdata; force=true, writer=ML.write_replica_snapshot)
        end
        for it in it0+1:nwarm+nprod
            recs = replica_device_step!(RD, it)
            for c in 1:nch
                haskey(recs[c], :probe) || continue
                for (k, v) in recs[c].probe
                    push!(get!(ptr[c], k, Vector{Vector{HostFloat}}()), v)
                end
            end
            it % spc == 0 || continue
            # ---- host checkpoint
            th = time()
            RD.tim["rebuild"] += @elapsed (drift = replica_rebuild!(RD))
            RD.tim["download"] += @elapsed replica_download!(RD)
            tr, twr = replica_redraw!(RD)                          # new random sites, same shapes (sources.jl), computed meanwhile
            RD.tim["redraw"] += tr; RD.tim["redraw_wait"] += twr; RD.tim["host"] += twr
            ncl = host(RD.dev[:nclip])
            npcl = replica_take_npclip!(RD)                        # clipped pair drifts per chain, summed over the interval
            G = replica_guards!(RD)                                # guard counts of the interval (row, family, guard)
            for c in 1:nch
                push!(traces[c], ML.replica_monitor(P, RD.LM, sets[c]))
                for (k, v) in ML.replica_record(P, sets[c], merge(recs[c], (; nclip=Int(ncl[c]), npclip=Int(npcl[c]))), RD.kref, time() - t0)
                    push!(get!(rtr[c], k, Vector{Vector{HostFloat}}()), v)
                end
                push!(get!(rtr[c], "residual_drift", Vector{Vector{HostFloat}}()), drift[slotrow(RD, c, 1):slotrow(RD, c, RD.Mr)])
                rows = slotrow(RD, c, 1):slotrow(RD, c, RD.Mp)       # the chain's replicas and probe slot
                push!(get!(rtr[c], "guard_root", Vector{Vector{HostFloat}}()), vec(sum(G[rows, :, 1]; dims=1)))
                push!(get!(rtr[c], "guard_cap", Vector{Vector{HostFloat}}()), vec(sum(G[rows, :, 2]; dims=1)))
                push!(get!(rtr[c], "guard_box", Vector{Vector{HostFloat}}()), vec(sum(G[rows, :, 3]; dims=1)))
                push!(get!(rtr[c], "row_sweeps", Vector{Vector{HostFloat}}()), [HostFloat(RD.isw)])
            end
            RD.isw = 0
            RD.tim["host"] += time() - th
            if (it ÷ spc) % max(1, (nwarm + nprod) ÷ spc ÷ 10) == 0 || it == nwarm + nprod
                for c in 1:nch
                    R = sets[c]
                    ML.logmsg(cfg, @sprintf("  step %4d/%d chain %d: k [%s] GW, active %d/%d, op %.4e, shed %.3g MWh, ε [%s], ηw [%s], inner %d, r drift %.2g MW  [%.0fs]",
                                            it, nwarm + nprod, c, join((@sprintf("%.1f", x / 1e3) for x in rtr[c]["ktot"][end]), ", "),
                                            count(R.active), RD.Mr, ML.mean(s.parts.op for s in R.reps),
                                            ML.mean(s.parts.shed for s in R.reps), join((@sprintf("%.2g", x) for x in R.ε), ", "),
                                            join((@sprintf("%.1e", x) for x in R.ηw), ", "), R.inner,
                                            maximum(rtr[c]["residual_drift"][end]), time() - t0))
                end
            end
            it < nwarm + nprod && ML.boundary!(Ck, cfg, P, :replicas, it, snapdata; writer=ML.write_replica_snapshot)
        end
        nst = nwarm + nprod - it0
        ML.logmsg(cfg, "device profile per step ($(device_inner(RD)) operation sweeps at the end, $(nch * RD.Mr) replicas, $(RD.Mp - RD.Mr) probe slot(s) per chain): " *
                       join((@sprintf("%s %.3f s", k, RD.tim[k] / max(nst, 1)) for k in sort(collect(keys(RD.tim)))), ", "))
        groot, gcap, gbox = replica_guard_arrays(rtr, length(RD.dev[:pl].fams))
        rsr = get(rtr[1], "row_sweeps", Vector{HostFloat}[])         # records before it (older snapshots): replica_inner per step
        rws = sum(first, rsr; init=0.0) + (size(groot, 3) - length(rsr)) * ctl.inner * spc
        rsw = rws * RD.nch * RD.Mp                                       # row-sweeps the records cover
        guard_log(cfg, RD.dev[:pl].fams, moves_per_sweep(RD.dev[:pl]), groot, gcap, rsw; box=gbox)
        res = ML.chains_report(cfg, P, names, traces, RD.kinds, nothing, nwarm ÷ spc, nprod ÷ spc, t0)
        ML.write_replica_outputs(cfg, P, RD.info, ctl, rtr, ptr, RD.restarts, snap)
        ML.write_replica_summary(cfg, P, ctl, rtr, ptr, RD.kinds, nwarm ÷ spc, res.passed, time() - t0; probe_warm=nwarm)
        ML.HDF5.h5open(cfg.out, "r+") do f
            for (k, v) in RD.tim
                f["device_profile/$k"] = v / max(nst, 1)
            end
            for (k, v) in RD.tc
                f["device_profile/compile_$k"] = v
            end
            if RD.dev[:sw] isa SweepPrograms                           # the operation programs (groups.jl): count and launch time per step
                f["device_profile/operation_programs"] = length(RD.dev[:sw].groups)
                f["device_profile/operation_launch"] = RD.dev[:sw].launch_s / max(nst, 1)
            end
            f["replicas/record_every"] = spc
            f["replicas/probe_slots"] = RD.Mp - RD.Mr
            write_guards(f, RD.dev[:pl].fams, values(moves_per_sweep(RD.dev[:pl])), groot, gcap, rsw; box=gbox)
        end
        return (; res..., P, sets, RD, status=:finished, exitcode=0, restarts=RD.restarts)
    catch e
        e isa ML.CheckpointStop || rethrow()
        ML.logmsg(cfg, "stop file $(cfg.stop_file): stopped after the snapshot $(e.path) ($(e.where_)); exit code $(ML.EXIT_CHECKPOINTED)")
        return (; status=:stopped, exitcode=ML.EXIT_CHECKPOINTED, states=e.states, sets, RD, restarts=RD.restarts, P)
    end
end
