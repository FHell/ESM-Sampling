# Operation mixing at fixed (k, x) on the device (ledger E34, campaign H15; docs/mixing_ladder.md):
# the operation sweeps of the device program from two far-apart dispatch starts in one chain batch,
# capacities and weather held fixed, and per sweep the observables ordered by scale.
#
#   nice -n 19 julia --project=device -t 4 device/scripts/opmix_device.jl <config.toml> <capacities> <sweeps>
#
# <capacities>: "heuristic" or "lp" (H10's two kinds) at the config's daily reference level and the
# historical weather year `weather_year` (required), which is also the weather of the run at its own
# step (opmix_problem, scripts/mixing/opmix_problem.jl: one physical year at every resolution; the
# "lp" LP from the cache, filled by scripts/mixing/opmix_lp.jl). Through hpc/run.sh in script mode the config is the run's
# (out, checkpoint, stop_file set to the run directory). Environment:
#   FAMILIES   all (every device family the model admits without host adaptation, `device_families`;
#              the default; the trajectory move `:traj` only with the Config key storage_traj = true)
#              or fast (FAMILIES_FAST);
#   COMPILE    1 (default): Reactant on cfg.device_backend; 0: the plain-array form (tiny shapes, tests);
#   KA, KB     coefficients per scale class in tier A (every A_EVERY sweeps, default 1) and tier B
#              (every B_EVERY sweeps, default 16);
#   A_EVERY    sweeps per device call and tier-A record (default 1);
#   B_EVERY    sweeps between tier-B records (default: max(A_EVERY, sweeps ÷ 2000) rounded to A_EVERY);
#   REDRAW_EVERY  sweeps between redraws of the random sites (default max(A_EVERY, 10), the drivers'
#              host-checkpoint interval `device_sweeps`); each redraw is computed on a host thread
#              during the device calls before it;
#   SWEEP_GROUP  families per compiled sweep program: 0 one program (the whole sweep, a traced sweep
#              count), k > 0 at most k families per program, -1 (default: cfg.device_group_families, whose
#              default is -1) as many as stay under the name budget of the compiler (ESMDevice.plan_groups;
#              device.md §4.1); the programs are called one after another for every sweep;
#   SPARSE_PACK  sites drawn per step by the sparse families (:xloc, :xlocc, :tcut, :tcutL) and :sxpair: a count (>= 1) or a
#              fraction of N (< 1); default cfg.sparse_pack = 8, the original packer (more: further rounds, device.md §3);
#   FAMTIME    1: after the run, every family alone compiled and timed for FAMTIME_SWEEPS sweeps
#              (FAMTIME_FAMS: a comma-separated list of the families to time, default every family)
#              (default 3) from the start state (family_cost.csv);
#   BUDGET_MB  memory budget of a round (`plan`, default 256); JUMP auto|none|all.
# The chains: nchains (even; chains 1…C/2 start A, the rest start B; make_starts!), the weather and the
# capacities of every chain the same; independent device streams. No capacity moves, no weather
# moves, no host adaptation: the kernel is fixed (the random sites of the sparse, aggregate and
# storage-pair families are redrawn between device calls, as in the drivers: a fixed mixture).
#
# Outputs next to `out` (dirname(cfg.out)):
#   opmix/meta.h5, opmix/seg_*.h5   the record (scalars, class powers, tier A every A_EVERY sweeps,
#                                   tier B every B_EVERY sweeps; scripts/mixing/scale_lib.jl reads it);
#   summary_opmix.toml               the run, the starts (cost, shed, penalty), the cost per sweep (device;
#                                    host split into download and observables; plan, compile, redraw
#                                    per call, peak host memory), the guard counts per family, the
#                                    per-run analysis (analyze_run);
#   summary_scales.csv, summary_scalars.csv   the per-scale and scalar tables (analyze_run);
#   summary_gaps.csv                 the gap between the two starts in 10 blocks of the run and its
#                                    e-folding, per class, pooled per field and space kind, per scalar
#                                    (analyze_run, scale_lib.jl write_gaps);
#   family_cost.csv                  (FAMTIME=1) seconds per sweep of every family alone;
#   stages.csv                       wall and CPU time per stage.
# Preemption: with ESM_IGNORE_SIGTERM=1 SIGTERM is ignored; when cfg.stop_file exists at a call
# boundary, the record buffer is written as a segment, the snapshot (cfg.checkpoint, its own layout:
# the node arrays of every chain and the counters) written, and the script exits with 75; both also
# every cfg.checkpoint_minutes. A run that finds the snapshot resumes from it: the same problem, starts
# and plan are rebuilt from the config (the plan from the starts, so the kernel and its slope-jump caps
# are those of the first attempt), the node arrays replaced, the residual cache rebuilt, the device
# stream and the site redraws re-seeded from seed and restart count (not a replay). Record segments
# written after the snapshot (a crash between the two writes) are removed.
using ESMSampling, ESMDevice, Reactant, Random, Statistics, LinearAlgebra, Printf
include(joinpath(@__DIR__, "opmix_lib.jl"))
get(ENV, "ESM_IGNORE_SIGTERM", "") == "1" && ML.ignore_sigterm()

cfgpath, capacities, nsweeps = ARGS[1], ARGS[2], parse(Int, ARGS[3])
cfg = ML.load_config(cfgpath)
outdir = dirname(abspath(cfg.out))
recdir = joinpath(outdir, "opmix")
mkpath(recdir)
clock = ML.StageClock(outdir)
fset = get(ENV, "FAMILIES", "all")
compile = get(ENV, "COMPILE", "1") != "0"
ka, kb = parse(Int, get(ENV, "KA", "1")), parse(Int, get(ENV, "KB", "16"))
aev = parse(Int, get(ENV, "A_EVERY", "1"))
bev = haskey(ENV, "B_EVERY") ? parse(Int, ENV["B_EVERY"]) : max(aev, aev * max(1, (nsweeps ÷ 2000) ÷ aev))
bev % aev == 0 || error("B_EVERY = $bev must be a multiple of A_EVERY = $aev")
rev = parse(Int, get(ENV, "REDRAW_EVERY", string(max(aev, 10))))
rev % aev == 0 || error("REDRAW_EVERY = $rev must be a multiple of A_EVERY = $aev")
budget = parse(Float64, get(ENV, "BUDGET_MB", "256")) * 2.0^20
jump = Symbol(get(ENV, "JUMP", "auto"))
spack_setting = haskey(ENV, "SPARSE_PACK") ? parse(Float64, ENV["SPARSE_PACK"]) : cfg.sparse_pack
snapfile = isempty(cfg.checkpoint) ? joinpath(outdir, "snapshot.h5") : cfg.checkpoint
say(s) = (println(s); flush(stdout))

# ---- problem, starts, plan (identical in every attempt) --------------------------------------
t0 = time()
pr = opmix_problem(cfg, capacities)
P, s0 = pr.P, pr.s0
L = ML.nlevels(P) - 1
C = cfg.nchains
M, ix = DV.pack(P, L)
chains = [s0 for _ in 1:C]
S = DV.to_device(P, M, ix, chains)
starts = make_starts!(S, P, M, ix; hmin=cfg.storage_long_hours)
S_start = deepcopy(S)
LM = ML.LocalModel(P, L; cell_power=cfg.cell_level_power, xr_partner=cfg.xloc_partner_hops, xr_ball=cfg.xloc_ball_hops)
ci = DV.cell_info(P, LM, ix)
src = DV.host_sources(P, LM, ix; chains=C)
fams = fset == "all" ? DV.device_families(M, ci; dshapes=false, groups=src.groups, traj=cfg.storage_traj) :
       fset == "fast" ? DV.FAMILIES_FAST : error("FAMILIES = $fset")
wsh = DV.load_shares(P, chains)
spack = DV.resolve_sparse_pack(spack_setting, M.N)      # sites per step of the sparse families and :sxpair (ESMDevice.resolve_sparse_pack)
tplan = @elapsed pl = DV.plan(M, S, P.βv; cls=DV.proxy_class(S.dnet, wsh), families=fams, cells=ci, budget=budget, jump=jump,
             backend=cfg.device_backend, rng=MersenneTwister(ML.restart_seed(cfg, 0) + 303), sources=src,
             tables=DV.host_tables(nothing), slong_moves=cfg.storage_long_moves, slong_hours=cfg.storage_long_hours,
             group_budget=cfg.storage_group_budget, sparse_pack=spack, traj_k=cfg.storage_traj_k, traj_steps=cfg.storage_traj_steps)
mv = DV.moves_per_sweep(pl)
O = ObsSpec(P, M, ix, chains; seed=cfg.seed, ka=ka, kb=kb)
say(@sprintf("opmix: %s, weather year %d, capacities %s (at the reference level %s), T = %d, N = %d, %d chains (two starts), families %s (%d), %s; %d classes, tier A %d, tier B %d coefficients; setup %.0f s",
             cfgpath, cfg.weather_year, capacities, string(cfg.levels[pr.ref.ref]), M.T, M.N, C, fset, length(pl.fams), compile ? cfg.device_backend : "arrays", length(O.cls), O.nA, O.nB, time() - t0))
say(@sprintf("plan built in %.0f s", tplan))
say("starts: " * join((@sprintf("%s op %.4e shed %.4e MWh dump %.4e MWh penalty %.4e", k, starts[k]["op"], starts[k]["shed_MWh"],
                                starts[k]["dump_MWh"], starts[k]["penalty"]) for k in ("A", "B")), "; ") *
    @sprintf("; steps scaled by line limits %d", starts["steps_scaled_by_line_limits"]))
ML.stage!(clock, "setup")

# ---- resume ------------------------------------------------------------------------------------
cnt = read_opmix_snapshot!(snapfile, S)
restarts = cnt === nothing ? 0 : Int(cnt["restarts"]) + 1
done = cnt === nothing ? 0 : Int(cnt["sweep"])
nseg = cnt === nothing ? 0 : Int(cnt["nseg"])
for f in segfiles(recdir)                                      # segments written after the snapshot
    parse(Int, f[5:9]) > nseg && rm(joinpath(recdir, f))
end
cnt === nothing && for f in segfiles(recdir); rm(joinpath(recdir, f)); end
tdev = cnt === nothing ? 0.0 : Float64(cnt["device_s"])
thost = cnt === nothing ? 0.0 : Float64(cnt["host_s"])
gsum = zeros(length(pl.fams), 3)                                # root, cap, box guard per family
cnt === nothing || (gp = Float64.(cnt["guards"]); gsum[:, 1:size(gp, 2)] .= gp)
cnt === nothing || say(@sprintf("resumed from %s at sweep %d (restart %d, %d segments)", snapfile, done, restarts, nseg))
isfile(joinpath(recdir, "meta.h5")) || write_meta(joinpath(recdir, "meta.h5"), O, M,
    Dict("config" => cfgpath, "capacities" => capacities, "families" => fset, "nchains" => C, "seed" => cfg.seed,
         "A_EVERY" => aev, "B_EVERY" => bev, "KA" => ka, "KB" => kb, "fams" => join(string.(pl.fams), ",")))

# ---- device arrays and the program ------------------------------------------------------------
compile && Reactant.set_default_backend(cfg.device_backend)
R = compile ? (x -> Reactant.to_rarray(DV.ftconv(x))) : (x -> deepcopy(x))
st = R(DV.flat_state(M, S))
cp, sp, kk, tabs = R(pl.cp), R(pl.sp), R(pl.k), R(pl.dev)
kgd, ksd, dn, crd, cap = R(S.kg), R(S.ks), R(S.dnet), R(S.cren), R(S.capren)
seed = DV.device_rng_seed(cfg, restarts)
drng = compile ? Reactant.ReactantRNG(R(seed)) : MersenneTwister(collect(reinterpret(UInt32, seed)))
gz() = R(DV.guard_zeros(C, length(pl.fams)))
gd = gz()
fv = Val(pl.fams)
num(x) = compile ? Reactant.ConcreteRNumber(x) : x
nsa = num(aev)
grp = DV.plan_groups(pl.fams, parse(Int, get(ENV, "SWEEP_GROUP", string(cfg.device_group_families))), pl, M)
tcomp = @elapsed swc = DV.sweep_programs(pl.fams, grp, (st, gd, cp, sp, kk, tabs, nsa, drng); compile=compile)
say(@sprintf("sweep programs: %d (families per program %s); compile %s s", length(grp), join(length.(grp), "+"),
             join((@sprintf("%.0f", x) for x in swc.compile_s), "+")))
rb, tcr = DV.rebuild_program(M, DV.rebuild_dims(C, M, ix), R, (st, kgd, ksd, dn, crd, cap); compile=compile)
st, _, _, _ = rb(st, kgd, ksd, dn, crd, cap)                   # the residual cache of the (resumed) state
say(@sprintf("compiled: operation sweeps %.0f s, residual rebuild %.0f s", tcomp, tcr))
ML.stage!(clock, "compile")

# ---- loop -------------------------------------------------------------------------------------
sr = MersenneTwister(ML.restart_seed(cfg, restarts) + 202)    # site redraws (sources.jl)
function timed_redraw()                                       # (redraw, its host seconds)
    t = time()
    x = DV.redraw_tables(pl, M, sr)
    return (x, time() - t)
end
redraw = Threads.@spawn timed_redraw()                         # the next redraw, on a host thread during the device calls
tredraw, nredraw = 0.0, 0                                      # host seconds of the redraws themselves (overlapped), their count
tdown, tobs = 0.0, 0.0                                         # host seconds of the downloads and of the observables
twait = 0.0                                                    # host time spent waiting for a redraw
Sh = deepcopy(S)
B = RecBuf()
tsnap = time()
counters() = Dict{String,Any}("sweep" => done, "nseg" => nseg, "restarts" => restarts, "device_s" => tdev, "host_s" => thost,
                              "guards" => gsum)
function boundary!(force::Bool)
    stop = !isempty(cfg.stop_file) && isfile(cfg.stop_file)
    (stop || force || time() - tsnap >= 60 * cfg.checkpoint_minutes) || return false
    flush_segment!(recdir, nseg + 1, B) && (global nseg += 1)
    write_opmix_snapshot(snapfile, Sh, counters())
    global tsnap = time()
    say(@sprintf("snapshot at sweep %d (%d segments)", done, nseg))
    if stop
        rm(cfg.stop_file; force=true)
        ML.stage!(clock, "main (stopped)")
        say("stop file: stopped after the snapshot; exit code $(ML.EXIT_CHECKPOINTED)")
        exit(ML.EXIT_CHECKPOINTED)
    end
    return false
end
lastlog = time()
oprel = 0.0                       # largest relative difference of the operation cost: device rebuild vs host cost_parts
tfirst, tdev_att, ncall_att = NaN, 0.0, 0   # the first call of this attempt alone (the programs' one-time first-execution cost), the rest
while done < nsweeps
    global st, gd, tabs, done, tdev, thost, lastlog, redraw, twait, tredraw, nredraw, tdown, tobs
    global oprel, tfirst, tdev_att, ncall_att
    local sc, pw, cA, cB, cS, dr, opd, g, rd, rdt, td, th, drh, oph, t1
    td = @elapsed begin
        st, gd = swc(st, gd, cp, sp, kk, tabs, nsa, drng)
        st, dr, opd, _ = rb(st, kgd, ksd, dn, crd, cap)
        compile && Reactant.synchronize(st.r)
    end
    tdev += td
    isnan(tfirst) ? (tfirst = td) : (tdev_att += td; ncall_att += 1)
    th = @elapsed begin
        done += aev
        t1 = time()                                               # (no @elapsed around assignments: it opens a scope)
        DV.unflat!(Sh, st)
        g = Array(gd); gd = gz()
        drh = Float64.(Array(dr)); oph = Float64.(Array(opd))
        tdown += time() - t1
        gsum .+= dropdims(sum(g; dims=1); dims=1)
        t1 = time()
        sc, pw, cA, cB, cS = observe(O, Sh, M, drh)
        tobs += time() - t1
        oprel = max(oprel, maximum(abs.(oph .- sc[1, :]) ./ abs.(sc[1, :])))   # device rebuild against host cost_parts
        push!(B.sweep, done); push!(B.scal, sc); push!(B.pw, pw); push!(B.cA, cA); push!(B.sc, cS); push!(B.dt, td); push!(B.ns, aev)
        if done % bev == 0
            push!(B.bsweep, done); push!(B.cB, cB)
        end
        if done % rev == 0                                      # new random sites, same shapes (computed meanwhile)
            t1 = time()
            rdt = fetch(redraw)
            twait += time() - t1
            rd = rdt[1][1]
            isempty(rd) || (tabs = merge(tabs, R(rd)))
            tredraw += rdt[2]; nredraw += 1
            redraw = Threads.@spawn timed_redraw()
        end
    end
    thost += th
    if time() - lastlog > 300 || done >= nsweeps
        say(@sprintf("sweep %d/%d: op %s  shed %s MWh  [device %.3f s/sweep, host %.3f s/record]", done, nsweeps,
                     join((@sprintf("%.4e", x) for x in sc[1, :]), " "), join((@sprintf("%.3g", x) for x in sc[4, :]), " "),
                     tdev / max(done, 1), thost / max(done ÷ aev, 1)))
        lastlog = time()
    end
    boundary!(false)
end
flush_segment!(recdir, nseg + 1, B) && (global nseg += 1)
write_opmix_snapshot(snapfile, Sh, counters())                 # the final state (kept in the run directory)
ML.stage!(clock, "main")

# ---- per-family cost (optional) ----------------------------------------------------------------
fcost = Dict{String,Any}()
if get(ENV, "FAMTIME", "0") == "1" && !isfile(joinpath(outdir, "family_cost.csv"))
    nft = parse(Int, get(ENV, "FAMTIME_SWEEPS", "3"))
    st0 = R(DV.flat_state(M, S_start))
    rows = ["family,rounds,sites_per_round,moves_per_chain_sweep,compile_s,s_per_sweep,us_per_move"]
    ftsel = split(get(ENV, "FAMTIME_FAMS", ""), ","; keepempty=false)   # empty: every family
    for f in pl.fams
        isempty(ftsel) || string(f) in ftsel || continue
        vf = Val((f,))
        swf(st, cp, sp, k, tabs, ns, rng) = DV.run_sweeps(st, cp, sp, k, tabs, ns, rng, vf)
        nsf = num(nft)
        tc = @elapsed fc = compile ? DV.ftcompile(() -> @compile swf(st0, cp, sp, kk, tabs, nsf, drng)) : swf
        fc(st0, cp, sp, kk, tabs, num(1), drng)                # warm-up
        compile && Reactant.synchronize(st0.r)
        ts = @elapsed begin
            x = fc(st0, cp, sp, kk, tabs, nsf, drng)
            compile && Reactant.synchronize(x.r)
        end
        ts /= nft
        fcost[string(f)] = ts
        push!(rows, @sprintf("%s,%d,%d,%d,%.1f,%.6g,%.4g", f, size(pl.dev[f].on, 2), size(pl.dev[f].on, 1), mv[f], tc, ts,
                             1e6 * ts / max(C * mv[f], 1)))
    end
    open(io -> foreach(r -> println(io, r), rows), joinpath(outdir, "family_cost.csv"), "w")
    ML.stage!(clock, "family costs")
end

# ---- summary and per-run analysis ---------------------------------------------------------------
an = analyze_run(recdir; out=outdir)
ML.stage!(clock, "analysis")
rsw = C * done
nrec = (done - (cnt === nothing ? 0 : Int(cnt["sweep"]))) ÷ aev          # records of this attempt (the split timings are per attempt)
summ = Dict{String,Any}("run_id" => get(ENV, "ESM_RUN_ID", ""), "commit" => get(ENV, "ESM_COMMIT", ""), "config" => cfgpath,
    "data" => cfg.data, "data_sha" => get(ENV, "ESM_DATA_SHA", ""), "capacities" => capacities, "capacity_source" => "daily reference level, weather year " * string(cfg.weather_year),
    "families" => fset, "fams" => string.(collect(pl.fams)), "backend" => compile ? cfg.device_backend : "arrays",
    "T" => M.T, "N" => M.N, "dt_hours" => M.Δt, "nchains" => C, "seed" => cfg.seed, "sweeps" => done, "restarts" => restarts,
    "A_EVERY" => aev, "B_EVERY" => bev, "KA" => ka, "KB" => kb, "classes" => length(O.cls),
    "sparse_pack" => spack,
    "sweep_programs" => length(swc.groups), "sweep_program_families" => [string.(g) for g in swc.groups],
    "sweep_program_compile_s" => swc.compile_s, "sweep_launch_s_per_call" => DV.launch_stats(swc).launch_s_per_call,
    "sweep_launch_s_per_call_steady" => DV.launch_stats(swc).launch_s_per_call_steady, "sweep_first_call_s" => DV.launch_stats(swc).first_call_s,
    "device_s_per_sweep" => tdev / max(done, 1), "first_call_s" => isnan(tfirst) ? 0.0 : tfirst,
    "device_s_per_sweep_steady" => ncall_att > 0 ? tdev_att / (ncall_att * aev) : tdev / max(done, 1), "host_s_per_record" => thost / max(done ÷ aev, 1), "compile_s" => tcomp, "op_device_vs_host_rel_max" => oprel,
    "weather_year" => cfg.weather_year, "reference_level" => collect(cfg.levels[pr.ref.ref]), "plan_s" => tplan,
    "redraw_s_per_call" => tredraw / max(nredraw, 1), "redraws" => nredraw,
    "host_download_s_per_record" => tdown / max(nrec, 1), "host_observe_s_per_record" => tobs / max(nrec, 1),
    "peak_host_memory_GB" => Sys.maxrss() / 2^30,
    "REDRAW_EVERY" => rev, "redraw_wait_s" => twait,
    "moves_per_chain_sweep" => Dict(string(f) => mv[f] for f in pl.fams),
    "starts" => starts,
    "guards" => Dict(string(f) => Dict("root" => gsum[i, 1], "cap" => gsum[i, 2], "box" => gsum[i, 3],
                                       "cap_rate" => mv[pl.fams[i]] > 0 ? gsum[i, 2] / (rsw * mv[pl.fams[i]]) : 0.0,
                                       "box_rate" => mv[pl.fams[i]] > 0 ? gsum[i, 3] / (rsw * mv[pl.fams[i]]) : 0.0)
                     for (i, f) in enumerate(pl.fams) if gsum[i, 1] + gsum[i, 2] + gsum[i, 3] > 0),
    "jump_caps" => Dict(string(f) => DV.jumpcap(pl, f) for f in pl.fams if DV.jumpform(pl, f)),
    "family_s_per_sweep" => fcost, "analysis" => an)
open(io -> ML.TOML.print(io, summ; sorted=true), joinpath(outdir, "summary_opmix.toml"), "w")
say(@sprintf("done: %d sweeps, device %.4f s/sweep, host %.4f s/record; summaries in %s", done, tdev / max(done, 1),
             thost / max(done ÷ aev, 1), outdir))
