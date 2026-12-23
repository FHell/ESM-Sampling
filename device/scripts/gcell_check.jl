# The gas-only tilt cells `:gcell` (device/src/gcell.jl) in the full dispatch at fixed weather and capacities: arm runs on
# arrays, history in the format of ladder_real.jl (history.csv, ladder.txt: h31_table.jl reads the run directory).
#
#   nice -n 19 julia --project=device -t 4 device/scripts/gcell_check.jl CONFIG ARM START MAXSWEEPS [MINUTES] [OUTDIR]
#
# CONFIG: a problem (campaigns/H31/configs/*.toml). START: far (make_starts!, as ladder_real.jl) | ctrl | traj (H23
# snapshots, 40 nodes x 24 h) | a state file *.h5. ARM, per sweep:
#   FGA   fast families + :slevel, upair (T draws per long storage unit), every internal cell once per step, all global
#   FGH   the same with local cells below the top d0 levels (GCELL_D0 = 3, halo GCELL_HALO = 1)
#   UGA   upair + all cells (global), all else held      UGH: upair + all cells (local)
#   GA    the cells only (global)                        GH: the cells only (local)
#   UGP   upair + gpair (one draw per gas node and step), all else held: the control of UGA
# Seeds as ladder_real.jl (families: (seed, sweep, 0); upair: tag 1; gcell: tag 3), so FG of campaign H31 and FGA see the
# same families' random numbers. Output OUTDIR/<config>_<ARM>_<START>/.
include(joinpath(@__DIR__, "ladder_real.jl"))

const GARMS = ("FGA", "FGH", "UGA", "UGH", "GA", "GH", "UGP")

gcell_tree(V, G, glob) = DV.gas_tree(G, V.P.E.sys, V.P.E.parts[1:end-1];
    d0=glob ? typemax(Int) : parse(Int, get(ENV, "GCELL_D0", "3")), halo=parse(Int, get(ENV, "GCELL_HALO", "1")))

function tree_report(tr)
    cs = tr.cells
    loc = [c for c in cs if !c.isglobal]
    @printf("tree: %d internal cells, depth %d, Σ cell sizes %d; global cells %d (Σ solve size %d), local %d (Σ size %d, Σ solve %d, Σ ring %d)\n",
            length(cs), maximum(c.depth for c in cs) + 1, sum(length(c.A) + length(c.B) for c in cs),
            count(c -> c.isglobal, cs), sum((c.nD for c in cs if c.isglobal); init=0), length(loc),
            sum((length(c.A) + length(c.B) for c in loc); init=0), sum((c.nD for c in loc); init=0), sum((length(c.ring) for c in loc); init=0))
end

function level_report(st, nsw, T, C)
    println("per depth (0 = root): draws/sweep, share with a movable unit on both sides, share accepted, mean |E| GWh (accepted), slice evals per draw, rejected proposals (lines, costs, Jacobian, range), share of draws stopped by the lines")
    for l in eachindex(st.draws)
        st.draws[l] == 0 && continue
        d = st.draws[l] - st.blocked[l]
        rej = st.rej_lines[l] + st.rej_cost[l] + st.rej_jac[l] + st.rej_range[l]
        @printf("  depth %2d: %8d  both %.3f  acc %.3f  |E| %9.2f  evals %5.1f  rej %.2f %.2f %.2f %.2f  lines %.3f\n", l - 1, st.draws[l] ÷ max(nsw, 1),
                d / st.draws[l], st.accepted[l] / max(d, 1), st.moved[l] / max(st.accepted[l], 1) / 1e3, st.evals[l] / max(d, 1),
                st.rej_lines[l] / max(rej, 1), st.rej_cost[l] / max(rej, 1), st.rej_jac[l] / max(rej, 1), st.rej_range[l] / max(rej, 1),
                st.lines_bound[l] / max(d, 1))
    end
end

"How much of the gas fleet the tilt sees in state S."
function gas_report(V, G_, S, label)
    M = V.M; N = G_.GN
    ys = [S.ω[c, τ, N.g[n]] for c in 1:V.C, τ in 1:M.T, n in N.nodes]
    κ = [N.p[c, n].κ for c in 1:V.C, n in N.nodes]
    out = [sum(κ[c, j] * clamp(ys[c, τ, j], 0, 1) for j in eachindex(N.nodes)) / sum(κ[c, :]) for c in 1:V.C, τ in 1:M.T]
    @printf("gas (%s): units with y ≤ 0: %.4f, 0 < y < 0.001: %.4f, < 0.01: %.4f, ≥ 1: %.4f; steps with fleet output < 0.1 %% of capacity %.3f, < 1 %% %.3f, median %.4f\n",
            label, mean(ys .<= 0), mean(0 .< ys .< 1e-3), mean(0 .< ys .< 1e-2), mean(ys .>= 1), mean(out .< 1e-3), mean(out .< 1e-2), median(out))
end

function gcell_run(V, G_, arm, S, maxsw, minutes, outdir; seed)
    T, C, N = V.M.T, V.C, V.M.N
    full, ups = startswith(arm, "F"), !startswith(arm, "G")
    tr = gcell_tree(V, G_.G, endswith(arm, "A"))
    tree_report(tr)
    pl = V.pl((DV.FAMILIES_FAST..., :slevel))
    H = Matrix{Float64}[]; times = Vector{Float64}[]
    tot = nothing
    mkpath(outdir)
    function record!(sw, t, mism)
        _, parts = DV.cost_parts(V.M, S)
        L, K, sc = observe_upair(V, S, parts)
        push!(H, history_row(V, L, K, sc)); push!(times, [t; mism])
        x = H[end]
        @printf("sw %5d | %s | t %s | mism %.2g\n", sw,
                join((@sprintf("%s %s", HCOLS[j], join((j == 7 ? @sprintf("%.5g", v) : @sprintf("%.3f", v) for v in x[:, j]), " ")) for j in (1, 3, 6, 7, 8, 9)), " | "),
                join((@sprintf("%.2f", v) for v in t), " "), mism)
        flush(stdout)
    end
    function save(sw)
        ML.atomic_write(joinpath(outdir, "history.csv")) do tmp
            open(tmp, "w") do io
                println(io, "sweep,chain,", join(HCOLS, ","))
                for (s, x) in enumerate(H), c in axes(x, 1)
                    println(io, s - 1, ",", c, ",", join((@sprintf("%.8g", v) for v in @view x[c, :]), ","))
                end
            end
        end
        ML.atomic_write(joinpath(outdir, "ladder.txt")) do tmp
            write(tmp, "arm = \"$arm\"\nN = $N\nT = $T\nchains = $C\nseed = $seed\nsweeps = $sw\n")
        end
        ML.atomic_write(joinpath(outdir, "timing.csv")) do tmp
            open(tmp, "w") do io
                println(io, "sweep,t_fam,t_upair,t_gcell,mismatch_EUR")
                for (s, t) in enumerate(times)
                    println(io, s - 1, ",", join((@sprintf("%.3g", v) for v in t), ","))
                end
            end
        end
        write_opmix_snapshot(joinpath(outdir, "state.h5"), S, Dict("sweeps" => sw))
    end
    gas_report(V, G_, S, "start")
    record!(0, zeros(3), 0.0)
    t0 = time(); sw = 0
    st = full ? flat_of(V, S) : nothing
    while sw < maxsw
        sw += 1
        t = zeros(3)
        if full
            t1 = time()
            g = DV.guard_zeros(C, length(pl.fams))
            st, g = DV.run_sweeps_g(flat_of(V, S), g, pl.cp, pl.sp, pl.k, pl.dev, 1, sweep_rngs(seed, sw, 0, 1)[1], Val(pl.fams))
            DV.unflat!(S, st)
            t[1] = time() - t1
        end
        r0, p0 = DV.cost_parts(V.M, S)
        r = copy(r0); dc = zeros(C)
        if ups
            t1 = time()
            x = DV.upair_sweep!(S.e, S.ω, r, V.M, V.ks, V.kg, V.units, V.P.βv, sweep_rngs(seed, sw, 1, N); ndraw=T)
            t[2] = time() - t1; dc .+= x.dcost
        end
        t1 = time()
        if arm == "UGP"
            y = DV.gpair_sweep!(S.θ, S.u, S.ω, r, V.M, G_.G, G_.GN, V.P.βv, sweep_rngs(seed, sw, 3, C))
            t[3] = time() - t1; dc .+= y.dcost
        else
            x = DV.gcell_sweep!(S.θ, S.u, S.ω, r, V.M, G_.G, G_.GN, tr, V.P.βv, sweep_rngs(seed, sw, 3, C))
            t[3] = time() - t1; dc .+= x.dcost
            tot = tot === nothing ? x : DV.gadd!(tot, x)
        end
        rn, pn = DV.cost_parts(V.M, S)
        maximum(abs.(rn .- r)) < 1e-2 || error("sweep $sw: residual cache drifted by $(maximum(abs.(rn .- r))) MW")
        mism = maximum(abs.((pn.op .- p0.op) .- dc))
        mism < 1e-8 * maximum(abs.(p0.op)) + 1 || error("sweep $sw: cost bookkeeping off by $mism EUR")
        record!(sw, t, mism)
        over = minutes > 0 && time() - t0 > 60minutes
        (over || sw == maxsw || sw % 5 == 0) && save(sw)
        over && break
    end
    tot === nothing || level_report(tot, sw, T, C)
    gas_report(V, G_, S, "end")
    k = sw > 1 ? (3:sw+1) : (2:sw+1)
    @printf("done: %d sweeps; mean seconds per sweep (from the second): fam %.2f upair %.2f gcell %.2f; peak memory %.2f GB\n", sw,
            (mean([times[i][j] for i in k]) for j in 1:3)..., Sys.maxrss() / 2^30)
end

function gcell_main(args)
    length(args) >= 4 || error("usage: gcell_check.jl CONFIG ARM START MAXSWEEPS [MINUTES] [OUTDIR]")
    cfgfile, arm, start, maxsw = args[1], args[2], args[3], parse(Int, args[4])
    minutes = length(args) >= 5 ? parse(Float64, args[5]) : 0.0
    root = length(args) >= 6 ? args[6] : "results/gcell"
    arm in GARMS || error("ARM $arm: one of $(GARMS)")
    cfg = ML.load_config(cfgfile)
    cfg.cache_dir = get(ENV, "UPAIR_CACHE", "results/upair/cache"); cfg.cache_mirror = ""
    if start == "far"
        V = upair_setup("far"; cfg)
    else
        V = endswith(start, ".h5") ? upair_setup("far"; cfg) : upair_setup(start)
        endswith(start, ".h5") && (read_opmix_snapshot!(start, V.S) === nothing && error("no state $start"))
    end
    G_ = gpair_setup(V)
    S = deepcopy(V.S)
    name = endswith(start, ".h5") ? replace(basename(start), ".h5" => "") : start
    println("gcell $arm from $start: T = $(V.M.T), N = $(V.M.N), chains $(V.C), lines $(length(V.M.lb)), links $(length(V.M.kcap)), ",
            "gas nodes $(length(G_.GN.nodes)), upair units $(length(V.units)); threads $(Threads.nthreads())")
    gcell_run(V, G_, arm, S, maxsw, minutes, joinpath(root, "$(replace(basename(cfgfile), ".toml" => ""))_$(arm)_$(name)"); seed=cfg.seed)
end

if abspath(PROGRAM_FILE) == @__FILE__
    gcell_main(ARGS)
end
