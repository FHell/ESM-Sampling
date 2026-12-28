# E51, stage C: the 40 nodes x 24 h of campaign H32 with the present density (b = 0, beta = 4e-5), one start per process.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/stage_c.jl START K ROUNDS [seed=1] [np=1] [limit=SECONDS] [burn=300] [dir=DIR] [data=FILE] [dirs=tree|local] [reach=99|r1|r0.5] [form=burn|net] [tag=TEXT]
#       [round=line|gauss] [alpha=0] [warm=0|N|damped] [init=far|tilt|centre|lewis] [e=0.35] [acc=1e-3] [passes=8] [own=off|on] [side=0|1|-1] [tilt=1,0] [push=FILE.states.f32] [cuts=2,4,..] [D=10] [signs=plus|auto] [walls=1|0] [thin=auto|0|Z] [kw=50] [solver=full|cg] [tol=0.1] [region=4] [blocks=hops|coupling] [most=16] [least=0.02] [zones=0] [tiny=auto|on|off] [split=auto|on|off] [few=16] [large=hydro,PHS] [every=1|pick] [settle=N] [pairs=on|off] [keep=10] [spread=FILE.states.f32,...]
# dirs=local: directions of single steps and one chain over the year per store node, followers within `reach` hops (src/local.jl); L<reach> before the tag.
# reach=r<a>: random reach (2, 4, 8 hops, anywhere; per node and pass, probability ~ (limits touched)^-a, src/local.jl); name Lr1, Lr0.5.
# form=net: stores cannot charge and release at once (src/real.jl, burn = false); needs dirs=local or round=gauss; "net" before L<reach>.
# round=gauss: one Gaussian draw of the whole year in place of the pass (src/gauss.jl, full tree, np = 1), reflected with weight alpha; name G<alpha> before the tag.
# warm=N: before round 1 N rounds of line draws (k = 4, local directions), not recorded: from a far start every Gaussian draw is refused.
# warm=damped: before round 1 damped rounds from the far start itself (`damped!` in src/gauss.jl: shortened steps of the mean, no shift, no pairs, not exact), until
# 5 running need no shortening; at most 300, else the run says so and stops. "D" after alpha. gauss.warmX holds the observables from the start on (the last column
# is the first of X), gauss.warmlog (taken, theta, calm, the limit that decided theta) per round; so arrival counts from the far start: rounds of the warm-up + rounds of X.
# init=tilt: from the centre of a tilted cost instead (A one side, B the other: `tilted`, `centre!` in src/gauss.jl), Gaussian rounds from round 1; "T" after alpha.
# init=centre, init=lewis: no line draws, Gaussian rounds from round 1 out of the centre at the given capacities (`centre_start` in src/volumetric.jl, X27): all weights 1 ("W1" after alpha), or weights
# with exponent e after `passes` passes ("W<e>"). Solved by conjugate gradients to the relative accuracy acc, whatever `solver` says. Kinks and walls do not enter: with form=net the centre is that of the form
# that can burn, and the energy burnt then goes to the dump (`unburnt`), which stays strictly inside; own=on: the centre of the polytope without burning itself, its kinks left out of the cost ("n" after W<e>). side=1 or -1: the centre of the tilted cost instead (`tilted` in src/gauss.jl; "tp", "tm" after that), a far-apart start; tilt: factors of its parts for stores and gas (tilted_starts.jl: gas=1 is refused in the cold). push=FILE (states of a run of the same system): the tilt along the slow contrasts themselves instead (`contrasts`, `pushed`), hydro, pumped storage and the gas of the cuts, D of their spreads in FILE; the contrasts are then recorded in every round, their mean and spread in FILE and their values at the start are in gauss.centre.push. signs=auto: each contrast to the side at which the others help it (`push_signs`, correlations over the states in FILE; the first stays +), "ap", "am" in place of "sp", "sm"; signs and row sums are printed and in gauss.centre.push. With one side A and B lead to the SAME state: they differ in the random numbers of the rounds only, so the two
# are no far-apart starts. gauss.centre: options, steps per centre, solves, iterations, seconds. Saved before round 1, so a restart does not solve again.
# The record holds the rounds after the switch only (warm says how many came before) and, per round, the prices of the capacity limits at the mean of the
# Gaussian, summed over the steps (lam: limits of a step x rounds, 1/MW, divide by beta for EUR/MW; lamkind, lamslot: kind and place of the limit in a step). walls=0: kinks in the test.
# thin=Z: level limits of the stores that others imply by Z standard deviations get no variable, the rest k = kw (src/thin.jl, E63); "Z<Z>" after alpha, T, D. auto: 6 with kw=72 at steps of at most an hour with solver=cg (X34, H72), else 0.
# gauss.unseen: per round the limits without a variable that the move put below 0 (such a round is refused). gauss.share: per round the share of the level limits with a variable, by carrier (sharekind), Float32. The prices of those without are 0 in that round.
# solver=cg: the round without the factor of the year (src/cg.jl, E64): conjugate gradients to the absolute error tol, yearly chains with blocks of `region` store nodes, the
# residual in the accept test; "C<region>" after alpha, T, D, Z. Starts by warm=N only. gauss.cg: its, fix (log of the residual's factor), seconds (4 parts, src/cg.jl `CG`) per round,
# K: (round, 99 % quantile and largest K_t, the same of p_t) every 100 rounds. No prices (lam is empty): they would need a solve of their own.
# blocks=coupling (X26; needs solver=cg and warm=N, or init=centre or lewis): blocks of at most `most` STORES that hang together in some step (`choose_blocks` in src/cg.jl) instead of neighbouring nodes; "K<most>" after C<region>.
# Chosen once and before round 1, so that the recorded rounds stay exact: from the state after the line draws (warm=N, settle=0), or out of a centre after `settle` = 50 Gaussian rounds with the hop
# blocks of `region`; these are warm-up with random numbers of their own and NOT in the record. every: steps looked at; pick: some 24 steps that the solver points to, however long the year (`soft_steps`). gauss.cg.chosen: options, steps (of pick), blocks (stores in the order of sys.lines), accepted
# in the settling, seconds. Saved before round 1; a restart reads the blocks back and refuses a record with other options.
# least: the coupling below which blocks are not joined. zones=r (X32): r parts of the grid as a coarse space on top of the blocks (`Coarse` in src/cg.jl), in the settling too; "Q<r>" after K<most>. large: the stores of these kinds in one block, `most` for the others ("H" after K<most>). The law does not depend on any of these.
# tiny (X36): limits with very little room as a small exact correction in the step's factor instead of dense answers (`Tiny` in src/cg.jl), in the settling too; auto: on from 1 000 nodes on. "R" after Q<r> when on; gauss.cg.tiny. The law does not depend on it. With it: `anew` (X41, on from f at the stop) and `soft` (X40, its threshold by weight). `sums` (X42, row sums in the ring of large blocks): always on; `zsums` (X43, row sums in the chain of the coarse vectors): on with split; `forces` (X44, cheaper energies for that chain): on with split; all five in gauss.cg.
# split (X38): coarse vectors per pair (block with at least `few` stores, zone) instead of per zone (`split_labels` in src/cg.jl), in the settling too; needs zones; auto: on at steps of 3 hours and finer. "S" after R when on; gauss.cg.split, gauss.cg.few. The law does not depend on it.
# levels=auto (X46, E80): on with tiny, never without it (there the steps' factors are the matrix itself, and need its digits: theory/33, Lemma 113; seen to start again in every round): the conjugate gradients on the levels alone (`solve_levels!` in src/cg.jl), in the settling too; off: on all coordinates. To go on from a record made without it say levels=off (the name differs). "V" after S when on; gauss.cg.levels (older records: off), again (further starts) and falls (rounds left to today's solver) of the process. The law does not depend on it.
# search=auto|hops: the solves of the search for the centre (init=centre or lewis) with the zones of the rounds as coarse space where split is on (theory/33 §33.10; `Picking` in src/volumetric.jl), or with blocks of neighbours only. The same centre within its tolerance.
# single=auto|M (X48, E82; needs blocks=coupling, split and levels; auto: 64 where these are on, 0: none): labels of their own in the coarse space for the M stores that the slow directions of the solve need, learned in 4 more rounds of the settling (`slow_stores` in src/cg.jl), then fixed; gauss.cg.chosen.single: these stores and all shares. "N<M>" after Q<zones>. With them few zones are enough: 4 at 40 nodes, 16 at 256. The law does not depend on it.
# pairs=off: no random pairs in time in the recorded rounds (the shifts of whole levels stay, the line draws of warm=N keep their pairs); name "P0" after alpha, T, D, Z, C.
# spread=FILES: 20 more rows "scaled q" at the end of X: random directions with every coordinate divided by its standard deviation in the kept states of these files (a pilot
# run of the same system and form, every 3rd state), so that all coordinates weigh alike; in the rows "random q", divided by the nominal scale, the angles are nearly all. The deviations are saved.
# from=RECORD: goes on from a record of the same run (start, k, seed, n, settings of the rounds) that is still in its burn-in, with other settings of the solver only: zones, few, levels, and most= with blockfile=FILE (the blocks that
# zones_time.jl chose, per most). No centre and no settling again. The blocks change before any round that counts, and the law does not depend on the solver, so the kept rounds are exact. gauss.cg.chosen.from: the file and its rounds.
# START: A or B, the far starts of H31 and H32 (chains 1 and 3 of `make_starts!`), moved 2 % inside. Per round: T random pairs in time and the
# shift of the whole level path for every store, then np passes. Every round is recorded; every 5 minutes and at the end the history and the
# state are written to DIR/C_<start>_k<k>_np<np>_s<seed><tag>.jls, from which a restarted run continues (the draws are keyed by seed and
# round: the same chain up to round-off). DIR: default /p/tmp/hellmann/esm/runs/E51.
# Beside it snapshot_<same name>.states.f32: every 10th (keep=N: every Nth) state after `burn` rounds, Float32, n numbers per state one after the other, in the order of
# DIR/coordinates.h5 (kind, step, item: node, or link, unit, store of the device's lists; node; carrier; unit of the number; capacity).
# Through hpc/run.sh (script mode) the first argument is the run directory's config.toml: then DIR is that directory, its STOP file ends the run
# (exit 75, continues on a restart), and the states file is not archived (its name begins with "snapshot"). data=FILE must then be absolute.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, LinearAlgebra, Random, HDF5
const BR = Barrier
BLAS.set_num_threads(1)
const PARTS = ("Gamma + shifts", "factor", "passes", "pairs", "recording", "directions (thread s)")
function save(out, d) ; tmp = out * ".tmp"; serialize(tmp, d); mv(tmp, out; force=true); end
"what every coordinate is: arrays in the order of the coordinates"
function write_map(path, R)
    d = R.d; n = BR.ncoord(R.sys.P); kind = fill("", n); step = zeros(Int, n); item = zeros(Int, n); node = zeros(Int, n); car = fill("", n); unit = fill("MW", n); cap = zeros(n)
    put(M, k, f) = for t in axes(M, 2), i in axes(M, 1); j = M[i, t]; j == 0 && continue; kind[j] = k; step[j] = t; (item[j], node[j], car[j], cap[j]) = f(i); end
    put(R.idx.theta, "angle", n -> (n, n, "", 0.0)); put(R.idx.link, "link flow", k -> (k, d.lbus0[k], "", d.kcap[k])); put(R.idx.shed, "shed", n -> (n, n, "", 0.0))
    put(R.idx.unit, "output", i -> (R.units[i], d.unode[R.units[i]], d.ucar[R.units[i]], d.Acap[R.units[i]]))
    E(q) = d.ks[q] * d.h[q] / d.dt; put(R.idx.lev, "level", i -> (q = R.stores[i]; (q, d.snode[q], d.scar[q], E(q)))); put(R.idx.ch, "charge", i -> (q = R.stores[i]; (q, d.snode[q], d.scar[q], d.ks[q])))
    unit[kind.=="angle"] .= "angle against the reference node"; unit[kind.=="level"] .= "MW x step ($(R.d.dt) h), start of the step"; all(!=(""), kind) || error("a coordinate without a name")
    tmp = "$path.$(getpid())"
    h5open(tmp, "w") do f
        for (k, v) in ("kind" => kind, "carrier" => car, "unit" => unit); u = unique(v); f["$(k)_names"] = u; f[k, deflate=3] = Int32[findfirst(==(z), u) for z in v]; end      # numbers into <name>_names, from 1
        for (k, v) in ("step" => step, "item" => item, "node" => node); f[k, deflate=3] = Int32.(v); end
        f["capacity", deflate=3] = Float32.(cap); f["reference_node"] = R.ref; f["store_eta_in"] = d.etain; f["store_eta_out"] = d.etaout; f["store_inflow_per_rating"] = d.qt; f["store_rating_MW"] = d.ks
        attributes(f)["derived"] = R.net ? "d = level(t+1) - level(t) - inflow rating; charge = max(d, 0) / eta_in; release = eta_out max(-d, 0); dump = balance of the node (barrier/src/real.jl, burn = false)" : "release = eta_out (level(t) - level(t+1) + eta_in charge + inflow rating); dump = balance of the node (barrier/src/real.jl)"
    end
    mv(tmp, path; force=true)
end
"standard deviation of every coordinate over the kept states of `files`, every 3rd"
function spreads(files, n)
    m = 0; s, q = zeros(n), zeros(n); y, y0 = zeros(Float32, n), zeros(Float32, n)
    for f in files
        filesize(f) > 0 && filesize(f) % 4n == 0 || error("$f: states of another system")
        open(io -> for i in 0:3:filesize(f)÷4n-1; seek(io, 4n * i); read!(io, y); m == 0 && (y0 .= y); @. s += Float64(y) - y0; @. q += (Float64(y) - y0)^2; m += 1; end, f)
    end
    sd = sqrt.(max.(q ./ m .- (s ./ m) .^ 2, 0)); all(>(0), sd) || error("a coordinate without spread in $files"); println("spread of the coordinates from $m states"); return sd
end
"mean, standard deviation and correlations K of the contrasts G'x over the states in `file` (whole ones: a run may still be writing), and their number"
function moments(file, G)
    n = size(G, 1); m = filesize(file) ÷ 4n; m >= 50 || error("$file: $m states"); y = zeros(Float32, n); V = zeros(size(G, 2), m)
    open(io -> for i in 1:m; read!(io, y); V[:, i] .= G' * y; end, file); return (; mean=vec(mean(V; dims=2)), sd=vec(std(V; dims=2)), K=cor(V; dims=2), m)
end
"the smallest whole k with 0.25 m sqrt(k) exp(-k/2) <= 0.1, m limits: rounds refused because a limit falls below 0 (docs/barrier_test.md)"
k_for(m) = (k = 1; while 0.25m * sqrt(k) * exp(-k / 2) > 0.1; k += 1; end; k)
function main(args)
    a = filter(z -> !occursin("=", z), args); rundir = endswith(a[1], ".toml") ? dirname(abspath(popfirst!(a))) : ""; stopfile = joinpath(rundir, "STOP")
    isempty(rundir) || ccall(:signal, Ptr{Cvoid}, (Cint, Ptr{Cvoid}), 15, Ptr{Cvoid}(1))      # SIGTERM ignored: run.sh makes the STOP file
    o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); opt(k, v) = String(get(o, k, v))
    start, k, n = a[1], parse(Float64, a[2]), parse(Int, a[3]); seed, np, burn = parse.(Int, (opt("seed", "1"), opt("np", "1"), opt("burn", "300"))); keep = parse(Int, opt("keep", "10")); limit = parse(Float64, opt("limit", "Inf"))
    reach = BR.parse_reach(opt("reach", "99")); loc = opt("dirs", "tree") == "local"; opt("dirs", "tree") in ("tree", "local") || error("dirs"); net = opt("form", "burn") == "net"; opt("form", "burn") in ("burn", "net") && (loc || !net || opt("round", "line") == "gauss") || error("form")
    gauss = opt("round", "line") == "gauss"; damped = opt("warm", "0") == "damped"; alpha, warm = parse(Float64, opt("alpha", "0")), damped ? 0 : parse(Int, opt("warm", "0")); init = opt("init", "far"); tilt = init == "tilt"; init in ("far", "tilt", "centre", "lewis") || error("init"); opt("search", "auto") in ("auto", "hops") || error("search: auto or hops"); centred = init in ("centre", "lewis"); acc, passes = parse(Float64, opt("acc", "1e-3")), parse(Int, opt("passes", "8")); own = opt("own", "off") == "on"; (opt("own", "off") in ("on", "off") && (!own || (centred && net))) || error("own: form=net, init=centre or lewis"); ew = init == "lewis" ? parse(Float64, opt("e", "0.35")) : nothing; side = parse(Int, opt("side", "0")); side in (0, 1, -1) && (side == 0 || centred) || error("side: 0, 1 or -1, with init=centre or lewis"); tilts = Tuple(parse.(Float64, split(opt("tilt", "1,0"), ","))); !centred || (gauss && opt("warm", "0") == "0") || error("init=$init: round=gauss, no warm-up"); cgs = opt("solver", "full") == "cg"; opt("solver", "full") in ("full", "cg") && (!cgs || (gauss && !tilt && !damped)) || error("solver=cg: round=gauss, warm=N"); tol, region = parse(Float64, opt("tol", "0.1")), parse(Int, opt("region", "4")); large = filter(!isempty, String.(split(opt("large", ""), ","))); isempty(large) || opt("blocks", "hops") == "coupling" || error("large: blocks=coupling"); least, zones = parse(Float64, opt("least", "0.02")), parse(Int, opt("zones", "0")); zones == 0 || cgs || error("zones: solver=cg"); opt("tiny", "auto") in ("auto", "on", "off") && (cgs || opt("tiny", "auto") != "on") || error("tiny: auto, on or off; on needs solver=cg"); split_ = opt("split", "auto") == "on"; few = parse(Int, opt("few", "16")); opt("split", "auto") in ("auto", "on", "off") && (!split_ || zones > 0) || error("split: auto, on or off; on needs zones"); levels = opt("levels", "auto") == "on"; opt("levels", "auto") in ("auto", "on", "off") && (!levels || cgs) || error("levels: auto, on or off; on needs solver=cg"); single = opt("single", "auto") == "auto" ? 0 : parse(Int, opt("single", "auto")); coupled = opt("blocks", "hops") == "coupling"; opt("blocks", "hops") in ("hops", "coupling") && (!coupled || (cgs && (warm > 0 || centred))) || error("blocks=coupling: solver=cg, and warm=N or init=centre or lewis"); most, settle = parse.(Int, (opt("most", "16"), opt("settle", centred ? "50" : "0"))); every = opt("every", "1") == "pick" ? :pick : parse(Int, opt("every", "1")); (!gauss && !tilt && !damped) || (gauss && np == 1 && !loc && !(tilt && warm > 0)) || error("round=gauss: full tree, np = 1")
    d = deserialize(opt("data", "results/barrier/n40_t24.jls")); tiny = cgs && (opt("tiny", "auto") == "on" || (opt("tiny", "auto") == "auto" && d.N >= 1000)); split_ |= opt("split", "auto") == "auto" && zones > 0 && d.dt <= 3; levels |= opt("levels", "auto") == "auto" && tiny; !levels || tiny || error("levels: needs tiny=on"); opt("single", "auto") == "auto" && coupled && split_ && levels && (single = 64); single == 0 || (coupled && split_ && levels) || error("single: blocks=coupling, split and levels")
    thins = opt("thin", "auto"); thins == "auto" && (thins = cgs && d.dt <= 1 ? "6" : "0"); thin, kw = parse.(Float64, (thins, opt("kw", opt("thin", "auto") == "auto" && thins == "6" ? "72" : "50"))); (gauss || thin == 0) || error("thin needs round=gauss")
    pairs = opt("pairs", "on") == "on"; opt("pairs", "on") in ("on", "off") || error("pairs"); dir = opt("dir", isempty(rundir) ? "/p/tmp/hellmann/esm/runs/E51" : rundir); mkpath(dir); base = joinpath(dir, "C_$(start)_k$(a[2])_np$(np)_s$seed$(net ? "net" : "")$(loc ? "L$reach" : "")$(gauss ? "G$(opt("alpha", "0"))$(tilt ? "T" : "")$(damped ? "D" : "")$(centred ? "W$(init == "centre" ? "1" : opt("e", "0.35"))$(own ? "n" : "")$(side == 0 ? "" : (!haskey(o, "push") ? "t" : opt("signs", "plus") == "auto" ? "a" : "s") * (side > 0 ? "p" : "m"))" : "")$(thin > 0 ? "Z$thins" : "")$(cgs ? "C$region" : "")$(coupled ? "K$most" : "")$(isempty(large) ? "" : "H")$(zones > 0 ? "Q$zones" : "")$(single > 0 ? "N$single" : "")$(tiny ? "R" : "")$(split_ ? "S" : "")$(levels ? "V" : "")" : "")$(pairs ? "" : "P0")$(opt("tag", ""))"); out = base * ".jls"; states = joinpath(dir, "snapshot_" * basename(base) * ".states.f32")
    if haskey(o, "from") && !isfile(out)
        coupled || error("from: blocks=coupling"); q = deserialize(o["from"]); q.passes <= burn || error("from: $(q.passes) rounds, past the burn-in of $burn"); c = q.gauss.cg; mostf = c.chosen.most
        b = haskey(o, "blockfile") ? deserialize(o["blockfile"])[most] : most == mostf ? c.chosen : error("from: most $most instead of $mostf needs blockfile")
        save(out, merge(q, (; gauss=merge(q.gauss, (; cg=merge(c, (; chosen=merge(c.chosen, (; most, b.blocks, b.steps, from=(; file=o["from"], rounds=q.passes, most=mostf))), few, levels))))))); println("goes on from round $(q.passes) of $(o["from"]); blocks of at most $most: $(BR.block_line(b.blocks))"); flush(stdout)
    end
    R = BR.real_system(d; burn=!net); sys = R.sys; P = BR.weigh(sys, "zero"); dirs = loc || cgs ? BR.LocalPlan(sys, P; reach) : BR.Plan(P; order=sys.order); pl = loc || cgs ? dirs.pl : dirs; PM = BR.PairMoves(pl, sys.lines)
    isfile(joinpath(dir, "coordinates.h5")) || write_map(joinpath(dir, "coordinates.h5"), R)
    x0 = BR.from_device(R, d.states[1], start == "A" ? 1 : start == "B" ? 3 : error("start $start"); inner=0.02)
    if gauss && warm > 0 && !isfile(out)
        lp = BR.LocalPlan(sys, P); W0 = BR.Chain(lp, x0; k=4, seed=100seed + (start == "A" ? 1 : 2) + 50, shifts=BR.level_shifts(sys)); PM0 = BR.PairMoves(lp.pl, sys.lines)
        t = @elapsed for _ in 1:warm; BR.pairs!(W0, PM0); BR.step!(W0, 1); end
        x0 = BR.coordinates(W0); @printf("%d rounds of line draws first: %.0f s\n", warm, t); flush(stdout)
    end
    centre = nothing; push = nothing; pushG = zeros(0, 0)
    if haskey(o, "push")
        side != 0 && own || error("push: side=1 or -1, own=on"); pn, pushG = BR.contrasts(R, parse.(Int, split(o["cuts"], ","))); push = (; names=pn, D=parse(Float64, opt("D", "10")), file=o["push"], moments(o["push"], pushG)...)
        opt("signs", "plus") in ("plus", "auto") || error("signs"); signs = opt("signs", "plus") == "auto" ? BR.push_signs(push.K)[1] : ones(Int, length(pn)); push = (; push..., signs, rows=signs .* (push.K * signs))
        println("push: signs and row sums of the correlations: ", join(("$n $(s > 0 ? "+" : "-") $(round(r; digits=2))" for (n, s, r) in zip(pn, signs, push.rows)), ", "), minimum(push.rows) < 0.6 ? "; the smallest is below 0.6$(opt("signs", "plus") == "auto" ? " with every choice of signs" : "")" : ""); flush(stdout)
    end
    if centred && !isfile(out)
        cost = isempty(pushG) ? nothing : BR.pushed(R, side, pushG, push.sd; D=push.D, push.signs)
        t1 = time(); step_(i, z) = i % 10 == 0 && (@printf("   centre, step %d: way %.2g %.2g, A'p = c to %.1e, limits to %.1e, largest product %.3g; %.0f s\n", i, z.ap, z.ad, z.dual, maximum(a -> abs(z.u[a] / z.s[a] - 1), eachindex(z.u)), maximum(a -> z.s[a] * z.p[a], eachindex(z.u)), time() - t1); flush(stdout))
        q = BR.centre_start(R, start == "A" ? 1 : 3; side, cost, tilt=tilts, e=ew, own, acc, passes, region, zones=opt("search", "auto") == "hops" ? 0 : split_ ? zones : 0, step=step_); x0 = q.x; centre = (; init, side, tilt=tilts, push=isempty(pushG) ? nothing : (; push..., start=pushG' * q.x), e=ew, own, acc, passes, q.steps, q.solves, q.iterations, q.gave, q.lost, q.seconds, q.chosen); GC.gc()
        @printf("start %s: %d steps (%s), %d solves, %d iterations, %d given up, pivots lost %d; %.1f s\n", init, sum(q.steps), join(q.steps, " "), q.solves, q.iterations, q.gave, q.lost, q.seconds); for z in q.chosen; println("   coarse space chosen after $(z.solves) solves: $(length(z.blocks)) blocks, largest $(maximum(z.blocks)); $(z.seen) slow directions from $(round(z.least; sigdigits=3))"); end; flush(stdout)
        isempty(pushG) || println("start in spreads from the mean of $(push.m) states of $(push.file): ", join(("$n $(round((v - m) / z; digits=1))" for (n, v, m, z) in zip(push.names, centre.push.start, push.mean, push.sd)), " ")); flush(stdout)
    end
    chosen = nothing; picked = Int[]
    if coupled && isfile(out); chosen = get(deserialize(out).gauss.cg, :chosen, nothing); chosen !== nothing && (chosen.most, chosen.every, chosen.settle, get(chosen, :least, 0.02), get(chosen, :large, String[])) == (most, every, settle, least, large) && (single == 0 || haskey(chosen, :single) && chosen.single.asked == single) || error("$out: another run")
    elseif coupled
        C0 = BR.Chain(dirs, x0; k, seed=100seed + (start == "A" ? 1 : 2) + 60, shifts=BR.level_shifts(sys)); PM0 = BR.PairMoves(pl, sys.lines)
        G0 = BR.Gauss(C0; alpha, lines=reduce(vcat, PM0.groups), walls=opt("walls", "1") == "1", thin, kw, sys, cg=(; tol, region, zones, tiny, anew=tiny ? 5 : 0, soft=tiny, sums=true, zsums=split_, forces=split_, split=split_, few, levels)); ts0 = @elapsed for _ in 1:settle; pairs && BR.pairs!(C0, PM0); BR.step!(G0); end
        settle > 0 && (x0 = BR.coordinates(C0)); tc = @elapsed lists = BR.choose_blocks(G0, most; every, least, sys, steps=picked, large=findall(in(large), [d.scar[q] for q in R.stores])); chosen = (; most, every, settle, least, large, steps=picked, blocks=lists, accepted=G0.accepted, seconds=(ts0, tc)); 
        if single > 0      # 4 rounds more, with the blocks chosen
            z = copy(G0.z); G0 = BR.Gauss(C0; alpha, lines=reduce(vcat, PM0.groups), walls=opt("walls", "1") == "1", thin, kw, sys, cg=(; tol, region=lists, zones, tiny, anew=tiny ? 5 : 0, soft=tiny, sums=true, zsums=split_, forces=split_, split=split_, few, levels)); G0.z .= z; tl = @elapsed q = BR.slow_stores(G0); x0 = BR.coordinates(C0)
            chosen = (; chosen..., single=(; asked=single, stores=q.seen > 0 ? q.stores[1:min(single, end)] : Int[], order=q.stores, q.shares, q.seen, q.least)); @printf("labels of their own for %d stores, share %.2f of %d slow directions, smallest value %.2g; learned in %.1f s\n", length(chosen.single.stores), sum(q.shares[1:length(chosen.single.stores)]), q.seen, q.least, tl); flush(stdout)
        end
        C0 = G0 = nothing; GC.gc()
        @printf("%d Gaussian rounds with hop blocks first: accepted %d, %.0f s; blocks by coupling: %s; chosen in %.1f s\n", settle, chosen.accepted, ts0, BR.block_line(lists), tc); isempty(picked) || println("steps the solver pointed to: ", join(picked, " ")); flush(stdout)
    end
    C = BR.Chain(dirs, x0; k, seed=100seed + (start == "A" ? 1 : 2), shifts=BR.level_shifts(sys)); G = gauss ? BR.Gauss(C; alpha, lines=reduce(vcat, PM.groups), walls=opt("walls", "1") == "1", thin, kw, sys, cg=cgs ? (; tol, region=coupled ? chosen.blocks : region, zones, tiny, anew=tiny ? 5 : 0, soft=tiny, sums=true, zsums=split_, forces=split_, split=split_, few, levels, alone=single > 0 ? chosen.single.stores : Int[]) : nothing) : nothing; tests = NTuple{3,Int}[]; unseen = Int[]      # per round: accepted, limits below 0, walls; of these limits those without a variable (thin)
    if gauss
        if tilt && !isfile(out); t = @elapsed q = BR.centre!(C, BR.tilted(R, start == "A" ? 1 : -1)); C.lost = 0; @printf("centre of the tilted cost: %d Newton steps, decrement^2 %.1e, %.0f s\n", q.steps, q.dec, t); end
        ms = length(sys.kind) ÷ d.T; all(a -> sys.kind[a] == sys.kind[mod1(a, ms)], eachindex(sys.kind)) || error("the steps differ in their limits")
        lamslot = cgs ? Int[] : findall(k -> k in (:line, :link) || endswith(string(k), "_hi"), sys.kind[1:ms]); G.lam = zeros(length(lamslot)); G.slot = [something(findfirst(==(mod1(a, ms)), lamslot), 0) for a in pl.lperm]
        lam = zeros(Float32, length(lamslot), n); lamkind = String.(sys.kind[lamslot])
        storekind = thin > 0 ? [String(sys.kind[pl.lperm[s.lev[1, 1]]])[7:end-3] for s in G.thin.stores] : String[]; sharekind = unique(storekind); share = zeros(Float32, length(sharekind), n)      # level_<carrier>_lo
        nc_ = cgs ? n : 0; cgits = zeros(Int32, nc_); cgfix = zeros(Float32, nc_); cgtime = zeros(Float32, 4, nc_); cgK = NTuple{5,Float64}[]
    end
    nc = BR.ncoord(sys.P); rng = Xoshiro(77); names = vcat([q.first for q in sys.obs], ["random $q" for q in 1:20], collect(BR.EXTRA))
    f0 = [q.second.c for q in sys.obs]; no = length(f0); F = BR.obs_matrix(sys, nc)
    Fr = zeros(20, nc); for q in 1:20; Fr[q, :] .= randn(rng, nc) ./ sys.scale ./ sqrt(nc); end
    n0 = length(names); sd = !haskey(o, "spread") ? zeros(0) : isfile(out) ? Float64.(deserialize(out).spread) : spreads(split(opt("spread", ""), ","), nc); isempty(sd) || append!(names, ["scaled $q" for q in 1:20])
    n1 = length(names); push === nothing || append!(names, ["push $q" for q in push.names])
    rng = Xoshiro(78); F2 = isempty(sd) ? zeros(0, nc) : permutedims(reduce(hcat, [randn(rng, nc) ./ Float32.(sd) ./ sqrt(nc) for _ in 1:20]))      # Float32 as saved
    X = zeros(length(names), n + 1); warmX = zeros(length(names), 0); warmlog = NamedTuple{(:ok, :theta, :calm, :at),Tuple{Bool,Float64,Bool,Int}}[]; warmed = true; done = 0; terms0 = 0; tm = zeros(6); tpass = Float64[]
    if isfile(out)
        s = deserialize(out); (s.start, s.k, s.seed, s.np, s.burn, get(s, :keep, 10)) == (start, k, seed, np, burn, keep) || error("$out: another run")
        done = min(size(s.X, 2) - 1, n); C.x .= s.x; C.u .= s.u; C.round = s.round; C.pass = np; X[:, 1:done+1] .= s.X[:, 1:done+1]; tm .= s.tm; tpass = s.tpass; terms0 = s.terms
        gauss && ((s.gauss.alpha, s.gauss.warm, get(s.gauss, :thin, 0.0), get(s.gauss, :kw, kw), get(s.gauss, :solver, "full")) == (alpha, warm, thin, kw, cgs ? "cg" : "full") || error("$out: another run"); G.z .= s.gauss.z; cgs && (q = s.gauss.cg; (q.tol, q.region, get(q, :tiny, false), get(q, :split, false), get(q, :levels, false)) == (tol, region, tiny, split_, levels) && (!split_ || q.few == few) || error("$out: another run"); G.cg.ref .= q.ref; cgits[1:done] .= q.its[1:done]; cgfix[1:done] .= q.fix[1:done]; cgtime[:, 1:done] .= q.time[:, 1:done]; append!(cgK, q.K)); lam[:, 1:done] .= s.gauss.lam[:, 1:done]; thin > 0 && (share[:, 1:done] .= s.gauss.share[:, 1:done]); append!(tests, s.gauss.tests); append!(unseen, get(s.gauss, :unseen, zeros(Int, done))); centred && (centre = s.gauss.centre; (centre.init, centre.e, centre.acc, centre.passes) == (init, ew, acc, passes) || error("$out: another run")); damped && (s.gauss.warmed || error("$out: its warm-up did not end"); warmX = s.gauss.warmX; append!(warmlog, s.gauss.warmlog))); println("continues after round $done")
    end
    kept(i) = max(0, (i - burn) ÷ keep); open(f -> truncate(f, 4nc * kept(done)), states, isfile(states) ? "r+" : "w")      # states after rounds burn + keep, burn + 2keep, ...
    isfile(out) && filesize(states) != 4nc * kept(done) && error("$states does not fit $out")
    rec(i) = (x = BR.coordinates(C); @views mul!(X[1:no, i], F', x); @views X[1:no, i] .+= f0; @views mul!(X[no+1:no+20, i], Fr, x); X[no+21:n0, i] .= BR.extras(R, x); isempty(sd) || @views mul!(X[n0+1:n1, i], F2, x); push === nothing || (X[n1+1:end, i] .= pushG' * x))
    if damped && !isfile(out)
        ts0 = time(); rec(1); warmX = X[:, 1:1]; warmed = false
        while !warmed && length(warmlog) < 300
            push!(warmlog, BR.damped!(G)); rec(1); warmX = hcat(warmX, X[:, 1]); warmed = length(warmlog) >= 5 && all(q -> q.calm, warmlog[end-4:end])
        end
        @printf("damped warm-up: %d rounds, %s; taken %.2f, shortened %d, the last of them round %d; %.0f s\n", length(warmlog), warmed ? "ended" : "NOT ENDED", mean(q -> q.ok, warmlog), count(q -> q.theta < 1, warmlog), something(findlast(q -> q.theta < 1, warmlog), 0), time() - ts0)
    end
    done == 0 && rec(1)
    at(nm) = findfirst(==(nm), names); show_ = [at(nm) for nm in ("Khyd", "Kphs", "Kh2", "exph", "op", "gas_TWh", "dump_TWh", "shed_TWh", "burnt_TWh")]
    line(i) = (@printf("round %5d | %s\n", i, join((@sprintf("%s %.6g", names[j], X[j, i+1]) for j in show_), " ")); flush(stdout))
    mem = 8e-9 * (length(C.Mx) + length(C.Lx) + length(pl.asm) + 2length(pl.S.Rj) + length(pl.S.Li) + 6length(C.u) + 4nc + C.ntask * (nc + 2length(C.u)) + BR.NB * (nc + length(C.u)))
    @printf("start %s k %g seed %d threads %d: n %d, m %d; arrays of the sampler %.2f GB, process %.2f GB\n", start, k, seed, C.ntask, nc, length(C.u), mem, Sys.maxrss() / 2^30)
    kneed = k_for(length(C.u)); gauss && k < kneed && println("WARNING: k $k is below $kneed, the smallest with 0.25 m sqrt(k) exp(-k/2) <= 0.1 for these $(length(C.u)) limits: more rounds will be refused"); flush(stdout)
    if loc && dirs.random !== nothing; q = dirs.random
        @printf("random reach %s: reach %s, limits per node and step %s, probability %s; symbolic parts of all classes %.0f MB\n", reach, join(q.reach, " "), join(round.(Int, q.b), " "),
                join(round.(q.prob; digits=3), " "), (Base.summarysize((q.group, dirs.step, P)) - Base.summarysize((dirs.step, P))) / 2^20)
    end
    line(done)
    ev() = (Ws = loc ? vcat(C.loc.work, [w for B in C.loc.pool for w in B.work]) : C.work; (sum(w.evals for w in Ws) / max(1, sum(w.draws for w in Ws)), sum(w.terms for w in Ws)))
    write_() = save(out, (; start, k, seed, np, burn, keep, names, X=X[:, 1:done+1], x=C.x, u=C.u, round=C.round, tm, tpass, passes=done, threads=C.ntask, rss=Sys.maxrss() / 2^30, lost=C.lost, kept=C.kept, drift=C.drift, spread=Float32.(sd), pairs,
                     evals=ev()[1], terms=terms0 + ev()[2], accepted=net ? (chains=loc ? BR.chain_tests(C) : zeros(Int, 2, 1), pairs=dropdims(sum(PM.tests; dims=3); dims=3)) : nothing,
                     gauss=gauss ? (; alpha, warm, tilt, damped, warmed, warmX, warmlog, z=G.z, tests, unseen, lam=lam[:, 1:done], lamkind, lamslot, thin, kw, share=share[:, 1:done], sharekind, solver=cgs ? "cg" : "full", cg=cgs ? (; tol, region, tiny, anew=tiny ? 5 : 0, soft=tiny, sums=true, zsums=split_, forces=split_, split=split_, few, ref=G.cg.ref, its=cgits[1:done], fix=cgfix[1:done], time=cgtime[:, 1:done], K=cgK, fails=G.cg.fails, levels, (levels ? (; G.cg.levels.again, falls=copy(G.cg.levels.falls)) : (;))..., (coupled ? (; chosen) : (;))...) : nothing, (centred ? (; centre) : (;))...) : nothing))
    if !warmed; write_(); error("the damped warm-up did not end within $(length(warmlog)) rounds: no exact rounds were made (record in $out)"); end
    W = loc ? [w for B in C.loc.pool for w in B.work] : C.work; first_ = true; t0 = time(); ts = time(); C.time .= 0
    (centred || coupled) && done == 0 && write_()
    while done < n
        t1 = time(); tp = @elapsed pairs && BR.pairs!(C, PM)
        if gauss; BR.step!(G); push!(tests, (G.last.ok, G.last.outside, G.last.walls)); push!(unseen, thin > 0 && G.last.outside > 0 ? count(a -> G.un[a] <= 0 && !BR.drawn(G, a), eachindex(G.un)) : 0); lam[:, done+1] .= G.lam; for (j, c) in enumerate(sharekind); share[j, done+1] = sum(G.thin.count[storekind.==c]) / (2d.T * count(==(c), storekind)); end; C.time .= (G.time[1], G.time[2], G.time[3] + G.time[4]); C.work[1].solve = G.time[3]; G.time .= 0
            if cgs
                S = G.cg; cgits[done+1] = S.its; cgfix[done+1] = G.last.fix; cgtime[:, done+1] .= S.time; C.time .= (C.time[1], S.time[1], sum(S.time[2:4])); S.time .= 0
                (done + 1) % 100 == 0 && (N = BR.step_numbers(S.P, C, S.walls, 1:max(1, length(sys.lines) ÷ 100):d.T); push!(cgK, (done + 1, quantile(N[1, :], 0.99), maximum(N[1, :]), quantile(N[2, :], 0.99), maximum(N[2, :]))))
            end
        else BR.step!(C, np); for _ in 2:np; BR.step!(C, np); end; end; t2 = time(); done += 1; rec(done + 1)
        done > burn && (done - burn) % keep == 0 && open(f -> write(f, Float32.(BR.coordinates(C))), states, "a")
        if first_; C.time .= 0; loc && (C.loc.time .= 0); foreach(w -> (w.solve = 0.0), W); first_ = false             # the first pass compiles
        else tm .+= vcat(C.time, tp, time() - t2, sum(w.solve for w in W)); C.time .= 0; foreach(w -> (w.solve = 0.0), W); push!(tpass, t2 - t1); end
        (done <= 20 || done % 10 == 0) && line(done)
        time() - ts > 300 && (write_(); ts = time())
        time() - t0 > limit && break
        if !isempty(rundir) && isfile(stopfile); write_(); rm(stopfile; force=true); println("stop file: state saved after round $done"); exit(75); end
    end
    write_(); m = max(length(tpass), 1)
    @printf("done %d rounds; seconds per round %.2f: %s; process %.2f GB; pivots lost %d, distances kept %d, drift %.1e; evaluations per draw %.1f\n", done, sum(tpass) / m,
            join(("$(PARTS[i]) $(round(tm[i] / m; sigdigits=3))" for i in 1:6), ", "), Sys.maxrss() / 2^30, C.lost, C.kept, C.drift, ev()[1])
    gauss && @printf("Gaussian draws: accepted %.3f of %d (last fifth %.3f), longest run of refusals %d, a limit below 0 in %.3f, walls per round %.0f\n", mean(first, tests), length(tests), mean(first, tests[end-length(tests)÷5:end]), BR.longest_refusal(tests), mean(q -> q[2] > 0, tests), mean(last, tests))
    cgs && @printf("conjugate gradients: iterations %.1f, largest %d, gave up %d; seconds per round: set-up %.3f, products %.3f, preconditioner %.3f, noise and test %.3f; log of the residual's factor, 99 %% %.2g; largest K_t %.3g\n",
        mean(cgits[1:done]), maximum(cgits[1:done]), G.cg.fails, mean(cgtime[:, 1:done]; dims=2)..., quantile(abs.(cgfix[1:done]), 0.99), maximum(q -> q[3], cgK; init=NaN))
    levels && println("solves on the levels alone, this process: ", BR.levels_line(G.cg.levels))
    gauss && thin > 0 && println("share of the level limits with a variable: ", join((@sprintf("%s %.3f", c, mean(share[j, 1:done])) for (j, c) in enumerate(sharekind)), ", "), @sprintf("; refused with a limit without a variable below 0: %d of %d rounds, only such limits in %d", count(>(0), unseen), done, count(j -> 0 < unseen[j] == tests[j][2], 1:done)))
    net && loc && println("accepted: chains ", BR.tests_line(BR.chain_tests(C)), "\n   pairs ", BR.tests_line(sum(PM.tests; dims=3)[:, :, 1]))
    if loc
        o = dirs.ops; c = BR.local_counts(C); @printf("ms per round: steps' factors %.1f, steps %.1f, answers %.1f, chains' factors %.1f, chains %.1f, followers %.1f\noperations per round, millions (factor, directions, limits x evaluations per draw): steps %.4g, %.4g, %.4g x %.1f; chains %.4g, %.4g, %.4g x %.1f\n",
            (1e3 / m .* C.loc.time)..., o.step_factor / 1e6, o.step_directions / 1e6, o.step_touched / 1e6, c.steps.evals, o.chain_factor / 1e6, o.answers / 1e6, o.chain_touched / 1e6, c.chains.evals)
    end
end
main(ARGS)
