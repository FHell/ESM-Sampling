# E74 (X17 of theory/NEXT_EXPERIMENTS.md): capacities moving at their own temperature at a fixed weather year (src/longstep.jl), one start per process.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/capacity_steps.jl START STEPS [data=FILE] [near=FILE] [factor=1] [eps=0.1] [slow=STEPS:EPS] [r=1e-3] [gamma=1] [learn=STEPS/3] [relax=3] [calm=20] [from=centre|moved] [stop=0.3] [k=32] [alpha=0.85] [tol=0.1] [acc=1e-3]
#                                                                       [check=25] [checkfrom=STEP] [checkrounds=60] [most=16] [every=1] [settle=50] [seed=1] [limit=SECONDS] [dir=DIR] [tag=TEXT]
# START: E68 (the near-optimal capacities in near=, written by near_optimal.jl) or big (1.5 times these, within the bounds). data: written by extract_capacity.jl. Form without burning. factor: on beta, as in near_optimal.jl (near= made with the same). slow=100:0.05: the first 100 steps with eps 0.05.
# Bounds: below at least 0.1 MW, a start at least 1 MW. A step: the logarithms of the capacities by eps widths with momentum, the centre at the new capacities from the last one (drag), `calm` exact rounds thrown away, `relax` rounds for the prices. learn: widths learned up to this step.
# calm=20: the dispatch has to arrive first. Right out of a centre the prices are too high, all with one sign: rounds 1 to 3 at 40 nodes by 13 % of the capital cost for gas, 7 % for battery and hydrogen, 3 to 5 %
# for renewables; rounds 10 to 12 by 0.5, 1 to 2 and 2 to 3 %; renewables need 20 to 30. An error that is the same in every step acts like a lower capital cost, so the capacities settle elsewhere (3 rounds: up to about
# one spread, a rough estimate) and neither the squared velocities nor the identity nor two starts show it (theory/27 par. 27.8).
# check: therefore after every check-th step from `checkfrom` on (default: the first multiple of check after learn; 0: never) `checkrounds` more rounds at the same capacities with random numbers of their own, whose later
# half gives the prices to compare with (`side_check!`); the run itself is the same bit by bit with and without. In the record: checks, a vector of (; step, b, se, ok, seconds), b and se per capacity in shares of the capital cost.
# from=moved: the rounds start from the last state moved along with the centre (`move_along!`) instead of the centre: about half of this error; a pilot only. stop: products distance x price of a centre within this share of 1.
# go=RECORD: the start is the last state of that record of the same problem (capacities, dispatch, centre, blocks) with new velocities; START then only names it. coordinate=mixed: z = w log(exp(kappa / w) - 1), w = 1 / (r beta capital cost)
# (log kappa near zero, kappa above w) in place of log kappa. widths=RECORD,RECORD widthsfrom=168: widths for the whole run (learn=0): the spread of the coordinate over the columns from there on of these records taken together, for the
# capacities of kind own_kind=gas their common root mean square. own=MW: width of their own for the sum of the capacities of this kind (`set_widths!`), whose exchange costs next to nothing while the sum is held tightly.
# direction=FILE (of capacity_direction.jl), in place of widths= and own=: the widths and a direction with a width of its own, learned from earlier runs, no kind named.
# FILE may come from widths_from_curvature.jl: from the centre alone, no run needed (theory/27 par. 27.11).
# In the record: law (; coordinate, own, own_kind, widths, direction, w, q, rho).
# Before step 1: the centre, `settle` rounds with blocks of neighbouring nodes, then blocks of at most `most` stores by coupling (`choose_blocks`), kept for the whole run and in the record.
# Record DIR/K_<start>_e<eps>_s<seed><tag>.jls, every 5 minutes and at the end; a restart continues from it bit by bit. Per step (columns, column 1: the start): kap (MW), vel and force (of log kap; sigma too), s (price sums), noise (of one round),
# cut (part of s clipped off), hit (prices clipped), cost and capital (EUR/a, state after the last round), drag (steps of the jump, iterations of its solves, halvings), its, ok (per round), fix, seconds (drag, rounds), theta (from=moved),
# small (the smallest capacity, MW; as a share of its upper bound; the smallest such share of any); widths: (step, sigma). A restart with another STEPS needs learn= as it was.
# Through hpc/run.sh (script mode) the first argument is the run directory's config.toml: DIR is then that directory, its STOP file ends the run (exit 75, continues on a restart).
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, LinearAlgebra
const BR = Barrier
BLAS.set_num_threads(1)
save(out, d) = (tmp = out * ".tmp"; serialize(tmp, d); mv(tmp, out; force=true))
function main(args)
    a = filter(z -> !occursin("=", z), args); rundir = endswith(a[1], ".toml") ? dirname(abspath(popfirst!(a))) : ""; stopfile = joinpath(rundir, "STOP")
    isempty(rundir) || ccall(:signal, Ptr{Cvoid}, (Cint, Ptr{Cvoid}), 15, Ptr{Cvoid}(1))      # SIGTERM ignored: run.sh makes the STOP file
    o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); opt(k, v) = String(get(o, k, v)); num(k, v) = parse(Float64, opt(k, v)); int(k, v) = parse(Int, opt(k, v)); start, n = a[1], parse(Int, a[2]); start in ("E68", "big") || error("start $start"); opt("from", "centre") in ("centre", "moved") || error("from")
    bad = setdiff(keys(o), split("check checkfrom checkrounds from stop data near eps r gamma learn relax calm k alpha tol acc most every settle seed limit dir tag go coordinate widths widthsfrom own own_kind direction factor slow")); isempty(bad) || error("options $bad")
    seed = int("seed", "1"); set = (; k=num("k", "32"), alpha=num("alpha", "0.85"), tol=num("tol", "0.1"), acc=num("acc", "1e-3"), r=num("r", "1e-3"), eps=num("eps", "0.1"), gamma=num("gamma", "1"), relax=int("relax", "3"), calm=int("calm", "20"), learn=int("learn", string(n ÷ 3)), stop=num("stop", "0.3"), along=opt("from", "centre") == "moved", seed=100seed + (start == "E68" ? 1 : 2))
    pick = (; most=int("most", "16"), every=int("every", "1"), settle=int("settle", "50")); every_ = int("check", "25"); every_ >= 0 || error("check"); side = (; check=every_, from=int("checkfrom", string(every_ * (set.learn ÷ max(every_, 1) + 1))), rounds=int("checkrounds", "60")); limit = num("limit", "Inf"); dir = opt("dir", isempty(rundir) ? "/p/tmp/hellmann/esm/runs/E74" : rundir); mkpath(dir)
    out = joinpath(dir, "K_$(start)_e$(opt("eps", "0.1"))_s$seed$(opt("tag", "")).jls"); t0 = time(); d = deserialize(opt("data", "/p/tmp/hellmann/esm/runs/E68/free_n40_t24.jls")); factor = num("factor", "1"); d = merge(d, (; beta=factor .* d.beta)); q = deserialize(opt("near", "/p/tmp/hellmann/esm/runs/E68/near_n40_T365_b1.jls"))
    caps = BR.free_caps(d); [(z.carrier, z.node, z.hi) for z in q.caps] == [(z.carrier, z.node, z.hi) for z in caps] || error("near= has other capacities than data="); lo, hi = [z.lo for z in caps], [z.hi for z in caps]
    base = max.(q.c, 2e-3); F = BR.free_dispatch(d, base); c = BR.inside(start == "big" ? min.(1.5 .* q.c, hi) : q.c, lo, hi)
    x0 = BR.unburnt(F.R, BR.real_system(BR.at_capacities(d, base)), q.x[1:end-length(caps)])      # inside at the capacities of near=, not at smaller ones: the first chain is made there, then jumps
    opt("coordinate", "log") in ("log", "mixed") || error("coordinate"); beta0 = BR.weigh(F.R.sys, "zero").beta; w = opt("coordinate", "log") == "mixed" ? [1 / (set.r * beta0 * z.cost) for z in caps] : Float64[]; law = (; coordinate=opt("coordinate", "log"), own=num("own", "0"), own_kind=opt("own_kind", "gas"), widths=opt("widths", ""), from=int("widthsfrom", "168"), direction=opt("direction", ""), (factor == 1 ? (;) : (; factor))..., (haskey(o, "slow") ? (; slow=String(o["slow"])) : (;))...); slow, eslow = haskey(o, "slow") ? parse.(Float64, split(o["slow"], ":")) : (0.0, set.eps); D = Float64[]; dir_ = nothing
    if !isempty(law.direction)
        set.learn == 0 && isempty(law.widths) && law.own == 0 && !isempty(w) || error("direction=: learn=0, coordinate=mixed, no widths=, own="); dir_ = deserialize(law.direction)
        [(z.carrier, z.node) for z in dir_.caps] == [(z.carrier, z.node) for z in caps] && dir_.w ≈ w || error("direction: other capacities or another r beta"); D = dir_.D; println("widths and direction from $(law.direction), rho $(round(dir_.rho; sigdigits=3))")
    elseif !isempty(law.widths)
        set.learn == 0 || error("widths=: learn=0"); Q = deserialize.(split(law.widths, ",")); all(q -> [(z.carrier, z.node) for z in q.caps] == [(z.carrier, z.node) for z in caps], Q) || error("widths: other capacities")
        Z = reduce(hcat, [BR.place(w, q.kap[:, i]) for q in Q for i in law.from:size(q.kap, 2)]); D = vec(std(Z; dims=2)); g = findall(z -> z.carrier == law.own_kind, caps); D[g] .= sqrt(mean(abs2, D[g])); println("widths from $(size(Z, 2)) states; those of $(law.own_kind): $(round(D[g[1]]; sigdigits=4))")
    else; law.own == 0 || error("own= needs widths="); end
    ready!(L) = isempty(D) ? L : dir_ === nothing ? BR.set_widths!(L, D, law.own_kind, law.own) : BR.set_widths!(L, D, dir_.q, dir_.rho)
    old = isfile(out) ? deserialize(out) : nothing; old === nothing || (old.set, old.pick, old.side, old.start, get(old, :law0, law)) == (set, pick, side, start, law) || error("$out: another run")
    if old === nothing && haskey(o, "go")
        q0 = deserialize(o["go"]); [(z.carrier, z.node, z.lo, z.hi) for z in q0.caps] == [(z.carrier, z.node, z.lo, z.hi) for z in caps] || error("go: other capacities"); blocks = q0.blocks; L = BR.LongSteps(F, base, x0; set..., w, region=blocks); v = copy(L.v); c = copy(q0.state.kap)
        BR.restore!(L, q0.state); L.v .= v; L.step = 0; empty!(L.Ks); empty!(L.Fs); ready!(L); BR.force!(L, c); println("goes on from step $(q0.state.step) of $(o["go"])")
    elseif old === nothing
        L0 = BR.LongSteps(F, base, x0; set...); t1 = @elapsed q1 = BR.jump!(L0, c); BR.to_centre!(L0); t2 = @elapsed for _ in 1:pick.settle; BR.step!(L0.G); end
        t3 = @elapsed blocks = BR.choose_blocks(L0.G, pick.most; pick.every); x1 = (y = similar(L0.x); y[L0.G.C.pl.S.perm] .= L0.x; y)
        @printf("centre at the start: %d steps, %d iterations, halved %d times, %.0f s; %d rounds from it: accepted %d, %.0f s; %s; chosen in %.1f s\n", q1.steps, q1.its, q1.halved, t1, pick.settle, L0.G.accepted, t2, BR.block_line(blocks), t3); flush(stdout)
        L = ready!(BR.LongSteps(F, c, x1; set..., w, region=blocks)); L.p .= L0.p; L0 = nothing; GC.gc(); BR.force!(L, c)
    else; blocks = old.blocks; L = ready!(BR.LongSteps(F, base, x0; set..., w, region=blocks)); BR.restore!(L, old.state); println("continues after step $(L.step)"); end
    isempty(D) || @printf("rho %.4f, sum of the widths squared %.4g\n", L.rho, sum(abs2, L.sig)); beta = L.G.C.pl.P.beta; nk = length(caps); capital = [z.cost for z in caps]; keys_ = (:kap, :vel, :force, :s, :noise, :cut, :hit)
    H = Dict{Symbol,Any}(k => zeros(k == :hit ? Int32 : k in (:kap, :vel, :force) ? Float64 : Float32, nk, n + 1) for k in keys_); one_ = Dict{Symbol,Any}(:cost => zeros(n + 1), :capital => zeros(n + 1), :drag => zeros(Int, 3, n + 1), :its => zeros(Int, set.relax + set.calm, n + 1), :ok => zeros(Bool, set.relax + set.calm, n + 1), :fix => zeros(n + 1), :seconds => zeros(2, n + 1), :theta => zeros(1, n + 1), :small => zeros(3, n + 1)); checks = NamedTuple[]; widths = Tuple{Int,Vector{Float64}}[(0, copy(L.sig))]
    function rec()
        i = L.step + 1; I = L.info; for (k, v) in zip(keys_, (L.kap, L.v, L.force, I.s, I.noise, I.cut, I.hit)); H[k][:, i] .= v; end
        for (k, v) in ((:drag, (I.steps, I.drag, I.halved)), (:its, I.its), (:ok, I.ok), (:seconds, I.seconds), (:theta, (I.theta,)), (:small, (minimum(L.kap), L.kap[argmin(L.kap)] / hi[argmin(L.kap)], minimum(L.kap ./ hi)))); one_[k][:, i] .= v; end; one_[:cost][i] = I.cost; one_[:capital][i] = dot(capital, L.kap); one_[:fix][i] = I.fix
    end
    if old === nothing; rec(); else; m = L.step + 1; m <= n + 1 || error("$out has $(m - 1) steps already"); for D in (H, one_), (k, v) in D; w = getfield(old, k); selectdim(v, ndims(v), 1:m) .= selectdim(w, ndims(w), 1:m); end; widths = old.widths; checks = old.checks; end
    write_() = (m = L.step + 1; save(out, merge((; start, set, law0=law, law=(; law..., w, L.q, L.rho), pick, side, checks, blocks, caps, beta, state=BR.state(L), widths, F.K, threads=L.G.C.ntask, rss=Sys.maxrss() / 2^30, args), (; (k => copy(selectdim(v, ndims(v), 1:m)) for D in (H, one_) for (k, v) in D)...))))
    line() = (I = L.info; @printf("step %4d | cost %.5g capital %.5g | drag %d steps, %d iterations%s, %.1f s | rounds %s, accepted %d, %.1f s | v^2 %.2f, largest %.1f | clipped %d | smallest %.2g MW\n", L.step, I.cost, dot(capital, L.kap), I.steps, I.drag, I.halved > 0 ? ", halved $(I.halved)" : "", I.seconds[1], join(I.its, " "), count(I.ok), I.seconds[2], mean(abs2, L.v), maximum(abs2, L.v), sum(I.hit), minimum(L.kap)); flush(stdout))
    @printf("start %s: %d capacities, %d coordinates, %d limits, beta %.3g, beta_k %.3g, k %g, threads %d; set up in %.0f s, process %.2f GB\n", start, nk, length(L.x), length(L.u), beta, set.r * beta, set.k, L.G.C.ntask, time() - t0, Sys.maxrss() / 2^30)
    old === nothing && (line(); write_()); t1 = ts = time()
    while L.step < n
        L.eps = L.step < slow ? eslow : set.eps; BR.capacity_step!(L); rec(); L.step <= set.learn && L.step % 10 == 0 && push!(widths, (L.step, copy(L.sig))); (L.step <= 20 || L.step % 10 == 0) && line()
        if every_ > 0 && L.step >= side.from && L.step % every_ == 0
            tc = @elapsed z = BR.side_check!(L; side.rounds); push!(checks, (; L.step, z..., seconds=tc))
            @printf("   side check: accepted %d of %d, %.1f s; prices too high by, %% of the capital cost: %s\n", z.ok, side.rounds, tc, join((@sprintf("%s %+.1f", k, 100sum(capital[i] * L.kap[i] * z.b[i] for i in 1:nk if caps[i].carrier == k) / sum(capital[i] * L.kap[i] for i in 1:nk if caps[i].carrier == k)) for k in unique(q.carrier for q in caps)), ", ")); flush(stdout)
        end
        time() - ts > 300 && (write_(); ts = time()); time() - t1 > limit && break
        if !isempty(rundir) && isfile(stopfile); write_(); rm(stopfile; force=true); println("stop file: state saved after step $(L.step)"); exit(75); end
    end
    write_(); w = 2:L.step+1; isempty(w) && return
    @printf("done %d steps: drag %.1f steps (largest %d) and %.0f iterations, %.2f s; %d rounds with %.1f iterations, accepted %.3f, %.2f s; %d side checks, %.1f s each; process %.2f GB\n", L.step, mean(one_[:drag][1, w]), maximum(one_[:drag][1, w]), mean(one_[:drag][2, w]), mean(one_[:seconds][1, w]), set.relax + set.calm, mean(one_[:its][:, w]), mean(one_[:ok][:, w]), mean(one_[:seconds][2, w]), length(checks), isempty(checks) ? 0.0 : mean(q.seconds for q in checks), Sys.maxrss() / 2^30)
end
main(ARGS)
