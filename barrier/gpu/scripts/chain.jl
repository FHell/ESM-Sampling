# A chain of `stage_c.jl` on the GPU: goes on from a record made on the CPU (blocks chosen, at least one round done), with random numbers of the GPU's own; the density and the rounds are the same.
#   run.sh 16 scripts/chain.jl FIXED.jls RECORD.jls ROUNDS dir=DIR [minutes=3] [limit=SECONDS] [room=4] [depth=4] [digits=0.1] [anew=off|on] [burn=N keep=N: with anew=on]       FIXED: what scripts/prepare.jl made of the same RECORD
# ROUNDS counts as in stage_c.jl, those of RECORD with them. Writes into DIR (src/record.jl) C_<...>RSUP0<tag>.jls, snapshot_C_<...>.states.f32 and coordinates.h5 (that of RECORD's folder): the name of RECORD with the solver's letters "RS" and "U" for the GPU (N<M> before them, labels of single stores, stays). A record is
# saved every `minutes` and at the end; the same call goes on from it with the same bits, after a kill at any moment (more ROUNDS: a longer chain). limit: saves and ends after so many seconds (exit 75), as stage_c.jl with a STOP file.
# On the CPU a chain goes on from this record when its files are copied to a new folder under the names with "V" in place of "U": stage_c.jl with the options of RECORD, levels=on and split=on.
# anew=on: RECORD's last state as the start of a new chain (its rounds are dropped; for tests). room: GB of work memory for the set-up, less memory for more time; what the chain will take is printed first, and it stops there if the card has not that much. depth: rounds that may wait to be written. digits: of `Problem`, for the preconditioner alone (hourly with thin: 0.001, theory/33 §33.17); a chain goes on with the same bits only with the same digits.
# Fields that differ from the CPU's record: gauss.cg.time holds set-up, 0, the whole solve, test and move; gauss.cg.K gets no entries; drift is that of RECORD; gauss.gpu: see `Record` in src/record.jl.
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Serialization, Printf, Statistics; const BG = BarrierGPU
gpu_name(f, zones) = (b = replace(splitext(basename(f))[1], r"Q\d+(N\d+)?R?S?[UV]?P0" => SubstitutionString("Q$(zones)\\1RSUP0"); count=1); occursin("RSUP0", b) || error("$f: name"); b)
"RECORD's last state as round 0"
function anew(s, burn, keep)
    g = s.gauss; c = g.cg; return merge(s, (; burn, keep, X=s.X[:, end:end], passes=0, tm=zeros(6), tpass=Float64[], kept=0, gauss=merge(g, (; tests=NTuple{3,Int}[], unseen=Int[], lam=g.lam[:, 1:0], share=g.share[:, 1:0], cg=merge(c, (; its=Int32[], fix=Float32[], time=zeros(Float32, 4, 0), K=NTuple{5,Float64}[], fails=0))))))
end
const SAME = (:start, :k, :seed, :np, :burn, :keep, :names, :spread)
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end]); all(in(("dir", "minutes", "limit", "room", "depth", "digits", "anew", "burn", "keep")), keys(o)) || error("options"); opt(k, v) = parse(typeof(v), get(o, k, string(v))); n = parse(Int, a[3]); dir = o["dir"]; every, limit = 60opt("minutes", 3.0), opt("limit", Inf); new = get(o, "anew", "off") == "on"
    new || !any(k -> haskey(o, k), ("burn", "keep")) || error("burn and keep are RECORD's"); d = deserialize(a[1]); s = deserialize(a[2]); new && (s = anew(s, opt("burn", s.burn), opt("keep", s.keep))); s.passes <= s.burn || error("$(a[2]): already past its burn-in: anew=on, or go on from its own folder")
    g = s.gauss; c = g.cg; (d.ref, d.k, d.tol, d.alpha, d.blocks) == (c.ref, s.k, c.tol, g.alpha, length.(c.chosen.blocks)) && (d.thin === nothing ? g.thin == 0 : (d.thin.z, d.kw) == (g.thin, g.kw)) || error("$(a[1]) was made of another record"); get(d, :alone, Int[]) == (haskey(c.chosen, :single) ? c.chosen.single.stores : Int[]) || error("$(a[1]): other stores with labels of their own than $(a[2])"); d.observables.names == s.names || error("observables")
    mkpath(dir); base = gpu_name(a[2], d.zones); out = joinpath(dir, base * ".jls"); states = joinpath(dir, "snapshot_$base.states.f32"); map_ = joinpath(dir, "coordinates.h5"); isfile(map_) || (cp(joinpath(dirname(a[2]), "coordinates.h5"), map_ * ".tmp"; force=true); mv(map_ * ".tmp", map_; force=true))
    if isfile(out); q = deserialize(out); all(k -> getfield(q, k) == getfield(s, k), SAME) && q.gauss.gpu.from == abspath(a[2]) && q.gauss.gpu.zones == d.zones && isequal(q.gauss.cg.chosen, c.chosen) || error("$out: another run"); s = q; println("goes on after round $(s.passes) of $out"); end
    s.passes < n || return println("$out has its $n rounds")
    kept = 4 * length(s.x) * max(0, (s.passes - s.burn) ÷ s.keep); size_ = isfile(states) ? filesize(states) : 0; size_ >= kept || error("$states has $size_ bytes, $out counts $kept"); open(io -> truncate(io, kept), states, isfile(states) ? "r+" : "w")
    free = CUDA.free_memory(); t0 = time(); P = BG.Problem(d; room=opt("room", 4.0), digits=opt("digits", 0.1)); BG.fits(P, BG.needs_chain(P)); S = BG.Solver(P); C = BG.Chain(S, d; s.x, s.gauss.z, s.u, seed=100s.seed + (s.start == "A" ? 1 : 2), s.round)      # the seed as in stage_c.jl
    R = BG.Record(P, d, s, n, out, open(states, "a"); gpu=(; from=abspath(a[2]), d.zones, card=CUDA.name(CUDA.device()), node=gethostname(), room=P.opts.room, fails=haskey(s.gauss, :gpu) ? s.gauss.gpu.fails : c.fails, memory=NaN))
    back = BG.observe!(zeros(size(s.X, 1)), R.O, Array(C.x)); off = maximum(abs.(back .- s.X[:, end]) ./ max.(1, abs.(s.X[:, end]))); off < 1e-8 || error("the observables of the start are not those of the record: $off")
    @printf("start %s k %g seed %d: %d coordinates, %d limits, T %d; %s on %s, %d threads; made in %.1f s; the start's observables equal the record's to %.1e\n", s.start, s.k, s.seed, length(s.x), length(s.u), P.dims.T, R.gpu.card, R.gpu.node, Threads.nthreads(), time() - t0, off); flush(stdout)
    show_ = [findfirst(==(nm), s.names) for nm in ("Khyd", "Kphs", "Kh2", "exph", "op", "gas_TWh", "dump_TWh", "shed_TWh", "burnt_TWh")]
    say(R, i) = (i <= 20 || i % 10 == 0) && (@printf("round %5d | %s | %d iterations, %.3f s\n", i, join((@sprintf("%s %.6g", s.names[j], R.X[j, i+1]) for j in show_ if j !== nothing), " "), R.its[i], R.wall[i]); flush(stdout))
    W = BG.writer(R, opt("depth", 4), say); done = first_ = s.passes; t0 = t1 = ts = time(); waits = 0.0; ended = false
    while !ended
        empty!(S.time); BG.round!(C); done += 1; now_ = time(); ended = done == n || now_ - t0 > limit; save = ended || (now_ - ts > every && R.saved[] >= 0); part(k) = get(S.time, k, 0.0)
        if done == first_ + 1; R.gpu = merge(R.gpu, (; memory=(free - CUDA.free_memory()) / 1e9)); end
        if save; while R.saved[] < 0 && !istaskdone(W.task); sleep(0.01); end; ts = time(); end; w = @elapsed CUDA.synchronize(); t2 = time()
        BG.send!(W, R, C, (; done, test=C.last, solved=C.solved, sec=(; start=part("distances") + part("shifts") + part("variables"), setup=part("set-up"), solve=part("solve"), rest=part("test") + part("move")), wall=t2 - t1, first_=done == first_ + 1), save); waits += time() - t2 + w; t1 = t2
    end
    close(W.full); wait(W.task); close(R.states); r = first_+1:done; tw = R.wall[r]; m = length(r); t = max(m - 1, 1)
    @printf("rounds %d to %d in %.0f s with everything after the start; from round to round: median %.3f s, mean without the first %.3f, largest of these %.3f; handing over %.4f s per round, writing beside it %.3f\n", first_ + 1, done, time() - t0, median(tw), m > 1 ? mean(tw[2:end]) : NaN, m > 1 ? maximum(tw[2:end]) : NaN, waits / m, R.busy / m)
    t = R.time[:, r]; T_ = R.tests[r]; @printf("ms per round: set-up %.0f, solve %.0f, test and move %.0f; taken from the card %.2f GB, process %.2f GB\n", 1e3 .* vec(median(t; dims=2))[[1, 3, 4]]..., R.gpu.memory, Sys.maxrss() / 1e9)
    @printf("accepted %.3f of %d, a limit below 0 in %.3f, only limits without a variable in %d, walls per round %.0f; iterations %.1f, largest %d; further starts %d, repair steps %d, unfinished solves %d; distances kept %d\n", mean(first, T_), m, mean(q -> q[2] > 0, T_), count(j -> 0 < R.unseen[j] == R.tests[j][2], r), mean(last, T_), mean(R.its[r]), maximum(R.its[r]),
        sum(R.again[r]), sum(R.more[r]), count(!=(:none), R.why[r]), C.kept)
    isempty(R.kinds) || println("share of the level limits with a variable: ", join((@sprintf("%s %.3f", k, mean(R.share[j, r])) for (j, k) in enumerate(s.gauss.sharekind)), ", ")); done == n || (println("limit reached: saved after round $done"); exit(75))
end
main(ARGS)
