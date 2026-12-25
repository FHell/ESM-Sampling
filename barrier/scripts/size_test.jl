# E76 (X29), part E (root environment): memory and seconds of a round of stage_c.jl (form=net round=gauss solver=cg blocks=coupling) at a new size, step by step, before a campaign goes there.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/size_test.jl FILE.jls [cap=0.5] [near=NEAR.jls] [region=4] [most=32] [every=pick] [tol=0.1] [k=35] [rounds=5] [settle=5] [start=far|centre] [acc=1e-2]
# FILE: a problem with free capacities (extract_series.jl): they are set to those of near_optimal.jl (near) or to lo + cap (hi - lo), beta to 4e-5 n / 99645 as in fix_capacities.jl; without near and cap: the file as it is.
# Through hpc/run.sh (script mode) the config.toml before FILE is ignored. Measured at 1 730 nodes x 365 steps, cap=0.5, far start: 15 minutes, 42 GB at 4 threads.
# Then: system, plan, chain, Gauss with hop blocks, observables (sparse), start (far: 2 % inside, its rounds are refused, their cost counts; centre: `centre_start`, one centre of the form's own polytope),
# settle rounds, choice of the blocks, rounds with them. Per line: seconds, the live memory after it and the largest so far (GB). Per round: iterations, seconds of the parts, steps with twice the digits, steps with Y.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics
const BR = Barrier
BR.LinearAlgebra.BLAS.set_num_threads(1)
part(f, name) = (t = @elapsed r = f(); GC.gc(); @printf("%-34s %8.1f s, live %6.2f GB, largest so far %6.2f GB\n", name, t, Base.gc_live_bytes() / 2^30, Sys.maxrss() / 2^30); flush(stdout); r)
gb(x) = Base.summarysize(x) / 2^30
function rounds!(G, C, PM, n)
    for i in 1:n
        t = @elapsed (BR.pairs!(C, PM); BR.step!(G)); S = G.cg; q = S.P.again
        @printf("  round %2d: %6.2f s, iterations %3d (gave up %d), set-up %.2f (steps' factors %.2f, blocks %.2f, chains' factors %.2f), products %.2f, preconditioner %.2f, noise and test %.2f; accepted %s, residual's factor %.2g; steps factored twice %d, pivots again %d, steps with Y %d, blocks from full answers %d; lost %d; process %.1f GB\n",
                i, t, S.its, S.fails, S.time[1], S.P.time..., S.time[2:4]..., G.last.ok, G.last.fix, q..., C.lost, Sys.maxrss() / 2^30); S.time .= 0; flush(stdout)
    end
end
function main(args)
    o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); isempty(setdiff(keys(o), split("cap near region most every tol k rounds settle start acc"))) || error("options $(keys(o))"); opt(k, v) = String(get(o, k, v)); num(k, v) = parse(Float64, opt(k, v)); int(k, v) = parse(Int, opt(k, v))
    d = deserialize(first(z for z in args if endswith(z, ".jls") && !occursin("=", z))); free = haskey(d, :free) && (haskey(o, "near") || haskey(o, "cap"))
    if free
        caps = BR.free_caps(d); c = haskey(o, "near") ? deserialize(o["near"]).c : [q.lo + num("cap", "0.5") * (q.hi - q.lo) for q in caps]; length(c) == length(caps) || error("near: other capacities"); d = BR.fixed_problem(d, c)
    end
    R = part(() -> BR.real_system(d; burn=false), "system"); n, m = BR.ncoord(R.sys.P), BR.nlimit(R.sys.P)
    if free; d = merge(d, (; beta=4e-5 * n / 99645)); R = part(() -> BR.real_system(d; burn=false), "system again, with its beta"); end; sys = R.sys
    @printf("%d nodes, %d steps: %d coordinates, %d limits, %d stores; beta %.3g; %d threads\n", d.N, d.T, n, m, length(sys.lines), d.beta[1], Threads.nthreads())
    lp = part(() -> BR.LocalPlan(sys, BR.weigh(sys, "zero")), "plan"); x0 = part(() -> BR.from_device(R, d.states[1], 1; inner=0.02), "far start")
    F = part(() -> BR.obs_matrix(sys, n), "observables, sparse"); @printf("  %d observables, %d entries, %.2f GB; dense %.1f GB\n", size(F, 2), length(F.nzval), gb(F), 8e-9 * length(F))
    if opt("start", "far") == "centre"; q = part(() -> BR.centre_start(R, 1; own=true, acc=num("acc", "1e-2"), region=int("region", "4")), "centre"); println("  steps $(q.steps), solves $(q.solves), iterations $(q.iterations), given up $(q.gave), pivots lost $(q.lost)"); x0 = q.x; end
    PM = part(() -> BR.PairMoves(lp.pl, sys.lines), "pairs"); lines = reduce(vcat, PM.groups); k, tol = num("k", "35"), num("tol", "0.1")
    new(x, blocks) = (C = BR.Chain(lp, x; k, seed=1, shifts=BR.level_shifts(sys)); (C, BR.Gauss(C; alpha=0.85, lines, sys, cg=(; tol, region=blocks))))
    C, G = part(() -> new(x0, int("region", "4")), "chain and Gauss, hop blocks"); K = G.cg.P; @printf("  per task Z %.2f GB, all tasks V, Z, twice %.2f GB; B, H of the blocks %.2f GB; a step with Y %.3f GB\n", gb(K.Z[1]), gb((K.V, K.Z, K.twice)), gb(K.regions), 8e-9 * lp.nx * length(K.stores))
    println("  hop blocks: ", length(K.regions), ", largest ", maximum(r -> r.tree.b, K.regions)); rounds!(G, C, PM, int("settle", "5"))
    steps = Int[]; ev = opt("every", "pick"); lists = part(() -> BR.choose_blocks(G, int("most", "32"); every=ev == "pick" ? :pick : parse(Int, ev), sys, steps), "choice of the blocks"); println("  steps ", join(steps, " "), "; ", length(lists), " blocks, sum b^3 ", sum(l -> length(l)^3, lists))
    x = BR.coordinates(C); C = G = K = nothing; GC.gc(); C, G = part(() -> new(x, lists), "chain and Gauss, chosen blocks"); rounds!(G, C, PM, int("rounds", "5"))
    f = part(() -> F' * BR.coordinates(C), "observables of one state"); println("  finite: ", all(isfinite, f))
end
main(ARGS)
