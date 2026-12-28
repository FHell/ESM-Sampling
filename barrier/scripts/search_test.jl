# The search for the centre (`centre_start`) with blocks of neighbours only and with the zones of the rounds as coarse space in its solves (theory/33 §33.10): steps, solves, iterations, seconds, and how far the two centres are apart.
#   julia --project=. -t 32 barrier/scripts/search_test.jl PROBLEM.jls ways=0,16 [passes=8] [e=0.35] [acc=5e-2] [start=1] [labels=64]
# ways: numbers of zones, 0: as built before. The first way is what the others are compared with: the ratio of the distances to the limits, 1 % to 99 % of them.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[2:end]); num(k, v) = parse(typeof(v), get(o, k, string(v))); d = deserialize(a[1]); R = BR.real_system(d; burn=false); P = BR.weigh(R.sys, "zero"); first_ = nothing
    @printf("%s: %d coordinates, %d threads\n", basename(a[1]), length(P.c), Threads.nthreads())
    for zones in parse.(Int, split(get(o, "ways", "0,16"), ","))
        t0 = time(); q = BR.centre_start(R, num("start", 1); e=num("e", 0.35), own=true, acc=num("acc", 5e-2), passes=num("passes", 8), zones, own_labels=num("labels", 64), step=(i, z) -> i % 10 == 0 && (@printf("   step %3d: way %.2g %.2g, A'p = c to %.1e; %.0f s\n", i, z.ap, z.ad, z.dual, time() - t0); flush(stdout)))
        u = BR.slacks(P, q.x); first_ === nothing && (first_ = u); r = quantile(u ./ first_, (0.01, 0.99))
        @printf("%d zones: steps %s, %d solves, %d iterations, %d given up, %.0f s; distances 1 %% to 99 %%: %.4f to %.4f of the first way's\n", zones, join(q.steps, " "), q.solves, q.iterations, q.gave, q.seconds, r...)
        at = 0; for (i, n) in enumerate(q.steps); i > 1 && (at += 8); e = q.each[at+1:at+2n]; at += 2n; @printf("   %s: iterations per solve: median %.0f, largest %d, last six %s\n", i == 1 ? "plain centre" : "pass $(i - 1)", median(e), maximum(e), join(e[max(1, end-5):end], " ")); end      # two solves per step, 8 between the centres
        for z in q.chosen; @printf("   chosen after %d solves: %d blocks, largest %d; %d slow directions from %.3g, share of the labels %.2f\n", z.solves, length(z.blocks), maximum(z.blocks), z.seen, z.least, sum(z.shares[1:min(end, num("labels", 64))])); end; flush(stdout)
    end
end
main(ARGS)
