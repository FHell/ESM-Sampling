# H117: the records of several years as the tools for one year read them.   julia campaigns/H117/split.jl RUNS        into runs/H117/split
# Y1/j, Y2/j: the record of run j with what year 1 or 2 has of its own (share, parts, side checks) where a chain with one year has it; capacities, velocities and forces are those of the run. mean_j.jls: the side checks of the mean force, at steps where no year had rounds.
# Report (d): the squared velocity along the sum of every kind less that of H116's arm E, the same starts and seeds with one year; and what the held part was wrong by, for one year and for the mean of the two.
using Serialization, Statistics, Printf
R = ARGS[1]; S = "$R/H117/split"; name(j) = "K_$(isodd(j) ? "E68" : "big").jls"; Q = [deserialize("$R/H117/E/$j/$(name(j))") for j in 1:4]; without(q, k...) = Base.structdiff(q, NamedTuple{k}(ntuple(_ -> 0, length(k)))); small(q) = merge(q, (; state=without(q.state, :x, :u, :p, :cx, :cu)))
for (j, q) in enumerate(Q)
    size(q.kap, 2) == 1501 || error("run $j is not complete: $(size(q.kap, 2) - 1) steps"); q = small(q); one_ = without(q.gpu, :years)
    for (k, y) in enumerate(q.gpu.years); mkpath("$S/Y$k/$j"); serialize("$S/Y$k/$j/$(name(j))", merge(q, (; y.checks, gpu=merge(one_, (; y.share, y.parts))))); end; serialize("$S/mean_$j.jls", merge(q, (; checks=[c for c in q.checks if !c.ran], gpu=one_)))
end
E1 = [deserialize("$R/H116/E/$j/$(name(j))") for j in 1:4]; car = [c.carrier for c in Q[1].caps]; w = 202:1501; along(q, k) = (D = q.widths[end][2]; i = car .== k; u = D .* i ./ sqrt(sum(abs2, D[i])); mean(abs2, q.vel[:, w]' * u))
"the residuals of the rounds in widths, summed along a kind, at the measurements after step 200"
wrong(q, g, k) = (J = [t for t in findall(g.ran) if t > 200]; u = q.widths[end][2] .* q.set.r .* -expm1.(-q.kap[:, J .+ q.gpu.first_ .+ 1] ./ q.law.wall); i = car .== k; vec(sum((u.*g.res[:, J])[i, :]; dims=1)) ./ sqrt(count(i)))
all(Q[j].set.seed == E1[j].set.seed for j in 1:4) || error("other seeds than H116"); println("== report (d): two copies of the year against one (H116, arm E)")
for k in unique(car)
    d = [along(a, k) - along(b, k) for (a, b) in zip(Q, E1)]; e2 = [reduce(vcat, wrong(q, q.gpu.years[y].share, k) for q in Q) for y in 1:2]; e1 = reduce(vcat, wrong(q, q.gpu.share, k) for q in E1)
    @printf("   %-8s squared velocity along the sum: two years %.3f, one %.3f, difference %+.3f +- %.3f | held part wrong by, along the sum, widths: one year %.3f; each of two %.3f, %.3f, in the mean force %.3f\n", k, mean(along(q, k) for q in Q), mean(along(q, k) for q in E1), mean(d), std(d) / 2, std(e1), std.(e2)..., sqrt(sum(var, e2)) / 2)
end
a(q) = mean(abs2, q.vel[:, w]); d = [a(x) - a(y) for (x, y) in zip(Q, E1)]; @printf("   all: squared velocity of the single capacities, difference %+.4f +- %.4f\n", mean(d), std(d) / 2)
