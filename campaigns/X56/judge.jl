# The rule of X56 (theory/NEXT_EXPERIMENTS.md), written before the runs.   julia judge.jl DIR       DIR/<arm>/K_E68.jls of steps.sbatch. Kinds of capacity are labels of the groups here.
using Serialization, Statistics, Printf
function main(dir)
    ctl = nothing
    for arm in ("a0.1", "a0.15", "a0.2", "b0.15")
        f = joinpath(dir, arm, "K_E68.jls"); isfile(f) || (println("$arm: no record"); continue); q = deserialize(f); n0 = q.gpu.first_; q.state.step == n0 + 300 || (println("$arm: $(q.state.step - n0) steps of 300"); continue)
        at(r) = n0 .+ r .+ 1; V = q.vel[:, at(51:300)] .^ 2; each = vec(mean(V; dims=2)); w = q.law.w; D = q.widths[end][2]; car = [z.carrier for z in q.caps]; near = vec(median(q.kap[:, at(51:300)]; dims=2)) ./ w
        G = [("widest 100 (D/w)", partialsortperm(D ./ w, 1:100; rev=true)); ("smallest 100 (kappa/w)", partialsortperm(near, 1:100)); [(k, findall(==(k), car)) for k in unique(car)]]; g = [(n, mean(each[i])) for (n, i) in G]
        above4, share = count(>(4), each), 100mean(each .> 2); ctl === nothing && (ctl = share); late, early = mean(q.vel[:, at(201:300)] .^ 2), mean(q.vel[:, at(51:150)] .^ 2); p = [mean(each) <= 1.05, all(x -> x[2] <= 1.15, g), above4 == 0 && share <= ctl + 2, late - early <= 0.05]
        @printf("%s (eps %g): %s\n   1. mean squared velocity %.3f: %s\n   2. groups %s: %s\n   3. above 4: %d (largest %.1f, %s); above 2: %.1f %% (control %.1f): %s\n   4. steps 201 to 300 less 51 to 150: %+.3f: %s\n", arm, q.set.eps, all(p) ? "HOLDS" : "does not hold", mean(each), p[1], join((@sprintf("%s %.3f", x...) for x in g), ", "), p[2], above4, maximum(each), car[argmax(each)], share, ctl, p[3], late - early, p[4])
        h = q.gpu.parts[max(1, end - 298):end]; r = at(2:300); @printf("   reported: %.2f s a step, centre %.2f s and %.1f steps; accepted %.3f; largest single values: %s\n", mean(z.wall for z in h), mean(z.centre for z in h), mean(q.drag[1, r]), mean(q.ok[:, r]), join((@sprintf("%s n%s %.1f (D/w %.2g, kappa/w %.2g)", car[i], q.caps[i].node, each[i], D[i] / w[i], near[i]) for i in partialsortperm(each, 1:5; rev=true)), "; "))
    end
end
main(ARGS[1])
