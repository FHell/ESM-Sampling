# H118: the limits 1 to 3 of X80 (theory/NEXT_EXPERIMENTS.md) and what it reports beside them. Written before any run.   julia campaigns/H118/judge.jl RUNS [H116]        RUNS/R/1..4, RUNS/F/1..4: the records; H116: the folder of its arm E, that R has to repeat to the bit
# Every number is made of the four runs together, its error from the four: of a mean over runs their standard deviation / 2; of a ratio or a distance from leaving out one start (its run of F and of R) at a time (jackknife). F and R of one start have the same first 480 steps, starts and random numbers.
# A limit is MISSED if it is exceeded by more than two errors, else OPEN if the error is larger than the limit (of a ratio or a sum: than the room it leaves, 0.3 and 0.15), else it holds; "just" where it is exceeded by less.
# Prices, 1: (used - measured) of a kind in % of its capital cost: 100 sum kappa (used - measured) / (beta sum K kappa) in each blind measurement, their mean over the run. Used is centre + line; a record has measured - used (gpu.share.res).
# Weeks, 3: shares in the income I_a(w) of the rounds (gpu.income), of every measurement after step 480 (the 20 of 530, 580, ..., 1480, in the line or blind), then their mean. Noise: the same distance between the means of R's runs 1, 2 and of 3, 4; for (ii) that of the same week.
using Serialization, Statistics, Printf
const FROM = 480; const LAST_STEP = 1500; const J = 1:4
one(d) = only(filter(endswith(".jls"), readdir(d; join=true))); load(d) = [deserialize(one("$d/$j")) for j in J]
"the estimate f(runs used) with its error, f taking a list of starts"
jack(f) = (x = [f(setdiff(J, j)) for j in J]; (f(collect(J)), sqrt(3 / 4 * sum(abs2, x .- mean(x)))))
over_runs(x) = (mean(x), std(x) / 2)
"beyond: by how much the limit is exceeded, negative inside"
verdict(beyond, e, limit) = beyond > 2e ? "MISSED" : e > limit ? "OPEN" : beyond > 0 ? "holds (just)" : "holds"
"limit 3: the noise compares two runs with two, F against R four with four, so by chance alone it is sqrt(2) times larger; a pass that needs more than noise / sqrt(2) is narrow (theory session, 31 December, 11:27, before any result; the rule stays)"
narrow(v, over, noise) = startswith(v, "holds") && over > noise / sqrt(2) ? v * ", NARROW" : v
"steps with the same bits in all fields two records share, up to step n; the names of the others"
function others(a, b, n)
    m = n - a.gpu.first_; cut(v, i) = selectdim(v, ndims(v), 1:i); bad = [String(k) for k in (:kap, :vel, :force, :s, :noise, :cut, :hit, :cost, :capital, :drag, :its, :ok, :fix, :small) if !isequal(cut(getfield(a, k), n + 1), cut(getfield(b, k), n + 1))]
    append!(bad, ["share.$k" for k in (:ran, :p, :centre, :res, :beyond, :scatter) if !isequal(cut(getfield(a.gpu.share, k), m), cut(getfield(b.gpu.share, k), m))]); A, B = ([c for c in q.checks if c.step <= n] for q in (a, b)); length(A) == length(B) && all(isequal(getfield(x, k), getfield(y, k)) for (x, y) in zip(A, B) for k in (:step, :b, :se, :ok, :ran, :base, :tens)) || push!(bad, "checks"); return bad
end
function tau(x); n = length(x); y = x .- mean(x); v = sum(abs2, y) / n; v == 0 && return 1.0; t = 1.0; for l in 1:n-1; t += 2 * sum(y[i] * y[i+l] for i in 1:n-l) / n / v; l >= 5t && break; end; return max(t, 1.0); end      # as in campaigns/H115/judge.jl
far(p, q) = sum(abs, p .- q) / 2
function main(a)
    R, F = load("$(a[1])/R"), load("$(a[1])/F"); car = [c.carrier for c in R[1].caps]; K = [c.cost for c in R[1].caps]; kinds = unique(car); is = [findall(==(k), car) for k in kinds]; w = FROM+2:LAST_STEP+1; all(q -> q.state.step == LAST_STEP && q.gpu.first_ == 0, [R; F]) || error("records that are not complete")
    for j in J; (R[j].start, R[j].set) == (F[j].start, F[j].set) && F[j].gpu.asked.alone == "480:200" && isempty(R[j].gpu.asked.alone) && F[j].gpu.share.state.every == R[j].gpu.share.state.every == 50 || error("start $j: not the runs of X80"); end
    b = [others(R[j], F[j], FROM) for j in J]; println("F and R the same bits up to step $FROM: ", all(isempty, b) ? "yes, in all four" : "NO: $b"); all(isempty, b) || println("NOT THE EXPERIMENT ASKED FOR")
    length(a) > 1 && (b = [others(deserialize(one("$(a[2])/$j")), R[j], LAST_STEP) for j in J]; println("R repeats H116's arm E to the bit: ", all(isempty, b) ? "yes, in all four" : "NO: $b"))
    line = [[i for i in findall(q.gpu.share.enters) if i > FROM] for q in F]; blind = [[i for i in findall(q.gpu.share.ran) if i > FROM && !(i in line[j])] for (j, q) in enumerate(F)]; all(==(collect(680:200:1480)), line) && all(==(setdiff(530:50:1480, 680:200:1480)), blind) || error("other measurements in the line: $line, blind: $blind"); println("in the line after step $FROM: ", line[1], "; blind: ", length(blind[1])); ok = Dict(1 => String[], 2 => String[], 3 => String[])

    println("== 1. prices, used less measured at the blind measurements, % of the capital cost (limit 2)")
    wrong(q, i, t) = -100 * sum(q.kap[i, t+1] .* q.gpu.share.res[i, t]) / (q.beta * sum(K[i] .* q.kap[i, t+1])); checked(q, i) = mean(100 * sum(K[i] .* q.kap[i, c.step+1] .* c.base[i]) / sum(K[i] .* q.kap[i, c.step+1]) for c in q.checks if c.step > FROM)
    for (k, i) in zip(kinds, is)
        x = [mean(wrong(F[j], i, t) for t in blind[j]) for j in J]; m, e = over_runs(x); v = verdict(abs(m) - 2, e, 2); push!(ok[1], v); r = over_runs([mean(wrong(R[j], i, t) for t in blind[j]) for j in J]); c = [over_runs([checked(q, i) for q in Q]) for Q in (F, R)]; s = mean(std(wrong(F[j], i, t) for t in blind[j]) for j in J)
        @printf("   %-8s %+.2f +- %.2f (%s) %s | scatter of one %.1f | report: held value of R there %+.2f +- %.2f; by the side checks, centre + line (F) %+.2f +- %.2f, centre + held (R) %+.2f +- %.2f\n", k, m, e, join((@sprintf("%+.2f", y) for y in x), " "), v, s, r..., c[1]..., c[2]...)
    end

    println("== 2. temperature: variance of the sum of a kind, each run about its own mean, F over R (0.7 to 1.3)")
    sums(q, i) = vec(sum(q.kap[i, w]; dims=1)) ./ 1e3; along(q, i) = (D = q.widths[end][2][i]; mean(abs2, D' * q.vel[i, w]) / sum(abs2, D))
    for (k, i) in zip(kinds, is)
        V = [[var(sums(q, i)) for q in Q] for Q in (F, R)]; m, e = jack(I -> mean(V[1][I]) / mean(V[2][I])); v = verdict(abs(m - 1) - 0.3, e, 0.3); push!(ok[2], v); d = over_runs([(mean(sums(F[j], i)) - mean(sums(R[j], i))) / sqrt(mean(V[2])) for j in J]); h = [over_runs([along(q, i) for q in Q]) for Q in (F, R)]
        @printf("   %-8s %.2f +- %.2f %s | report: sum of F less that of R %+.2f +- %.2f spreads (spread of R %.2f GW); squared velocity along the sum %.2f +- %.2f, R %.2f +- %.2f; correlation time, steps %.0f, R %.0f\n", k, m, e, v, d..., sqrt(mean(V[2])), h[1]..., h[2]..., mean(tau(sums(q, i)) for q in F), mean(tau(sums(q, i)) for q in R))
    end
    m, e = over_runs([mean(abs2, q.vel[:, w]) for q in F]); v = verdict(m - 1.15, e, 0.15); push!(ok[2], v); @printf("   mean v^2 %.3f +- %.3f (at most 1.15) %s | R %.3f +- %.3f\n", m, e, v, over_runs([mean(abs2, q.vel[:, w]) for q in R])...)

    println("== 3. weeks"); pick(q, f) = (I = q.gpu.income; I.kinds == kinds || error("kinds in another order"); t = findall(>(FROM), I.step); I.step[t] == 530:50:1480 || error("other measurements"); getfield(I, f)[:, :, t])
    shares(X) = dropdims(mean(X ./ sum(X; dims=2); dims=3); dims=3); tops(X) = [argmax(vec(sum(@view(X[:, :, n]); dims=1))) for n in axes(X, 3)]; nw = size(R[1].gpu.income.rounds, 2)
    X = Dict(z => pick.(z[1] == :F ? F : R, z[2]) for z in ((:F, :rounds), (:R, :rounds), (:R, :centre), (:F, :centre))); Q = Dict(z => shares.(x) for (z, x) in X); T = Dict(z => tops.(x) for (z, x) in X); some(I, H) = [j for j in I if j in H]; av(M, I) = sum(M[j] for j in I) ./ length(I)
    how(z, I) = (t = reduce(vcat, T[z][I]); [count(==(u), t) / length(t) for u in 1:nw]); cost = [mean(sum(K[i] .* q.kap[i, w]) for q in R) for i in is]; cost ./= sum(cost)
    println("   (i) half the sum over the weeks of |share in F - share in R|, beyond that between R's runs 1, 2 and 3, 4 (0.05)")
    for (n, k) in enumerate(kinds)
        q(z, I) = av(Q[z], I)[n, :]; d(I) = far(q((:F, :rounds), I), q((:R, :rounds), I)); noise(I) = far(q((:R, :rounds), some(I, 1:2)), q((:R, :rounds), some(I, 3:4))); m, e = jack(I -> d(I) - noise(I)); counts = cost[n] >= 0.03; v = narrow(verdict(m - 0.05, e, 0.05), d(J) - 0.05, noise(J)); counts && push!(ok[3], v); c = jack(I -> far(q((:R, :centre), I), q((:R, :rounds), I))); u = sortperm(q((:R, :rounds), J); rev=true)[1:3]
        @printf("   %-8s %.3f less %.3f: %+.3f +- %.3f %s | %.1f %% of the capital cost (3 count) | dearest weeks of R %s | report: centre alone against the rounds in R %.3f +- %.3f\n", k, d(J), noise(J), m, e, counts ? v : d(J) > 0.05 ? "(does not count; A FINDING: above 0.05)" : "(does not count)", 100cost[n], join((@sprintf("%d (%.2f, F %.2f)", i, q((:R, :rounds), J)[i], q((:F, :rounds), J)[i]) for i in u), ", "), c...)
    end
    println("   (ii) share of the measured states in which a week is the dearest, |F - R| beyond that between R's runs 1, 2 and 3, 4 (0.10); weeks that are the dearest nowhere left out")
    for u in 1:nw
        p(z, I) = how(z, I)[u]; p((:F, :rounds), J) + p((:R, :rounds), J) > 0 || continue; d(I) = abs(p((:F, :rounds), I) - p((:R, :rounds), I)); noise(I) = abs(p((:R, :rounds), some(I, 1:2)) - p((:R, :rounds), some(I, 3:4))); m, e = jack(I -> d(I) - noise(I)); v = narrow(verdict(m - 0.10, e, 0.10), d(J) - 0.10, noise(J)); push!(ok[3], v)
        @printf("   week %2d  F %.3f, R %.3f, noise %.3f: %+.3f +- %.3f %s | report: by the centre in R %.3f\n", u, p((:F, :rounds), J), p((:R, :rounds), J), noise(J), m, e, v, p((:R, :centre), J))
    end
    same(z) = over_runs([mean(T[(z, :centre)][j] .== T[(z, :rounds)][j]) for j in J]); @printf("   report: the centre has the same dearest week as the rounds in %.0f +- %.0f %% of R's states, %.0f +- %.0f %% of F's\n", (100 .* same(:R))..., (100 .* same(:F))...)

    println("== report: time"); for (name, Z) in (("R", R), ("F", F)); sec(on) = mean(p.wall for q in Z for p in q.gpu.parts if p.step > FROM && p.ran == on); full = mean(sum(p.wall for p in q.gpu.parts if p.step > FROM) for q in Z) / 60; @printf("   %s: a step without rounds %.2f s, with %.2f s; steps %d to %d %.1f minutes without side checks%s; ways that fell back %d\n", name, sec(false), sec(true), FROM + 1, LAST_STEP, full, name == "F" ? @sprintf(", %.1f if the 15 blind measurements were steps without rounds", full - 15 * (sec(true) - sec(false)) / 60) : "", sum(count(p -> p.fell !== nothing, q.gpu.parts) for q in Z)); end
    all_(v) = any(==("MISSED"), v) ? "MISSED" : any(==("OPEN"), v) ? "OPEN" : "holds"; println("== limits: ", join(("$n $(all_(ok[n]))" for n in 1:3), " | "))
    println("   predictions of X80: 1 ", all_(ok[1]), ", missed or open by ", [k for (k, v) in zip(kinds, ok[1]) if !startswith(v, "holds")], " | 2 ", all_(ok[2]), " | 3 ", all_(ok[3]), " | 4 the centre alone knows the dearest week in at least 90 % of the states: ", same(:R)[1] >= 0.9)
end
main(ARGS)
