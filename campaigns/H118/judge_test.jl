# Records with known answers for judge.jl, made of H116's arm E before any run of H118.   julia campaigns/H118/judge_test.jl H116/E OUT good|bad; julia campaigns/H118/judge.jl OUT/good H116/E
# R: H116's records with an income by week drawn at random; F: the same up to step 480, from then on the states and residuals of another start, measurements marked as X80 wants them. good: nothing else, every limit should hold or be just within the noise of four runs. bad: used prices of H2 5 % of the capital cost higher (1), deviations of the gas sum 1.5 times as large, so its variance 2.25 times (2), velocities 1.2 times (2),
# a fifth of the batteries' income moved into week 10 (3 (i)), and week 20 the dearest in half of F's states (3 (ii)).
using Serialization, Random, Statistics
function main(a)
    bad = a[3] == "bad"; load(j) = deserialize(only(filter(endswith(".jls"), readdir("$(a[1])/$j"; join=true)))); q = load.(1:4); car = [c.carrier for c in q[1].caps]; K = [c.cost for c in q[1].caps]; kinds = unique(car); rng = Xoshiro(1); profile = exp.(randn(rng, length(kinds), 53)); keep(d, x) = (mkpath(d); serialize("$d/K.jls", merge(x, (; state=(; x.state.step)))))
    function income(x, change)      # mostly week 4 is the dearest, else 3; the centre takes the other one in 1 state of 20
        t = findall(x.gpu.share.ran); I = [stack(profile .* exp.(0.3 .* randn(rng, size(profile))) for _ in t) for _ in 1:2]; for n in eachindex(t); w = rand(rng) < 0.7 ? 4 : 3; for (k, X) in enumerate(I); v = k == 2 && rand(rng) < 0.05 ? 7 - w : w; X[4, v, n] += 200; end; end
        change && for n in eachindex(t); t[n] > 480 || continue; s = sum(I[1][5, :, n]); I[1][5, :, n] .*= 0.8; I[1][5, 10, n] += 0.2s; iseven(n) && (I[1][4, 20, n] += 500); end
        return (; kinds, step=t, rounds=I[1], centre=I[2])
    end
    for j in 1:4
        x, y = q[j], q[mod1(j + 1, 4)]; I = income(x, false); keep("$(a[2])/$(a[3])/R/$j", merge(x, (; gpu=merge(x.gpu, (; asked=merge(x.gpu.asked, (; alone="")), income=I)))))
        joined(k) = (v = copy(getfield(x, k)); selectdim(v, ndims(v), 482:1501) .= selectdim(getfield(y, k), ndims(v), 482:1501); v); kap, vel, force = joined.((:kap, :vel, :force)); g = x.gpu.share; res = copy(g.res); res[:, 481:end] .= y.gpu.share.res[:, 481:end]; enters = copy(g.ran); enters[481:end] .= false; enters[680:200:1480] .= true; checks = [c.step > 480 ? merge(c, (; base=zero(c.base))) : c for c in x.checks]
        if bad; i = car .== "H2"; res[i, 481:end] .-= 0.05 .* x.beta .* K[i]; i = car .== "gas"; s = vec(sum(kap[i, 482:end]; dims=1)); kap[i, 482:end] .*= (mean(s) .+ 1.5 .* (s .- mean(s)))' ./ s'; vel[:, 482:end] .*= 1.2; end
        J = income(x, bad); early = J.step .<= 480; J.rounds[:, :, early] .= I.rounds[:, :, early]; J.centre[:, :, early] .= I.centre[:, :, early]; keep("$(a[2])/$(a[3])/F/$j", merge(x, (; kap, vel, force, checks, gpu=merge(x.gpu, (; asked=merge(x.gpu.asked, (; alone="480:200")), income=J, share=merge(g, (; res, enters)))))))
    end
end
main(ARGS)
