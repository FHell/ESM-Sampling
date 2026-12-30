# What the steps with rounds of a chain found beyond the centre's prices and what was learned: res of the record as a force in units of the widths, D r g res, by kind (labels of this report) and by kappa / w.   julia campaigns/H109/first_y.jl RECORD.jls
using Serialization, Printf, Statistics
q = deserialize(ARGS[1]); g = q.gpu.share; W = haskey(q.law, :wall) ? q.law.wall : q.law.w; car = [z.carrier for z in q.caps]; edges = [0, 0.1, 0.3, 1, 3, 10, 100, Inf]; rms(x) = isempty(x) ? NaN : sqrt(mean(abs2, x))
for j in findall(g.ran)[1:min(end, 6)]
    c = q.kap[:, j+q.gpu.first_+1]; y = q.widths[end][2] .* q.set.r .* -expm1.(-c ./ W) .* g.res[:, j]; x = c ./ q.law.w; @printf("step %d: rms %.3f, mean %.3f, largest %.2f; rounds accepted %d of %d\n", j + q.gpu.first_, rms(y), mean(y), y[argmax(abs.(y))], sum(q.ok[:, j+q.gpu.first_+1]), size(q.ok, 1))
    println("   kind        rms   mean  | rms (mean, number) by kappa / w: ", join(("$(edges[k])-$(edges[k+1])" for k in 1:length(edges)-1), "  ")); for k in unique(car); i = car .== k; @printf("   %-10s %.3f %+.3f |", k, rms(y[i]), mean(y[i])); for e in 1:length(edges)-1; h = i .& (edges[e] .<= x .< edges[e+1]); any(h) ? @printf("  %.2f (%+.2f, %d)", rms(y[h]), mean(y[h]), sum(h)) : print("  -"); end; println(); end
end
