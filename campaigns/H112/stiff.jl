# H112: how stiff the runs of the arrival are along given directions: the forces and moves along q (directions of files for direction=, in widths of the file) in steps FIRST to LAST; sample moments of all directions are noise with so few steps (8 688 capacities), so only given ones are looked at.
#   julia campaigns/H112/stiff.jl FIRST LAST DIRECTION.jls[,…] RECORD.jls …
# Printed per pair: std of the force f = q'(D force) and of the place y = q'(z / D); slope of f on y through the means, slope of the changes (steps next to each other: with the other capacities almost at rest), both as frequency (minus the slope); squared velocity along q; what rho would be: 0.35 / (0.1 x frequency), sqrt(1 / changes' slope)
using Serialization, Statistics, LinearAlgebra, Printf
place(w, c) = c .+ w .* log.(-expm1.(-c ./ w)); a, b = parse.(Int, ARGS[1:2]); Q = [(basename(dirname(String(f))), deserialize(String(f))) for f in split(ARGS[3], ",")]
length(Q) > 1 && @printf("overlap of the directions: %.4f, in MW %.4f\n", abs(Q[1][2].q'Q[2][2].q), (u = [normalize(q.D .* q.q) for (_, q) in Q]; abs(u[1]'u[2])))
for file in ARGS[4:end]
    s = deserialize(file); t = a+1:min(b, s.state.step)+1; W = haskey(s.law, :wall) ? s.law.wall : s.law.w; println(basename(file), ", steps $(first(t) - 1) to $(last(t) - 1)")
    for (n, d) in Q
        y = [dot(d.q, place(W, s.kap[:, j]) ./ d.D) for j in t]; f = [dot(d.q, d.D .* s.force[:, j]) for j in t]; dy, df = diff(y), diff(f); sl(x, z) = cov(x, z) / var(x); h = -sum(dy .* df) / sum(abs2, dy); w = -sl(y, f)
        @printf("  %-9s force %.2f (mean %+.2f), place %.3f, slope %.1f, of the changes %.1f (correlation %.2f) | rho by 0.35 / (0.1 std f): %.3f, by the changes' slope: %.3f; in the file %.3f\n", n, std(f), mean(f), std(y), w, h, cor(dy, df), 0.35 / (0.1std(f)), sqrt(1 / max(h, 1e-9)), d.rho)
    end
end
