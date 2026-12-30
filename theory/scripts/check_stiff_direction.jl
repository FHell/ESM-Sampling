# 27 §27.11, H112: the stiff direction as the forces of a run show it, without a given one: leading singular vector of the changes of the force between neighbouring steps without rounds; and the frequency that is left with the direction of a file.
#   julia --project=. -t 4 theory/scripts/check_stiff_direction.jl RECORD.jls FIRST LAST FILE1.jls[,FILE2.jls] [EPS=0.1]      (10 s and 20 GB at 8 688 capacities; files: D, q, rho as for direction=)
# With the change of place y (widths of the file) and of force f: f = -(diag + w^2 n n') y. n: from f alone; w^2: slope of n.f on n.y. Left with rho along q: w sqrt(1 - (1 - rho^2) (n.q)^2); steps are stable below 2 / eps.
using Serialization, Statistics, LinearAlgebra, Printf
place(w, c) = c .+ w .* log.(-expm1.(-c ./ w)); a, b = parse.(Int, ARGS[2:3]); Q = [deserialize(String(f)) for f in split(ARGS[4], ",")]; eps_ = length(ARGS) > 4 ? parse(Float64, split(ARGS[5], "=")[2]) : 0.1
s = deserialize(ARGS[1]); W = haskey(s.law, :wall) ? s.law.wall : s.law.w; car = [c.carrier for c in s.caps]; b = min(b, size(s.kap, 2) - 1, something(findlast(>(0), vec(sum(s.its; dims=1))), 1) - 1); g = s.gpu.share; ran = falses(b + 1); for j in findall(g.ran); k = j + s.gpu.first_; k <= b && (ran[k] = true); end
kap, force = s.kap[:, 1:b+1], s.force[:, 1:b+1]; s = nothing; GC.gc(); println(ARGS[1], ", steps $a to $b, rounds in ", count(ran[a:b]), " of them")
for (n, d) in enumerate(Q); others = [abs(dot(d.q, o.q)) for o in Q]
    y, f = [place(W, kap[:, j+1]) ./ d.D for j in a:b], [d.D .* force[:, j+1] for j in a:b]; T = [i for i in 1:length(y)-1 if !ran[a+i-1] && !ran[a+i]]; dy, df = reduce(hcat, [y[i+1] .- y[i] for i in T]), reduce(hcat, [f[i+1] .- f[i] for i in T])
    for (name, c) in (("all", 1:length(T)), ("first half", 1:length(T)÷2), ("second half", length(T)÷2+1:length(T)))
        U = svd(df[:, c]); u = U.U[:, 1]; p, r = dy[:, c]' * u, df[:, c]' * u; h = -dot(p, r) / dot(p, p); w = sqrt(max(h, 0)); sh = Dict(k => sum(abs2, u[car.==k]) for k in unique(car)); k1 = argmax(sh)
        @printf("  widths of file %d, %-11s %3d pairs | singular values %s | %s %.2f, sum along it %.2f | frequency %.1f (correlation %.2f)", n, name, length(c), join([@sprintf("%.1f", x) for x in U.S[1:4]], " "), k1, sh[k1], abs(sum(u[car.==k1])) / sqrt(count(car .== k1)), w, cor(p, r))
        for (m, o) in enumerate(Q); m == n || (q = normalize(o.q .* o.D ./ d.D .* 1.0); q = normalize(d.D ./ o.D .* o.q)); m == n && (q = d.q); v = abs(dot(u, q)); left = w * sqrt(1 - (1 - o.rho^2) * v^2); @printf(" | file %d: overlap %.3f, left %.1f, eps x left %.2f", m, v, left, eps_ * left); end; println()
        name == "all" || continue; for (m, o) in enumerate(Q); q = m == n ? d.q : normalize(d.D ./ o.D .* o.q); p, r = dy' * q, df' * q; h = -dot(p, r) / dot(p, p); noise = sum(abs2, U.S[2:4]) / 3 / length(T)       # along a file's own direction; the slope from the sizes takes the noise of the force off and is an upper one where the direction is not quite right
            @printf("     along the direction of file %d: frequency by the slope %.1f, by the sizes %.1f, correlation %.2f; move a step %.4f (a single direction %.4f), change of the force %.1f\n", m, sqrt(max(h, 0)), sqrt(sqrt(max(sum(abs2, r) / length(T) - noise, 0)) / sqrt(sum(abs2, p) / length(T))), cor(p, r), sqrt(mean(abs2, p)), sqrt(mean(abs2, dy)), sqrt(mean(abs2, r))); end
    end
end
