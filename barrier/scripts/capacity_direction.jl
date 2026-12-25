# E74 (X17, third run): the direction with a width of its own, learned from records of capacity_steps.jl (`stiff_direction` in src/longstep.jl).
#   nice -n 19 julia --project=. barrier/scripts/capacity_direction.jl OUT.jls widths=RECORD,RECORD[:from] learn=RECORD:FROM:TO,...
# widths: the widths D as capacity_steps.jl makes them from these records (from step `from`, default 168; one common value for gas, as in H62). learn: the runs and steps the direction is learned from.
# OUT: (; caps, D, q, rho, w, ...) for `direction=` of capacity_steps.jl. Printed: the overlap with the sum of gas (a report only), the steepest frequency and the softest spread of the scaled coordinates
# with this direction, with the sum of gas at 1.1 GW by hand, and without any; also with every capacity's own spread in place of the common one for gas; each run alone.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Serialization, Printf, Statistics, LinearAlgebra
const BR = Barrier
function main(args)
    o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); out = args[1]; sp = split(o["widths"], ":"); from = length(sp) > 1 ? parse(Int, sp[2]) : 168; Q = deserialize.(split(sp[1], ",")); caps = Q[1].caps; car = [c.carrier for c in caps]
    r = Q[1].set.r; b = Q[1].beta; K = [c.cost for c in caps]; w = 1 ./ (r .* b .* K); W = reduce(hcat, [BR.place(w, q.kap[:, i]) for q in Q for i in from:size(q.kap, 2)]); D0 = vec(std(W; dims=2)); D = copy(D0); g = car .== "gas"; D[g] .= sqrt(mean(abs2, D[g]))
    runs = map(split(o["learn"], ",")) do z
        p, a, e = split(z, ":"); q = deserialize(String(p)); t = parse(Int, a)+1:parse(Int, e)+1; [(c.carrier, c.node) for c in q.caps] == [(c.carrier, c.node) for c in caps] || error("$p: other capacities"); k = q.kap[:, t]; gg = 1 .- exp.(-k ./ w)
        F = gg .* (r .* q.s[:, t] .- r .* b .* K) .+ (1 .- gg) ./ w; haskey(q, :law) && q.law.coordinate == "mixed" && println("  $(basename(p)): force from the prices against the recorded one, largest relative difference ", @sprintf("%.1e", maximum(abs, F .- q.force[:, t]) / maximum(abs, F)))
        (; Z=reduce(hcat, [BR.place(w, c) for c in eachcol(k)]), F, N=(q.noise[:, t] .* gg .* r) .^ 2 ./ q.set.relax, name="$(basename(p)) $a-$e")
    end
    n = sum(size(z.Z, 2) for z in runs); c(X) = X .- mean(X; dims=2); C = sum(c(z.Z) * c(z.Z)' for z in runs) ./ n; Cp = cov(reduce(hcat, [z.Z for z in runs])'); a = Float64.(g)
    function score(D, q, rho, H); L = Diagonal(D) * (I - (1 - rho) * q * q'); X = inv(L); return sqrt(eigmax(Symmetric(L' * H * L))), sqrt(eigmax(Symmetric(X * C * X'))), sqrt(eigmax(Symmetric(X * Cp * X'))); end
    say(t, D, q, rho, H) = (s = score(D, q, rho, H); @printf("  %-34s steepest %.2f, softest %.1f (runs together %.1f), product %.0f\n", t, s..., s[1] * s[2]); s[1])
    println("$(length(caps)) capacities; learned from ", join((z.name for z in runs), ", "), ": $n steps"); z = BR.stiff_direction(runs, D); ga = normalize(D .* a); @printf("first direction: frequency %.1f, spread %.3f, rho %.3f; the next frequencies %s; overlap with the sum of gas %.3f, share of gas %.3f; largest others %s\n", z.freq, z.spread, z.rho, join(round.(sqrt.(max.(z.values[2:6], 0)); digits=1), " "), abs(dot(z.q, ga)), sum(abs2, z.q[g]),
        join(("$(car[i]) $(caps[i].node) $(round(z.q[i]; digits=2))" for i in sortperm(-abs.(z.q)) if !g[i])|>x->collect(x)[1:5], ", "))
    for q in runs; y = BR.stiff_direction([q], D); @printf("  %s alone: overlap with the learned one %.3f, with the sum of gas %.3f, frequency %.1f, rho %.3f\n", q.name, abs(dot(y.q, z.q)), abs(dot(y.q, ga)), y.freq, y.rho); end
    f0 = say("sum of gas by hand", D, ga, 1100 / norm(D .* a), z.H); f1 = say("learned", D, z.q, z.rho, z.H); say("no direction", D, ga, 1.0, z.H); y = BR.stiff_direction(runs, D0); say("learned, every spread its own", D0, y.q, y.rho, z.H); @printf("steepest, learned against by hand: %.3f\n", f1 / f0)
    serialize(out, (; caps, D, z.q, z.rho, w, args, freq=(f0, f1)))
end
main(ARGS)
