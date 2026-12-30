# H113: the stiffest directions learned from the forces of runs (`stiff_direction` of barrier/src/longstep.jl, theory/30 §30.11), the widths D of the direction file FROM kept; for thousands of capacities by the steps' own small matrix. No unit type is named but in the report.
#   julia --project=. -t 4 campaigns/H113/direction.jl OUT.jls FROM.jls FIRST RECORD.jls [RECORD.jls …]        FIRST: first step that counts
# Printed: frequency of the leading directions without any treatment (noise of the prices taken off is not possible here: `noise` is of one capacity; it is 0.1 widths, against tens), each run alone, the spread along the first, rho = sqrt(spread / frequency), what is left with FROM's direction and with the new one.
using Serialization, Statistics, LinearAlgebra, Printf
function main(a)
    old = deserialize(a[2]); D = old.D; first_ = parse(Int, a[3]); Q = deserialize.(a[4:end]); car = [z.carrier for z in old.caps]; place(w, c) = c .+ w .* log1p.(-exp.(-c ./ w))
    runs = map(Q) do q; t = first_+1:q.state.step+1; W = haskey(q.law, :wall) ? q.law.wall : q.law.w; F = D .* q.force[:, t]; Z = reduce(hcat, [place(W, c) for c in eachcol(q.kap[:, t])]) ./ D; (; F=F .- mean(F; dims=2), Z=Z .- mean(Z; dims=2)); end
    lead(F, m) = (e = eigen(Symmetric(F'F ./ size(F, 2))); i = sortperm(e.values; rev=true)[1:m]; (sqrt.(e.values[i]), reduce(hcat, [normalize(F * e.vectors[:, j]) for j in i]))); F, Z = reduce(hcat, [r.F for r in runs]), reduce(hcat, [r.Z for r in runs])
    fr, U = lead(F, 5); q = U[:, 1] .* sign(sum(U[:, 1])); s = std(Z' * q); rho = min(sqrt(s / fr[1]), 1.0); left(F, q, rho) = lead(F .- (1 - rho) .* q * (q' * F), 3)[1]
    @printf("frequencies %s; spread along the first %.3f, product %.2f; rho %.4f; overlap with the old direction %.3f\n", join(round.(fr; digits=1), " "), s, s * fr[1], rho, abs(q'old.q)); for (r, f) in zip(runs, a[4:end]); y = lead(r.F, 1); @printf("  %s alone: %.1f, overlap %.4f\n", f, y[1][1], abs(y[2][:, 1]'q)); end
    for (i, k) in enumerate(unique(car)); @printf("  %-8s share %.3f\n", k, sum(abs2, q[car.==k])); end; println("left with the old direction ", round.(left(F, old.q, old.rho); digits=1), ", with the new one ", round.(left(F, q, rho); digits=1), "; times eps 0.15: ", round.(0.15 .* left(F, q, rho); digits=2))
    serialize(a[1], (; old.caps, D, q, rho, old.w, args=a))
end
main(ARGS)
