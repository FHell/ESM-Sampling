# 27 §27.8: what the error of the prices a few rounds after a jump does to the law of the capacities. From the side checks in the records of capacity_steps.jl; a minute.
#   julia --project=. -t 4 theory/scripts/check_price_bias.jl RECORD.jls [RECORD.jls …] [first=201 or first=A,B,...: one for every record]
# Per kind: the error b (% of the capital cost) by the size of the capacity in units of w = 1 / (r beta cost), and the shift of the kind's sum in its own spreads, to first order Cov(S, sum of phi_i),
# phi = integral of b over kappa / w (Prop. 33 with b depending on kappa; b constant within a bin); beside it the shift if b were the same at every size (mean weighted by kappa).
using Serialization, Statistics, Printf
o = Dict(split(z, "="; limit=2) for z in ARGS if occursin("=", z)); first_ = parse.(Int, split(get(o, "first", "201"), ",")); Q = deserialize.(filter(z -> !occursin("=", z), ARGS)); length(first_) == 1 && (first_ = fill(first_[1], length(Q))); length(first_) == length(Q) || error("one first step for all records, or one for every record")
q = Q[1]; car = [z.carrier for z in q.caps]; w = q.law.w; edges = [0, 0.1, 0.3, 1, 3, 10, Inf]
bin(x) = clamp(searchsortedlast(edges, x), 1, length(edges) - 1)
println("b in % +- error; in brackets the share of the steps spent in the bin\nkind        ", join([@sprintf("%-22s", "$(edges[j]) to $(edges[j+1]) w") for j in 1:length(edges)-1]), "shift of the sum in spreads: with b by size, with b constant; error of the latter")
for K in unique(car)
    i = findall(==(K), car); b = zeros(length(edges) - 1); X, B, S = Float64[], Float64[], Int[]
    for (r, q) in enumerate(Q), c in q.checks; c.step >= first_[r] || continue; append!(X, q.kap[i, c.step+1] ./ w[i]); append!(B, c.b[i]); append!(S, fill(100000r + c.step, length(i))); end
    Z = [q.kap[i, first_[r]+1:end] ./ w[i] for (r, q) in enumerate(Q)]; at = bin.(X); all_ = reduce(vcat, vec.(Z)); @printf("%-10s", K)
    for j in eachindex(b)
        m = findall(==(j), at); f = 100mean(bin.(all_) .== j); isempty(m) && (@printf("%-22s", "  -"); continue); b[j] = mean(B[m]); g = [mean(B[m[S[m].==s]]) for s in unique(S[m])]; @printf("%-22s", @sprintf("%6.2f +- %.2f (%.0f %%)", 100b[j], 100std(g) / sqrt(length(g)), f))
    end
    phi(x) = sum(b[j] * max(0.0, min(x, edges[j+1]) - edges[j]) for j in eachindex(b)); s = [vec(sum(z; dims=1)) for z in Z]; p = [vec(sum(phi, z; dims=1)) for z in Z]; sd = mean(std.(s))
    each = [sum(B[S.==t] .* X[S.==t]) / sum(X[S.==t]) for t in unique(S)]; @printf("  %5.2f  %5.2f +- %.2f\n", mean(cov.(s, p)) / sd, mean(each) * sd, std(each) / sqrt(length(each)) * sd)
end
