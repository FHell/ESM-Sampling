# X71, H115, point 3: heat put in by the held difference B (hourly less mixed year), after step 200; and which correction would take it away, learned on the other runs and tested on one.
#   julia --project=. -t 2 theory/scripts/check_coarse_work.jl RECORD.jls [...]      (20 s a record at 217 capacities; no card)
# Not corrected: the work "into the sums" is along the sum of the coordinates, v^2 along the sum of the capacities (review 23). The arm it was made for (X in X71) is put aside.
# short form: -1/2 dB dz over pairs with the same weeks; exact form: B less its mean per choice of weeks, times the move while it was held, all pairs (34 §34.14, Prop. 133). Errors by holds in one run, by runs in the mean.
using Serialization, Statistics, LinearAlgebra, Printf
er(x) = std(x) / sqrt(length(x))
function read_(f)
    q = deserialize(f); g = q.gpu.share; o = q.gpu.first_; D = q.widths[end][2]; W = haskey(q.law, :wall) ? q.law.wall : q.law.w; car = [c.carrier for c in q.caps]; M = g.state.every; t = q.set.gamma * M * q.set.eps; J = findall(g.ran)
    B = reduce(hcat, [Float64.(q.gpu.parts[j].mixed.B) for j in J]); other = [q.gpu.parts[j].mixed.other for j in J]; seg = cumsum(other); K = q.kap[:, J .+ o .+ 1]; Z = (K .+ W .* log.(-expm1.(-K ./ W))) ./ D; G = D .* q.set.r .* -expm1.(-K ./ W) .* g.centre[:, J] .- B
    I = [i for i in 2:length(J) if J[i-1] + o > 200 && J[i] - J[i-1] == M]; good = filter(i -> !other[i], I); H = B[:, I.-1]; for s in unique(seg[I.-1]); c = seg[I.-1] .== s; H[:, c] .-= mean(H[:, c]; dims=2); end
    v = q.vel[:, 202:end]; return (; f, car, t, n=length(I), left=length(I) - length(good), changed=J[other], dz=Z[:, good] .- Z[:, good.-1], dB=B[:, good] .- B[:, good.-1], dG=G[:, good] .- G[:, good.-1], H, move=Z[:, I] .- Z[:, I.-1], v, D, steps=size(q.kap, 2) - 1)
end
Q = read_.(ARGS); car = Q[1].car; kinds = unique(car); P = reduce(hcat, [(car .== k) ./ sqrt(count(car .== k)) for k in kinds]); names = ["all"; kinds]
heats(E, z, t) = [vec(mean(E .* z; dims=1)) ./ t [vec((P[:, j]' * E) .* (P[:, j]' * z)) ./ t for j in eachindex(kinds)]...]; line(m, e) = join([@sprintf("%s %+.4f +- %.4f", names[j], m[j], e[j]) for j in eachindex(names)], ", ")
S, X = zeros(length(Q), length(names)), zeros(length(Q), length(names))
for (n, q) in enumerate(Q)
    s, x = heats(-q.dB ./ 2, q.dz, q.t), heats(q.H, q.move, q.t); S[n, :], X[n, :] = vec(mean(s; dims=1)), vec(mean(x; dims=1)); e(y) = [er(c) for c in eachcol(y)]
    println("$(q.f): $(q.steps) steps, $(q.n) holds, $(q.left) with other weeks\n   short: ", line(S[n, :], e(s)), "\n   exact: ", line(X[n, :], e(x))); println("   v^2 - 1 along the sums: ", join([(u = q.D .* P[:, j]; u ./= norm(u); y = abs2.(q.v' * u); b = [mean(y[i:i+49]) for i in 1:50:length(y)-49]; @sprintf("%s %+.2f +- %.2f", kinds[j], mean(y) - 1, er(b))) for j in eachindex(kinds)], ", "))
end
length(Q) > 1 || exit(); println("mean of $(length(Q)) runs (limits: all 0.01, a kind 0.05)\n   short: ", line(vec(mean(S; dims=1)), [er(c) for c in eachcol(S)]), "\n   exact: ", line(vec(mean(X; dims=1)), [er(c) for c in eachcol(X)]))
b = P[:, findfirst(==("battery"), kinds)]; A = reduce(hcat, [P' * q.dz for q in Q])'; y = reduce(vcat, [vec(b' * q.dB) for q in Q]); c = A \ y; r = y .- A * c; se = sqrt.(diag(inv(A'A)) .* sum(abs2, r) / (length(y) - size(A, 2)))
println("change of B along the batteries' sum per width of move of every sum: ", join([@sprintf("%s %+.2f +- %.2f", kinds[j], c[j], se[j]) for j in eachindex(kinds)], ", "), @sprintf("; explains %.2f of its variance", 1 - sum(abs2, r) / sum(abs2, y)))
fits = ["as held", "own slope", "own slope and own mixed force", "own slope and 1 direction", "own slope and 2 directions", "own slope and 5 directions"]; T = zeros(length(Q), length(fits), length(names)); size_ = zeros(length(Q), length(fits)); λ = 0.1
for n in eachindex(Q)
    o = setdiff(eachindex(Q), n); z1, b1, g1 = (reduce(hcat, [getfield(Q[i], s) for i in o]) for s in (:dz, :dB, :dG)); q = Q[n]; own = vec(sum(b1 .* z1; dims=2) ./ (sum(abs2, z1; dims=2) .+ λ * mean(sum(abs2, z1; dims=2)))); R1 = b1 .- own .* z1; E = Any[q.dB, q.dB .- own .* q.dz]
    F = similar(q.dB); for i in axes(b1, 1); a = hcat(g1[i, :], z1[i, :]); m = a'a; h = (m + λ * Diagonal(m) + 1e-9I) \ (a' * b1[i, :]); F[i, :] = q.dB[i, :] .- hcat(q.dG[i, :], q.dz[i, :]) * h; end; push!(E, F); for k in (1, 2, 5); U = svd(R1).U[:, 1:k]; a = (U' * R1) * z1' * U / (U' * (z1 * z1') * U); push!(E, E[2] .- U * (a * (U' * q.dz))); end
    for (i, e) in enumerate(E); T[n, i, :] = vec(mean(heats(-e ./ 2, q.dz, q.t); dims=1)); size_[n, i] = sqrt(mean(abs2, e)); end
end
println("corrections learned on the other runs, tested on one, mean of the runs (short form; factor 1 / t as above):"); for i in eachindex(fits); println("   ", rpad(fits[i], 32), @sprintf("size of the change %.3f; ", mean(size_[:, i])), join([@sprintf("%s %+.4f", names[j], mean(T[:, i, j])) for j in eachindex(names)], ", ")); end
