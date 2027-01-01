# Why does the residual at the end of a hold have a mean (H112: batteries -0.4 spreads in both starts), and what does the chain see of it? (NEXT_EXPERIMENTS X65, the report beside point 4.)
#   julia --project=. -t 1 theory/scripts/check_residual_sign.jl FROM RECORD.jls [FROM RECORD.jls ...]      FROM: the first step that counts; 2 s to read 9 GB, 10 s in all
# What is held (shares.jl) is y - y(z), y = u (s - s_c) with u the factor from a price to the force; it is built up again with the sampler's own code and compared with the saved one. In the income of a kind a residual e counts kappa e / (u beta), here in % of the capital cost. Its mean over the measurements in three parts, which add up:
# moved: what y itself changed from one measurement to the next (adds up over a run, so it goes to zero with its length); line: less what the learned line said it would change; weight: the rest, large residuals at capacities that have just grown or shrunk.
# share: mean square of the move of the line's abscissa over l steps, over that of M steps; its mean over the lags 0 to M - 1 is the part of the residual at the end that the chain sees on average, if the residual grows like it.
using Serialization, Statistics, Printf
include(joinpath(@__DIR__, "..", "..", "barrier", "gpu", "src", "shares.jl"))
function look(from, q, name)
    D, W, st, g = Vector{Float64}(q.widths[end][2]), Vector{Float64}(haskey(q.law, :wall) ? q.law.wall : q.law.w), q.gpu.share.state, q.gpu.share; o = q.gpu.first_ + 1; M = st.every; car = [c.carrier for c in q.caps]; K = Float64[c.cost for c in q.caps]; J = findall(g.ran); N = length(J)
    place(k) = W .* (k ./ W .+ log.(-expm1.(-k ./ W))) ./ D; k = Float64.(q.kap[:, J.+o]); X = place(k); U = D .* q.set.r .* -expm1.(-k ./ W); Q = holding(st.every, st.always, st.from, length(D); slope=st.slope, w=st.w); Y, E, L, Z = (zeros(size(k)) for _ in 1:4)
    for i in 1:N; z = abscissa(Q, k[:, i], X[:, i]); Z[:, i] = z; e = U[:, i] .* Float64.(g.res[:, J[i]]); i > 1 && (L[:, i] = learned(Q, z) .- learned(Q, Z[:, i-1])); Y[:, i] = expected(Q, z) .+ e; E[:, i] = e; learn!(Q, J[i], z, Y[:, i], e); end
    S = [i for i in 2:N if J[i] + q.gpu.first_ >= from && J[i] - J[i-1] == M]; all_ = Float64.(q.kap[:, from+1:end]); F = abscissa(Q, all_, place(all_)); T = size(F, 2)
    @printf("%s: %d measurements from step %d on, M %d; held values found again within %.0e\n  kind      mean residual +- error, %% of cost (halves) |  moved   line  weight | share seen | so on average in a hold\n", name, length(S), from, M, maximum(abs, Q.h .- st.h))
    for kd in unique(car)
        I = findall(==(kd), car); G = k[I, :] ./ U[I, :] ./ vec(sum(K[I] .* k[I, :]; dims=1))' .* (100 / q.beta); m = vec(mean(G[:, S]; dims=2)); r = [sum(G[:, i] .* E[I, i]) for i in S]; a = sum(m .* mean(Y[I, S] .- Y[I, S.-1]; dims=2)); b = -sum(m .* mean(L[I, S]; dims=2)); h = length(S) ÷ 2
        d = [mean(mean(abs2, @view(F[I, t]) .- @view(F[I, t-l])) for t in M+1:T) for l in 1:M]; seen = sum(d[1:M-1]) / M / d[M]; @printf("  %-8s %+.2f +- %.2f (%+.2f, %+.2f) | %+.2f  %+.2f  %+.2f | %.2f | %+.2f\n", kd, mean(r), std(r) / sqrt(length(r)), mean(r[1:h]), mean(r[h+1:end]), a, b, mean(r) - a - b, seen, seen * mean(r))
    end
end
for i in 1:2:length(ARGS); look(parse(Int, ARGS[i]), deserialize(ARGS[i+1]), basename(ARGS[i+1])); GC.gc(); end
