# theory/31 par. 31.8: are the limits that are near in a state of the real system only weakly coupled? Window of W steps (levels at its two ends fixed), G = sum a a' / mean room^2,
# near limits N: room below DELTA of its mean; J = inverse covariance of their rooms under the Gaussian with precision G; B = |J_ab| / sqrt(J_aa J_bb) (no diagonal). Largest eigenvalue of B below 1: Theorem 43 with single limits.
# Else limits are joined to clusters (B_ab above a threshold, the largest one that works) until the matrix between clusters has its largest eigenvalue at most 0.9; printed: the largest cluster.
#   julia --project=. -t 4 theory/scripts/check_near_limits.jl PROBLEM.jls STATES.f32 [W=8] [windows=6] [states=3]
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Statistics, LinearAlgebra, Printf, SparseArrays; const BR = Barrier; BLAS.set_num_threads(3)
opt(k, v) = (z = filter(startswith(k * "="), ARGS); isempty(z) ? v : parse(typeof(v), split(z[1], "=")[2]))
perron(B) = (isempty(B) ? 0.0 : (v = ones(size(B, 1)); r = 0.0; for _ in 1:300; w = B * v .+ 1e-12; r = norm(w) / norm(v); v = w / norm(w); end; r))
function clusters(B, th); n = size(B, 1); lab = zeros(Int, n); k = 0; for i in 1:n; lab[i] > 0 && continue; k += 1; st = [i]; lab[i] = k; while !isempty(st); a = pop!(st); for b in 1:n; lab[b] == 0 && B[a, b] > th && (lab[b] = k; push!(st, b)); end; end; end; return [findall(==(c), lab) for c in 1:k]; end
function between(J, cl); L = [inv(cholesky(Symmetric(J[c, c])).L) for c in cl]; K = length(cl); M = zeros(K, K); for a in 1:K, b in 1:a-1; M[a, b] = M[b, a] = opnorm(L[a] * J[cl[a], cl[b]] * L[b]'); end; return M; end
function main(fp, fx, W, nw, ns)
    d = deserialize(fp); R = BR.real_system(d; burn=false); P = R.sys.P; n, m = BR.ncoord(P), BR.nlimit(P); T = d.T; ms = m ÷ T; At = SparseMatrixCSC(P.A'); K = filesize(fx) ÷ 4n; X = Matrix{Float32}(undef, n, K); read!(fx, X); X = X[:, ceil(Int, 0.2K)+1:K]; K = size(X, 2); kind = String.(R.sys.kind)
    @printf("%d nodes, %d steps, %d limits and %d coordinates per step, %d states, window %d steps\n", d.N, T, ms, n ÷ T, K, W); cnt = diff(SparseMatrixCSC(P.A).colptr); acc = Dict{Float64,Vector{Any}}(); worst = Dict{Float64,Any}()
    for t0 in round.(Int, range(2, T - W, nw))
        L = (t0-1)*ms+1:(t0+W-1)*ms; Aw = At[:, L]; inw = diff(SparseMatrixCSC(Aw').colptr); C = findall((inw .== cnt) .& (inw .> 0)); Aw = Aw[C, :]; use = findall(vec(sum(!=(0), Aw; dims=1)) .> 0)
        U = P.a0[L] .+ Float64.(At[:, L]' * X); U .= max.(U, 0); mu = vec(mean(U; dims=2)); Y = Matrix(Aw)' ./ mu; Y = Y[use, :]; F = cholesky(Symmetric(Y' * Y + 1e-12I)); H = Y / F.U
        for s in round.(Int, range(1, K, ns)), del in (0.3, 0.1, 0.03, 0.01)
            N = [i for i in eachindex(use) if U[use[i], s] < del * mu[use[i]]]; Q = Symmetric(H[N, :] * H[N, :]'); D = 1 ./ sqrt.(diag(Q)); Rn = Symmetric(D .* Q .* D'); e = isempty(N) ? 1.0 : eigmin(Rn); J = inv(Rn + (e < 1e-9 ? 1e-9I : 0I)); g = 1 ./ sqrt.(diag(J)); B = abs.(g .* J .* g'); B[diagind(B)] .= 0; p = perron(B); big = 1; th = 1.0; q = p
            if p > 0.9; for outer th in (0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.01); cl = clusters(B, th); big = maximum(length, cl); q = perron(between(J, cl)); q <= 0.9 && break; end; end
            push!(get!(acc, del, []), (length(N) / length(use), e, p, big, th, q)); (!haskey(worst, del) || p > worst[del][1]) && (i = isempty(N) ? CartesianIndex(0, 0) : argmax(B); worst[del] = (p, i[1] == 0 ? "" : join([kind[L[use[N[j]]]] * " step $((L[use[N[j]]]-1) ÷ ms + 1)" for j in Tuple(i)], " / ")))
        end
    end
    for del in sort(collect(keys(acc)); rev=true); v = acc[del]; c(j) = [o[j] for o in v]; @printf("near below %.2f: share of limits %.3f | smallest eigenvalue of the correlations: median %.3f, least %.1e | single limits, largest eigenvalue of B: median %.2f, largest %.2f, below 1 in %d of %d | with clusters: largest cluster median %d, max %d; eigenvalue then at most %.2f | strongest pair: %s\n", del, mean(c(1)), median(c(2)), minimum(c(2)), median(c(3)), maximum(c(3)), count(<(1), c(3)), length(v), round(Int, median(c(4))), maximum(c(4)), maximum(c(6)), worst[del][2]); end
end
main(ARGS[1], ARGS[2], opt("W", 8), opt("windows", 6), opt("states", 3))
