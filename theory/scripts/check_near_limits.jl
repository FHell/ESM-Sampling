# theory/31 par. 31.8: are the limits that are near in a state of the real system only weakly coupled? Window of W steps (levels at its two ends fixed), G = sum a a' / mean room^2,
# near limits N: room below DELTA of its mean; J = inverse covariance of their rooms under the Gaussian with precision G; B = |J_ab| / sqrt(J_aa J_bb) (no diagonal). Largest eigenvalue of B below 1: Theorem 43 with single limits.
# Else limits are joined to clusters (B_ab above a threshold, the largest one that works) until the matrix between clusters has its largest eigenvalue at most 0.9; printed: the largest cluster.
#   julia --project=. -t 4 theory/scripts/check_near_limits.jl PROBLEM.jls STATES.f32 [W=8] [windows=6] [states=3]
#   ... thin state=0.5 [delta=0.03]: the same with thinned levels (par. 31.10)
#   ... year state=0.5 [delta=0.03]: the whole year in one Gaussian, one state (0: first kept, 1: last); lists what the groups are made of (40 nodes: 1 to 2 min, 6 GB)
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
"join groups only where the largest eigenvalue sits: the pair with the largest v_a M_ab v_b, until it is at most goal. M: Frobenius norms between whitened groups, an upper bound. Returns groups, eigenvalue, number of joins"
function greedy(J, cl, goal)
    cl = copy(cl); K = length(cl); n = size(J, 1); W = copy(J); M = zeros(K, K); alive = trues(K); white(c) = cholesky(Symmetric(J[c, c])).L
    for c in cl; W[:, c] = J[:, c] / white(c)'; end      # columns whitened
    row(k) = (Y = white(cl[k]) \ W[cl[k], :]; [alive[l] && l != k ? sqrt(sum(abs2, @view Y[:, cl[l]])) : 0.0 for l in 1:K]); for k in 1:K; M[k, :] = row(k); end; M .= max.(M, M')
    v = ones(K); joins = 0; r = Inf
    while true
        for _ in 1:(joins == 0 ? 300 : 40); w = M * v .+ 1e-9; r = norm(w) / norm(v); v = w ./ norm(w); end
        (r <= goal || joins >= 3000) && break; top = partialsortperm(v, 1:min(60, K); rev=true); best = (0.0, 0, 0); for a in top, b in 1:K; z = v[a] * M[a, b] * v[b]; z > best[1] && (best = (z, a, b)); end
        (_, a, b) = best; cl[a] = [cl[a]; cl[b]]; cl[b] = Int[]; alive[b] = false; M[b, :] .= 0; M[:, b] .= 0; v[b] = 0; c = cl[a]; W[:, c] = J[:, c] / white(c)'; m = row(a); M[a, :] = m; M[:, a] = m; joins += 1
    end
    return filter(!isempty, cl), r, joins
end
function year(fp, fx, frac, dmax)
    d = deserialize(fp); R = BR.real_system(d; burn=false); P = R.sys.P; n, m = BR.ncoord(P), BR.nlimit(P); T = d.T; ms = m ÷ T; At = SparseMatrixCSC(P.A'); K = filesize(fx) ÷ 4n; k0 = ceil(Int, 0.2K) + 1; kind = String.(R.sys.kind)
    io = open(fx); xm = zeros(n); x = zeros(n); v = Vector{Float32}(undef, n); pick = k0 + round(Int, frac * (K - k0)); for k in 1:K; read!(io, v); k >= k0 && (xm .+= v); k == pick && (x .= v); end; close(io); xm ./= K - k0 + 1
    mu = P.a0 .+ At' * xm; u = max.(P.a0 .+ At' * x, 0.0); use = findall((mu .> 0) .& (diff(At.colptr) .> 0)); G = At[:, use] * Diagonal(1 ./ mu[use] .^ 2) * At[:, use]'; F = cholesky(Symmetric(G, :L))
    N = [a for a in use if u[a] < dmax * mu[a]]; r = length(N); Q = zeros(r, r); AN = At[:, N] * Diagonal(1 ./ mu[N]); for p in Iterators.partition(1:r, 400); Q[:, p] .= AN' * (F \ Matrix(AN[:, p])); end; Q .= (Q .+ Q') ./ 2
    for del in (dmax, dmax / 3)
        I = findall(a -> u[a] < del * mu[a], N); D = 1 ./ sqrt.(diag(Q)[I]); Rn = Symmetric(D .* Q[I, I] .* D' + 1e-9LinearAlgebra.I); J = inv(cholesky(Rn)); J = Matrix(Symmetric(J)); g = 1 ./ sqrt.(diag(J)); J .= g .* J .* g'; B = abs.(J); B[diagind(B)] .= 0; p1 = perron(B); cl = [[i] for i in eachindex(I)]; q = p1; th = 0
        p1 > 0.9 && ((cl, q, th) = greedy(J, clusters(B, 0.5), 0.9))
        sz = sort(length.(cl); rev=true); pr = Dict{String,Int}(); for j in axes(B, 2), i in 1:j-1; B[i, j] > 0.3 && (a = sort([kind[N[I[i]]], kind[N[I[j]]]]); key = join(a, "/"); pr[key] = get(pr, key, 0) + 1); end
        @printf("year, state %d of %d, near below %.3f: %d limits near (%.4f of all) | single limits: largest eigenvalue of B %.2f | groups (%d joins beyond B > 0.5): eigenvalue at most %.2f, largest %s, groups of more than one %d\n   pairs with B > 0.3: %s\n", pick, K, del, length(I), length(I) / length(use), p1, round(Int, th), q, join(sz[1:min(8, end)], " "), count(>(1), sz), join(["$k $v" for (k, v) in sort(collect(pr), by=x -> -x[2])[1:min(8, end)]], ", "))
        for c in sort(cl, by=c -> -length(c))[1:min(4, end)]; z = sort(N[I[c]]); slots = sort(unique((z .- 1) .% ms .+ 1)); st = unique((z .- 1) .÷ ms .+ 1); println("   group of $(length(c)): $(length(slots)) different limits of a step (places $(join(slots[1:min(12, end)], " ")) in the list of a step), $(length(st)) steps from $(minimum(st)) to $(maximum(st)): ", join(unique(kind[z]), ", ")); end
    end
end
# thinned levels (par. 31.10): a store keeps the variable of every q-th level only, q = size / full power / 4 in steps (no names). Limits without a variable still cut; near for them: room below delta * mean * max(1, sqrt(P)), P their variance under
# the Gaussian of the limits with a variable. Counted: limits WITH a variable per group. Also the crowding number of each store's levels, all and thinned (one run, so a little too large).
function thinned(fp, fx, frac, del)
    d = deserialize(fp); R = BR.real_system(d; burn=false); P = R.sys.P; n, m = BR.ncoord(P), BR.nlimit(P); T = d.T; ms = m ÷ T; At = SparseMatrixCSC(P.A'); A = SparseMatrixCSC(P.A); cnt = diff(At.colptr); K = filesize(fx) ÷ 4n; k0 = ceil(Int, 0.2K) + 1; kind = String.(R.sys.kind)
    ns = length(R.stores); Lev = zeros(Float32, ns, T, K - k0 + 1); io = open(fx); seek(io, 4n * (k0 - 1)); xm = zeros(n); x = zeros(n); v = Vector{Float32}(undef, n); pick = 1 + round(Int, frac * (K - k0)); for k in 1:K-k0+1; read!(io, v); xm .+= v; k == pick && (x .= v); for t in 1:T, i in 1:ns; Lev[i, t, k] = v[R.idx.lev[i, t]]; end; end; close(io); xm ./= K - k0 + 1
    mu = P.a0 .+ At' * xm; u = max.(P.a0 .+ At' * x, 0.0); valid = (mu .> 0) .& (cnt .> 0); on = copy(valid); sp = [max(1, floor(Int, d.h[R.stores[i]] / d.dt / 4)) for i in 1:ns]; store = zeros(Int, m)
    signed(i, ts) = (rows = [(permutedims(Float64.(Lev[i, t, :])) .* nonzeros(At)[first(nzrange(At, a))] ./ mu[a]) for t in ts for a in rowvals(A)[nzrange(A, R.idx.lev[i, t])] if cnt[a] == 1]; Y = reduce(vcat, rows); Y .-= mean(Y; dims=2); eigmax(Symmetric(Y' * Y)) / size(Y, 2))
    for i in 1:ns, t in 1:T, a in rowvals(A)[nzrange(A, R.idx.lev[i, t])]; cnt[a] == 1 && (store[a] = i; mod(t, sp[i]) == 0 || (on[a] = false)); end
    al = [signed(i, 1:T) for i in 1:ns]; th = [signed(i, filter(t -> mod(t, sp[i]) == 0, 1:T)) for i in 1:ns]; car = String.(d.scar[R.stores]); for c in unique(car); q = findall(==(c), car); @printf("%-8s keeps every %d to %d-th level: crowding number, largest store: all levels %.1f, thinned %.1f\n", c, minimum(sp[q]), maximum(sp[q]), maximum(al[q]), maximum(th[q])); end
    o = findall(on); F = cholesky(Symmetric(At[:, o] * Diagonal(1 ./ mu[o] .^ 2) * At[:, o]', :L)); Ps = ones(ns); for i in 1:ns; sp[i] == 1 && continue; for t in (T ÷ 4, T ÷ 2, 3T ÷ 4); t2 = t - mod(t, sp[i]) + sp[i] ÷ 2; e = zeros(n); e[R.idx.lev[i, t2]] = 1; vr = dot(e, F \ e); a = [a for a in rowvals(A)[nzrange(A, R.idx.lev[i, t2])] if cnt[a] == 1]; Ps[i] = max(Ps[i], maximum(vr ./ mu[a] .^ 2)); end; end
    N = [a for a in findall(valid) if u[a] < del * mu[a] * (on[a] ? 1.0 : sqrt(Ps[store[a]]))]; r = length(N); Q = zeros(r, r); AN = At[:, N] * Diagonal(1 ./ mu[N]); for p in Iterators.partition(1:r, 400); Q[:, p] .= AN' * (F \ Matrix(AN[:, p])); end; Q .= (Q .+ Q') ./ 2
    D = 1 ./ sqrt.(diag(Q)); J = Matrix(Symmetric(inv(cholesky(Symmetric(D .* Q .* D' + 1e-9LinearAlgebra.I))))); g = 1 ./ sqrt.(diag(J)); J .= g .* J .* g'; B = abs.(J); B[diagind(B)] .= 0; p1 = perron(B); cl, q, joins = p1 > 0.9 ? greedy(J, clusters(B, 0.5), 0.9) : ([[i] for i in 1:r], p1, 0)
    won = [count(i -> on[N[i]], c) for c in cl]; @printf("state %d, near below %.3f: %d limits near, %d of them with a variable; variance factor of levels without one at most %.2f; eigenvalue at most %.2f after %d joins; limits per group, largest %s; WITH a variable, largest %s\n", pick, del, r, count(a -> on[a], N), maximum(Ps), q, joins, join(sort(length.(cl); rev=true)[1:min(6, end)], " "), join(sort(won; rev=true)[1:min(6, end)], " "))
end
# rule=FILE (from check_rule_theorem.jl; g=1: states of run A with the weights of run B, g=2 the reverse): groups with the weights pbar, near below delta * mean * max(1, sqrt(P)); then the rule is run on the state itself, 25 draws: limits REALLY named per group (all others than levels: always).
function ruled(fp, fx, frac, del, file, g)
    let s = read(joinpath(@__DIR__, "..", "..", "barrier", "src", "thin.jl"), String), i = findfirst("function Thin(pl::Plan", s)[1], j = findnext("\nend", s, i)[end]; Base.include_string(BR, replace(s[i:j], "pl::Plan" => "pl")); end; Base.invokelatest(ruled_, fp, fx, frac, del, file, g)
end
function ruled_(fp, fx, frac, del, file, g; k=32, kw=50, z=5.0)
    d = deserialize(fp); R = BR.real_system(d; burn=false); P = R.sys.P; n, m = BR.ncoord(P), BR.nlimit(P); T = d.T; At = SparseMatrixCSC(P.A'); K = filesize(fx) ÷ 4n; k0 = ceil(Int, 0.2K) + 1; kind = String.(R.sys.kind); q = deserialize(file); wt = q.w[3-g]; Pa = q.Pa[3-g]
    io = open(fx); seek(io, 4n * (k0 - 1)); xm = zeros(n); x = zeros(n); v = Vector{Float32}(undef, n); pick = 1 + round(Int, frac * (K - k0)); for j in 1:K-k0+1; read!(io, v); xm .+= v; j == pick && (x .= v); end; close(io); xm ./= K - k0 + 1
    mu = P.a0 .+ At' * xm; u = max.(P.a0 .+ At' * x, 1e-9); use = findall((mu .> 0) .& (diff(At.colptr) .> 0)); F = cholesky(Symmetric(At[:, use] * Diagonal(wt[use] ./ mu[use] .^ 2) * At[:, use]', :L))
    N = [a for a in use if u[a] < del * mu[a] * max(1, sqrt(Pa[a]))]; r = length(N); Q = zeros(r, r); AN = At[:, N] * Diagonal(1 ./ mu[N]); for p in Iterators.partition(1:r, 400); Q[:, p] .= AN' * (F \ Matrix(AN[:, p])); end; Q .= (Q .+ Q') ./ 2
    D = 1 ./ sqrt.(diag(Q)); J = Matrix(Symmetric(inv(cholesky(Symmetric(D .* Q .* D' + 1e-9LinearAlgebra.I))))); g_ = 1 ./ sqrt.(diag(J)); J .= g_ .* J .* g_'; B = abs.(J); B[diagind(B)] .= 0; p1 = perron(B); cl, ev, joins = p1 > 0.9 ? greedy(J, clusters(B, 0.5), 0.9) : ([[i] for i in 1:r], p1, 0)
    H = BR.Thin((; a0=P.a0), R.sys.lines; z, k, kw); order = BR.coarse(T); q1, w1 = BR.law(k; keep=1); c1 = cumsum(w1); q2, w2 = BR.law(kw; keep=1); c2 = cumsum(w2); draw(c, q) = q[min(searchsortedfirst(c, rand()), length(q))]; most = zeros(Int, length(cl)); mean_ = zeros(length(cl))
    for _ in 1:25; on = ones(Bool, m); rr = zeros(m); Threads.@threads for s in H.stores; for b in s.boxes, a in Iterators.flatten((b.up, b.lo)); rr[a] = k * draw(c1, q1) / u[a]; end; for a in s.lev; rr[a] = kw * draw(c2, q2) / u[a]; end; BR.needed!(on, H, rr, s, order, rand(0:length(order)-1)); end; c = [count(i -> on[N[i]], e) for e in cl]; most .= max.(most, c); mean_ .+= c ./ 25; end
    o = sortperm(length.(cl); rev=true); @printf("state %d of the kept ones, near below %.3f: %d limits near; eigenvalue at most %.2f after %d joins; limits per group, largest %s, really named in these (most of 25 draws) %s; most really named in any group %d (mean there %.1f)\n", pick, del, r, ev, joins, join(length.(cl)[o[1:min(5, end)]], " "), join(most[o[1:min(5, end)]], " "), maximum(most), mean_[argmax(most)])
    for c in cl[sortperm(most; rev=true)[1:min(3, end)]]; println("   group of $(length(c)): ", join(sort(unique(kind[N[c]])), ", "), ", steps ", minimum((N[c] .- 1) .÷ (m ÷ T)) + 1, " to ", maximum((N[c] .- 1) .÷ (m ÷ T)) + 1); end
end
ru = filter(startswith("rule="), ARGS); !isempty(ru) ? ruled(ARGS[1], ARGS[2], opt("state", 0.5), opt("delta", 0.03), String(ru[1][6:end]), opt("g", 1)) : "thin" in ARGS ? thinned(ARGS[1], ARGS[2], opt("state", 0.5), opt("delta", 0.03)) : "year" in ARGS ? year(ARGS[1], ARGS[2], opt("state", 0.5), opt("delta", 0.03)) : main(ARGS[1], ARGS[2], opt("W", 8), opt("windows", 6), opt("states", 3))
