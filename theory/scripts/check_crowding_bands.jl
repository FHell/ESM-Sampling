# theory/31 par. 31.9: crowding number of all limits of the year and the grid together, by time scale. Relative rooms y (limit of a step x step), cosines in time (orthonormal). In a band of frequencies the covariance between the limits of a step
# is taken as the same for every frequency and pooled over them (that is exact for a law that does not change over the year; else a mean over the year): few directions, many samples. Largest eigenvalue: direction from one run, judged on the other, and back.
# weights=1: level limits weighted by min(1, largest possible change of the level per step, inflow included / mean room) (par. 31.11, Lemma 48). weights=2: also the branches of a node's kink by how often a rule names them (par. 31.13; km=1: with the conditions of Theorem 47). steps=1: single steps too (40 nodes). pbar=FILE: weights of check_rule_theorem.jl instead.
# Sets: all limits; without the levels of reservoirs; without any levels; only levels.
#   julia --project=. -t 4 theory/scripts/check_crowding_bands.jl PROBLEM.jls STATES_A.f32 STATES_B.f32 [skip=1: every Nth state]      (40 nodes: 30 s; 256: 1 to 2 min)
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Statistics, LinearAlgebra, Printf, SparseArrays, Random; const BR = Barrier; BLAS.set_num_threads(4)
# km=1: Theorem 47 for the branches (par. 31.13): per node and step in the coordinates (dump, changes of the stores), Gb = sum pbar_j b_j b_j' / mean^2 + power limits (mean rooms); M = delta^2 x largest eigenvalue of Gb^-1 x (far branches really named, b b' / u^2);
# far: room >= delta_j mean, delta_j = delta max(1, sqrt P_j). States of the second run, weights from the first. Also the near branches really named.
function kink_theorem(R, P, L, H, pb, mu, At, c1, q1, c2, q2, k, kw, z; del=0.03, ns=24)
    f = ARGS[3]; n = BR.ncoord(P); K = filesize(f) ÷ 4n; T = size(R.sys.lines[1].lim, 2); io = open(f); v = Vector{Float32}(undef, n); Ms = Float64[]; nn = Int[]; al = Int[]; lk = ReentrantLock(); draw(c, q) = q[min(searchsortedfirst(c, rand()), length(q))]
    for q in unique(round.(Int, range(ceil(Int, 0.2K) + 1, K, ns))); seek(io, 4n * (q - 1)); read!(io, v); u = max.(P.a0 .+ At' * Float64.(v), 1e-9)
        Threads.@threads for I in L; li = [R.sys.lines[i] for i in I]; nb = length(li[1].dump); s = length(I); b = [j == 1 ? 1.0 : li[j-1].dump[a] for a in 1:nb, j in 1:s+1]; m_ = Float64[]; n_ = Int[]; a_ = Int[]; r = zeros(length(u))
            for t in 1:T; lim = li[1].lim[9:8+nb, t]; G = zeros(s + 1, s + 1); for j in 1:nb; G .+= pb[lim[j]] / mu[lim[j]]^2 .* (b[j, :] * b[j, :]'); end; ds = zeros(s); vs = zeros(s); for x in 1:s; B = H.stores[I[x]].boxes[1]; G[x+1, x+1] += B.gu^2 / mu[B.up[t]]^2 + B.gl^2 / mu[B.lo[t]]^2; for a in (B.up[t], B.lo[t]); r[a] = k * draw(c1, q1) / u[a]; end; ds[x], vs[x] = BR.estimate(H, B, r, t); end
                C = inv(Symmetric(G)); da = [del * max(1, sqrt(dot(b[j, :], C, b[j, :])) / mu[lim[j]]) for j in 1:nb]; est = zeros(nb); named = Int[]
                for j in randperm(nb); imp = any(named) do j0; e = est[j0]; va = (H.rel * est[j0])^2; for x in 1:s; db = b[j, x+1] - b[j0, x+1]; e += db * ds[x]; va += db^2 * vs[x]; end; e > z * sqrt(va); end; imp && continue; est[j] = u[lim[j]] / draw(c2, q2) / H.i1; push!(named, j); end
                D = zeros(s + 1, s + 1); near = 0; for j in named; if u[lim[j]] >= da[j] * mu[lim[j]]; D .+= (b[j, :] * b[j, :]') ./ u[lim[j]]^2; else near += 1; end; end; push!(m_, del^2 * maximum(real, eigvals(C * D))); push!(n_, near); push!(a_, count(j -> u[lim[j]] < da[j] * mu[lim[j]], 1:nb)); end
            lock(lk) do; append!(Ms, m_); append!(nn, n_); append!(al, a_); end; end
    end; close(io); @printf("kinks, theorem: %d draws; M of the branches really named: median %.3f, 99 %% %.2f, 99.9 %% %.2f, largest %.2f | near branches: 99 %% %d, largest %d; really named among them: 99 %% %d, 99.9 %% %d, largest %d\n", length(Ms), median(Ms), quantile(Ms, 0.99), quantile(Ms, 0.999), maximum(Ms), round(Int, quantile(al, 0.99)), maximum(al), round(Int, quantile(nn, 0.99)), round(Int, quantile(nn, 0.999)), maximum(nn))
end
"""root of the share of draws in which a branch limit of a node's kink is named (par. 31.13): random order; branch j is left out if one named before, j0, implies it: est_j = est_j0 + sum (b_j - b_j0) change_i, z standard deviations"""
function kinks(d, R, P, f, ks, At, mu; k=32, kw=50, z=5.0, ns=24)
    s = read(joinpath(@__DIR__, "..", "..", "barrier", "src", "thin.jl"), String); i = findfirst("function Thin(pl::Plan", s)[1]; j = findnext("\nend", s, i)[end]; Base.include_string(BR, replace(s[i:j], "pl::Plan" => "pl"))
    return Base.invokelatest(kinks_, d, R, P, f, ks, At, mu, k, kw, z, ns)
end
function kinks_(d, R, P, f, ks, At, mu, k, kw, z, ns)
    H = BR.Thin((; a0=P.a0), R.sys.lines; z, k, kw); q1, w1 = BR.law(k; keep=1); c1 = cumsum(w1); q2, w2 = BR.law(kw; keep=1); c2 = cumsum(w2); draw(c, q) = q[min(searchsortedfirst(c, rand()), length(q))]; n, m = BR.ncoord(P), BR.nlimit(P); T = d.T
    nodes = Dict{Int,Vector{Int}}(); for (i, s) in enumerate(R.sys.lines); length(s.dump) > 1 && push!(get!(nodes, s.node, Int[]), i); end; L = collect(values(nodes)); cn = zeros(m); io = open(f); v = Vector{Float32}(undef, n); err = 0.0; size_ = 0; tot = 0.0
    for q in unique(round.(Int, range(first(ks), last(ks), ns))); seek(io, 4n * (q - 1)); read!(io, v); u = max.(P.a0 .+ At' * Float64.(v), 1e-9)
        Threads.@threads for I in L; r = zeros(m); lim = R.sys.lines[I[1]].lim; nb = length(R.sys.lines[I[1]].dump); for t in 1:T; ds = zeros(length(I)); vs = zeros(length(I)); for (x, i) in enumerate(I); B = H.stores[i].boxes[1]; for a in (B.up[t], B.lo[t]); r[a] = k * draw(c1, q1) / u[a]; end; ds[x], vs[x] = BR.estimate(H, B, r, t); end
            o = randperm(nb); named = Int[]; est = zeros(nb); for j in o; imp = any(named) do j0; e = est[j0]; va = (H.rel * est[j0])^2; for (x, i) in enumerate(I); db = R.sys.lines[i].dump[j] - R.sys.lines[i].dump[j0]; e += db * ds[x]; va += db^2 * vs[x]; end; e > z * sqrt(va); end
                imp && continue; a = lim[8+j, t]; est[j] = u[a] / draw(c2, q2) / H.i1; push!(named, j); cn[a] += 1; end; end; end
        size_ += 1
    end; close(io); I = L[argmax(length.(L))]; W = ones(m); at = [R.sys.lines[I[1]].lim[8+j, t] for I in L for t in 1:T for j in 1:length(R.sys.lines[I[1]].dump)]; W[at] .= sqrt.(cn[at] ./ size_); per = [sum(cn[R.sys.lines[I[1]].lim[8+j, t]] for t in 1:T, j in 1:length(R.sys.lines[I[1]].dump)) / size_ / T for I in L]
    @printf("kinks: %d nodes, branches per node %d to %d; named per node and step: mean %.2f, node with most %.2f\n", length(L), minimum(length(R.sys.lines[I[1]].dump) for I in L), maximum(length(R.sys.lines[I[1]].dump) for I in L), mean(per), maximum(per)); "km=1" in ARGS && kink_theorem(R, P, L, H, W .^ 2, mu, At, c1, q1, c2, q2, k, kw, z); return W
end
"largest possible change of the level of a store in one step (its box, as in thin.jl), over the year"
change(P, s) = (gu = isempty(s.dump) ? s.eout : 1 / s.ein; maximum(max(abs(P.a0[s.lim[5, t]] / gu), abs(P.a0[s.lim[6, t]] / s.eout)) for t in axes(s.lim, 2)))
function top(X; its=80); v = normalize!(randn(Float32, size(X, 1))); l = 0f0; for _ in 1:its; w = X * (X' * v); l = norm(w); v = w ./ l; end; return l / size(X, 2), v; end
function main(fp, files, skip, weights)
    d = deserialize(fp); R = BR.real_system(d; burn=false); P = R.sys.P; n, m = BR.ncoord(P), BR.nlimit(P); T = d.T; ms = m ÷ T; At = SparseMatrixCSC(P.A'); kind = String.(R.sys.kind[1:ms])
    bands = [r for r in (0:2, 3:8, 9:26, 27:3:80, 81:12:364) if last(r) < T]; fr = reduce(vcat, collect.(bands)); C = Float32[sqrt((j == 0 ? 1 : 2) / T) * cos(pi * j * (t - 0.5) / T) for t in 1:T, j in fr]
    Ks = [filesize(f) ÷ 4n for f in files]; ks = [ceil(Int, 0.2K)+1:skip:K for K in Ks]; xm = zeros(n); v = Vector{Float32}(undef, n); each(g) = for (f, r) in zip(files, ks); open(f) do io; for k in r; seek(io, 4n * (k - 1)); read!(io, v); g(v); end; end; end
    each(v -> xm .+= v); K = sum(length, ks); xm ./= K; mu = P.a0 .+ At' * xm; w = Float32.(ifelse.(mu .> 1e-9, 1 ./ max.(mu, 1e-9), 0)); weights >= 1 && for (i, s) in enumerate(R.sys.lines), t in 1:T; lo, up = s.lim[1, t], s.lim[2, t]; e = change(P, s); for a in (lo, up); w[a] *= sqrt(min(1, e / mu[a])); end; end; pb = filter(startswith("pbar="), ARGS); isempty(pb) || (w .*= Float32.(sqrt.(sum(deserialize(pb[1][6:end]).w) ./ 2))); weights == 2 && (w .*= kinks(d, R, P, files[1], ks[1], At, mu)); Z = Array{Float32}(undef, ms, size(C, 2), K); k = 0; AT = [At[:, (t-1)*ms+1:t*ms] for t in 1:T]; Y = Matrix{Float32}(undef, ms, T); tr = 0.0
    each() do v
        x = v .- xm; Threads.@threads for t in 1:T; Y[:, t] = (AT[t]' * x) .* view(w, (t-1)*ms+1:t*ms); end; k += 1; Z[:, :, k] = Y * C; tr += sum(abs2, Y)
    end
    KA = length(ks[1]); for r in (1:KA, KA+1:K); Z[:, :, r] .-= mean(@view(Z[:, :, r]); dims=3); end
    @printf("%d nodes, %d steps, %d limits per step, states %d and %d; mean variance of a relative room %.2f; per band: judged (one run alone)\n", d.N, T, ms, KA, K - KA, tr / K / m)
    if "steps=1" in ARGS; X = Matrix{Float32}(undef, n, K); k = 0; each() do v; k += 1; X[:, k] = v .- xm; end; J = zeros(T); O = zeros(T); who = fill("", T)
        Threads.@threads for t in 1:T; y = Float32.(AT[t]' * X) .* view(w, (t-1)*ms+1:t*ms); A = y[:, 1:KA] .- mean(y[:, 1:KA]; dims=2); B = y[:, KA+1:K] .- mean(y[:, KA+1:K]; dims=2); (la, va), (lb, vb) = top(A), top(B); J[t] = (sum(abs2, B' * va) / size(B, 2) + sum(abs2, A' * vb) / size(A, 2)) / 2; O[t] = (la + lb) / 2; who[t] = kind[argmax(abs.(va))]; end
        o = sortperm(J; rev=true); @printf("single steps: judged, largest %.1f (step %d, %s; one run %.1f), next %.1f %.1f %.1f, median %.1f; one run alone, largest %.1f\n", J[o[1]], o[1], who[o[1]], O[o[1]], J[o[2]], J[o[3]], J[o[4]], median(J), maximum(O)); end
    for (name, on) in ("all" => trues(ms), "no reservoir levels" => .!startswith.(kind, "level_hydro"), "no levels" => .!startswith.(kind, "level_"), "only levels, no reservoirs" => startswith.(kind, "level_") .& .!startswith.(kind, "level_hydro")); o = findall(on); print(rpad(name, 28))
        for b in bands; f = findall(in(b), fr); A = reshape(Z[o, f, 1:KA], length(o), :); B = reshape(Z[o, f, KA+1:K], length(o), :); (la, va), (lb, vb) = top(A), top(B); j = (sum(abs2, B' * va) / size(B, 2) + sum(abs2, A' * vb) / size(A, 2)) / 2
            sh = Dict{String,Float64}(); for (i, z) in enumerate(va); q = kind[o[i]]; sh[q] = get(sh, q, 0.0) + z^2; end; z = argmax(sh); @printf("| %d-%d: %.1f (%.1f) %s %.2f, one %.2f ", first(b), last(b), j, (la + lb) / 2, z, sh[z], maximum(abs2, va)); end; println()
    end
end
opt(k, v) = (z = filter(startswith(k * "="), ARGS); isempty(z) ? v : parse(typeof(v), split(z[1], "=")[2]))
main(ARGS[1], ARGS[2:3], opt("skip", 1), opt("weights", 0))
