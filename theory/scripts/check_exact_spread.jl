# 31 §31.39: is the spread of a slow sum S = sum u_a / mean u_a (one kind of limit) that of the law? For a field V along the coordinates that vanishes at the walls and L = beta c.V - div V the law has E[L] = 0 and cov(L, S) = E[V.grad S], exactly.
# V_j = lo hi / (lo + hi), lo and hi the ways to the walls along coordinate j. The ratio cov(L, S) / E[V.grad S] is 1 for the law; it is about (spread of the chain / spread of the law) if S swings too widely. Per kind of coordinate and for all; error from ten blocks.
#   julia --project=. -t 16 theory/scripts/check_exact_spread.jl PROBLEM.jls STATES.f32 [STATES.f32 ...] [skip=100: states left out] [kinds=dump_branch,gas_lo]
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Statistics, LinearAlgebra, Printf, SparseArrays; const BR = Barrier
function main(fp, runs, skip, want)
    d = deserialize(fp); R = BR.real_system(d; burn=false); P = BR.weigh(R.sys, "zero"); n, m = BR.ncoord(P), BR.nlimit(P); T = d.T; ms = m ÷ T; At = SparseMatrixCSC(P.A'); A = P.A; kind = String.(R.sys.kind[1:ms]); all(iszero, P.b) || error("exponents")
    lab = fill("rest", n); for (nm, z) in pairs(R.idx); z isa AbstractArray || continue; for j in z; j isa Integer && j > 0 && (lab[j] = String(nm)); end; end
    for j in 1:n; lab[j] in ("unit", "lev") || continue; for p in A.colptr[j]:A.colptr[j+1]-1; k = kind[mod1(A.rowval[p], ms)]; if lab[j] == "unit" ? !startswith(k, "dump") : startswith(k, "level"); lab[j] *= ":" * replace(k, r"_(lo|hi)$" => "", "level_" => ""); break; end; end; end
    fam = sort(unique(lab)); fid = [findfirst(==(l), fam) for l in lab]; G = length(fam); v = Vector{Float32}(undef, n); bc = P.beta .* P.c; H = length(want)
    for fs in runs; K = filesize(fs) ÷ 4n; ks = collect(skip+1:K); h2 = length(ks) ÷ 2; ks = vcat(ks[1:h2-10], ks[h2+11:end]); KA = h2 - 10; X = [zeros(n), zeros(n)]; open(fs) do io; for (c, k) in enumerate(ks); seek(io, 4n * (k - 1)); read!(io, v); X[c <= KA ? 1 : 2] .+= v; end; end; X[1] ./= KA; X[2] ./= length(ks) - KA
        rows = [[a for a in 1:m if kind[mod1(a, ms)] == w] for w in want]; Gh = [zeros(n, H), zeros(n, H)]; for q in 1:2, h in 1:H; mu = P.a0 .+ At' * X[3-q]; w = zeros(m); w[rows[h]] .= 1 ./ max.(mu[rows[h]], 1e-9) ./ sqrt(length(rows[h])); Gh[q][:, h] = A' * w; end   # divisors from the other half (31 §31.39)
        S = zeros(H, length(ks)); L = zeros(G, length(ks)); D = zeros(G, H, length(ks)); u = zeros(m); nt = Threads.nthreads()
        open(fs) do io; for (c, k) in enumerate(ks); seek(io, 4n * (k - 1)); read!(io, v); x = Float64.(v); Threads.@threads for a in 1:m; q = P.a0[a]; for p in At.colptr[a]:At.colptr[a+1]-1; q += At.nzval[p] * x[At.rowval[p]]; end; u[a] = q; end
            half = c <= KA ? 1 : 2; Gs = Gh[half]; for h in 1:H; S[h, c] = dot(@view(Gs[:, h]), x .- X[half]); end
            part = [(zeros(G), zeros(G, H)) for _ in 1:nt]; Threads.@threads :static for w in 1:nt; l, r = part[w]; for j in (n*(w-1))÷nt+1:(n*w)÷nt; lo = hi = Inf; for p in A.colptr[j]:A.colptr[j+1]-1; z = A.nzval[p]; q = max(u[A.rowval[p]], 0.0) / abs(z); z > 0 ? (lo = min(lo, q)) : (hi = min(hi, q)); end
                f, df = isinf(lo) && isinf(hi) ? (0.0, 0.0) : isinf(hi) ? (lo, 1.0) : isinf(lo) ? (hi, -1.0) : lo + hi <= 0 ? (0.0, 0.0) : (lo * hi / (lo + hi), (hi - lo) / (lo + hi)); g = fid[j]; l[g] += bc[j] * f - df; for h in 1:H; r[g, h] += f * Gs[j, h]; end; end; end
            for (l, r) in part; L[:, c] .+= l; D[:, :, c] .+= r; end; end; end
        cnt = [count(==(g), fid) for g in 1:G]; println("\n", basename(fs), ": ", length(ks), " states"); N = length(ks); B = [(N*(b-1))÷10+1:(N*b)÷10 for b in 1:10]
        for h in 1:H; s = S[h, :]; @printf("S over %s: variance %.2f\n%-18s %9s | %-26s | %10s %12s | %s\n", want[h], var(s), "coordinates", "number", "L/sqrt number: mean, var", "cov(L,S)", "E[V.grad S]", "ratio (1 for the law) +- error")
            line(nm, l, r, c) = begin rat(id) = (dot(l[id] .- mean(l[id]), s[id]) / (length(id) - 1)) / mean(r[id]); full = rat(1:N); J = [rat(setdiff(1:N, b)) for b in B]; @printf("%-18s %9d | %10.2f %10.2f      | %10.3g %12.3g | %6.2f +- %.2f\n", nm, c, mean(l) / sqrt(c), var(l) / c, cov(l, s), mean(r), full, sqrt(9 / 10 * sum(abs2, J .- mean(J)))); end
            for g in 1:G; line(fam[g], L[g, :], D[g, h, :], cnt[g]); end; line("all", vec(sum(L; dims=1)), vec(sum(D[:, h, :]; dims=1)), n); end; flush(stdout); end
end
o = filter(a -> occursin("=", a), ARGS); opt(k, v) = (z = filter(startswith(k * "="), o); isempty(z) ? v : String(split(z[1], "=")[2])); f = filter(a -> !occursin("=", a), ARGS)
main(f[1], f[2:end], parse(Int, opt("skip", "100")), String.(split(opt("kinds", "dump_branch,gas_lo"), ",")))
