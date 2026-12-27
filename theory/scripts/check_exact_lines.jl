# 31 §31.39: an exact test of the law of a chain, state by state. Along one coordinate the conditional law is known: density e^{-r t} on the interval that the rooms leave. For a set of coordinates that share no limit these laws are independent given all the rest,
# so the ranks z (uniform) summed over the set, (z - 1/2) sqrt(12) / sqrt(number), have mean 0 and variance exactly 1 in EVERY state of the right law, whatever is correlated otherwise. Same for the exponential score -log(1 - z) - 1 (z counted from the cheap end).
#   julia --project=. -t 16 theory/scripts/check_exact_lines.jl PROBLEM.jls STATES.f32 [STATES.f32 ...]
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Statistics, LinearAlgebra, Printf, SparseArrays, Random; const BR = Barrier
acf(x, l) = (y = x .- mean(x); sum(@view(y[1:end-l]) .* @view(y[l+1:end])) / sum(abs2, y))
"rank of 0 in the density e^{-r t} on [-a, b], counted from the cheap end"
rank0(a, b, r) = (r < 0 && ((a, b, r) = (b, a, -r)); q = r * (a + b); q < 1e-9 ? a / (a + b) : expm1(-r * a) / expm1(-q))
function main(fp, runs)
    d = deserialize(fp); R = BR.real_system(d; burn=false); P = BR.weigh(R.sys, "zero"); n, m = BR.ncoord(P), BR.nlimit(P); T = d.T; ms = m ÷ T; At = SparseMatrixCSC(P.A'); A = P.A; kind = String.(R.sys.kind[1:ms]); all(iszero, P.b) || error("exponents")
    lab = fill("", n); for (nm, z) in pairs(R.idx); z isa AbstractArray || continue; for j in z; j isa Integer && j > 0 && (lab[j] = String(nm)); end; end
    for j in 1:n; lab[j] in ("unit", "lev", "ch", "") || continue; k = [kind[mod1(A.rowval[p], ms)] for p in A.colptr[j]:A.colptr[j+1]-1]; k = filter(q -> !startswith(q, "dump") && q != "line" && !(lab[j] in ("lev", "ch") && !startswith(q, "level") && !startswith(q, "charge")), k); lab[j] = lab[j] * ":" * (isempty(k) ? "?" : replace(first(k), r"_(lo|hi)$" => "")); end
    sets = Pair{String,Vector{Int}}[]; for nm in sort(unique(lab)); used = falses(m); s = Int[]; J = shuffle(Xoshiro(1), findall(==(nm), lab)); for j in J; r = A.colptr[j]:A.colptr[j+1]-1; isempty(r) && continue; any(p -> used[A.rowval[p]], r) && continue; for p in r; used[A.rowval[p]] = true; end; push!(s, j); end; push!(sets, "$nm" => s); end
    v = Vector{Float32}(undef, n); bc = P.beta .* P.c
    for fs in runs; K = filesize(fs) ÷ 4n; k0 = K ÷ 5 + 1; G = length(sets); U = zeros(G, K); E = zeros(G, K); bad = zeros(G); u = zeros(m)
        open(fs) do io; for k in 1:K; seek(io, 4n * (k - 1)); read!(io, v); x = Float64.(v); Threads.@threads for a in 1:m; q = P.a0[a]; for p in At.colptr[a]:At.colptr[a+1]-1; q += At.nzval[p] * x[At.rowval[p]]; end; u[a] = q; end
            Threads.@threads for g in 1:G; su = se = 0.0; for j in sets[g].second; lo = hi = Inf; for p in A.colptr[j]:A.colptr[j+1]-1; w = A.nzval[p]; q = max(u[A.rowval[p]], 0.0) / abs(w); w > 0 ? (lo = min(lo, q)) : (hi = min(hi, q)); end
                (lo + hi > 0) || (k >= k0 && (bad[g] += 1); continue); z = isinf(lo) ? 1 - exp(-abs(bc[j]) * hi) : isinf(hi) ? 1 - exp(-abs(bc[j]) * lo) : rank0(lo, hi, bc[j]); z = clamp(z, 1e-12, 1 - 1e-12); su += (z - 0.5) * sqrt(12); se += -log(1 - z) - 1; end; c = sqrt(length(sets[g].second)); U[g, k] = su / c; E[g, k] = se / c; end; end; end
        println("\n", basename(fs), ": ", K - k0 + 1, " states after the start"); @printf("%-18s %9s | %-40s | %-40s | %s\n", "coordinate", "number", "ranks: mean, variance (1), memory, first", "exp. scores: mean, variance (1), memory", "ten parts of the scores")
        for g in 1:G; f(q) = (z = q[k0:end]; tau = 1 + 2sum(max(acf(z, l), 0) for l in 1:30); (mean(z), var(z), tau, q[1])); a, b = f(U[g, :]), f(E[g, :]); L = K - k0 + 1; @printf("%-18s %9d | %7.2f %7.2f %6.1f %7.1f  %9.0e | %7.2f %7.2f %6.1f            | %s\n", sets[g].first, length(sets[g].second), a..., bad[g] / L / length(sets[g].second), b[1:3]..., join([@sprintf("%5.1f", mean(E[g, k0-1+(i-1)*L÷10+1:k0-1+i*L÷10])) for i in 1:10])); end; flush(stdout); end
end
main(ARGS[1], ARGS[2:end])
