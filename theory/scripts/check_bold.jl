# The way to the next centre with the bold branch of 34 §34.8 (Proposition 126), from the old distances and from the local start, against today's.
#   julia --project=. -t 8 theory/scripts/check_bold.jl DATA.jls RECORD.jls FACTOR FIRST COUNT
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Printf, Statistics, LinearAlgebra, SparseArrays; const BR = Barrier; BLAS.set_num_threads(1); include(joinpath(@__DIR__, "curve.jl"))
q = deserialize(ARGS[2]); d = deserialize(ARGS[1]); d = merge(d, (; beta=parse(Float64, ARGS[3]) .* d.beta)); first_, count_ = parse.(Int, ARGS[4:5]); first_ == 0 && (first_ = q.state.step + 2 - count_); c0 = max.(q.state.kap, 2e-3); F = BR.free_dispatch(d, c0); pl0 = BR.LocalPlan(F.R.sys, BR.weigh(F.R.sys, "zero")).pl; x0 = similar(q.state.x); x0[pl0.S.perm] .= q.state.x
L = BR.LongSteps(F, c0, x0; r=q.set.r, eps=q.set.eps, gamma=q.set.gamma, relax=q.set.relax, calm=q.set.calm, stop=0.1, acc=5e-2, w=q.law.w, region=q.blocks); BR.restore!(L, q.state); V = L.V; pl = L.G.C.pl; m = length(L.u); D = q.widths[end][2]; one_ = ones(m); kind = F.R.sys.kind
at!(c) = (z = BR.constants!(copy(L.F.a00), L.F, c); pl.P.a0 .= z; pl.a0 .= z[pl.lperm]); byrow(p) = (z = zeros(m); z[pl.lperm] .= p; z); sums(p, c) = BR.price_sums(L.F, byrow(p), c; L.big, L.small)[1]; g = q.set.r .* D
"the pairs of limits (a, b, rho) with A_b = -A_a / rho where a capacity moves a constant, and that capacity"
function pairs_of(F)
    A = F.R.sys.P.A; At = sparse(A'); out = Tuple{Int,Int,Float64,Int}[]; seen = falses(size(A, 1)); row(a) = (r = nzrange(At, a); (@view(At.rowval[r]), @view(At.nzval[r])))
    for j in eachindex(F.parts), (B, _) in F.parts[j]; size(B, 1) == 1 || continue; for a in vec(B); seen[a] && continue; i, v = row(a); for z in nzrange(A, i[1]); b = A.rowval[z]; b == a && continue; k, w = row(b); length(k) == length(i) && k == i || continue; rho = -v[1] / w[1]; rho > 0 && all(abs(v[l] + rho * w[l]) <= 1e-9 * abs(v[l]) for l in eachindex(v)) || continue; push!(out, (a, b, rho, j)); seen[a] = seen[b] = true; break; end; end; end
    return out
end
PR = pairs_of(F); @printf("%d limits, %d capacities, %d pairs moved by a capacity: %s\n", m, length(c0), length(PR), join(unique(string(kind[a], "/", kind[b]) for (a, b, _, _) in PR[1:min(end, 10^6)]), " ")); flush(stdout)
"distances (order of the polytope) at the constants a0 of now, from those of the last centre: net price of the pair as it was"
function local_start(y, old, new)
    s = byrow(y.u); p = byrow(y.p); far = 0.0
    for (a, b, rho, _) in PR
        R = s[a] + rho * s[b] + (new[a] - old[a]) + rho * (new[b] - old[b]); R > 0 || error("a room below 0"); f = (p[a] - p[b] / rho) * R; root = sqrt(f^2 + 4); ta = 2R / (2 + f + root); tb = 2R / (2 - f + root); far = max(far, abs(log(ta / s[a])), abs(log(tb / rho / s[b]))); s[a] = ta; s[b] = tb / rho
    end
    return s[pl.lperm], far
end
function way(c, x, u, p; bold=0.0)
    at!(c); empty!(V.its); S = Vector{Float64}[]; r = curve(V, one_, x, u, p; tol=0.1, dual=0.01, most=60, even=-0.3, guard=0.25, bold, watch=(i, s, p, off, b) -> (push!(S, sums(p, c)); nothing)); return (; r..., its=sum(V.its), S)
end
stand(S) = something(findfirst(i -> i > 1 && (e = g .* (S[i] .- S[i-1]); sqrt(mean(abs2, e)) < 0.02 && maximum(abs, e) < 0.2), eachindex(S)), length(S)); VAR = ((0.0, false), (0.5, false), (0.8, false), (0.9, false), (0.8, true)); NAMES = ("today", "bold beyond 0.5", "0.8", "0.9", "0.8 and local start"); T = [NTuple{3,Int}[] for _ in NAMES]
y1 = way(q.kap[:, first_-1], copy(L.x), copy(L.u), copy(L.p)); println("start there: ", y1.ok); flush(stdout)
for j in first_:first_+count_-1
    global y1; c = q.kap[:, j]; old, new = (BR.constants!(copy(L.F.a00), L.F, k) for k in (q.kap[:, j-1], c)); s1 = local_start(y1, old, new)[1]; r = way(c, y1.x, y1.u, y1.p); r.ok || (println("way $j not there"); break); print("way $j:")
    for (n, (b, l)) in enumerate(VAR); z = n == 1 ? r : way(c, y1.x, l ? s1 : y1.u, l ? 1 ./ s1 : y1.p; bold=b)
        push!(T[n], (z.steps, z.its, stand(z.S))); @printf(" | %s: %d%s, %d its, sums after %d, off %.4f", NAMES[n], z.steps, z.ok ? "" : " NOT THERE", z.its, stand(z.S), sqrt(mean(abs2, g .* (z.S[end] .- r.S[end]))))
    end
    println(); flush(stdout); y1 = r
end
for (n, v) in zip(NAMES, T); @printf("mean, %s: %.1f steps, %.0f iterations, sums stand after %.1f\n", n, mean(getindex.(v, 1)), mean(getindex.(v, 2)), mean(getindex.(v, 3))); end
