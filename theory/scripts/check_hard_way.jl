# Where a way to the next centre is held up: V of Theorem 123 by time step after every Newton step, the worst limit, the worst price sums. 34 §34.8.
#   julia --project=. -t 8 theory/scripts/check_hard_way.jl DATA.jls RECORD.jls FACTOR WAY 1
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Printf, Statistics, LinearAlgebra, SparseArrays; const BR = Barrier; BLAS.set_num_threads(1); include(joinpath(@__DIR__, "curve.jl"))
q = deserialize(ARGS[2]); d = deserialize(ARGS[1]); d = merge(d, (; beta=parse(Float64, ARGS[3]) .* d.beta)); first_, count_ = parse.(Int, ARGS[4:5]); first_ == 0 && (first_ = q.state.step + 2 - count_); c0 = max.(q.state.kap, 2e-3); F = BR.free_dispatch(d, c0); pl0 = BR.LocalPlan(F.R.sys, BR.weigh(F.R.sys, "zero")).pl; x0 = similar(q.state.x); x0[pl0.S.perm] .= q.state.x
L = BR.LongSteps(F, c0, x0; r=q.set.r, eps=q.set.eps, gamma=q.set.gamma, relax=q.set.relax, calm=q.set.calm, stop=0.1, acc=5e-2, w=q.law.w, region=q.blocks); BR.restore!(L, q.state); V = L.V; pl = L.G.C.pl; m = length(L.u); D = q.widths[end][2]; one_ = ones(m); kind = F.R.sys.kind
at!(c) = (z = BR.constants!(copy(L.F.a00), L.F, c); pl.P.a0 .= z; pl.a0 .= z[pl.lperm]); byrow(p) = (z = zeros(m); z[pl.lperm] .= p; z); sums(p, c) = BR.price_sums(L.F, byrow(p), c; L.big, L.small)[1]; g = q.set.r .* D
"(as in check_local_start.jl) the pairs of limits (a, b, rho) with A_b = -A_a / rho where a capacity moves a constant, and that capacity"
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

T_ = d.T; ms = m ÷ T_; A = F.R.sys.P.A; tof(a) = (a - 1) ÷ ms + 1; println("rows per step ", ms, ", same kinds in all steps: ", all(kind[a] == kind[mod1(a, ms)] for a in 1:m))
function way(c, x, u, p); at!(c); empty!(V.its); Z = Vector{Float64}[]; Y = Vector{Float64}[]; r = curve(V, one_, x, u, p; tol=0.1, dual=0.01, most=80, even=-0.3, guard=0.25, watch=(i, s, p, off, b) -> (push!(Z, copy(s)); push!(Y, sums(p, c)); nothing)); return (; r..., Z, Y); end
y1 = way(q.kap[:, first_-1], copy(L.x), copy(L.u), copy(L.p)); println("there ", y1.ok); r = way(q.kap[:, first_], y1.x, y1.u, y1.p); u = byrow(r.u); println("steps ", r.steps); e1 = zeros(m)
unit(k) = first(split(String(k), "_"))
for (i, z) in enumerate(r.Z)
    h = byrow(z) ./ u; e = h .+ 1 ./ h .- 2; Vt = zeros(T_); for a in 1:m; Vt[tof(a)] += e[a]; end; o = sortperm(Vt; rev=true); cs = cumsum(Vt[o]) ./ sum(Vt); k = argmax(e); err = g .* (r.Y[i] .- r.Y[end]); w_ = sortperm(abs.(err); rev=true)[1:3]
    @printf("%2d: V %.3g in %d steps 90 %%, %d steps 99 %%; worst steps %s; worst limit %s step %d: s %.3g, at the end %.3g (prices %.3g, %.3g) | sums off %.3f, worst %s\n", i, sum(e), findfirst(>(0.9), cs), findfirst(>(0.99), cs), join(o[1:5], " "), kind[k], tof(k), byrow(z)[k], u[k], 1 / byrow(z)[k] / d.beta / d.dt, 1 / u[k] / d.beta / d.dt, sqrt(mean(abs2, err)), join([@sprintf("%s@%d %.2f (%.3g MW)", F.caps[j].carrier, F.caps[j].node, err[j], q.kap[j, first_]) for j in w_], ", ")); 
end
