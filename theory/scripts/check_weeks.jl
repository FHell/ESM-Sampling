# 36: the year cut into blocks (weeks). Which of them change the force of the capacities from step to step, and which are settled early on the way to the centre?
#   julia --project=. -t 32 theory/scripts/check_weeks.jl DATA.jls RECORD.jls FACTOR FIRST COUNT ZONES BLOCKS
# Along the recorded capacities of the steps FIRST, ...: the centre of each; the force of every capacity split by blocks (the prices of its limits in each). In widths, as check_early_end.jl.
# (A) in how many blocks does the rent of a kind arise (80 %)? (B) after 1, 2, 5 steps: error of the force if only m blocks are computed anew and the others keep their old part; the m blocks with the largest change (best), or those with the largest change over the step before (known beforehand).
# (D) the direction in which the recorded force (in widths, second half of the record) is stiffest: which blocks make the change of the force along it?
# (C) after how many Newton steps does the part of a block stay within 0.01 widths (root mean square) of its end?
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Printf, Statistics, LinearAlgebra, SparseArrays; const BR = Barrier; BLAS.set_num_threads(1); include(joinpath(@__DIR__, "curve.jl"));
q = deserialize(ARGS[2]); d = deserialize(ARGS[1]); d = merge(d, (; beta=parse(Float64, ARGS[3]) .* d.beta)); first_, count_ = parse.(Int, ARGS[4:5]); ZONES, NB = parse.(Int, ARGS[6:7]); c0 = max.(q.state.kap, 2e-3); F = BR.free_dispatch(d, c0); pl0 = BR.LocalPlan(F.R.sys, BR.weigh(F.R.sys, "zero")).pl; x0 = similar(q.state.x); x0[pl0.S.perm] .= q.state.x
L = BR.LongSteps(F, c0, x0; r=q.set.r, eps=q.set.eps, gamma=q.set.gamma, relax=q.set.relax, calm=q.set.calm, stop=0.1, acc=5e-2, w=q.law.w, region=q.blocks); BR.restore!(L, q.state); V = L.V; pl = L.G.C.pl; m = length(L.u); D = q.widths[end][2]; one_ = ones(m)
at!(c) = (z = BR.constants!(copy(L.F.a00), L.F, c); pl.P.a0 .= z; pl.a0 .= z[pl.lperm]); byrow(p) = (z = zeros(m); z[pl.lperm] .= p; z); W_ = haskey(q.law, :wall) ? q.law.wall : q.law.w
ZONES > 0 && (V.K = BR.Cheap(V.C, F.R.sys, 4; zones=ZONES, dense=48, split=true, few=16, sums=true, zsums=true, forces=true)); car = [z.carrier for z in q.caps]; kinds = unique(car); n = length(car)
function blocks(p, c)      # price_sums, by blocks
    lam = byrow(p); G = zeros(n, NB)
    Threads.@threads for j in 1:n; for (A, h) in F.parts[j], t in eachindex(h); v = 0.0; for b in axes(A, 1); v += lam[A[b, t]]; end; top = max(L.big, L.small / (c[j] * h[t])); G[j, (t-1)*NB÷length(h)+1] += h[t] * clamp(v, -top, top); end; end; return G
end
size_(e) = (sqrt(mean(abs2, e)), maximum(abs, e), maximum(abs(sum(e[car.==k])) / sqrt(count(==(k), car)) for k in kinds)); show_(z) = @sprintf("%.3f %.2f %.2f", z...)
function way(c, y); at!(c); empty!(V.its); f = q.set.r .* D .* -expm1.(-c ./ W_); S = Matrix{Float64}[]; r = curve(V, one_, y.x, y.s, y.p; tol=0.1, dual=0.01, most=80, even=-0.3, guard=0.25, watch=(i, s, p, off, b) -> (push!(S, blocks(p, c)); nothing)); return (; r..., S, f, its=sum(V.its)); end
t0 = time(); y = way(q.kap[:, first_-1], (; L.x, s=L.u, L.p)); @printf("%d capacities, %d blocks; start there: %s, %.0f s\n", n, NB, y.ok, time() - t0); G = [y.S[end] .* y.f]; steps = [Int[]]
s_ = BR.price_sums(F, byrow(y.p), q.kap[:, first_-1]; L.big, L.small)[1]; @printf("the blocks add up to the force: largest difference %.1e\n", maximum(abs, vec(sum(y.S[end]; dims=2)) .- s_) / maximum(abs, s_))
for k in kinds; g = sort(vec(sum(max.(y.S[end][car.==k, :], 0) .* q.kap[car.==k, first_-1]; dims=1)); rev=true); println("  rent of $k: 50 % in $(findfirst(>=(0.5sum(g)), cumsum(g))) blocks, 80 % in $(findfirst(>=(0.8sum(g)), cumsum(g))), 95 % in $(findfirst(>=(0.95sum(g)), cumsum(g)))"); end; flush(stdout)
for j in first_:first_+count_-1
    r = way(q.kap[:, j], y); r.ok || (println("way $j not there"); break); push!(G, r.S[end] .* r.f); e = [sqrt(mean(abs2, (r.S[i][:, b] .- r.S[end][:, b]) .* r.f)) for i in eachindex(r.S), b in 1:NB]; a = [something(findlast(>(0.01), e[:, b]), 0) + 1 for b in 1:NB]; global y = r
    @printf("way %d: %d Newton steps, %d iterations, %.0f s; blocks settled after steps (min, 25 %%, median, 75 %%, max): %s, mean %.1f\n", j, r.steps, r.its, time() - t0, string(Int.(round.(quantile(a, [0, 0.25, 0.5, 0.75, 1])))), mean(a)); flush(stdout)
end
top(z, m) = partialsortperm(z, 1:m; rev=true); norm_(E) = vec(sum(abs2, E; dims=1))
for h in (1, 2, 5); h + 1 < length(G) || continue; println("after $h steps; force error: root mean square, largest, along a kind"); 
    for m_ in unique(round.(Int, NB .* (0, 0.06, 0.1, 0.2, 0.4))); B, K = NTuple{3,Float64}[], NTuple{3,Float64}[]
        for j in 2:length(G)-h; E = G[j+h] .- G[j]; b = trues(NB); b[top(norm_(E), m_)] .= false; push!(B, size_(vec(sum(E[:, b]; dims=2)))); b = trues(NB); b[top(norm_(G[j] .- G[j-1]), m_)] .= false; push!(K, size_(vec(sum(E[:, b]; dims=2)))); end
        mean_(X) = Tuple(mean(x[i] for x in X) for i in 1:3); println("  $m_ of $NB blocks anew: best ", show_(mean_(B)), " | chosen beforehand ", show_(mean_(K))); end; end
# (D)
half = size(q.force, 2)÷3:size(q.force, 2); Y = q.force[:, half] .* D; Y .-= mean(Y; dims=2); ev = eigen(Symmetric(Y' * Y ./ length(half)), length(half)-1:length(half)); V2 = q.vel[:, half]
for z in 2:-1:1; g = Y * ev.vectors[:, z]; g ./= norm(g); share = [kinds[a] => round(sum(abs2, g[car.==kinds[a]]); digits=2) for a in eachindex(kinds)]; Pj = reduce(hcat, [vec(g' * X) for X in G]); dP = diff(Pj; dims=2); tot = vec(sum(dP; dims=1)); b_ = [dot(dP[b, :], tot) for b in 1:NB] ./ sum(abs2, tot); o = sortperm(b_; rev=true)[1:4]
    @printf("direction %d: frequency %.1f (spread of the recorded force), eps times it %.2f, squared velocity along it %.2f; %s; its change comes from blocks %s, shares %s\n", 3 - z, sqrt(ev.values[z]), q.set.eps * sqrt(ev.values[z]), mean(abs2, g' * V2), string(filter(x -> x[2] > 0.02, share)), string(o), string(round.(b_[o]; digits=2))); end
