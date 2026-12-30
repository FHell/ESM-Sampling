# 36 §36.8: how many lines does a cut through the network hit (halves by the second eigenvector, 35 to 65 % of the nodes on a side, four levels), and where does the stiff gas direction of H113 sit? julia --project=. -t 4 theory/scripts/check_space_cuts.jl, 1 to 2 minutes
using Serialization, LinearAlgebra, Statistics
BLAS.set_num_threads(8); I_ = "/p/projects/coen/esm/campaigns/H58/data/"
function split_(nodes, e)      # halves by the second eigenvector of the graph (every connected part joined weakly)
    n = length(nodes); at = Dict(v => i for (i, v) in enumerate(nodes)); L = fill(-1e-6, n, n); for (a, b) in e; (haskey(at, a) && haskey(at, b)) || continue; L[at[a], at[b]] -= 1; L[at[b], at[a]] -= 1; end
    for i in 1:n; L[i, i] = 0; end; for i in 1:n; L[i, i] = -sum(L[i, :]); end; f = eigen(Symmetric(L), 1:2).vectors[:, 2]; o = sortperm(f); best = (Inf, 0); side = falses(n); cut = 0
    for k in 1:n-1; side[o[k]] = true; k in round(Int, .35n):round(Int, .65n) || continue; c = count(((a, b),) -> haskey(at, a) && haskey(at, b) && side[at[a]] != side[at[b]], e); c < best[1] && (best = (c, k)); end; return nodes[o[1:best[2]]], nodes[o[best[2]+1:end]], best[1]
end
for f in ("free_40_t24.jls", "free_256_t24.jls", "free_all_t24.jls"); d = deserialize(I_ * f); N = size(d.dnet, 3); e = unique([minmax(a, b) for (a, b) in zip([d.bus0; d.lbus0], [d.bus1; d.lbus1])]); parts = [collect(1:N)]; print("$f: $N nodes, $(length(e)) lines, $(length(d.snode)) stores; lines cut: ")
    for lev in 1:4; new = Vector{Int}[]; cs = Int[]; for p in parts; length(p) < 8 && (push!(new, p); continue); a, b, c = split_(p, e); push!(new, a, b); push!(cs, Int(c)); end; parts = new; print("into $(length(parts)): largest cut $(maximum(cs; init=0)), sum of this level $(sum(cs)); "); end; println()
    if N == 1730; global P16 = parts; end
end
x = deserialize("/p/tmp/hellmann/esm/runs/H113/direction.jls"); println("direction file: ", typeof(x), " ", x isa NamedTuple ? keys(x) : ""); q = deserialize("/p/tmp/hellmann/esm/runs/H107/run/K_big.jls"); g = vec(Float64.(x isa NamedTuple ? (haskey(x, :q) ? x.q : first(values(x))) : x)); gas = [c.carrier == "gas" for c in q.caps]
h = sort(g[gas] .^ 2; rev=true); h ./= sum(h); println("gas units $(count(gas)); same sign (weight) $(round(max(sum(abs2, g[gas .& (g .> 0)]), sum(abs2, g[gas .& (g .< 0)])) / sum(abs2, g[gas]); digits=3)); half of the direction in $(findfirst(>=(0.5), cumsum(h))) units, 80 % in $(findfirst(>=(0.8), cumsum(h)))")
node = [c.node for c in q.caps]; println("shares of 16 regions: ", sort([round(sum(abs2, g[gas .& in.(node, Ref(Set(p)))]); digits=3) for p in P16]; rev=true))
