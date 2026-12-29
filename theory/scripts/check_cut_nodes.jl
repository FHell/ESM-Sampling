# Do the slow directions of the hourly full grid sit at nodes whose stores the preconditioner's blocks cut apart (33 §33.21)? Two stores of one node always see the same price, so a swap between them is as soft as it can be.
#   julia --project=. theory/scripts/check_cut_nodes.jl STATE.jls       STATE: from barrier/gpu/scripts/slow.jl
# A direction's swap inside nodes: 2 min(x, rest) summed over the nodes, x the share of the largest block at the node, rest that of all others there. By chance: the same with the shares given to random stores of the same kind.
using Serialization, Printf, Statistics, Random
d = deserialize(ARGS[1]); ns = length(d.stores); n = [count(==(b), d.block) for b in 1:maximum(d.block)]; at = Dict(v => findall(==(v), d.node) for v in unique(d.node))
several = [v for (v, I) in at if count(q -> n[d.block[q]] > 1, I) > 1]; cut = [v for v in several if length(unique(d.block[q] for q in at[v] if n[d.block[q]] > 1)) > 1]
@printf("%d nodes with stores; %d with two or more stores in blocks of several, of these %d cut between blocks (%d stores)\n", length(at), length(several), length(cut), sum(v -> count(q -> n[d.block[q]] > 1, at[v]), cut; init=0))
function inside(p); s = 0.0; for (_, I) in at; g = Dict{Int,Float64}(); for q in I; g[d.block[q]] = get(g, d.block[q], 0.0) + p[q]; end; t = sum(values(g)); m = maximum(values(g)); s += 2min(m, t - m); end; return s; end
incut(p) = sum(sum(p[q] for q in at[v] if n[d.block[q]] > 1) for v in cut; init=0.0)
shuffled(p) = (x = copy(p); for k in unique(d.kind); I = findall(==(k), d.kind); x[I] = p[shuffle(I)]; end; x)
Random.seed!(1); @printf("%-16s draw | all: weight 1/value, in cut nodes, swap inside nodes, by chance | the ten smallest: swap inside nodes, each\n", "arm")
for r in d.results
    J = findall(==(0), r.of); w = 1 ./ r.values[J]; w ./= sum(w); P = [r.portraits[j].p for j in J]
    @printf("%-16s %d | %.2f, %.2f, %.2f | %s\n", r.arm, r.draw, sum(w .* incut.(P)), sum(w .* inside.(P)), sum(w .* inside.(shuffled.(P))), join((@sprintf("%.2f", inside(p)) for p in P[1:min(10, end)]), " "))
end
