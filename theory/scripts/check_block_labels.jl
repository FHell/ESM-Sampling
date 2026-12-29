# Which labels would catch the slow directions of the hourly full grid (33 §33.21)? From the shares per store that barrier/gpu/scripts/slow.jl writes: the share held by the M best single stores, and by the M best whole blocks (stores with a label of their own left out).
#   julia --project=. theory/scripts/check_block_labels.jl STATE.jls [OTHER_STATE.jls]
# Labels are chosen from one draw and judged on another: of the same state, and of the other state if given. Weights 1/value: a direction costs iterations the more the smaller its value. Held is not caught: blocks of 16 stores have labels already (one per zone), and the slow directions live in them all the same. What the numbers show is that the areas last from state to state and the single stores do not.
using Serialization, Printf, Statistics
shares(r) = (j = findall(==(0), r.of); w = 1 ./ r.values[j]; reduce(hcat, [r.portraits[i].p for i in j]) * (w ./ sum(w)))
function held(d, pairs, M)
    n = maximum(d.block); free = trues(length(d.stores)); free[d.alone] .= false; one_, all_, in_ = Float64[], Float64[], Int[]
    for (a, b) in pairs
        s = a .* free; push!(one_, sum(b[sortperm(s; rev=true)[1:M]])); g = zeros(n); for q in eachindex(s); g[d.block[q]] += s[q]; end
        k = Set(sortperm(g; rev=true)[1:M]); hit = [free[q] && d.block[q] in k for q in eachindex(s)]; push!(all_, sum(b[hit])); push!(in_, count(hit))
    end
    return mean(one_), mean(all_), round(Int, mean(in_))
end
d = deserialize(ARGS[1]); e = length(ARGS) > 1 ? deserialize(ARGS[2]) : nothing; e === nothing || (d.block == e.block && d.alone == e.alone) || error("other blocks")
n = [count(==(b), d.block) for b in 1:maximum(d.block)]; @printf("%d stores, %d blocks: %d of one store, %d of 2 to 8, %d larger; labels of single stores %d\n", length(d.stores), length(n), count(==(1), n), count(x -> 2 <= x <= 8, n), count(>(8), n), length(d.alone))
for arm in unique(r.arm for r in d.results)
    S = [shares(r) for r in d.results if r.arm == arm]; O = e === nothing ? [] : [shares(r) for r in e.results if r.arm == arm]
    for (tag, pairs) in (("chosen from the other draw of this state", [(S[1], S[2]), (S[2], S[1])]), ("chosen from the other state", [(o, s) for o in O for s in S])); isempty(pairs) && continue
        @printf("%s, %s; held by the labels there are %.2f; more:%s\n", arm, tag, mean(sum(s[d.alone]) for s in S), join((@sprintf("  %d: single %.2f, blocks %.2f (%d stores)", M, held(d, pairs, M)...) for M in (8, 16, 32, 64)), ";"))
    end
end
