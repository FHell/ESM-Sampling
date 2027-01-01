# Free capacities without cost and ceiling whose size in the file's optimum is a fixed multiple of a partner's (the link that runs the other way between the same two buses): tied in the solve, though the file does not say so.
# K = K_partner / efficiency (what the partner brings in must be able to leave again) or K = K_partner, if it holds for ALL links of that carrier; the others are printed.       usage: julia sectors/scripts/ties.jl FILE OUT.txt [share=1]     lines: capacity<TAB>partner<TAB>factor
# share=1: links with a single partner that were not tied get its size all the same. For a study of places: otherwise goods flow back where no pipe is built.
using HDF5
const SHARE = "share=1" in ARGS
h5open(ARGS[1]) do h
    s(k) = String.(read(h["links_" * k])); n, c, b0, b1 = s("i"), s("carrier"), s("bus0"), s("bus1"); o, e, free = read(h["links_p_nom_opt"]), read(h["links_efficiency"]), read(h["links_p_nom_extendable"]) .!= 0; cost = haskey(h, "links_capital_cost") ? read(h["links_capital_cost"]) : zeros(length(n)); top = haskey(h, "links_p_nom_max") ? read(h["links_p_nom_max"]) : fill(Inf, length(n))
    at = Dict{Tuple{String,String},Vector{Int}}(); for i in eachindex(n); push!(get!(at, (b0[i], b1[i]), Int[]), i); end; loose = [i for i in eachindex(n) if free[i] && cost[i] == 0 && top[i] == Inf]; out = String[]
    for k in sort!(unique(c[loose])); I = [i for i in loose if c[i] == k]; P = [filter(j -> free[j] && (cost[j] > 0 || top[j] < Inf), get(at, (b1[i], b0[i]), Int[])) for i in I]; all(p -> length(p) == 1, P) || (println(k, ": no single partner"); continue); P = only.(P)
        rule = findfirst(f -> all(abs(o[i] - o[j] / f(i)) <= 1e-6max(o[i], 1.0) for (i, j) in zip(I, P)), (i -> e[i], i -> 1.0)); if rule === nothing; println(k, ": not tied to its partner", SHARE ? ", now given its size" : ""); SHARE || continue; rule = 2; end; println(k, ": tied to ", c[P[1]], rule == 1 ? " by its efficiency" : ", same size")
        append!(out, ["$(n[i])\t$(n[j])\t$(rule == 1 ? 1 / e[i] : 1.0)" for (i, j) in zip(I, P)]); end
    write(ARGS[2], join(out, "\n") * "\n")
end
