# theory/43 §43.5 (k): in a kept state of sectors/scripts/centre.jl, which limits have products distance x price far above or below the mean. Reads only.
#   julia theory/scripts/who_is_far.jl NETWORK.nc TIES.txt steps=1:2920 STATE [STATE ...]
using SparseArrays, LinearAlgebra, Printf, Serialization, Statistics
const S = joinpath(@__DIR__, "..", "..", "sectors", "src"); include(joinpath(S, "network.jl")); using .SectorNetwork; include(joinpath(S, "centre.jl")); using .Centres
r = parse.(Int, split(split(ARGS[3], "=")[2], ":")); tied = [(String(a), String(b), parse(Float64, x)) for (a, b, x) in split.(readlines(ARGS[2]), '\t')]
n, _ = ways_out(part_of(read_network(ARGS[1]; tied), collect(r[1]:r[end])), 30000.0); p = Centres.assemble(n); G = sparse(p.G'); T, nu, ns = n.T, length(n.unit), length(n.level); println("assembled: ", size(G)); flush(stdout)
short(s) = replace(String(s), r"^[A-Z]{2}[0-9]* ?[0-9]* ?" => "")
# kind of every limit: 1 flow, 2 level, 3 capacity, 4 over the year; its unit or level or capacity; floor or ceiling; by capacity or by a number
function kind(i); q = nzrange(G, i); length(q) > 6 && return ("limit over the year", i, 0); js = @view rowvals(G)[q]; j = js[1]; side = nonzeros(G)[q[1]] > 0 ? "floor" : "ceiling"; cap = any(>((nu + ns) * T), js) ? " by capacity" : ""
    j <= nu * T ? (u = mod1(j, nu); ("flow $(n.unit[u].part) $(n.unit[u].carrier) $side$cap", u, (j - 1) ÷ nu + 1)) : j <= (nu + ns) * T ? (l = j - nu * T; s = mod1(l, ns); ("level $(n.level[s].carrier) $side$cap", nu + s, (l - 1) ÷ ns + 1)) : (k = j - (nu + ns) * T; ("capacity $(n.caps[k].part) $(n.caps[k].carrier) $side", nu + ns + k, 0)); end
where(u) = u <= nu ? n.unit[u].name : u <= nu + ns ? n.level[u-nu].name : u <= nu + ns + length(n.caps) ? n.caps[u-nu-ns].name : "-"
for f in ARGS[4:end]
    q = deserialize(f); m = length(q.s); m == size(G, 2) || (println("$f: another program"); continue); P = q.s .* q.z; mu = mean(P); P ./= mu; println("\n== $f: step $(q.it), distance x price $mu"); @printf("share of all products in those above 10, 100, 1000 times the mean: %.2f %.2f %.2f; their number %d %d %d; below 0.1, 0.01, 0.001: %d %d %d\n", (sum(P[P.>x]) / m for x in (10, 100, 1000))..., (count(>(x), P) for x in (10, 100, 1000))..., (count(<(x), P) for x in (0.1, 0.01, 0.001))...)
    for (title, sel) in (("above 30 times the mean", findall(>(30), P)), ("below 0.03 of the mean", findall(<(0.03), P)))
        d = Dict{String,Vector{Int}}(); for i in sel; push!(get!(d, kind(i)[1], Int[]), i); end; println(title, ": ", length(sel))
        for (k, v) in first(sort(collect(d); by=x -> -(title[1] == 'a' ? sum(P[x[2]]) : Float64(length(x[2])))), 12); us = Dict{Int,Int}(); for i in v; u = kind(i)[2]; us[u] = get(us, u, 0) + 1; end; top = first(sort(collect(us); by=x -> -x[2]), 2)
            @printf("  %8d  %-60s middle %.1e, extreme %.1e; %d units, most: %s\n", length(v), k, median(P[v]), title[1] == 'a' ? maximum(P[v]) : minimum(P[v]), length(us), join(("$(where(a)) ($b)" for (a, b) in top), ", ")); end; end
    flush(stdout); q = nothing; GC.gc(); end
