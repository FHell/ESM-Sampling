# 31 §31.39: does the crowding number grow with the grid? Relative rooms u/mean u summed over blocks of nodes x steps, per kind of limit, divided by the root of their number; covariance over the kinds (about 28), averaged over all
# blocks of one size; largest eigenvalue. Blocks of nodes by repeated halving along the slowest wave. One run, two halves: direction from one half, judged on the other, and back; "worst" = the block that is largest in one half, judged on the other.
# The mean rooms that divide a half's rooms come from the OTHER half (a gap of 2 x 10 states between them). Means over the same states make a false mode of the whole grid and year: a state is correlated with its own divisor, by an amount that is the same for all limits and changes with the chain's speed.
# own=1 brings the wrong version back.
#   julia --project=. -t 16 theory/scripts/check_crowding_blocks.jl PROBLEM.jls STATES.f32 [skip=1: every Nth state] [own=0]
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Statistics, LinearAlgebra, Printf, SparseArrays; const BR = Barrier; BLAS.set_num_threads(4)
"order of the nodes by repeated halving along the slowest wave; list of levels, each a list of ranges"
function halving(N, e0, e1)
    A = zeros(N, N); for (i, j) in zip(e0, e1); i == j && continue; A[i, j] = A[j, i] = 1; end; ord = Int[]; leaves = Dict{Int,Vector{UnitRange{Int}}}(); depth = ceil(Int, log2(N))
    wave(I) = (B = A[I, I]; L = Diagonal(vec(sum(B; dims=1))) - B; F = eigen(Symmetric(Matrix(L) + 1e-9 * Diagonal(1.0:length(I)) / length(I)), 2:min(3, length(I))); F.vectors)
    function cut(I, k); a = length(ord) + 1; if length(I) == 1; push!(ord, I[1]); for q in k:depth; push!(get!(leaves, q, []), a:a); end; return; end
        v = wave(I)[:, 1]; o = I[sortperm(v)]; h = length(o) ÷ 2; push!(get!(leaves, k, []), a:a+length(I)-1); cut(o[1:h], k + 1); cut(o[h+1:end], k + 1); end
    cut(collect(1:N), 0); return ord, [leaves[k] for k in 0:depth], wave(collect(1:N))
end
function main(fp, fs, skip, own)
    d = deserialize(fp); R = BR.real_system(d; burn=false); P = R.sys.P; n, m = BR.ncoord(P), BR.nlimit(P); T, N = d.T, d.N; ms = m ÷ T; At = SparseMatrixCSC(P.A'); kind = String.(R.sys.kind[1:ms])
    ord, levels, W = halving(N, [d.bus0; d.lbus0], [d.bus1; d.lbus1]); pos = invperm(ord)
    # node and kind of every limit of a step
    col = zeros(Int, n); for i in 1:N; R.idx.theta[i, 1] > 0 && (col[R.idx.theta[i, 1]] = i); col[R.idx.shed[i, 1]] = i; end; for u in eachindex(d.unode); R.idx.unit[u, 1] > 0 && (col[R.idx.unit[u, 1]] = d.unode[u]); end
    for s in eachindex(d.snode); for z in (R.idx.lev[s, 1], R.idx.ch[s, 1]); z > 0 && (col[z] = d.snode[s]); end; end
    node = zeros(Int, ms); nd = 0; nl = 0; nk = 0; sgn = zeros(ms, 2); isl = kind .== "line"; isk = kind .== "link"
    for a in 1:ms; if kind[a] == "dump"; nd += 1; node[a] = nd; elseif isl[a] || isk[a]; c = isl[a] ? (nl += 1) : (nk += 1); e = (c + 1) ÷ 2; i, j = isl[a] ? (d.bus0[e], d.bus1[e]) : (d.lbus0[e], d.lbus1[e]); node[a] = i; for q in 1:2; sgn[a, q] = sign(W[j, q] - W[i, q]) * (isodd(c) ? 1 : -1); end
        elseif kind[a] != "dump_branch"; r = At.colptr[a]:At.colptr[a+1]-1; q = [col[At.rowval[z]] for z in r if col[At.rowval[z]] > 0]; isempty(q) || (node[a] = q[1]); end; end
    for s in R.sys.lines, b in 9:size(s.lim, 1); a = s.lim[b, 1]; a > 0 && a <= ms && kind[a] == "dump_branch" && (node[a] = s.node); end
    nd == N || error("dump limits: $nd"); any(==(0), node) && @printf("%d limits per step without a node (left out): %s\n", count(==(0), node), join(unique(kind[node.==0]), ", "))
    # line limits must come in pairs of opposite rows
    l = findall(isl); for e in 1:2:min(length(l), 200); x = At[:, l[e]] + At[:, l[e+1]]; maximum(abs, x; init=0.0) < 1e-9 || error("line limits are not in pairs"); end
    names = [filter(k -> k ∉ ("line", "link"), sort(unique(kind))); "line_1"; "line_2"; "link_1"; "link_2"]; any(isk) || (names = filter(!startswith("link"), names)); id = Dict(k => i for (i, k) in enumerate(names)); G = length(names)
    ent = Tuple{Int,Int,Int,Float64}[]; for a in 1:ms; node[a] == 0 && continue; if isl[a] || isk[a]; for q in 1:2; push!(ent, (a, id["$(kind[a])_$q"], pos[node[a]], sgn[a, q])); end; else; push!(ent, (a, id[kind[a]], pos[node[a]], 1.0)); end; end
    num = zeros(G, N); for (a, g, i, s) in ent; num[g, i] += s != 0; end                     # number of limits per kind and node
    K = filesize(fs) ÷ 4n; ks = ceil(Int, 0.2K)+1:skip:K; h2 = length(ks) ÷ 2; ks = own ? ks : vcat(ks[1:h2-10], ks[h2+11:end]); KA = length(ks) ÷ 2; v = Vector{Float32}(undef, n); each(g) = open(fs) do io; for (c, k) in enumerate(ks); seek(io, 4n * (k - 1)); read!(io, v); g(c, v); end; end
    xs = [zeros(n), zeros(n)]; each((c, v) -> xs[c <= KA ? 1 : 2] .+= v); all_ = (xs[1] .+ xs[2]) ./ length(ks); xs[1] ./= KA; xs[2] ./= length(ks) - KA; own && (xs = [all_, all_]); inv_(x) = (mu = P.a0 .+ At' * x; ifelse.(mu .> 1e-9, 1 ./ max.(mu, 1e-9), 0.0)); ws_ = [inv_(xs[2]), inv_(xs[1])]; AT = [At[:, (t-1)*ms+1:t*ms] for t in 1:T]
    lens = [l for l in (1, 4, 16, 64, T) if l <= T]; keepl = [k for k in eachindex(levels) if k == 1 || length(levels[k]) <= N]; use = unique([keepl[1:1]; keepl[2:end]])
    big(k, L) = length(levels[k]) * (T ÷ L) <= 3000; M = Dict((k, L, h) => zeros(G, G) for k in use, L in lens, h in 1:2); S = Dict((k, L) => zeros(Float32, G, length(levels[k]) * (T ÷ L), length(ks)) for k in use, L in lens if big(k, L)); cntz = Dict(k => [sum(@view num[g, r]) for g in 1:G, r in levels[k]] for k in use)
    Q = zeros(G, N, T); @printf("%d nodes, %d steps, %d limits per step, %d kinds, states %d and %d of one run\n", N, T, ms, G, KA, length(ks) - KA); flush(stdout)
    each() do c, v
        h = c <= KA ? 1 : 2; x = v .- xs[h]; w = ws_[h]; fill!(Q, 0); Threads.@threads for t in 1:T; y = (AT[t]' * x) .* view(w, (t-1)*ms+1:t*ms); for (a, g, i, s) in ent; Q[g, i, t] += s * y[a]; end; end
        for L in lens; nb = T ÷ L; q = L == 1 ? Q : zeros(G, N, nb); if L > 1; Threads.@threads for b in 1:nb; for t in (b-1)*L+1:b*L, i in 1:N, g in 1:G; q[g, i, b] += Q[g, i, t]; end; end; end; cur = q; lev = nothing
            for k in reverse(use); rs = levels[k]; z = zeros(G, length(rs), nb); Threads.@threads for b in 1:nb; for (j, r) in enumerate(rs), i in r, g in 1:G; z[g, j, b] += q[g, i, b]; end; end
                z ./= sqrt.(max.(cntz[k], 1) .* L); X = reshape(z, G, :); mul!(M[(k, L, h)], X, X', 1.0, 1.0); haskey(S, (k, L)) && (S[(k, L)][:, :, c] .= X); end; end
    end
    sets = ["no levels" => [i for (i, k) in enumerate(names) if !startswith(k, "level")], "lines, links" => [i for (i, k) in enumerate(names) if startswith(k, "li")], "levels, no reservoirs" => [i for (i, k) in enumerate(names) if startswith(k, "level") && !startswith(k, "level_hydro")], "all but reservoir levels" => [i for (i, k) in enumerate(names) if !startswith(k, "level_hydro")], "all" => collect(1:G)]
    for (nm, o) in sets; println("\n", nm, ": mean over the blocks, judged (one half alone) | worst block, judged"); @printf("%14s", "nodes / steps"); foreach(L -> @printf("%26d", L), lens); println()
        for k in reverse(use); rs = levels[k]; @printf("%14.1f", mean(length, rs)); for L in lens; nz = [max(count(>(0), @view cntz[k][g, :]), 1) for g in o]; f = 1 ./ sqrt.(nz .* (T ÷ L)); A = Symmetric(M[(k, L, 1)][o, o] .* f .* f' ./ KA); B = Symmetric(M[(k, L, 2)][o, o] .* f .* f' ./ (length(ks) - KA)); EA, EB = eigen(A), eigen(B); va, vb = EA.vectors[:, end], EB.vectors[:, end]
                j = (dot(va, B, va) + dot(vb, A, vb)) / 2; one = (EA.values[end] + EB.values[end]) / 2; ws = NaN; q = names[o[argmax(abs.(va))]]
                if haskey(S, (k, L)); Z = S[(k, L)]; f2 = zeros(2); for (h, r1, r2) in ((1, 1:KA, KA+1:length(ks)), (2, KA+1:length(ks), 1:KA)); best = 0.0; for z in axes(Z, 2); Y = Float64.(Z[o, z, r1]); E = eigen(Symmetric(Y * Y' ./ length(r1)), length(o):length(o)); if E.values[1] > best; best = E.values[1]; f2[h] = sum(abs2, Float64.(Z[o, z, r2])' * E.vectors[:, 1]) / length(r2); end; end; end; ws = mean(f2); end
                @printf("%6.2f (%5.2f) %-9s", j, one, first(q, 9)); isnan(ws) ? print("   -") : @printf("%5.1f", ws); end; println(); end; end
end
opt(k, v) = (z = filter(startswith(k * "="), ARGS); isempty(z) ? v : parse(typeof(v), split(z[1], "=")[2]))
main(ARGS[1], ARGS[2], opt("skip", 1), opt("own", 0) == 1)
