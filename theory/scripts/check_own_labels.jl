# 33 §33.7: labels of their own in the coarse space for the few stores that the slow directions of the solve need. Which stores: learned in the first WARM rounds, then fixed. For the Ritz vectors w below 0.1 of these rounds a store's share is
# sum_t F_qq(t) (w_qt - w_q,t+1)^2 over the same sum for all stores (F_qq: energy of its own step): who would pay for the jumps if each store jumped alone. Then ROUNDS rounds from the same states with the labels of today and with M more.
#   julia --project=. -t 32 theory/scripts/check_own_labels.jl PROBLEM.jls RECORD.jls ROUNDS [seed=2] [zones=16] [blocks=record|new] [thin=Z,KW] [warm=4] [own=4,8,16,32]
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(4)
@eval BR begin
    const LOG = NTuple{2,Float64}[]; const YS = Matrix{Float64}[]; const KEEP = Ref(false);
    function turn!(L::Levels, be, nt)
        (; y, Sy, p, Sp, part) = L; KEEP[] && push!(YS, copy(y))
        run_chunks(nt, length(part)) do t, _
            @inbounds if be == 0; for q in axes(y, 1); p[q, t] = y[q, t]; Sp[q, t] = Sy[q, t]; end; else; @simd for q in axes(y, 1); p[q, t] = y[q, t] + be * p[q, t]; Sp[q, t] = Sy[q, t] + be * Sp[q, t]; end; end
            s = 0.0; @inbounds @simd for q in axes(y, 1); s += p[q, t] * Sp[q, t]; end; part[t] = s
        end; push!(LOG, (be, sum(part))); return sum(part)
    end
    const OWN = Ref{Vector{Int}}(Int[])      # positions of stores (order of `Cheap`) that get a label of their own
end
let text = read(joinpath(@__DIR__, "..", "..", "barrier", "src", "cg.jl"), String)
    i = findfirst("function split_labels(", text)[1]; j = findnext("\nend\n", text, i)[end]; Base.include_string(BR, replace(text[i:j], "function split_labels(" => "function split_labels_("))
    @eval BR split_labels(block, zone, few) = (l = split_labels_(block, zone, few); n = maximum(l); for (i, q) in enumerate(OWN[]); l[q] = n + i; end; u = sort(unique(l)); [searchsortedfirst(u, x) for x in l])
end
"The Ritz values and the k lowest Ritz vectors of the longest start of a solve"
function ritz(gains, log, k)
    n = min(length(gains), length(log)); rz = [sqrt(gains[j] * log[j][2]) for j in 1:n]; al = rz ./ [log[j][2] for j in 1:n]; starts = [findall(j -> log[j][1] == 0, 1:n); n + 1]; m_ = argmax(diff(starts)); i = starts[m_]; J = i:starts[m_+1]-1
    F = eigen(SymTridiagonal([1 / al[j] + (j == i ? 0.0 : log[j][1] / al[j-1]) for j in J], [sqrt(max(log[j][1], 0.0)) / al[j-1] for j in J[2:end]])); k = min(k, length(J)); Y = BR.YS; W = zeros(length(Y[1]), k)
    Threads.@threads for m in 1:k; for (l, j) in enumerate(J); axpy!((-1)^l * F.vectors[l, m] / sqrt(rz[j]), vec(Y[j]), view(W, :, m)); end; end; return F.values, W
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end]); N = parse(Int, a[3]); zones = parse(Int, get(o, "zones", "16")); d, s = deserialize(a[1]), deserialize(a[2]); g = s.gauss; q = g.cg; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero"))
    PM = BR.PairMoves(lp.pl, sys.lines); x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x; thin, kw = haskey(o, "thin") ? parse.(Float64, split(o["thin"], ",")) : (0.0, 50.0); cg(region) = (; q.tol, region, zones, tiny=true, anew=5, soft=true, sums=true, zsums=true, forces=true, split=true, few=16, levels=true)
    C = BR.Chain(lp, x0; k=s.k, seed=parse(Int, get(o, "seed", "2")), ntask=Threads.nthreads(), shifts=BR.level_shifts(sys)); blocks = haskey(q, :chosen) ? q.chosen.blocks : q.region
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin, kw, cg=cg(blocks)); G.z .= g.z; G.cg.ref .= q.ref
    keep() = (; x=copy(C.x), u=copy(C.u), z=copy(G.z), C.round, r=copy(C.r), t=copy(G.t), G.done); back!(b) = (C.x .= b.x; C.u .= b.u; G.z .= b.z; C.round = b.round; C.r .= b.r; G.t .= b.t; G.done = b.done); b = keep()
    get(o, "blocks", "record") == "new" && (blocks = BR.choose_blocks(G, q.chosen.most; every=:pick, least=get(q.chosen, :least, 0.02), sys); back!(b); G.cg = BR.CG(C, G.W, sys; cg(blocks)...); G.cg.ref .= q.ref); S = G.cg; tol = S.tol; B = S.P.coarse
    warm = parse(Int, get(o, "warm", "4")); more = parse.(Int, split(get(o, "own", "4,8,16,32"), ",")); K = S.P; T = K.lp.T; ns = length(K.stores); J = zeros(ns); at = [(j, i) for (j, Q) in enumerate(K.regions) for i in 1:Q.tree.b]; vecs = 0
    println("$(split(BR.block_line(blocks), ",")[1]); coarse vectors $(B.r); thin $thin kw $kw; tol $tol; $(C.ntask) threads"); flush(stdout); BR.step!(G); back!(b)
    for i in 1:warm
        BR.KEEP[] = true; empty!(BR.LOG); empty!(BR.YS); BR.step!(G); e, W = ritz(S.gains, BR.LOG, 40); println("warm-up $i: $(S.its) iterations; Ritz values ", join((@sprintf("%.2g", x) for x in e[1:min(8, end)]), " "))
        for m in 1:count(<(0.1), e); m > size(W, 2) && break; w = reshape(view(W, :, m), ns, T); p = [sum(K.regions[at[q][1]].own[at[q][2], t] * (w[q, t] - w[q, mod1(t + 1, T)])^2 for t in 1:T) for q in 1:ns]; J .+= p ./ sum(p); vecs += 1; end
    end; BR.KEEP[] = false; empty!(BR.YS); vecs == 0 && (println("no slow directions"); return); J ./= vecs; o_ = sortperm(J; rev=true); real_ = findall(>(1e-6), d.ks)[K.stores]
    println("$vecs slow directions; stores by share (node, hours, share): ", join([@sprintf("%d, %.0f, %.2f", d.snode[real_[q]], d.h[real_[q]], J[q]) for q in o_[1:min(16, end)]], "; ")); println("share of the first 4, 8, 16, 32: ", join([@sprintf("%.2f", sum(J[o_[1:min(k, end)]])) for k in (4, 8, 16, 32)], " "))
    solvers = Pair{String,Any}["today" => S]; for k in more; BR.OWN[] = o_[1:k]; X = BR.CG(C, G.W, sys; cg(blocks)...); push!(solvers, "own $k" => X); end; its = Dict(n => Int[] for (n, _) in solvers); fix = Dict(n => Float64[] for (n, _) in solvers)
    for i in 1:N
        b = keep(); after = b; line = ""
        for (n, X) in solvers; back!(b); X.ref .= S.ref; G.cg = X; empty!(BR.LOG); n0 = X.levels.again; fell = sum(values(X.levels.falls)); BR.step!(G); n == "today" && (after = keep()); push!(its[n], X.its); push!(fix[n], G.last.fix); line *= @sprintf("%s %d%s%s; ", n, X.its, X.levels.again > n0 ? "*" : "", sum(values(X.levels.falls)) > fell ? "!" : ""); end
        back!(after); println("round $i: ", line); flush(stdout)
    end
    for (n, X) in solvers; @printf("%-7s: %d coarse vectors, iterations %.1f, over today %.3f; |log factor| median %.2g, 90 %% %.2g\n", n, X.P.coarse.r, mean(its[n]), sum(its[n]) / sum(its["today"]), quantile(abs.(fix[n]), (0.5, 0.9))...); end
end
main(ARGS)
