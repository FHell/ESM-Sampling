# What the slow directions of the rounds' solves are made of (theory/33 §33.20): from a chain's last state the variables of the next rounds, one draw after the other, the state never moves; per draw the solve as a round has it, then ITS iterations on the same matrix, whose numbers give the Ritz values and vectors.
#   run.sh 16 scripts/slow.jl PROBLEM.jls FIXED.jls RECORD.jls [arms=a,thinoff,zones16,thin>24] [draws=2] [its=250] [below=0.1] [most=40] [out=FILE]
# arms: joined by "+": a: as FIXED and RECORD are; thinoff: every level limit has its variable (the same scores and kw; k in place of kw would be another density); thin>H: thinned are only stores of more than H hours at full power; zonesN: N parts of the grid in the labels in place of FIXED's, blocks and labels of single stores stay.
# The parts are made here from the lines of PROBLEM as barrier/src/cg.jl makes them; FIXED's own have to come out, or it stops. Same random numbers in every arm.
# Per direction (Ritz value below `below`): value, and how far it is off at most (residual; "~n": the same vector as direction n, which conjugate gradients find again: not counted). A store's share p is its part of sum own2 D^2 + sum lam w^2 (w: levels, D: their change from step to step, own2: energy of the store alone for a change, lam: of its level limits).
#   part: 1 / sum p^2 over the stores; blk: the same over the blocks, and how many blocks hold 90 %. lev: part of the energy in the level limits. own: share of stores with a label of their own. var: share of their level limits that have a variable, weighted with p.
#   hours: quartiles (by p) of the stores' hours at full power. sign: steps a year over changes of sign, run: length of the stretches of one sign weighted with their energy, both of D (of w, marked *, where most energy sits in the level limits), averaged with p.
#   net: sum_t |sum_q D| / sum_t sum_q |D|: 0: the stores swap energy among themselves, 1: all move together. parts of 16: shares of the three largest of 16 parts of the grid, whatever the arm's labels are.
# Names of kinds are for the printout alone. out: the numbers of all directions, with the stores' shares.
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, LinearAlgebra, Serialization, Printf, Statistics; const BG = BarrierGPU; include("pick.jl")
module Labels; end; pick!(Labels, joinpath(@__DIR__, "..", "..", "src", "cg.jl"), (:parts_by_hops, :split_labels))
"hops between nodes over lines and links"
function hops(N, ends)
    near = [Int[] for _ in 1:N]; for (a, b) in ends; push!(near[a], b); push!(near[b], a); end; H = fill(99.0, N, N)
    Threads.@threads for s in 1:N; H[s, s] = 0; list = [s]; for v in list, w in near[v]; w != s && H[w, s] == 99 && (H[w, s] = H[v, s] + 1; push!(list, w)); end; end; return H
end
same_parts(a, b) = length(Set(zip(a, b))) == length(Set(a)) == length(Set(b))
"weighted quantiles"
function wquantile(x, p, qs); o = sortperm(x); c = cumsum(p[o]) ./ sum(p); return [x[o[min(end, searchsortedfirst(c, q))]] for q in qs]; end
effective(p) = 1 / sum(abs2, p ./ sum(p))
gathered(p, g, n) = (s = zeros(n); for (x, i) in zip(p, g); s[i] += x; end; s)
"the variables of the round K at the state as it is, `auxiliaries!` of round.jl; long: only stores of more hours than this are thinned"
function draw!(C, K, hours, long)
    (; T, nx, mx, ns) = C.S.P.dims; m = mx + 2ns; @cuda threads=BG.NL blocks=(BG.grid(m), T) BG.scores_kernel!(C.w, C.z, C.u, C.F, K, mx); @cuda threads=BG.NL blocks=(BG.grid(ns), T) BG.walls_kernel!(C.w, C.wt, C.wa, C.x, C.F, K, nx, m)
    C.F.thin === nothing && return; keep = findall(<=(long), hours); rows = CuArray([mx .+ keep; mx + ns .+ keep]); old = isempty(keep) ? nothing : C.w[rows, :]; BG.thin!(C, K); old === nothing || (C.w[rows, :] = old); return
end
"n iterations on the matrix as it is set up, from the start of `solve!`: vectors (Float32, main memory) and numbers"
function lanczos(S, st, n)
    P = S.P; v = S.v; Z = Matrix{Float32}[]; al, be = Float64[], Float64[]; v.f .= 2 .* P.V.ref; BG.fresh!(S, st); BG.precondition!(S, v.z, v.R; start=true); BG.add!(v.f, 1 / P.opts.c, v.z); BG.fresh!(S, st); BG.steps_first!(S, v.z, v.R)
    BG.descend!((i, new) -> i >= n, S, Float64[], P.opts.c; most=n, watch=(y, new, b, a) -> (push!(al, a); push!(be, b); push!(Z, Array(Float32.(y .* (1 / sqrt(new))))))); return Z, al, be
end
function directions(S, Z, al, be; below, most)
    m = length(al); d = [1 / al[i] + (i > 1 ? be[i] / al[i-1] : 0.0) for i in 1:m]; o = [sqrt(be[i+1]) / al[i] for i in 1:m-1]; e = eigen(SymTridiagonal(d, o)); n = min(most, count(<(below), e.values)); (; T, ns) = S.P.dims; W = Matrix{Float32}[]; r = CuArray(Float32.(sqrt.(S.own2))); cosines = zeros(n, n)
    for V in BG.chunks(n, 20); w = CUDA.zeros(Float32, ns * T, length(V)); M = Float32.([(-1)^i * e.vectors[i, v] for i in 1:m, v in V]); for I in BG.chunks(m, 16); z = CuArray(reduce(hcat, vec.(Z[I]))); mul!(w, z, CuArray(M[I, :]), 1f0, 1f0); CUDA.unsafe_free!(z); end; for j in axes(w, 2); push!(W, Array(reshape(w[:, j], ns, T))); end; CUDA.unsafe_free!(w); end
    G = CUDA.zeros(Float32, ns * T, n); for j in 1:n; w = CuArray(W[j]); G[:, j] .= vec(r .* (w .- circshift(w, (0, -1)))); end; n > 0 && (g = Float64.(Array(G' * G)); s = sqrt.(diag(g)); cosines = abs.(g ./ (s .* s'))); CUDA.unsafe_free!(G); CUDA.reclaim()
    copy_ = [something(findfirst(i -> cosines[i, j] > 0.9, 1:j-1), 0) for j in 1:n]; return (; values=e.values[1:n], off=[sqrt(1 / al[m]) * abs(e.vectors[m, j]) for j in 1:n], of=copy_, W, below=count(<(below), e.values))
end
"the numbers of one direction; own2, lam: (store, step)"
function portrait(w, own2, lam, B)
    ns, T = size(w); Ec, El, sgn, run, nets, both = zeros(ns), zeros(ns), zeros(ns, 2), zeros(ns, 2), zeros(T), zeros(T); D(q, t) = @inbounds Float64(w[q, t]) - w[q, t == T ? 1 : t + 1]
    Threads.@threads for t in 1:T; a = b = 0.0; for q in 1:ns; x = D(q, t); a += x; b += abs(x); end; nets[t] = abs(a); both[t] = b; end
    Threads.@threads for q in 1:ns
        for (k, f, e) in ((1, D, own2), (2, (q, t) -> Float64(w[q, t]), lam))
            tot = 0.0; for t in 1:T; tot += e[q, t] * f(q, t)^2; end; (k == 1 ? Ec : El)[q] = tot; pos(t) = f(q, t) > 0; n = 0; first_ = 0; for t in 1:T; if pos(t) != pos(mod1(t + 1, T)); n += 1; first_ == 0 && (first_ = t); end; end; sgn[q, k] = T / max(n, 1); if n == 0 || tot == 0; run[q, k] = T; continue; end
            s = 0.0; len = 0; en = 0.0; for i in 1:T; t = mod1(first_ + i, T); len += 1; en += e[q, t] * f(q, t)^2; pos(t) != pos(mod1(t + 1, T)) && (s += len * en; len = 0; en = 0.0); end; run[q, k] = s / tot
        end
    end
    all_ = sum(Ec) + sum(El); p = (Ec .+ El) ./ all_; k = sum(Ec) >= sum(El) ? 1 : 2; b = sort(gathered(p, B.block, maximum(B.block)); rev=true); z = sort(gathered(p, B.parts16, maximum(B.parts16)); rev=true)
    return (; p, part=effective(p), blk=effective(b), blocks=searchsortedfirst(cumsum(b), 0.9), lev=sum(El) / all_, own=sum(p[B.alone]), var=sum(p .* B.var), hours=wquantile(B.hours, p, (0.25, 0.5, 0.75)), k, sign=sum(p .* sgn[:, k]), run=sum(p .* run[:, k]), net=sum(nets) / sum(both), z, kinds=[sum(p[B.kind.==n]) for n in B.names])
end
function main(a)
    f = filter(!contains("="), a); o = Dict(split(z, "="; limit=2) for z in a if contains(z, "=")); all(in(("arms", "draws", "its", "below", "most", "out")), keys(o)) || error("options"); num(k, v) = parse(typeof(v), get(o, k, string(v))); arms = split(get(o, "arms", "a,thinoff,zones16"), ",")
    R = deserialize(f[1]); g = (; R.N, ends=[zip(R.bus0, R.bus1)...; zip(R.lbus0, R.lbus1)...], R.snode, R.h, R.scar); R = nothing; d = deserialize(f[2]); haskey(d, :alone) || (d = merge(d, (; alone=Int[]))); s = deserialize(f[3]); c = s.gauss.cg; (d.ref, d.k) == (c.ref, s.k) && d.blocks == length.(c.chosen.blocks) && d.alone == (haskey(c.chosen, :single) ? c.chosen.single.stores : Int[]) || error("FIXED was made of another record")
    q = d.stores; ns, T = d.dims.ns, d.dims.T; node = d.observables.cost.node; node == g.snode || error("the stores of the problem are others"); hours = g.h[q]; kind = d.kinds[q]; block = reduce(vcat, [fill(i, b) for (i, b) in enumerate(d.blocks)]); alone = Int.(indexin(d.alone, q)); nodes = sort(unique(node)); H = hops(g.N, g.ends)[nodes, nodes]; weight = [count(==(v), node) for v in nodes]
    parts(n) = (lab = Labels.parts_by_hops(H, weight, n); [lab[searchsortedfirst(nodes, node[x])] for x in q]); labels(n) = Labels.split_labels(block, parts(n), 16, alone); same_parts(labels(d.zones), d.zone) || error("the parts of the grid made here are not those of FIXED"); parts16 = parts(16); names = sort(unique(kind)); lists = [findall(==(i), block) for i in 1:maximum(block)]
    println("$(basename(f[3])): round $(s.round), T $T, $ns stores, $(length(d.blocks)) blocks, $(length(alone)) labels of single stores, $(d.zones) parts of the grid, $(d.dims.r) labels; k $(d.k), kw $(d.kw), thin $(d.thin === nothing ? "off" : d.thin.z)"); println("hours at full power, 10 %, median, 90 %: ", join((@sprintf("%s %d: %.3g %.3g %.3g", n, count(==(n), kind), quantile(hours[kind.==n], (0.1, 0.5, 0.9))...) for n in names), "; ")); flush(stdout)
    state = (; s.x, s.gauss.z, s.u); seed = 100s.seed + (s.start == "A" ? 1 : 2); r0 = s.round; s = nothing; c = nothing; CUDA.reclaim(); free = CUDA.free_memory(); P0 = BG.Problem(d); S = nothing; C = nothing; zones = -1; results = []; warm = false
    for arm in arms
        words = split(arm, "+"); long = 0.0; n = d.zones; for w in words; w == "a" || (w == "thinoff" ? (long = Inf) : startswith(w, "thin>") ? (long = parse(Float64, w[6:end])) : startswith(w, "zones") ? (n = parse(Int, w[6:end])) : error("arm $arm")); end
        if n != zones; S === nothing || (foreach(x -> x isa CuArray && CUDA.unsafe_free!(x), (getfield(C, k) for k in fieldnames(BG.Chain))); C = nothing; BG.release!(S); S = nothing; GC.gc(); CUDA.reclaim()); P = n == d.zones ? P0 : BG.Problem(P0, lists, labels(n)); println("\n$n parts of the grid, $(P.dims.r) labels"); BG.fits(P, BG.needs_chain(P)); S = BG.Solver(P); C = BG.Chain(S, d; state..., seed, round=r0); zones = n; end
        for i in (warm ? (1:num("draws", 2)) : [1; 1:num("draws", 2)])
            BG.put_state!(C; state...); K = BG.Keys(C.seed, r0 + i); BG.refresh!(C); BG.shift!(C, K); draw!(C, K, hours, long); empty!(S.time); CUDA.synchronize(); t1 = @elapsed (BG.setup!(S, C.w); CUDA.synchronize()); q_ = BG.inputs(C, K); t2 = @elapsed (z = BG.solve!(S, q_); CUDA.synchronize()); if !warm; warm = true; continue; end; ok = BG.test!(C, K, z.why !== :number); cap = S.notes[:capped].limits / T
            L = d.dims.mx; var = Array(sum(view(C.w, L+1:L+2ns, :) .> 0; dims=2))[:]; var = (var[1:ns] .+ var[ns+1:2ns]) ./ 2T; used = (free - CUDA.free_memory()) / 1e9; Z, al, be = lanczos(S, q_, num("its", 250)); own2, lam = Array(S.own2), Array(S.lam); Q = directions(S, Z, al, be; below=num("below", 0.1), most=num("most", 40)); Z = nothing
            B = (; block, parts16, alone, hours, kind, names, var); X = [portrait(w, own2, lam, B) for w in Q.W]; real_ = findall(==(0), Q.of); push!(results, (; arm, draw=i, its=z.its, z.why, z.again, z.more, setup=t1, solve=t2, gb=used, below=Q.below, Q.values, Q.off, Q.of, portraits=X, var))
            @printf("\n== arm %s, draw %d: %d iterations (%s), further starts %d, repairs %d; set-up %.2f s, solve %.2f s; %.1f GB on the card; %s; capped limits a step %.2f; level limits with a variable: %s\n", arm, i, z.its, z.why, z.again, z.more, t1, t2, used, ok ? "accepted" : "refused", cap, join((@sprintf("%s %.3f", m, mean(var[kind.==m])) for m in names), ", "))
            @printf("Ritz values below %.2g after %d iterations: %d, of the first %d distinct %d\n", num("below", 0.1), length(al), Q.below, length(Q.values), length(real_))
            isempty(X) && continue; println("  #    value      off | ", join((@sprintf("%8s", m) for m in names)), " |   part    blk  90 % | lev  own  var | hours 25 50 75 %      |   sign     run |  net | parts of 16")
            for (j, x) in enumerate(X); @printf("%3d %8.5f %8.1e%s | %s | %6.1f %6.1f %5d | %.2f %.2f %.2f | %6.1f %6.1f %7.1f |%7.1f %7.1f%s| %.2f | %s\n", j, Q.values[j], Q.off[j], Q.of[j] == 0 ? "" : " ~$(Q.of[j])", join((@sprintf("%8.2f", y) for y in x.kinds)), x.part, x.blk, x.blocks, x.lev, x.own, x.var, x.hours..., x.sign, x.run, x.k == 1 ? " " : "*", x.net, join((@sprintf("%.2f", y) for y in x.z[1:min(3, end)]), " ")); end
            for (tag, I) in (("ten smallest", real_[1:min(10, end)]), ("all", real_)); v(g_) = [g_(X[j]) for j in I]; @printf("%s, medians: part %.1f, blocks %.1f, own %.2f, var %.2f, hours %.1f, sign %.1f, run %.1f, net %.2f, largest part of 16 %.2f; mean share: %s\n", tag, median(v(x -> x.part)), median(v(x -> x.blk)), median(v(x -> x.own)), median(v(x -> x.var)), median(v(x -> x.hours[2])), median(v(x -> x.sign)), median(v(x -> x.run)), median(v(x -> x.net)), median(v(x -> x.z[1])), join((@sprintf("%s %.2f", m, mean(v(x -> x.kinds[u]))) for (u, m) in enumerate(names)), ", ")); end; flush(stdout)
        end
    end
    println("\narm | draw | iterations | further starts | set-up s | solve s | GB | Ritz values below $(num("below", 0.1)) | smallest"); for r in results; @printf("%s | %d | %d | %d | %.2f | %.2f | %.1f | %d (distinct %d) | %.4g\n", r.arm, r.draw, r.its, r.again, r.setup, r.solve, r.gb, r.below, count(==(0), r.of), isempty(r.values) ? NaN : r.values[1]); end
    haskey(o, "out") && serialize(o["out"], (; files=f, stores=q, kind, hours, node=node[q], block, parts16, alone, results))
end
main(ARGS)
