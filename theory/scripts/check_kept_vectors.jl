# 33 §33.7: would a few extra directions help, the slowest ones of an earlier solve, taken out of the search (deflation)? The slow directions are the lowest Ritz vectors of the solve on the levels. own k: the k lowest of this very round, the best
# that can be had (not usable: known only afterwards); last k: of the round before; first k: of the first round, then kept; four k: k each from the last four rounds. W: these vectors, E = W'SW with this round's S. Start at W E^-1 W'b,
# and from each answer y of the preconditioner W E^-1 W'Sy is taken off, so the search never goes back there.
#   julia --project=. -t 32 theory/scripts/check_kept_vectors.jl PROBLEM.jls RECORD.jls ROUNDS [seed=2] [zones=16] [thin=Z,KW] [look=1: describe the slowest directions of two rounds; with ROUNDS = 0 nothing else]
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(4)
@eval BR begin
    const LOG = NTuple{2,Float64}[]; const YS = Matrix{Float64}[]; const KEEP = Ref(false); const DW = Ref{Any}(nothing); const DS = Ref{Any}(nothing)      # DW: the vectors (levels x k), DS: S times them and the inverse of E
    function turn!(L::Levels, be, nt)
        (; y, Sy, p, Sp, part) = L; KEEP[] && push!(YS, copy(y))
        run_chunks(nt, length(part)) do t, _
            @inbounds if be == 0; for q in axes(y, 1); p[q, t] = y[q, t]; Sp[q, t] = Sy[q, t]; end; else; @simd for q in axes(y, 1); p[q, t] = y[q, t] + be * p[q, t]; Sp[q, t] = Sy[q, t] + be * Sp[q, t]; end; end
            s = 0.0; @inbounds @simd for q in axes(y, 1); s += p[q, t] * Sp[q, t]; end; part[t] = s
        end; push!(LOG, (be, sum(part))); return sum(part)
    end
    function taken_out!(L::Levels, S, C)
        DW[] === nothing && return; W = DW[]::Matrix{Float64}; SW = similar(W); for j in axes(W, 2); times_S!(reshape(view(SW, :, j), size(L.b)), reshape(view(W, :, j), size(L.b)), L, S, C); end
        E = Symmetric(W' * SW); d = [1 / sqrt(E[j, j]) for j in axes(E, 1)]; F = eigen(Symmetric(d .* Matrix(E) .* d')); V = d .* F.vectors; e = [x > 1e-9 * maximum(F.values) ? 1 / x : 0.0 for x in F.values]; DS[] = (SW, V * (e .* V'))
        x = DS[][2] * (W' * vec(L.b)); mul!(vec(L.b), SW, x, -1.0, 1.0); mul!(vec(L.l), W, x)
    end
    away!(L::Levels) = DW[] === nothing ? nothing : (W = DW[]::Matrix{Float64}; (SW, Ei) = DS[]; x = Ei * (SW' * vec(L.y)); mul!(vec(L.y), W, x, -1.0, 1.0); mul!(vec(L.Sy), SW, x, -1.0, 1.0); nothing)
end
let text = read(joinpath(@__DIR__, "..", "..", "barrier", "src", "cg.jl"), String)
    i = findfirst("function solve_levels!(", text)[1]; j = findnext("\nend\n", text, i)[end]; f = text[i:j]
    a = "base = length(gains); why = :none\n"; b = "new = join!(L, B !== nothing, nt) / c;"; count(a, f) == 1 && count(b, f) == 1 || error("the text of solve_levels! has changed")
    Base.include_string(BR, replace(f, a => "base = length(gains); why = :none; taken_out!(L, S, C); L.l .= DW[] === nothing ? 0.0 : L.l ./ c\n", b => b * " away!(L);"))
end
"The Ritz values and the k lowest Ritz vectors of the longest start of a solve"
function ritz(gains, log, k)
    n = min(length(gains), length(log)); rz = [sqrt(gains[j] * log[j][2]) for j in 1:n]; al = rz ./ [log[j][2] for j in 1:n]; starts = [findall(j -> log[j][1] == 0, 1:n); n + 1]; m_ = argmax(diff(starts)); i = starts[m_]; J = i:starts[m_+1]-1
    F = eigen(SymTridiagonal([1 / al[j] + (j == i ? 0.0 : log[j][1] / al[j-1]) for j in J], [sqrt(max(log[j][1], 0.0)) / al[j-1] for j in J[2:end]])); k = min(k, length(J)); Y = BR.YS; W = zeros(length(Y[1]), k)
    Threads.@threads for m in 1:k; for (l, j) in enumerate(J); axpy!((-1)^l * F.vectors[l, m] / sqrt(rz[j]), vec(Y[j]), view(W, :, m)); end; end; return F.values, W
end
"What the slow directions look like. Size of an entry: D w^2, D the median over the year of the store's diagonal of S (the diagonal itself is no measure: at a stiff tie of two steps it is huge, and both move alike). Energy: per step and store h (w_t - w_(t+1)) + lam w^2, sum w'Sw"
function look(S, d, own, e, C)
    K = S.P; B = K.coarse; T = K.lp.T; ns = length(K.stores); L = S.levels; D = copy(L.lam); at = [(j, i) for (j, Q) in enumerate(K.regions) for i in 1:Q.tree.b]; for t in 1:T, q in 1:ns; o = K.regions[at[q][1]].own[at[q][2], t]; D[q, t] += o; D[q, t == T ? 1 : t + 1] += o; end
    real_ = findall(>(1e-6), d.ks)[K.stores]; h = d.h[real_]; eff(p) = sum(p)^2 / sum(abs2, p); M = [median(view(D, q, :)) for q in 1:ns]; hh = zeros(ns, T); Sw = zeros(ns, T); println("value | steps | stores | nodes | labels | blocks | next step alike | in the labels' vectors | shares of stores up to 10 h, 1000 h, above | energy at the own level limits, steps that hold the energy | first stores (node, hours, share) | steps with the most")
    for m in 1:min(10, size(own, 2)); w = reshape(view(own, :, m), ns, T); w = Matrix(w); p = M .* w .^ 2; p ./= sum(p); BR.times_S!(Sw, w, L, S, C); hh .= L.h; en = [hh[q, t] * (w[q, t] - w[q, mod1(t + 1, T)]) + L.lam[q, t] * w[q, t]^2 for q in 1:ns, t in 1:T]; en ./= sum(en); et = vec(sum(en; dims=1)); eq_ = vec(sum(L.lam .* w .^ 2; dims=2)) ./ sum(w .* Sw); pt = vec(sum(p; dims=1)); pq = vec(sum(p; dims=2)); by(f) = (r = Dict{Int,Float64}(); for q in 1:ns; r[f(q)] = get(r, f(q), 0.0) + pq[q]; end; collect(values(r)))
        near = sum(M[q] * w[q, t] * w[q, mod1(t + 1, T)] for q in 1:ns, t in 1:T) / sum(M .* w .^ 2); a = zeros(B.r, T); b = zeros(B.r, T); for t in 1:T, q in 1:ns; Z = B.Z[q, t]; a[B.zone[q], t] += M[q] * Z * w[q, t]; b[B.zone[q], t] += M[q] * Z^2; end
        hard = sum(eq_); o = sortperm(pq; rev=true)[1:4]; ot = sortperm(pt; rev=true)[1:5]
        @printf("%.2g | %.0f | %.1f | %.1f | %.1f | %.1f | %.2f | %.2f | %.2f %.2f %.2f | %.2f, %.0f | %s | %s\n", e[m], eff(pt), eff(pq), eff(by(q -> d.snode[real_[q]])), eff(by(q -> B.zone[q])), eff(by(q -> at[q][1])), near, sum(a .^ 2 ./ max.(b, 1e-300)) / sum(M .* w .^ 2), sum(pq[h.<=10]), sum(pq[10 .< h .<= 1000]), sum(pq[h.>1000]), hard, eff(max.(et, 0.0)), join([@sprintf("%d, %.0f, %.2f", d.snode[real_[q]], h[q], pq[q]) for q in o], "; "), join(sort(ot), " "))
    end; flush(stdout)
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end]); N = parse(Int, a[3]); zones = parse(Int, get(o, "zones", "16")); d, s = deserialize(a[1]), deserialize(a[2]); g = s.gauss; q = g.cg; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero"))
    PM = BR.PairMoves(lp.pl, sys.lines); x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x; thin, kw = haskey(o, "thin") ? parse.(Float64, split(o["thin"], ",")) : (0.0, 50.0); cg(region) = (; q.tol, region, zones, tiny=true, anew=5, soft=true, sums=true, zsums=true, forces=true, split=true, few=16, levels=true)
    C = BR.Chain(lp, x0; k=s.k, seed=parse(Int, get(o, "seed", "2")), ntask=Threads.nthreads(), shifts=BR.level_shifts(sys)); blocks = haskey(q, :chosen) ? q.chosen.blocks : q.region
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin, kw, cg=cg(blocks)); G.z .= g.z; G.cg.ref .= q.ref
    keep() = (; x=copy(C.x), u=copy(C.u), z=copy(G.z), C.round, r=copy(C.r), t=copy(G.t), G.done); back!(b) = (C.x .= b.x; C.u .= b.u; G.z .= b.z; C.round = b.round; C.r .= b.r; G.t .= b.t; G.done = b.done); b = keep()
    get(o, "blocks", "record") == "new" && (blocks = BR.choose_blocks(G, q.chosen.most; every=:pick, least=get(q.chosen, :least, 0.02), sys); back!(b); G.cg = BR.CG(C, G.W, sys; cg(blocks)...); G.cg.ref .= q.ref); S = G.cg; tol = S.tol; B = S.P.coarse
    names = vcat("fresh", ["own $k" for k in (5, 10, 20)], ["last $k" for k in (10, 20, 40)], "first 20", "four 10"); first_ = Ref{Any}(nothing); past = Matrix{Float64}[]
    println("$(split(BR.block_line(blocks), ",")[1]); coarse vectors $(B.r); thin $thin kw $kw; tol $tol; $(C.ntask) threads"); flush(stdout); BR.step!(G); back!(b); its = Dict(w => Int[] for w in names); fix = Dict(w => Float64[] for w in names)
    for i in 1:N+4
        b = keep(); after = b; line = ""; own = zeros(0, 0)
        for name in (i <= 4 ? names[1:1] : names)
            w = split(name); k = length(w) > 1 ? parse(Int, w[2]) : 0; back!(b); BR.DW[] = w[1] == "fresh" ? nothing : w[1] == "own" ? own[:, 1:k] : w[1] == "last" ? past[end][:, 1:k] : w[1] == "first" ? first_[][:, 1:k] : reduce(hcat, [p[:, 1:k] for p in past])
            BR.KEEP[] = name == "fresh"; empty!(BR.LOG); BR.YS |> empty!; n0 = S.levels.again; fell = sum(values(S.levels.falls)); BR.step!(G)
            if name == "fresh"; after = keep(); e, own = ritz(S.gains, BR.LOG, 40); empty!(BR.YS); haskey(o, "look") && i in (2, 4) && look(S, d, own, e, C); line *= @sprintf("(Ritz %s; below 0.03: %d, 0.1: %d of %d); ", join((@sprintf("%.2g", x) for x in e[1:min(8, end)]), " "), count(<(0.03), e), count(<(0.1), e), length(e)); end
            i > 4 && (push!(its[name], S.its); push!(fix[name], G.last.fix)); line *= @sprintf("%s %d%s%s; ", name, S.its, S.levels.again > n0 ? "*" : "", sum(values(S.levels.falls)) > fell ? "!" : "")
        end
        i == 1 && (first_[] = own); push!(past, own); length(past) > 4 && popfirst!(past); back!(after); println("round $(i-4): ", line); flush(stdout); GC.gc(false)
    end
    N > 0 && for n in names; @printf("%-9s: iterations %.1f, over fresh %.3f; |log factor| median %.2g, 90 %% %.2g\n", n, mean(its[n]), sum(its[n]) / sum(its["fresh"]), quantile(abs.(fix[n]), (0.5, 0.9))...); end
end
main(ARGS)
