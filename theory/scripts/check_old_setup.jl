# 33 §33.7: what a solve costs in iterations if parts of its set-up are some rounds old, or if it stops earlier. The steps' factors, the product with S and the test of the round are always those of the present round.
#   julia --project=. -t 32 theory/scripts/check_old_setup.jl PROBLEM.jls RECORD.jls ROUNDS [seed=2] [zones=16] [blocks=record|new] [thin=Z,KW]
# only=sum: the ways that begin so alone. old=2: in so many rounds the ways with older factors as well.
# Every round from the same state with the same random numbers in all ways; the chain goes on with the present way. copy: a copy of this round's own factors (control); blocks 1: the block chains
# one round old; coarse 1: the coarse chain with its weights one round old (then not symmetric: plain conjugate gradients); flex 1: the same with the direction made conjugate to the last one by a product of its own; sum X: blocks and X times the coarse answer side by side, both from the same residual, so that an iteration needs one product with S in place of two; half: B and G of the coarse chain in 16 bits; tol X: everything fresh, X times the tolerance. Last: Ritz values of the present way.
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
@eval BR begin
    const OLDB = Ref{Any}(nothing); const OLDC = Ref{Any}(nothing); const FLEX = Ref(false); const ADD = Ref(0.0); const HALF = Ref(false); const LOG = NTuple{2,Float64}[]; const PSP = Ref(1.0)
    function block_answers!(put, get, K::Cheap, C::Chain)
        regions = OLDB[] === nothing ? K.regions : OLDB[]::Vector{RegionChain}; T = K.lp.T; nt = min(C.ntask, T); rings = [G for G in regions if G.ring !== nothing]
        isempty(rings) || run_chunks(nt, T) do t, _; @inbounds for G in rings; A = G.ring::DenseRing; for i in 1:A.b; A.v[i, t] = get(G.o + i, t); end; end; end
        solve!(DenseRing[G.ring for G in rings], C.ntask)
        isempty(rings) || run_chunks(nt, T) do t, _; @inbounds for G in rings; A = G.ring::DenseRing; for i in 1:A.b; put(G.o + i, t, A.v[i, t]); end; end; end
        run_free(min(C.ntask, length(regions)), length(regions)) do i, _
            G = regions[i]; G.ring === nothing || return; J = G.tree; v = G.v
            @inbounds for j in eachindex(v); v[j] = get(G.o + J.q[j], J.t[j]); end; solve_columns!(v, J.S, G.Lx); @inbounds for j in eachindex(v); put(G.o + J.q[j], J.t[j], v[j]); end
        end
    end
    function coarse_answer!(w, B::Coarse, ring, C::Chain, b, Sy)
        Z, ring = OLDC[] === nothing ? (B.Z, ring) : OLDC[]; T = size(w, 2); nt = min(C.ntask, T)
        run_chunks(nt, T) do t, _; c = view(ring.v, :, t); fill!(c, 0.0); @inbounds for q in axes(w, 1); c[B.zone[q]] += Z[q, t] * (ADD[] > 0 ? ADD[] * b[q, t] : b[q, t] - Sy[q, t]); end; end; v = solve!(ring, C.ntask)
        run_chunks(nt, T) do t, _; @inbounds for q in axes(w, 1); w[q, t] = Z[q, t] * v[B.zone[q], t]; end; end
    end
    function turn!(L::Levels, be, nt)
        (; y, Sy, p, Sp, part) = L; if FLEX[] && be != 0; run_chunks(nt, length(part)) do t, _; s = 0.0; @inbounds @simd for q in axes(y, 1); s += y[q, t] * Sp[q, t]; end; part[t] = s; end; be = -sum(part) / PSP[]; end; be_ = be
        run_chunks(nt, length(part)) do t, _
            @inbounds if be_ == 0; for q in axes(y, 1); p[q, t] = y[q, t]; Sp[q, t] = Sy[q, t]; end; else; @simd for q in axes(y, 1); p[q, t] = y[q, t] + be_ * p[q, t]; Sp[q, t] = Sy[q, t] + be_ * Sp[q, t]; end; end
            s = 0.0; @inbounds @simd for q in axes(y, 1); s += p[q, t] * Sp[q, t]; end; part[t] = s
        end; PSP[] = sum(part); push!(LOG, (be_, PSP[])); return PSP[]
    end
end
let text = read(joinpath(@__DIR__, "..", "..", "barrier", "src", "cg.jl"), String)      # the coarse chain's difference form with its B and G in 16 bits
    i = findfirst("function differences(", text)[1]; j = findnext("\nend\n", text, i)[end]; Base.include_string(BR, replace(text[i:j], "function differences(" => "function differences_("))
    @eval BR differences(old::Union{Nothing,DiffRing}, A::DenseRing, nt) = (X = differences_(old, A, nt); HALF[] && (X.B .= Float32.(Float16.(X.B)); X.G .= Float32.(Float16.(X.G))); X)
end
"Ritz values from the coefficients of the longest start: 1 / al_j + be_j / al_(j-1) on the diagonal, sqrt(be_j) / al_(j-1) beside it, al = rz / pSp"
function ritz(gains, log)
    n = min(length(gains), length(log)); rz = [sqrt(gains[j] * log[j][2]) for j in 1:n]; al = rz ./ [log[j][2] for j in 1:n]; i = something(findlast(j -> log[j][1] == 0, 1:n), 1); J = i:n
    return eigvals(SymTridiagonal([1 / al[j] + (j == i ? 0.0 : log[j][1] / al[j-1]) for j in J], [sqrt(max(log[j][1], 0.0)) / al[j-1] for j in J[2:end]]))
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end]); N = parse(Int, a[3]); zones = parse(Int, get(o, "zones", "16")); d, s = deserialize(a[1]), deserialize(a[2]); g = s.gauss; q = g.cg; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero"))
    PM = BR.PairMoves(lp.pl, sys.lines); x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x; thin, kw = haskey(o, "thin") ? parse.(Float64, split(o["thin"], ",")) : (0.0, 50.0); cg(region) = (; q.tol, region, zones, tiny=true, anew=5, soft=true, sums=true, zsums=true, forces=true, split=true, few=16, levels=true)
    C = BR.Chain(lp, x0; k=s.k, seed=parse(Int, get(o, "seed", "2")), ntask=Threads.nthreads(), shifts=BR.level_shifts(sys)); blocks = haskey(q, :chosen) ? q.chosen.blocks : q.region
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin, kw, cg=cg(blocks)); G.z .= g.z; G.cg.ref .= q.ref
    keep() = (; x=copy(C.x), u=copy(C.u), z=copy(G.z), C.round, r=copy(C.r), t=copy(G.t), G.done); back!(b) = (C.x .= b.x; C.u .= b.u; G.z .= b.z; C.round = b.round; C.r .= b.r; G.t .= b.t; G.done = b.done); b = keep()
    get(o, "blocks", "record") == "new" && (blocks = BR.choose_blocks(G, q.chosen.most; every=:pick, least=get(q.chosen, :least, 0.02), sys); back!(b); G.cg = BR.CG(C, G.W, sys; cg(blocks)...); G.cg.ref .= q.ref); S = G.cg; tol = S.tol; B = S.P.coarse
    old = parse(Int, get(o, "old", "2")); past = Any[]      # -1: the copy of this round's own factors, a control
    slow = [("copy", -1, -1, false, 1.0), ("blocks 1", 1, 0, false, 1.0), ("coarse 1", 0, 1, false, 1.0), ("flex 1", 0, 1, true, 1.0)]; ways = vcat([("fresh", 0, 0, false, 1.0)], slow, [("sum $x", 0, 0, false, -float(x)) for x in (0.5, 1, 2)], [("half", 0, 0, false, 1.0)], [("tol $x", 0, 0, false, float(x)) for x in (3, 10, 30)]); haskey(o, "only") && (ways = filter(w -> w[1] == "fresh" || startswith(w[1], o["only"]), ways))
    println("$(BR.block_line(blocks)); coarse vectors $(B.r); thin $thin kw $kw; tol $tol; $(C.ntask) threads"); flush(stdout); BR.step!(G); back!(b); its = Dict(w[1] => Int[] for w in ways); fix = Dict(w[1] => Float64[] for w in ways); ok = Dict(w[1] => Bool[] for w in ways)
    for i in 1:N+1
        b = keep(); after = b; line = ""
        for (name, ab, ac, flex, f) in (i <= 1 ? ways[1:1] : ways)
            any(w -> w[1] == name, slow) && i > old + 1 && continue; from(k) = k < 0 ? FRESH : past[end-k+1]
            back!(b); BR.OLDB[] = ab == 0 ? nothing : from(ab).regions; BR.OLDC[] = ac == 0 ? nothing : (from(ac).Z, from(ac).ring); BR.FLEX[] = flex; S.tol = max(f, 1.0) * tol; BR.ADD[] = max(-f, 0.0); BR.HALF[] = name == "half"; empty!(BR.LOG); w = S.levels.again; fell = sum(values(S.levels.falls)); BR.step!(G)
            if name == "fresh"; after = keep(); new = (regions=deepcopy(S.P.regions), Z=copy(B.Z), ring=deepcopy(S.levels.ring)); else; new = nothing; end
            i > 1 && (push!(its[name], S.its); push!(fix[name], G.last.fix); push!(ok[name], G.last.ok); line *= @sprintf("%s %d%s%s; ", name, S.its, S.levels.again > w ? "*" : "", sum(values(S.levels.falls)) > fell ? "!" : ""))
            if name == "fresh"; global FRESH = new; i > 1 && (e = ritz(S.gains, BR.LOG); line *= @sprintf("(Ritz %s ... %s; below 0.03: %d, 0.1: %d of %d); ", join((@sprintf("%.2g", x) for x in e[1:min(8, end)]), " "), join((@sprintf("%.3g", x) for x in e[max(1, end - 2):end]), " "), count(<(0.03), e), count(<(0.1), e), length(e))); end
        end
        push!(past, FRESH); length(past) > 1 && popfirst!(past); back!(after); i > 1 && (println("round $(i-1): ", line); flush(stdout)); GC.gc(false)
    end
    for w in ways; n = w[1]; @printf("%-9s: iterations %.1f, over fresh %.3f; |log factor| median %.2g, 90 %% %.2g; accepted %d of %d, judged differently %d\n", n, mean(its[n]), sum(its[n]) / sum(its["fresh"][1:length(its[n])]), quantile(abs.(fix[n]), (0.5, 0.9))..., count(ok[n]), length(ok[n]), count(ok[n] .!= ok["fresh"][1:length(ok[n])])); end
end
main(ARGS)
